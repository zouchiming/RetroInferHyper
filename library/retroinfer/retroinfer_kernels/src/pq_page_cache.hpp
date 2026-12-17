#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

// One instance per KV head. CPU updates only select GPU slot destinations;
// actual overwrites still occur after the existing GPU gather.
class PQPageCache {
    struct Entry {
        int page = -1;
        uint8_t mask = 0xff;
        int prev = -1;
        int next = -1;
    };
    struct Miss {
        int page;
        int size;
        int staging_offset;
        uint8_t mask;
    };

    std::vector<int> page_slots_;
    std::vector<Entry> slots_;
    std::vector<int> hits_;
    std::vector<Miss> misses_;
    int front_ = -1, back_ = -1;
    int allocated_ = 0;

    void unlink(int slot) {
        auto& e = slots_[slot];
        if (e.prev < 0) front_ = e.next;
        else slots_[e.prev].next = e.next;
        if (e.next < 0) back_ = e.prev;
        else slots_[e.next].prev = e.prev;
    }

    void push_front(int slot) {
        auto& e = slots_[slot];
        e.prev = -1;
        e.next = front_;
        if (front_ < 0) back_ = slot;
        else slots_[front_].prev = slot;
        front_ = slot;
    }

public:
    PQPageCache(int capacity, int pages, int max_consider)
        : page_slots_(pages, -1), slots_(capacity) {
        hits_.reserve(max_consider);
        misses_.reserve(max_consider);
    }

    int slot(int page) const { return page_slots_.at(page); }

    int slot(int page, uint8_t mask) const {
        const int id = slot(page);
        return id >= 0 && slots_[id].mask == mask ? id : -1;
    }

    void begin_access() {
        hits_.clear();
        misses_.clear();
    }

    void hit(int slot_id) { hits_.push_back(slot_id); }
    void miss(int page, int size, int offset, uint8_t mask = 0xff) {
        misses_.push_back({page, size, offset, mask});
    }

    int update(int* staging_offsets, int* sizes, int* destinations) {
        for (auto i = hits_.rbegin(); i != hits_.rend(); ++i) {
            unlink(*i);
            push_front(*i);
        }

        const int count = std::min(misses_.size(), slots_.size());
        for (int i = 0; i < count; ++i) {
            const auto& miss = misses_[i];
            int slot_id = page_slots_[miss.page];
            if (slot_id >= 0) {
                unlink(slot_id);
            } else if (allocated_ < int(slots_.size())) {
                slot_id = allocated_++;
            } else {
                slot_id = back_;
                page_slots_[slots_[slot_id].page] = -1;
                unlink(slot_id);
            }
            slots_[slot_id].page = miss.page;
            slots_[slot_id].mask = miss.mask;
            page_slots_[miss.page] = slot_id;
            push_front(slot_id);
            staging_offsets[i] = miss.staging_offset;
            sizes[i] = miss.size;
            destinations[i] = slot_id;
        }
        return count;
    }

    size_t resident_bytes() const {
        return page_slots_.capacity() * sizeof(int) + slots_.capacity() * sizeof(Entry) +
               hits_.capacity() * sizeof(int) + misses_.capacity() * sizeof(Miss);
    }
};
