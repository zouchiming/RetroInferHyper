#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <list>
#include <unordered_map>
#include <vector>

// Cache exact AIO ranges. HyperPage supplies one aligned physical page per key;
// split and compact layouts keep their original unaligned offsets and lengths.
class HostKVReadCache {
    struct Key {
        int fd;
        int64_t offset;
        size_t bytes;

        bool operator==(const Key& rhs) const {
            return fd == rhs.fd && offset == rhs.offset && bytes == rhs.bytes;
        }
    };

    struct Hash {
        size_t operator()(const Key& key) const {
            auto mix = [](size_t seed, size_t value) {
                return seed ^ (value + 0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2));
            };
            return mix(mix(std::hash<int64_t>{}(key.offset), std::hash<int>{}(key.fd)),
                       std::hash<size_t>{}(key.bytes));
        }
    };

    struct Entry {
        Key key;
        std::vector<char> data;
    };

    const size_t capacity_;
    std::list<Entry> entries_;
    std::unordered_map<Key, std::list<Entry>::iterator, Hash> by_key_;

public:
    explicit HostKVReadCache(size_t capacity) : capacity_(capacity) {}

    size_t capacity() const { return capacity_; }
    size_t entry_count() const { return entries_.size(); }

    size_t resident = 0, peak = 0, hit_ops = 0, hit_bytes = 0, miss_ops = 0, miss_bytes = 0;
    size_t eviction_ops = 0, eviction_bytes = 0, kernel_eviction_ops = 0;

    bool copy_if_cached(int fd, int64_t offset, size_t bytes, char* target) {
        const auto entry = by_key_.find({fd, offset, bytes});
        if (entry == by_key_.end()) {
            ++miss_ops;
            miss_bytes += bytes;
            return false;
        }
        ++hit_ops;
        hit_bytes += bytes;
        entries_.splice(entries_.begin(), entries_, entry->second);
        std::memcpy(target, entry->second->data.data(), bytes);
        return true;
    }

    void remember(int fd, int64_t offset, size_t bytes, const char* source) {
        if (bytes == 0 || bytes > capacity_) return;
        const Key key{fd, offset, bytes};
        const auto existing = by_key_.find(key);
        if (existing != by_key_.end()) {
            entries_.splice(entries_.begin(), entries_, existing->second);
            return;
        }
        while (resident > capacity_ - bytes) {
            const Key& oldest = entries_.back().key;
            resident -= oldest.bytes;
            ++eviction_ops;
            eviction_bytes += oldest.bytes;
            by_key_.erase(oldest);
            entries_.pop_back();
        }
        entries_.push_front({key, std::vector<char>(source, source + bytes)});
        try {
            by_key_.emplace(key, entries_.begin());
        } catch (...) {
            entries_.pop_front();
            throw;
        }
        resident += bytes;
        if (peak < resident) peak = resident;
    }
};
