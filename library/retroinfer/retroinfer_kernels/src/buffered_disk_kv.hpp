#pragma once

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <deque>
#include <exception>
#include <fstream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <vector>
#include <fcntl.h>
#include <linux/aio_abi.h>
#include "host_kv_read_cache.hpp"
#include <sys/syscall.h>
#include <unistd.h>

class BufferedDiskKV {
    using Clock = std::chrono::steady_clock;
    using Op = std::tuple<int, int, int64_t, uintptr_t, size_t>;
    static constexpr int entries = 4096;
    static constexpr int vectors_per_page = 8;
    static constexpr int page_bytes = 4096;

    struct FreeBuffer {
        void operator()(char* ptr) const { std::free(ptr); }
    };
    static char* aligned_buffer(size_t bytes) {
        void* buffer = nullptr;
        if (posix_memalign(&buffer, page_bytes, bytes) != 0) throw std::bad_alloc();
        return static_cast<char*>(buffer);
    }

    struct Group {
        bool token_pages = false;
        int filled = 0;
        int next_page = 0;
        int begin = 0;
        int end = 0;
        int first_page = 0;
        int last_page = 0;
        int full_pages = 0;
        std::vector<int> locations;
        Clock::time_point started, finished;
    };

    struct Miss {
        int* id;
        int destination;
        int size;
        int lane;
        size_t staging_offset;
        size_t scratch_offset;
        int64_t physical_page = -1;
    };

    struct PrefillWrite {
        int slot;
        std::vector<Op> ops;
    };

    struct IoCounters {
        int64_t operations = 0, submissions = 0;
        double submit_s = 0, getevents_s = 0;
    };

    const std::string layout_;
    const int groups_, stride_, stage_stride_, vector_bytes_, slots_;
    const size_t group_bytes_;
    std::vector<Group> states_;
    std::unique_ptr<char[], FreeBuffer> write_buffer_;
    std::unique_ptr<char[], FreeBuffer> second_write_buffer_;
    std::mutex write_mutex_;
    std::condition_variable write_ready_;
    std::deque<PrefillWrite> pending_writes_;
    std::array<bool, 2> busy_write_slots_{};
    std::thread write_worker_;
    std::exception_ptr write_error_;
    bool write_queue_closed_ = false;
    int packing_slot_ = 0;
    IoCounters worker_io_;
    double write_buffer_wait_s_ = 0;
    int64_t queued_write_batches_ = 0;
    bool read_only_ = false;
    std::unique_ptr<char[], FreeBuffer> read_buffer_;
    bool direct_io_ = false;
    std::ofstream token_trace_;
    std::vector<int32_t> trace_batch_;
    int logical_batch_ = 0;
    int64_t staged_vectors_ = 0, requested_pages_ = 0, submitted_pages_ = 0;
    std::vector<Op> reads_, values_;
    std::unique_ptr<HostKVReadCache> host_cache_;
    std::vector<Op> host_missing_, disk_batch_;
    std::vector<Miss> misses_;
    std::unordered_map<int64_t, size_t> seen_;
    std::vector<int> page_to_request_;
    std::vector<std::pair<int64_t, size_t>> unique_pages_;
    std::array<iocb, entries> requests_;
    std::array<iocb*, entries> pointers_;
    std::array<io_event, entries> events_;
    std::array<int64_t, entries> results_;
    aio_context_t context_ = 0;

    template <typename... Args>
    static long call(long number, const char* name, Args... args) {
        long result;
        do { result = syscall(number, args...); } while (result < 0 && errno == EINTR);
        if (result < 0) throw std::system_error(errno, std::generic_category(), name);
        return result;
    }

    static double seconds(Clock::duration duration) {
        return std::chrono::duration<double>(duration).count();
    }

    Group& group(int layer, int index) { return states_.at(size_t(layer) * groups_ + index); }

    void destroy_context() {
        if (context_) {
            call(SYS_io_destroy, "io_destroy", context_);
            context_ = 0;
        }
    }

    void start_io(std::vector<Op>& ops, IoCounters* counters = nullptr) {
        if (!context_) throw std::runtime_error("AIO context is closed");
        auto& submit_time = counters ? counters->submit_s : submit_s;
        auto& completion_time = counters ? counters->getevents_s : getevents_s;
        auto& operation_count = counters ? counters->operations : operations;
        auto& submission_count = counters ? counters->submissions : submissions;
        for (size_t first = 0; first < ops.size();) {
            const auto count = std::min<size_t>(entries, ops.size() - first);
            for (size_t i = 0; i < count; ++i) {
                auto [opcode, fd, offset, address, bytes] = ops[first + i];
                if (direct_io_ && ((offset | address | bytes) & (page_bytes - 1)))
                    throw std::invalid_argument("Unaligned Direct I/O KV operation");
                requests_[i] = {};
                requests_[i].aio_data = i;
                requests_[i].aio_lio_opcode = opcode;
                requests_[i].aio_fildes = fd;
                requests_[i].aio_buf = address;
                requests_[i].aio_offset = offset;
                requests_[i].aio_nbytes = bytes;
                pointers_[i] = &requests_[i];
            }
            auto start = Clock::now();
            const auto submitted = call(SYS_io_submit, "io_submit", context_, count, pointers_.data());
            submit_time += seconds(Clock::now() - start);
            if (submitted == 0) throw std::runtime_error("io_submit made no progress");
            operation_count += submitted;
            ++submission_count;
            try {
                for (long completed = 0; completed < submitted;) {
                    start = Clock::now();
                    const auto received = call(SYS_io_getevents, "io_getevents", context_, 1L,
                                               submitted - completed, events_.data(), nullptr);
                    completion_time += seconds(Clock::now() - start);
                    for (long i = 0; i < received; ++i) {
                        const auto& event = events_[i];
                        results_[event.data] = event.res ? event.res : event.res2;
                    }
                    completed += received;
                }
            } catch (...) {
                destroy_context();
                throw;
            }
            size_t done = first;
            for (long i = 0; i < submitted; ++i) {
                auto& op = ops[first + i];
                const auto bytes = std::get<4>(op);
                const auto result = results_[i];
                if (result <= 0 || size_t(result) > bytes)
                    throw std::system_error(result < 0 ? -result : EIO, std::generic_category(), "KV AIO");
                if (direct_io_ && size_t(result) != bytes)
                    throw std::runtime_error("Short Direct I/O KV operation");
                if (size_t(result) == bytes) {
                    std::swap(ops[done++], op);
                } else {
                    std::get<2>(op) += result;
                    std::get<3>(op) += result;
                    std::get<4>(op) -= result;
                }
            }
            first = done;
        }
    }

    char* packing_buffer() const {
        return packing_slot_ == 0 ? write_buffer_.get() : second_write_buffer_.get();
    }

    void wait_for_write_slot() {
        std::unique_lock<std::mutex> lock(write_mutex_);
        if (busy_write_slots_[packing_slot_] && !write_error_) {
            const auto start = Clock::now();
            write_ready_.wait(lock, [this] { return write_error_ || !busy_write_slots_[packing_slot_]; });
            write_buffer_wait_s_ += seconds(Clock::now() - start);
        }
        if (write_error_) std::rethrow_exception(write_error_);
    }

    void enqueue_prefill_write(std::vector<Op> ops) {
        if (ops.empty()) return;
        {
            std::lock_guard<std::mutex> lock(write_mutex_);
            if (write_error_) std::rethrow_exception(write_error_);
            if (busy_write_slots_[packing_slot_]) throw std::logic_error("KV write buffer is still busy");
            pending_writes_.push_back({packing_slot_, std::move(ops)});
            busy_write_slots_[packing_slot_] = true;
            packing_slot_ = 1 - packing_slot_;
            ++queued_write_batches_;
        }
        write_ready_.notify_all();
    }

    void prefill_writer() {
        try {
            while (true) {
                std::unique_lock<std::mutex> lock(write_mutex_);
                write_ready_.wait(lock, [this] { return write_queue_closed_ || !pending_writes_.empty(); });
                if (pending_writes_.empty()) return;
                auto current = std::move(pending_writes_.front());
                pending_writes_.pop_front();
                lock.unlock();
                // Both AIO submission and completion may block on storage.
                start_io(current.ops, &worker_io_);
                lock.lock();
                busy_write_slots_[current.slot] = false;
                lock.unlock();
                write_ready_.notify_all();
            }
        } catch (...) {
            {
                std::lock_guard<std::mutex> lock(write_mutex_);
                write_error_ = std::current_exception();
                pending_writes_.clear();
            }
            write_ready_.notify_all();
        }
    }

public:
    int64_t operations = 0, submissions = 0, logical_reads = 0, read_ops = 0, write_ops = 0;
    int64_t read_bytes = 0, write_bytes = 0, packed_chunks = 0, plan_groups = 0;
    int64_t full_pages_written = 0, tail_pages_written = 0;
    double submit_s = 0, getevents_s = 0, construct_s = 0;
    bool baseline_lookup = false, profile_lookup = false;
    double read_map_s = 0, read_dedup_s = 0, read_sort_s = 0, read_ops_s = 0;
    double page_lookup_enqueue_s = 0, page_lookup_wait_s = 0, page_lookup_scan_s = 0;
    double page_update_enqueue_s = 0;
    double host_ram_probe_s = 0, host_ram_fill_s = 0, host_kernel_evict_s = 0, host_disk_s = 0;

    void set_direct_io(bool enabled) {
        if (write_worker_.joinable()) throw std::logic_error("Prefill writer is active");
        if (enabled && !hyper()) throw std::invalid_argument("Direct I/O requires HyperPage");
        direct_io_ = enabled;
    }

    void enable_async_prefill_writes() {
        if (!direct_io_ || read_only_ || write_queue_closed_ || write_worker_.joinable())
            throw std::logic_error("Async Prefill writes require writable Direct I/O");
        second_write_buffer_.reset(aligned_buffer(groups_ * group_bytes_));
        write_worker_ = std::thread([this] { prefill_writer(); });
    }

    void finish_prefill_writes() {
        if (!write_worker_.joinable()) {
            if (write_error_) std::rethrow_exception(write_error_);
            return;
        }
        {
            std::lock_guard<std::mutex> lock(write_mutex_);
            write_queue_closed_ = true;
        }
        write_ready_.notify_all();
        write_worker_.join();
        operations += worker_io_.operations;
        submissions += worker_io_.submissions;
        submit_s += worker_io_.submit_s;
        getevents_s += worker_io_.getevents_s;
        packing_slot_ = 0;
        second_write_buffer_.reset();
        if (write_error_) std::rethrow_exception(write_error_);
    }

    std::tuple<int64_t, double, double, double> async_prefill_write_stats() const {
        if (write_worker_.joinable()) throw std::logic_error("Drain Prefill writes before reading stats");
        return {queued_write_batches_, write_buffer_wait_s_, worker_io_.submit_s, worker_io_.getevents_s};
    }
    void capture_tokens(const std::string& path) {
        token_trace_.open(path, std::ios::binary | std::ios::trunc);
        if (!token_trace_) throw std::runtime_error("Cannot open token trace");
    }
    void finish_token_trace() {
        if (token_trace_.is_open()) {
            token_trace_.close();
            if (token_trace_.fail()) throw std::runtime_error("Cannot finish token trace");
        }
    }
    std::array<int64_t, 3> token_io_stats() const {
        return {staged_vectors_, requested_pages_, submitted_pages_};
    }
    void set_token_locations(int layer, int first, const int* positions, int rows, int cols) {
        if (!hyper() || cols != stride_ || first < 0 || rows > groups_ - first)
            throw std::invalid_argument("Invalid token layout shape");
        for (int i = 0; i < rows; ++i) {
            auto& state = group(layer, first + i);
            if (state.filled || state.token_pages || state.next_page)
                throw std::logic_error("Token layout must be set before initial write");
            state.token_pages = true;
            const int* row = positions + size_t(i) * cols;
            state.locations.assign(row, row + cols);
        }
    }

    void configure_host_read_cache(size_t capacity) {
        if (host_cache_) throw std::logic_error("Host KV read cache is already configured");
        host_cache_ = std::make_unique<HostKVReadCache>(capacity);
    }

    const HostKVReadCache& host_cache_stats() const {
        if (!host_cache_) throw std::logic_error("Host KV read cache is not configured");
        return *host_cache_;
    }
    int64_t page_pool_batches = 0;

    void configure_lookup(bool baseline, bool profile) {
        baseline_lookup = baseline;
        profile_lookup = profile;
        if (hyper() && !baseline) {
            if (page_to_request_.empty())
                page_to_request_.assign(size_t(groups_) * slots_, -1);
        }
        else
            page_to_request_.clear();
    }

    Clock::time_point lookup_time() const {
        return profile_lookup ? Clock::now() : Clock::time_point{};
    }

    void lookup_elapsed(double& total, Clock::time_point begin) const {
        if (profile_lookup) total += seconds(Clock::now() - begin);
    }

    BufferedDiskKV(const std::string& layout, int layers, int groups, int stride, int clusters,
                   int dim, int stage_stride)
        : layout_(layout), groups_(groups), stride_(stride), stage_stride_(stage_stride),
          vector_bytes_(dim * sizeof(uint16_t)),
          slots_((stride + (vectors_per_page - 1) * clusters) / vectors_per_page),
          group_bytes_(hyper() ? size_t(slots_) * page_bytes : size_t(stride) * 2 * vector_bytes_),
          states_(size_t(layers) * groups) {
        if (layout != "split" && layout != "paired_compact" && layout != "hyperpage")
            throw std::invalid_argument("Unsupported buffered KV layout");
        if (fused() && dim != 128) throw std::invalid_argument("Paired KV requires dimension 128");
        if (fused()) {
            write_buffer_.reset(aligned_buffer(groups_ * group_bytes_));
            read_buffer_.reset(aligned_buffer(size_t(groups_) * stage_stride_ * page_bytes));
        }
        configure_lookup(false, false);
        call(SYS_io_setup, "io_setup", entries, &context_);
    }

    ~BufferedDiskKV() { try { close(); } catch (...) {} }
    void close() {
        try {
            finish_prefill_writes();
        } catch (...) {
            destroy_context();
            throw;
        }
        destroy_context();
    }
    bool hyper() const { return layout_ == "hyperpage"; }
    bool fused() const { return layout_ != "split"; }
    size_t file_bytes() const {
        return groups_ * (fused() ? group_bytes_ : size_t(stride_) * vector_bytes_);
    }
    size_t metadata_bytes() const {
        size_t size = 0;
        for (const auto& state : states_) size += state.locations.capacity() * sizeof(int);
        return size;
    }
    size_t write_buffer_bytes() const { return write_buffer_ ? groups_ * group_bytes_ : 0; }
    int groups() const { return groups_; }
    int stride() const { return stride_; }

    void make_read_only() {
        if (write_worker_.joinable()) throw std::logic_error("Prefill writer is active");
        write_buffer_.reset();
        read_only_ = true;
    }

    void save_locations(int layer, int* locations) {
        if (!hyper()) throw std::invalid_argument("Only HyperPage has a persisted page map");
        for (int head = 0; head < groups_; ++head) {
            const auto& source = group(layer, head).locations;
            if (source.size() != size_t(stride_)) throw std::runtime_error("Uninitialized HyperPage map");
            std::copy(source.begin(), source.end(), locations + size_t(head) * stride_);
        }
    }

    void load_locations(int layer, const int* locations) {
        if (!hyper() || !read_only_) throw std::invalid_argument("Expected read-only HyperPage");
        for (int head = 0; head < groups_; ++head) {
            const auto* source = locations + size_t(head) * stride_;
            for (int offset = 0; offset < stride_; ++offset)
                if (source[offset] < -1 || source[offset] >= slots_ * vectors_per_page)
                    throw std::runtime_error("Invalid persisted HyperPage map location");
            group(layer, head).locations.assign(source, source + stride_);
        }
    }

    void prepare_write(int layer, int first_group, const int* counts, int rows, int columns,
                       const std::string& mode, const std::vector<std::vector<std::vector<int>>>& plans) {
        if (read_only_) throw std::runtime_error("Cannot pack into a read-only checkpoint");
        if (write_worker_.joinable()) wait_for_write_slot();
        if (first_group < 0 || first_group + rows > groups_ || (!plans.empty() && int(plans.size()) != rows))
            throw std::invalid_argument("Invalid KV construction group range");
        for (int row = 0; row < rows; ++row) {
            auto& state = group(layer, first_group + row);
            state.begin = state.filled;
            state.end = state.begin;
            state.first_page = state.next_page;
            state.started = state.finished = {};
            state.full_pages = 0;
            std::vector<std::pair<int, int>> tails;
            for (int column = 0; column < columns; ++column) {
                const int count = counts[row * columns + column];
                if (count < 0 || count > stride_ - state.end)
                    throw std::invalid_argument("Cluster exceeds the reserved KV stride");
                if (count == 0) continue;
                const int full = count / vectors_per_page;
                const int tail = count % vectors_per_page;
                if (hyper() && tail)
                    tails.emplace_back(state.end + full * vectors_per_page, tail);
                state.full_pages += full;
                packed_chunks += full + (tail != 0);
                state.end += count;
            }
            if (state.token_pages) {
                if (state.begin != 0) throw std::logic_error("Token layout does not support index append");
                std::vector<bool> seen(size_t(slots_) * vectors_per_page);
                int last = -1;
                for (int i = 0; i < state.end; ++i) {
                    const int position = state.locations[i];
                    if (position < 0 || size_t(position) >= seen.size() || seen[position])
                        throw std::invalid_argument("Duplicate or out-of-range token location");
                    seen[position] = true;
                    last = std::max(last, position);
                }
                state.last_page = (last + vectors_per_page) / vectors_per_page;
                auto* head = packing_buffer() + size_t(first_group + row) * group_bytes_;
                for (int position = 0; position < state.last_page * vectors_per_page; ++position) {
                    if (seen[position]) continue;
                    auto* key = head + size_t(position / vectors_per_page) * page_bytes
                        + (position % vectors_per_page) * vector_bytes_;
                    std::memset(key, 0, vector_bytes_);
                    std::memset(key + vectors_per_page * vector_bytes_, 0, vector_bytes_);
                }
                continue;
            }
            state.last_page = state.first_page + state.full_pages;
            if (!hyper()) continue;
            if (state.locations.empty()) state.locations.resize(stride_, -1);

            auto add_page = [&]() {
                if (state.last_page >= slots_) throw std::runtime_error("KV page range overflow");
                return state.last_page++;
            };
            if (state.last_page > slots_) throw std::runtime_error("KV page range overflow");
            if (!plans.empty()) {
                for (const auto& page : plans[row]) {
                    if (page.empty()) throw std::invalid_argument("Empty page in learned KV plan");
                    const int slot = add_page();
                    int lane = 0;
                    for (int offset : page) {
                        auto tail = std::lower_bound(tails.begin(), tails.end(), std::pair<int, int>{offset, 0});
                        if (tail == tails.end() || tail->first != offset || state.locations[offset] >= 0 ||
                            lane + tail->second > vectors_per_page)
                            throw std::invalid_argument("Invalid tail in learned KV plan");
                        state.locations[offset] = slot * vectors_per_page + lane;
                        lane += tail->second;
                    }
                    clear_tail_padding(first_group + row, slot, lane);
                }
                ++plan_groups;
            } else if (mode == "padded") {
                for (auto [offset, width] : tails) {
                    const int slot = add_page();
                    state.locations[offset] = slot * vectors_per_page;
                    clear_tail_padding(first_group + row, slot, width);
                }
            } else {
                std::array<std::vector<int>, vectors_per_page + 1> free;
                for (auto [offset, width] : tails) {
                    int room = width;
                    while (room < vectors_per_page && free[room].empty()) ++room;
                    int slot;
                    if (room == vectors_per_page) {
                        slot = add_page();
                    } else {
                        slot = free[room].back();
                        free[room].pop_back();
                    }
                    state.locations[offset] = slot * vectors_per_page + vectors_per_page - room;
                    if (room > width) free[room - width].push_back(slot);
                }
                for (int room = 1; room < vectors_per_page; ++room)
                    for (int slot : free[room])
                        clear_tail_padding(first_group + row, slot, vectors_per_page - room);
            }
            for (auto [offset, width] : tails)
                if (state.locations[offset] < 0) throw std::invalid_argument("Missing tail in learned KV plan");
        }
    }

    void clear_tail_padding(int head, int slot, int lanes) {
        auto* page = packing_buffer() + size_t(head) * group_bytes_ + size_t(slot) * page_bytes;
        const auto padding = (vectors_per_page - lanes) * vector_bytes_;
        std::memset(page + lanes * vector_bytes_, 0, padding);
        std::memset(page + (vectors_per_page + lanes) * vector_bytes_, 0, padding);
    }

    int begin_copy(int layer, int head) {
        auto& state = group(layer, head);
        state.started = Clock::now();
        return state.first_page;
    }
    void end_copy(int layer, int head) { group(layer, head).finished = Clock::now(); }

    void copy_cluster(int layer, int head, int start, int count, const int* tokens,
                      const uint16_t* keys, const uint16_t* values, int& next_full_page) {
        auto& state = group(layer, head);
        char* buffer = packing_buffer() + size_t(head) * group_bytes_;
        const int dim = vector_bytes_ / sizeof(uint16_t);
        if (state.token_pages) {
            for (int i = 0; i < count; ++i) {
                const int location = state.locations.at(start + i);
                auto* k = buffer + size_t(location / vectors_per_page) * page_bytes
                    + (location % vectors_per_page) * vector_bytes_;
                std::memcpy(k, keys + tokens[i] * dim, vector_bytes_);
                std::memcpy(k + vectors_per_page * vector_bytes_, values + tokens[i] * dim, vector_bytes_);
            }
            return;
        }
        for (int chunk = 0; chunk < count; chunk += vectors_per_page) {
            const int size = std::min(vectors_per_page, count - chunk);
            const int offset = start + chunk;
            char* k;
            char* v;
            if (hyper()) {
                if (size == vectors_per_page) state.locations[offset] = next_full_page++ * vectors_per_page;
                const int location = state.locations[offset];
                k = buffer + size_t(location / vectors_per_page) * page_bytes
                    + (location % vectors_per_page) * vector_bytes_;
                v = k + vectors_per_page * vector_bytes_;
            } else {
                k = buffer + size_t(offset) * 2 * vector_bytes_;
                v = k + size * vector_bytes_;
            }
            for (int lane = 0; lane < size; ++lane) {
                const int token = tokens[chunk + lane];
                std::memcpy(k + lane * vector_bytes_, keys + token * dim, vector_bytes_);
                std::memcpy(v + lane * vector_bytes_, values + token * dim, vector_bytes_);
            }
        }
    }

    void finish_construction(int layer, int first, int rows) {
        auto started = Clock::time_point::max(), finished = Clock::time_point::min();
        for (int head = first; head < first + rows; ++head) {
            const auto& state = group(layer, head);
            started = std::min(started, state.started);
            finished = std::max(finished, state.finished);
        }
        if (finished >= started) construct_s += seconds(finished - started);
    }

    void write_fused(int layer, int first, int rows, int fd) {
        if (read_only_) throw std::runtime_error("Cannot write a read-only checkpoint");
        std::vector<Op> ops;
        for (int head = first; head < first + rows; ++head) {
            const auto& state = group(layer, head);
            const int64_t offset = hyper() ? int64_t(state.first_page) * page_bytes
                                           : int64_t(state.begin) * 2 * vector_bytes_;
            const size_t bytes = hyper() ? size_t(state.last_page - state.first_page) * page_bytes
                                         : size_t(state.end - state.begin) * 2 * vector_bytes_;
            if (bytes) {
                const auto position = head * group_bytes_ + offset;
                ops.emplace_back(IOCB_CMD_PWRITE, fd, position, uintptr_t(packing_buffer() + position), bytes);
            }
        }
        if (write_worker_.joinable()) {
            for (const auto& op : ops) write_bytes += std::get<4>(op);
            write_ops += ops.size();
            enqueue_prefill_write(std::move(ops));
        } else {
            write(std::move(ops));
        }
        for (int head = first; head < first + rows; ++head) {
            auto& state = group(layer, head);
            state.filled = state.end;
            state.next_page = state.last_page;
            if (hyper()) {
                full_pages_written += state.full_pages;
                tail_pages_written += state.last_page - state.first_page - state.full_pages;
            }
        }
    }

    void write(std::vector<Op> ops) {
        if (write_worker_.joinable()) throw std::logic_error("Prefill writer is active");
        if (read_only_) throw std::runtime_error("Cannot write a read-only checkpoint");
        ops.erase(std::remove_if(ops.begin(), ops.end(), [](const Op& op) { return std::get<4>(op) == 0; }), ops.end());
        for (const auto& op : ops) write_bytes += std::get<4>(op);
        write_ops += ops.size();
        start_io(ops);
    }

    void prepare_reads(int layer, int k_fd, int v_fd, char* stage_k, char* stage_v,
                       const int* nums, int* ids, const int* sizes, const int* starts, int row_width, const uint8_t* masks = nullptr) {
        const auto begin = lookup_time();
        reads_.clear();
        values_.clear();
        misses_.clear();
        trace_batch_.clear();
        logical_batch_ = 0;
        for (int head = 0; head < groups_; ++head) {
            const auto count = nums[head];
            if (count < 0 || count > row_width) throw std::runtime_error("Invalid KV miss count");
            for (int column = 0; column < count; ++column) {
                const int i = head * row_width + column;
                const int size = sizes[i], source = ids[i], destination = starts[i];
                if (size <= 0) continue;
                if (source < 0 || source > stride_ - size || destination < 0 || destination > stage_stride_ - size)
                    throw std::runtime_error("Invalid KV miss range");
                ++logical_batch_;
                staged_vectors_ += size;
                const size_t stage = (size_t(head) * stage_stride_ + destination) * vector_bytes_;
                if (masks) {
                    if (!hyper()) throw std::logic_error("Masked KV requires HyperPage");
                    const auto& state = group(layer, head);
                    int copied = 0;
                    for (int lane = 0; lane < vectors_per_page; ++lane) {
                        if (!(masks[i] & (1u << lane))) continue;
                        if (source + lane >= state.filled)
                            throw std::out_of_range("Token mask exceeds stored KV");
                        const int location = state.token_pages ? state.locations.at(source + lane)
                                                               : state.locations.at(source) + lane;
                        if (location < 0) throw std::runtime_error("Missing token location");
                        const int64_t page = int64_t(head) * slots_ + location / vectors_per_page;
                        misses_.push_back({copied ? nullptr : ids + i, destination, 1,
                                           location % vectors_per_page,
                                           stage + size_t(copied) * vector_bytes_, 0, page});
                        if (token_trace_.is_open()) {
                            trace_batch_.push_back(head);
                            trace_batch_.push_back(source + lane);
                        }
                        ++copied;
                    }
                    if (copied != size) throw std::logic_error("Token mask size mismatch");
                    continue;
                }
                if (!fused()) {
                    const auto offset = (int64_t(head) * stride_ + source) * vector_bytes_;
                    reads_.emplace_back(IOCB_CMD_PREAD, k_fd, offset, uintptr_t(stage_k + stage), size * vector_bytes_);
                    values_.emplace_back(IOCB_CMD_PREAD, v_fd, offset, uintptr_t(stage_v + stage), size * vector_bytes_);
                    misses_.push_back({ids + i, destination, size, 0, stage, 0});
                    continue;
                }
                if (size > vectors_per_page || misses_.size() >= size_t(groups_) * stage_stride_)
                    throw std::runtime_error("Paired KV staging overflow");
                if (hyper()) {
                    const auto& state = group(layer, head);
                    const int location = state.locations.at(source);
                    const int lane = location % vectors_per_page;
                    if (location < 0 || lane + size > vectors_per_page)
                        throw std::runtime_error("No complete KV chunk at this location");
                    const int64_t page = int64_t(head) * slots_ + location / vectors_per_page;
                    misses_.push_back({ids + i, destination, size, lane, stage, 0, page});
                } else {
                    const auto scratch = reads_.size() * page_bytes;
                    const int64_t offset = (int64_t(head) * stride_ + source) * 2 * vector_bytes_;
                    reads_.emplace_back(IOCB_CMD_PREAD, k_fd, offset,
                                        uintptr_t(read_buffer_.get() + scratch), size * 2 * vector_bytes_);
                    misses_.push_back({ids + i, destination, size, 0, stage, scratch});
                }
            }
        }
        if (token_trace_.is_open()) {
            const int32_t header[] = {layer, int32_t(trace_batch_.size() / 2)};
            token_trace_.write(reinterpret_cast<const char*>(header), sizeof(header));
            token_trace_.write(reinterpret_cast<const char*>(trace_batch_.data()), trace_batch_.size() * sizeof(int32_t));
            if (!token_trace_) throw std::runtime_error("Cannot write token trace");
        }
        if (!fused()) reads_.insert(reads_.end(), values_.begin(), values_.end());
        lookup_elapsed(read_map_s, begin);
        if (!hyper() || misses_.empty()) return;
        if (baseline_lookup) prepare_hyper_reads_baseline(k_fd);
        else prepare_hyper_reads(k_fd);
    }

    void prepare_hyper_reads_baseline(int fd) {
        auto begin = lookup_time();
        seen_.clear();
        for (auto& miss : misses_) {
            const auto scratch = reads_.size() * page_bytes;
            const auto [entry, inserted] = seen_.emplace(miss.physical_page, scratch);
            miss.scratch_offset = entry->second;
            if (inserted)
                reads_.emplace_back(IOCB_CMD_PREAD, fd, miss.physical_page * page_bytes,
                                    uintptr_t(read_buffer_.get() + scratch), page_bytes);
        }
        lookup_elapsed(read_dedup_s, begin);
        begin = lookup_time();
        std::sort(reads_.begin(), reads_.end(), [](const Op& a, const Op& b) {
            return std::get<2>(a) < std::get<2>(b);
        });
        lookup_elapsed(read_sort_s, begin);
    }

    void prepare_hyper_reads(int fd) {
        auto begin = lookup_time();
        unique_pages_.clear();
        unique_pages_.reserve(misses_.size());
        reads_.reserve(misses_.size());
        for (auto& miss : misses_) {
            const auto page = miss.physical_page;
            auto& request = page_to_request_[page];
            if (request < 0) {
                request = static_cast<int>(unique_pages_.size());
                unique_pages_.emplace_back(page, size_t(request) * page_bytes);
            }
            miss.scratch_offset = size_t(request) * page_bytes;
        }
        lookup_elapsed(read_dedup_s, begin);
        begin = lookup_time();
        std::sort(unique_pages_.begin(), unique_pages_.end());
        lookup_elapsed(read_sort_s, begin);
        begin = lookup_time();
        for (auto [page, scratch] : unique_pages_) {
            reads_.emplace_back(IOCB_CMD_PREAD, fd, page * page_bytes,
                                uintptr_t(read_buffer_.get() + scratch), page_bytes);
            page_to_request_[page] = -1;
        }
        lookup_elapsed(read_ops_s, begin);
    }

    bool has_reads() const { return !reads_.empty(); }

    void read() {
        if (write_worker_.joinable()) throw std::logic_error("Drain Prefill writes before Decode");
        logical_reads += logical_batch_;
        if (hyper()) requested_pages_ += reads_.size();
        if (!host_cache_) {
            for (const auto& op : reads_) read_bytes += std::get<4>(op);
            read_ops += reads_.size();
            start_io(reads_);
            return;
        }

        auto begin = Clock::now();
        host_missing_.clear();
        for (const auto& op : reads_) {
            const auto [opcode, fd, offset, address, bytes] = op;
            if (!host_cache_->copy_if_cached(fd, offset, bytes, reinterpret_cast<char*>(address)))
                host_missing_.push_back(op);
        }
        host_ram_probe_s += seconds(Clock::now() - begin);
        if (host_missing_.empty()) return;

        begin = Clock::now();
        read_ops += host_missing_.size();
        if (hyper()) submitted_pages_ += host_missing_.size();
        for (const auto& op : host_missing_) read_bytes += std::get<4>(op);
        disk_batch_ = host_missing_;
        start_io(disk_batch_);
        host_disk_s += seconds(Clock::now() - begin);

        begin = Clock::now();
        for (const auto& op : host_missing_) {
            const auto [opcode, fd, offset, address, bytes] = op;
            host_cache_->remember(fd, offset, bytes, reinterpret_cast<const char*>(address));
        }
        host_ram_fill_s += seconds(Clock::now() - begin);

        if (direct_io_) return;

        // Separate the explicit RAM LRU from Linux file-page reuse. The read
        // list is grouped by file (split), or uses one file (paired/HyperPage).
        begin = Clock::now();
        int previous_fd = -1;
        for (const auto& op : host_missing_) {
            const int fd = std::get<1>(op);
            if (fd == previous_fd) continue;
            const int status = posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
            if (status != 0) throw std::system_error(status, std::generic_category(), "KV DONTNEED");
            previous_fd = fd;
            ++host_cache_->kernel_eviction_ops;
        }
        host_kernel_evict_s += seconds(Clock::now() - begin);
    }

    void unpack(char* stage_k, char* stage_v) {
        for (const auto& miss : misses_) {
            if (fused()) {
                const char* k = read_buffer_.get() + miss.scratch_offset + miss.lane * vector_bytes_;
                const char* v = k + (hyper() ? vectors_per_page : miss.size) * vector_bytes_;
                const size_t bytes = miss.size * vector_bytes_;
                std::memcpy(stage_k + miss.staging_offset, k, bytes);
                std::memcpy(stage_v + miss.staging_offset, v, bytes);
            }
            if (miss.id) *miss.id = miss.destination;
        }
    }
};
