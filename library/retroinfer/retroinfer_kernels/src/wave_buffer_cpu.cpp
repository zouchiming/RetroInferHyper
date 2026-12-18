#include <pybind11/pybind11.h>
#include <torch/extension.h>

#include <iostream>
#include <unordered_map>
#include <unordered_set>
#include <list>
#include <vector>
#include <tuple>
#include <stdexcept>
#include <omp.h>
#include "thread_pool.hpp"
#include "buffered_disk_kv.hpp"
#include "hyperpage_pq.hpp"
#include "pq_page_cache.hpp"
#include <pybind11/stl.h>

#define PRE_ALLOCATED_NUM 4


class ThreadPool {
    private:
        MyThreadPool* threadpool;
    
    public:
        ThreadPool(int num_threads) {
            threadpool = new MyThreadPool();
            threadpool->Start(static_cast<uint32_t>(num_threads));
        }

        ~ThreadPool() {
            threadpool->Stop();
            delete threadpool;
        }

        MyThreadPool* get() {
            return threadpool;
        }
};


struct ClusterDescriptor {
    bool inBlockCache = false;      // whether the cluster is in the block cache
    int* GPUBlockIDs = nullptr;     // GPU block ids of the cluster, can be incontiguous
    int PQPageBegin = 0;
    int CPUStartIndex = 0;          // start CPU vector index of the cluster
    int BlockNum = 0;               // number of blocks of the cluster
    int LastBlockSize = 0;          // valid vector number of the last block (only last block may be not full)
    std::list<int64_t>::iterator LRUEntryPointer; // pointer for the cluster in the LRU list
};


class BufferManager {
private:
    const int capacity;             // number of total blocks for LRU Cache
    const int block_size;           // full vector number for one block
    const int max_consider_block;   // max consider block number for each group
    ClusterDescriptor* cluster_descriptors; // cluster descriptors
    std::unordered_set<int> free_block_ids; // free block ids
    std::list<int64_t> lru_keys;            // LRU list for recently used keys

    int miss_num = 0;                   // number of missing keys
    int hit_num = 0;                    // number of hit keys
    int64_t* _miss_keys = nullptr;      // missing keys
    int64_t* _hit_keys = nullptr;       // hit keys
    std::vector<int> _miss_offsets;   // staging offset of each full, admissible cluster

    inline void removeLeastRecentlyUsed() noexcept {
        if (lru_keys.empty()) return;

        // find the least recently used key
        const int64_t lru_key = lru_keys.back();
        lru_keys.pop_back();

        // collect its block ids
        int* block_ids = cluster_descriptors[lru_key].GPUBlockIDs;
        free_block_ids.insert(block_ids, block_ids + cluster_descriptors[lru_key].BlockNum);

        // set to miss
        cluster_descriptors[lru_key].inBlockCache = false;
    }

public:
    BufferManager(int capacity, int nprobe, int block_size, int max_consider_block, ClusterDescriptor* cluster_descriptors)
     : capacity(capacity), block_size(block_size), max_consider_block(max_consider_block),
     cluster_descriptors(cluster_descriptors), _miss_offsets(nprobe) {
        // set free block ids
        free_block_ids.reserve(capacity);
        for (int i = 0; i < capacity; ++i) {
            free_block_ids.insert(i);
        }

        _miss_keys = new int64_t[nprobe];
        _hit_keys = new int64_t[nprobe];
        miss_num = 0;
        hit_num = 0;
    }

    ~BufferManager() {
        free_block_ids.clear();
        lru_keys.clear();
        if (_miss_keys != nullptr) delete[] _miss_keys;
        if (_hit_keys != nullptr) delete[] _hit_keys;
        cluster_descriptors = nullptr;
    }

    inline std::tuple<int, int> batch_update(
        int* update_block_ids, int* update_block_sizes, int* update_block_sizes_cumsum
    ) noexcept {
        // reverse iterate over the hit keys and update the LRU order.
        for (int i = hit_num - 1; i >= 0; --i) {
            const int64_t& key = _hit_keys[i];
            auto& cluster_descriptor = cluster_descriptors[key];

            // update LRU order
            lru_keys.erase(cluster_descriptor.LRUEntryPointer);
            lru_keys.push_front(key);
            cluster_descriptor.LRUEntryPointer = lru_keys.begin();
        }

        int admiss_num = 0;             // number of admissible keys
        int total_blocks_needed = 0;    // total number of blocks needed for cache update
        // iterate sequentially over the miss keys and filter out keys that exceed the capacity.
        for (int i = 0; i < miss_num; ++i) {
            const int64_t& key = _miss_keys[i];
            auto& cluster_descriptor = cluster_descriptors[key];

            if (total_blocks_needed + cluster_descriptor.BlockNum <= capacity) {
                admiss_num++;
                total_blocks_needed += cluster_descriptor.BlockNum;
            } else {
                // exceed capacity, drop the following keys
                break;
            }
        }

        if (admiss_num == 0) {
            // reset
            miss_num = 0;
            hit_num = 0;
            return { 0, 0 };
        }

        // evict to ensure the have enough space for the admissible keys
        while (free_block_ids.size() < static_cast<size_t>(total_blocks_needed)) {
            removeLeastRecentlyUsed();
        }

        // insert the admissible keys into the cache
        int update_block_num = 0;
        int update_cumsum = 0;
        for (int i = 0; i < admiss_num; ++i) {
            const int64_t& key = _miss_keys[i];
            auto& cluster_descriptor = cluster_descriptors[key];

            update_cumsum = _miss_offsets[i];
            cluster_descriptor.inBlockCache = true;

            auto free_it = free_block_ids.begin();
            for (int j = 0; j < cluster_descriptor.BlockNum - 1; ++j) {
                const int block_id = *free_it;
                free_block_ids.erase(free_it++);
                cluster_descriptor.GPUBlockIDs[j] = block_id;
                update_block_ids[update_block_num] = block_id;
                update_block_sizes[update_block_num] = block_size;
                update_block_sizes_cumsum[update_block_num] = update_cumsum;
                update_cumsum += block_size;
                update_block_num++;
            }
            // last block
            const int block_id = *free_it;
            free_block_ids.erase(free_it++);
            cluster_descriptor.GPUBlockIDs[cluster_descriptor.BlockNum - 1] = block_id;
            update_block_ids[update_block_num] = block_id;
            update_block_sizes[update_block_num] = cluster_descriptor.LastBlockSize;
            update_block_sizes_cumsum[update_block_num] = update_cumsum;
            update_cumsum += cluster_descriptor.LastBlockSize;
            update_block_num++;

            // update LRU order
            lru_keys.push_front(key);
            cluster_descriptor.LRUEntryPointer = lru_keys.begin();
        }

        // if (update_block_num != total_blocks_needed) {
        //     throw std::runtime_error("Update block ids size mismatch!");
        // }

        // reset
        miss_num = 0;
        hit_num = 0;

        return { admiss_num, update_block_num };
    }

    inline std::tuple<int, int, int, int> batch_access(
        const int64_t* keys, const int num, 
        int* hit_block_ids, int* hit_block_sizes, int* hit_block_sizes_cumsum,
        int* miss_block_ids, int* miss_block_sizes, int* miss_block_sizes_cumsum,
        HyperPagePQ* pq, int head
    ) noexcept {
        if (num == 0) {
            return { 0, 0, 0, 0 };
        }

        miss_num = 0;
        hit_num = 0;
        int hit_block_num = 0;
        int miss_block_num = 0;
        int hit_cumsum = 0;
        int miss_cumsum = 0;
        int consider_block_num = 0;

        for (int i = 0; i < num; ++i) {
            const int64_t& key = keys[i];
            auto& cluster_descriptor = cluster_descriptors[key];
            
            consider_block_num += cluster_descriptor.BlockNum;
            // ignore clusters that can not fit in the buffer
            if (consider_block_num > max_consider_block) {
                printf("Warning: retrieved pages exceeds max consider pages, will skip the remaining clusters, please increase buffer_cluster_num to solve this.\n");
                break;
            }
            
            if (cluster_descriptor.BlockNum == 0) continue;
            // A partial cluster can be used this step but cannot enter the whole-cluster LRU.
            if (!cluster_descriptor.inBlockCache) {
                const auto* selected = pq ? pq->select_pages(head, i, cluster_descriptor.CPUStartIndex,
                                                             cluster_descriptor.BlockNum,
                                                             cluster_descriptor.LastBlockSize, block_size) : nullptr;
                if (selected != nullptr) {
                    for (const auto& page : *selected) {
                        const int size = page.index + 1 == cluster_descriptor.BlockNum
                            ? cluster_descriptor.LastBlockSize : block_size;
                        miss_block_ids[miss_block_num] = cluster_descriptor.CPUStartIndex + page.index * block_size;
                        miss_block_sizes[miss_block_num] = size;
                        miss_block_sizes_cumsum[miss_block_num] = miss_cumsum;
                        miss_cumsum += size;
                        ++miss_block_num;
                    }
                    continue;
                }
                _miss_offsets[miss_num] = miss_cumsum;
                _miss_keys[miss_num++] = key;
                int CPUStartID = cluster_descriptor.CPUStartIndex;
                for (int j = 0; j < cluster_descriptor.BlockNum - 1; ++j) {
                    miss_block_ids[miss_block_num] = CPUStartID;
                    miss_block_sizes[miss_block_num] = block_size;
                    miss_block_sizes_cumsum[miss_block_num] = miss_cumsum;
                    miss_cumsum += block_size;
                    CPUStartID += block_size;
                    miss_block_num++;
                }
                // last block
                miss_block_ids[miss_block_num] = CPUStartID;
                miss_block_sizes[miss_block_num] = cluster_descriptor.LastBlockSize;
                miss_block_sizes_cumsum[miss_block_num] = miss_cumsum;
                miss_cumsum += cluster_descriptor.LastBlockSize;
                miss_block_num++;
            // hit keys, copy from GPU Cache
            } else {
                _hit_keys[hit_num++] = key;

                int* GPUBlockIDs = cluster_descriptor.GPUBlockIDs;
                std::copy(GPUBlockIDs, GPUBlockIDs + cluster_descriptor.BlockNum, hit_block_ids + hit_block_num);
                for (int j = 0; j < cluster_descriptor.BlockNum - 1; ++j) {
                    hit_block_sizes[hit_block_num] = block_size;
                    hit_block_sizes_cumsum[hit_block_num] = hit_cumsum;
                    hit_cumsum += block_size;
                    hit_block_num++;
                }
                // last block
                hit_block_sizes[hit_block_num] = cluster_descriptor.LastBlockSize;
                hit_block_sizes_cumsum[hit_block_num] = hit_cumsum;
                hit_cumsum += cluster_descriptor.LastBlockSize;
                hit_block_num++;
            }
        }

        return { hit_num, miss_num, hit_block_num, miss_block_num };
    }
};


class WaveBufferCPU {
    std::shared_ptr<BufferedDiskKV> disk_;
    std::unique_ptr<HyperPagePQ> pq_;
    std::vector<PQPageCache> pq_cache_;
    float token_score_gap_ = -1;
    int token_keep_percent_ = 0;
    std::vector<uint8_t> token_masks_;
    std::vector<std::vector<float>> token_scores_;
    std::vector<std::vector<float>> token_rank_scores_;
    std::vector<uint8_t> token_page_overflow_;
    std::vector<std::array<int64_t, 2>> token_counts_;
    std::vector<int> pq_next_page_;
    std::vector<int64_t> pq_hits_, pq_misses_;
    int disk_layer_ = 0;
    using Clock = std::chrono::steady_clock;
    std::vector<std::pair<Clock::time_point, Clock::time_point>> lookup_span_;

public:
    void attach_buffered_disk(std::shared_ptr<BufferedDiskKV> disk, int layer) {
        disk_ = std::move(disk);
        disk_layer_ = layer;
    }

    void enable_pq(int stride, int queries_per_head, int keep_percent, int protect_clusters, bool page_cache) {
        TORCH_CHECK(disk_ && disk_->hyper() && dim == 128 && block_size == 8 && 
                    stride > 0 && queries_per_head > 0 && keep_percent > 0 && keep_percent < 100 &&
                    protect_clusters >= 0, "Unsupported HyperPage PQ configuration");
        pq_ = std::make_unique<HyperPagePQ>(batch_groups, stride, queries_per_head, buffer_size,
                                           keep_percent, protect_clusters);
        pq_hits_.resize(batch_groups);
        pq_misses_.resize(batch_groups);
        if (page_cache) enable_page_cache(stride);
    }
    void enable_token_pq(int stride, int queries_per_head, float gap, int keep_percent) {
        TORCH_CHECK(disk_ && disk_->hyper() && dim == 128 && block_size == 8 &&
                    std::isfinite(gap) && gap >= 0 && stride > 0 && queries_per_head > 0 &&
                    keep_percent >= 0 && keep_percent <= 100 && (!keep_percent || gap == 0),
                    "Invalid token PQ setup");
        enable_page_cache(stride);
        pq_ = std::make_unique<HyperPagePQ>(batch_groups, stride, queries_per_head, buffer_size, 100, 0);
        token_score_gap_ = gap * std::sqrt(float(dim));
        token_keep_percent_ = keep_percent;
        token_masks_.resize(size_t(batch_groups) * buffer_size);
        token_counts_.resize(batch_groups);
        token_scores_.resize(batch_groups);
        for (auto& scores : token_scores_) scores.resize(size_t(buffer_size) * block_size);
        if (keep_percent) {
            token_rank_scores_.resize(batch_groups);
            token_page_overflow_.resize(batch_groups);
        }
    }

    std::array<int64_t, 2> token_selection_stats() const {
        std::array<int64_t, 2> result{};
        for (const auto& counts : token_counts_) {
            result[0] += counts[0];
            result[1] += counts[1];
        }
        return result;
    }

    void set_token_locations(int first_group, const torch::Tensor& positions) {
        TORCH_CHECK(positions.device().is_cpu() && positions.is_contiguous() &&
                    positions.scalar_type() == at::kInt && positions.dim() == 2,
                    "Invalid token layout tensor");
        disk_->set_token_locations(disk_layer_, first_group, positions.data_ptr<int>(),
                                   positions.size(0), positions.size(1));
    }

    void enable_page_cache(int stride) {
        TORCH_CHECK(disk_ && disk_->hyper() && stride > 0 && pq_cache_.empty(), "Invalid page cache setup");
        pq_hits_.resize(batch_groups);
        pq_misses_.resize(batch_groups);
        pq_next_page_.resize(batch_groups);
        pq_cache_.reserve(batch_groups);
        const int page_limit = (stride + (block_size - 1) * final_n_centroids) / block_size;
        for (int i = 0; i < batch_groups; ++i)
            pq_cache_.emplace_back(capacity, page_limit, buffer_size);
    }
    void set_pq_input(const torch::Tensor& codes, const torch::Tensor& books) { pq_->set_input(codes, books); }
    void clear_pq_input() { pq_->clear_input(); }
    void set_pq_query(const torch::Tensor& query) { pq_->set_query(query); }

    torch::Tensor save_pq_codes() const {
        TORCH_CHECK(pq_, "WaveBuffer has no PQ codes");
        return pq_->save_codes();
    }

    void load_pq_codes(const torch::Tensor& codes, const torch::Tensor& books) {
        TORCH_CHECK(pq_, "WaveBuffer has no PQ codes");
        pq_->load_codes(codes, books);
    }

    torch::Tensor save_disk_locations() {
        TORCH_CHECK(disk_ && disk_->hyper(), "WaveBuffer has no HyperPage map");
        auto locations = torch::empty({disk_->groups(), disk_->stride()}, torch::dtype(torch::kInt32));
        disk_->save_locations(disk_layer_, locations.data_ptr<int>());
        return locations;
    }

    void load_disk_index(const torch::Tensor& cluster_sizes, const torch::Tensor& locations) {
        TORCH_CHECK(disk_ && last_n_centroids == 0 && cluster_sizes.device().is_cpu() &&
                    cluster_sizes.is_contiguous() && cluster_sizes.scalar_type() == at::kInt &&
                    cluster_sizes.dim() == 2 && cluster_sizes.size(0) == batch_groups &&
                    cluster_sizes.size(1) > 0 && cluster_sizes.size(1) <= final_n_centroids,
                    "Invalid checkpoint cluster sizes");
        const int columns = cluster_sizes.size(1);
        const int* counts = cluster_sizes.data_ptr<int>();
        for (int head = 0; head < batch_groups; ++head) {
            int offset = 0, page = 0;
            auto* descriptors = cluster_descriptors + int64_t(head) * final_n_centroids;
            for (int c = 0; c < columns; ++c) {
                const int size = counts[head * columns + c];
                TORCH_CHECK(size >= 0 && size <= disk_->stride() - offset, "Invalid cluster range in checkpoint");
                auto& entry = descriptors[c];
                entry.CPUStartIndex = offset;
                entry.BlockNum = (size + block_size - 1) / block_size;
                entry.LastBlockSize = (size % block_size) ? size % block_size : block_size;
                entry.PQPageBegin = page;
                if (entry.BlockNum > PRE_ALLOCATED_NUM) {
                    auto* slots = new int[entry.BlockNum];
                    delete[] entry.GPUBlockIDs;
                    entry.GPUBlockIDs = slots;
                }
                offset += size;
                page += entry.BlockNum;
            }
            last_seq_lengths[head] = offset;
            if (!pq_cache_.empty()) pq_next_page_[head] = page;
        }
        if (disk_->hyper()) {
            TORCH_CHECK(locations.device().is_cpu() && locations.is_contiguous() &&
                        locations.scalar_type() == at::kInt && locations.dim() == 2 &&
                        locations.size(0) == batch_groups && locations.size(1) == disk_->stride(),
                        "Invalid checkpoint page map");
            disk_->load_locations(disk_layer_, locations.data_ptr<int>());
        }
        last_n_centroids = columns;
    }
    std::array<double, 8> pq_stats() const {
        std::array<double, 8> result{};
        if (pq_) {
            const auto stats = pq_->stats();
            std::copy(stats.begin(), stats.end(), result.begin());
        }
        for (int head = 0; head < batch_groups; ++head) {
            result[5] += pq_hits_[head];
            result[6] += pq_misses_[head];
        }
        for (const auto& cache : pq_cache_) result[7] += cache.resident_bytes();
        return result;
    }

    bool prepare_disk_reads(int k_fd, int v_fd, uintptr_t stage_k, uintptr_t stage_v) {
        disk_->prepare_reads(disk_layer_, k_fd, v_fd, reinterpret_cast<char*>(stage_k),
                             reinterpret_cast<char*>(stage_v), miss_block_nums, miss_block_ids,
                             miss_block_sizes, miss_block_sizes_cumsum, buffer_size,
                             token_masks_.empty() ? nullptr : token_masks_.data());
        return disk_->has_reads();
    }

    void prepare_disk_write(int first_group, const torch::Tensor& sizes, const std::string& mode,
                            const std::vector<std::vector<std::vector<int>>>& plans) {
        disk_->prepare_write(disk_layer_, first_group, sizes.data_ptr<int>(), sizes.size(0),
                             sizes.size(1), mode, plans);
    }

private:
    const int batch_size;   // total batch size
    const int group_num;    // kv_head_num
    int batch_groups;
    const int dim;          // dimension of the vector

    int nprobe;             // searched cluster number
    const int block_size;   // full vector number for one block
    const int final_n_centroids;  // final number of clusters for each group (since index may insert new data during decoding)

    const int buffer_size;  // max consider block number for each group
    const int capacity;     // cache capacity

    int num_threads;        // used thread number
    int group_per_thread;   // groups per thread for decoding and updating
    int construct_groups_per_thread; // groups per thread for construction

    MyThreadPool* pool_;                    // thread pool
    std::vector<BufferManager*> caches;     // Buffer manager (LRU)

    ClusterDescriptor* cluster_descriptors; // cluster descriptors, (batch_size*group_num, final_n_centroids)

    // pointer to the retrieved clusters, [batch_size*group_num, nprobe]
    int64_t* searched_clusters_ptr;         

    // input data to re-organize keys & values based on the clustering results
    // groups = prefill_bsz*group_num when build index during prefilling
    // groups = batch_size*group_num when update index during decoding
    uint16_t* input_key_ptr;        // (groups, input_seq_length, dim)
    uint16_t* input_value_ptr;      // (groups, input_seq_length, dim)
    int* clusters_ptr;              // key id of each cluster in single batch, (groups, n_centroids, max_cluster_size)
    int* cluster_size_ptr;          // cluster size of each cluster in single batch, (groups, n_centroids)
    int64_t input_seq_length;
    int64_t max_cluster_size;
    int current_start_batch = 0;    // current processing batch index
    int process_groups = 0;         // clusters.shape[0] and cluster_size.shape[0]
    int n_centroids = 0;            // clusters.shape[1] and cluster_size.shape[1]

    // last-round sequence length of each group, [batch_size*group_num]
    int* last_seq_lengths = nullptr;
    // last-round number of clusters
    int last_n_centroids;

public:
    // output indices buffer    
    int* hit_block_ids;             // cache block ids of hit keys
    int* hit_block_sizes;           // valid vector number of each hiy blocks
    int* hit_block_sizes_cumsum;    // cumsum of hit_block_sizes
    int* hit_block_nums;            // number of hit block ids for each group
    
    int* miss_block_ids;            // cpu list block ids of missing keys
    int* miss_block_sizes;          // valid vector number of each missing blocks
    int* miss_block_sizes_cumsum;   // cumsum of miss_block_sizes
    int* miss_block_nums;           // number of missing block ids for each group
        
    int* update_buffer_indices;     // buffer start vector position of each update blocks
    int* update_block_sizes;        // valid vector number of each update blocks
    int* update_cache_indices;      // cache update block ids
    int* update_block_nums;         // number of update block ids for each group

    // output kv buffer
    uint16_t* ivf_key_array;        // cluster keys, (batch_size, group_num, output_seq_length, dim)
    uint16_t* ivf_value_array;      // cluster values, (batch_size, group_num, output_seq_length, dim)
    int64_t output_seq_length;


    WaveBufferCPU(int batch_size, int group_num, int dim, int nprobe, int new_nprobe, int block_size, 
        int final_n_centroids, int buffer_size, int capacity, int threads, MyThreadPool* pool)
     : batch_size(batch_size), group_num(group_num), dim(dim), nprobe(nprobe), block_size(block_size),
     final_n_centroids(final_n_centroids), buffer_size(buffer_size), capacity(capacity), pool_(pool) {
        batch_groups = batch_size * group_num;
        // count valid threads and groups per thread
        int min_group_per_thread = 1;
        num_threads = std::min(threads, (batch_groups + min_group_per_thread - 1) / min_group_per_thread);
        lookup_span_.resize(num_threads);
        group_per_thread = (batch_groups + num_threads - 1) / num_threads;

        ivf_key_array = nullptr;
        ivf_value_array = nullptr;
        
        input_key_ptr = nullptr;
        input_value_ptr = nullptr;
        clusters_ptr = nullptr;
        cluster_size_ptr = nullptr;

        searched_clusters_ptr = nullptr;

        hit_block_ids = nullptr;
        hit_block_sizes = nullptr;
        hit_block_sizes_cumsum = nullptr;
        hit_block_nums = nullptr;

        miss_block_ids = nullptr;
        miss_block_sizes = nullptr;
        miss_block_sizes_cumsum = nullptr;
        miss_block_nums = nullptr;

        update_buffer_indices = nullptr;
        update_block_sizes = nullptr;
        update_cache_indices = nullptr;
        update_block_nums = nullptr;

        last_seq_lengths = new int[batch_groups];
        std::fill(last_seq_lengths, last_seq_lengths + batch_groups, 0);
        last_n_centroids = 0;

        // store descriptor of each cluster
        if (final_n_centroids == 0) {   // will not build index at all
            cluster_descriptors = nullptr;
        } else {
            cluster_descriptors = new ClusterDescriptor[batch_groups * final_n_centroids];
            for (int i = 0; i < batch_groups * final_n_centroids; ++i) {
                cluster_descriptors[i].GPUBlockIDs = new int[PRE_ALLOCATED_NUM];    // pre-allocate memory
            }
        }

        // prepare caches
        caches.resize(batch_groups, nullptr);
        if (final_n_centroids > 0) {
            for (int i = 0; i < batch_groups; ++i) {
                caches[i] = new BufferManager(capacity, nprobe+new_nprobe, block_size, buffer_size,
                                              cluster_descriptors + i * final_n_centroids);
            }
        }
    }

    ~WaveBufferCPU() {
        for (int i = 0; i < batch_groups; ++i) {
            if (caches[i] != nullptr) {
                delete caches[i];
                caches[i] = nullptr;
            }
        }
        caches.clear();
        
        if (cluster_descriptors != nullptr) {
            for (int i = 0; i < batch_groups * final_n_centroids; ++i) {
                if (cluster_descriptors[i].GPUBlockIDs != nullptr) {
                    delete[] cluster_descriptors[i].GPUBlockIDs;
                    cluster_descriptors[i].GPUBlockIDs = nullptr;
                }
            }
            delete[] cluster_descriptors;
            cluster_descriptors = nullptr;
        }

        if (last_seq_lengths != nullptr) {
            delete[] last_seq_lengths;
            last_seq_lengths = nullptr;
        }

        ivf_key_array = nullptr;
        ivf_value_array = nullptr;

        input_key_ptr = nullptr;
        input_value_ptr = nullptr;
        clusters_ptr = nullptr;
        cluster_size_ptr = nullptr;

        searched_clusters_ptr = nullptr;

        hit_block_ids = nullptr;
        hit_block_sizes = nullptr;
        hit_block_sizes_cumsum = nullptr;
        hit_block_nums = nullptr;

        miss_block_ids = nullptr;
        miss_block_sizes = nullptr;
        miss_block_sizes_cumsum = nullptr;
        miss_block_nums = nullptr;

        update_buffer_indices = nullptr;
        update_block_sizes = nullptr;
        update_cache_indices = nullptr;
        update_block_nums = nullptr;
    }

    void set_indices(
        torch::Tensor& hit_block_ids_tensor,
        torch::Tensor& hit_block_sizes_tensor,
        torch::Tensor& hit_block_sizes_cumsum_tensor,
        torch::Tensor& hit_block_nums_tensor,

        torch::Tensor& miss_block_ids_tensor,
        torch::Tensor& miss_block_sizes_tensor,
        torch::Tensor& miss_block_sizes_cumsum_tensor,
        torch::Tensor& miss_block_nums_tensor,

        torch::Tensor& update_buffer_indices_tensor,
        torch::Tensor& update_block_sizes_tensor,
        torch::Tensor& update_cache_indices_tensor,
        torch::Tensor& update_block_nums_tensor,

        torch::Tensor& searched_clusters
    ) {
        hit_block_ids = static_cast<int*>(hit_block_ids_tensor.data_ptr<int32_t>());
        hit_block_sizes = static_cast<int*>(hit_block_sizes_tensor.data_ptr<int32_t>());
        hit_block_sizes_cumsum = static_cast<int*>(hit_block_sizes_cumsum_tensor.data_ptr<int32_t>());
        hit_block_nums = static_cast<int*>(hit_block_nums_tensor.data_ptr<int32_t>());
        // AT_ASSERT(hit_block_ids_tensor.size(-1) == buffer_size, "Wrong hit block ids size.");
        // AT_ASSERT(hit_block_sizes_tensor.size(-1) == buffer_size, "Wrong hit block sizes size.");
        // AT_ASSERT(hit_block_sizes_cumsum_tensor.size(-1) == buffer_size, "Wrong hit block sizes cumsum size.");

        miss_block_ids = static_cast<int*>(miss_block_ids_tensor.data_ptr<int32_t>());
        miss_block_sizes = static_cast<int*>(miss_block_sizes_tensor.data_ptr<int32_t>());
        miss_block_sizes_cumsum = static_cast<int*>(miss_block_sizes_cumsum_tensor.data_ptr<int32_t>());
        miss_block_nums = static_cast<int*>(miss_block_nums_tensor.data_ptr<int32_t>());
        // AT_ASSERT(miss_block_ids_tensor.size(-1) == buffer_size, "Wrong miss block ids size.");
        // AT_ASSERT(miss_block_sizes_tensor.size(-1) == buffer_size, "Wrong miss block sizes size.");
        // AT_ASSERT(miss_block_sizes_cumsum_tensor.size(-1) == buffer_size, "Wrong miss block sizes cumsum size.");

        update_buffer_indices = static_cast<int*>(update_buffer_indices_tensor.data_ptr<int32_t>());
        update_block_sizes = static_cast<int*>(update_block_sizes_tensor.data_ptr<int32_t>()); 
        update_cache_indices = static_cast<int*>(update_cache_indices_tensor.data_ptr<int32_t>());
        update_block_nums = static_cast<int*>(update_block_nums_tensor.data_ptr<int32_t>());
        // AT_ASSERT(update_buffer_indices_tensor.size(-1) == buffer_size, "Wrong update buffer indices size.");
        // AT_ASSERT(update_block_sizes_tensor.size(-1) == buffer_size, "Wrong update block sizes size.");
        // AT_ASSERT(update_cache_indices_tensor.size(-1) == capacity, "Wrong update cache indices size.");

        searched_clusters_ptr = static_cast<int64_t*>(searched_clusters.data_ptr<int64_t>());
        // AT_ASSERT(searched_clusters.size(-1) == nprobe, "Wrong searched clusters size.");
    }

    void set_kv(
        torch::Tensor& ivf_key_tensor,      // (batch_size, group_num, output_seq_len, dim)
        torch::Tensor& ivf_value_tensor,    // (batch_size, group_num, output_seq_len, dim)
        torch::Tensor& input_keys,          // (groups, input_seq_len, dim)
        torch::Tensor& input_values         // (groups, input_seq_len, dim)
    ) {
        if (ivf_key_tensor.dtype() == torch::kFloat16) {     // fp16
            ivf_key_array = reinterpret_cast<uint16_t*>(ivf_key_tensor.data_ptr<at::Half>());
            ivf_value_array = reinterpret_cast<uint16_t*>(ivf_value_tensor.data_ptr<at::Half>());
            input_key_ptr = reinterpret_cast<uint16_t*>(input_keys.data_ptr<at::Half>());
            input_value_ptr = reinterpret_cast<uint16_t*>(input_values.data_ptr<at::Half>());
        } else {    // bf16
            ivf_key_array = reinterpret_cast<uint16_t*>(ivf_key_tensor.data_ptr<at::BFloat16>());
            ivf_value_array = reinterpret_cast<uint16_t*>(ivf_value_tensor.data_ptr<at::BFloat16>());
            input_key_ptr = reinterpret_cast<uint16_t*>(input_keys.data_ptr<at::BFloat16>());
            input_value_ptr = reinterpret_cast<uint16_t*>(input_values.data_ptr<at::BFloat16>());
        }
        output_seq_length = ivf_key_tensor.size(2);
        input_seq_length = input_keys.size(1);
    }



    // organize the KV for each group
    void construct_func(
        void* para
        // int* clusters_ptr,       // (groups, n_centroids, max_cluster_size)
        // int* cluster_size_ptr    // (groups, n_centroids)
    ) {
        int thread_idx = reinterpret_cast<std::intptr_t>(para);
        int _start = thread_idx * construct_groups_per_thread;
        int _end = std::min((thread_idx + 1) * construct_groups_per_thread, process_groups);

        for (int idx = _start; idx < _end; ++idx) {
            auto cluster_descriptors_group = cluster_descriptors + (current_start_batch * group_num + idx) * static_cast<int64_t>(final_n_centroids);
            int* invlists = clusters_ptr + idx * n_centroids * max_cluster_size;
            int* invlists_size = cluster_size_ptr + idx * n_centroids;
            uint16_t* values = input_value_ptr + idx * input_seq_length * dim;
            uint16_t* keys = input_key_ptr + idx * input_seq_length * dim;
            uint16_t* parse_key = ivf_key_array ? ivf_key_array + (current_start_batch * group_num + idx) * output_seq_length * dim : nullptr;
            uint16_t* parse_value = ivf_value_array ? ivf_value_array + (current_start_batch * group_num + idx) * output_seq_length * dim : nullptr;

            // organize keys & values by clusters
            const int disk_group = current_start_batch * group_num + idx;
            const bool fused = disk_ && disk_->fused();
            int full_page = disk_ ? disk_->begin_copy(disk_layer_, disk_group) : 0;
            int start_idx = 0;
            for (int i = 0; i < n_centroids; ++i) {
                int list_size = invlists_size[i];  // actual list size, count by vectors
                // calculate the number of blocks for this cluster
                const int block_num = (list_size + block_size - 1) / block_size;

                // initialize the cluster descriptor
                cluster_descriptors_group[i].inBlockCache = false;
                if (block_num > PRE_ALLOCATED_NUM) {
                    delete[] cluster_descriptors_group[i].GPUBlockIDs;
                    cluster_descriptors_group[i].GPUBlockIDs = new int[block_num];  // allocate larger memory
                }
                cluster_descriptors_group[i].CPUStartIndex = start_idx;
                cluster_descriptors_group[i].BlockNum = block_num;
                if (!pq_cache_.empty()) {
                    cluster_descriptors_group[i].PQPageBegin = pq_next_page_[disk_group];
                    pq_next_page_[disk_group] += block_num;
                }
                cluster_descriptors_group[i].LastBlockSize = list_size % block_size == 0 ? block_size : list_size % block_size;

                // copy KV vectors
                if (pq_ && list_size)
                    pq_->organize(disk_group, idx, start_idx, invlists + i * max_cluster_size, list_size);
                if (fused) {
                    disk_->copy_cluster(disk_layer_, disk_group, start_idx, list_size,
                                        invlists + i * max_cluster_size, keys, values, full_page);
                } else {
                    for (int j = 0; j < list_size; ++j) {
                        int kv_id = invlists[i * max_cluster_size + j];
                        memcpy(parse_value + (start_idx + j) * dim, values + kv_id * dim, dim * sizeof(uint16_t));
                        memcpy(parse_key + (start_idx + j) * dim, keys + kv_id * dim, dim * sizeof(uint16_t));
                    }
                }

                start_idx += list_size;
            }
            if (disk_) disk_->end_copy(disk_layer_, disk_group);
            last_seq_lengths[current_start_batch * group_num + idx] = start_idx;
        }
    }

    void para_construct() {
        // update the last_n_centroids
        if (last_n_centroids == 0) {
            last_n_centroids = n_centroids;  
        } else {
            AT_ASSERT(last_n_centroids == n_centroids, "n_centroids not equal in one batch.");
        }

        // count valid threads and groups per thread
        int used_threads = std::min(num_threads, process_groups);
        construct_groups_per_thread = (process_groups + used_threads - 1) / used_threads;

        // submit construct job
        pool_->LockQueue();
        for (int i = 0; i < used_threads; ++i) {
            pool_->QueueJobWOLock([this](void* para) { return this->construct_func(para); }, 
                                  reinterpret_cast<void*>(static_cast<std::intptr_t>(i)));
        }
        pool_->AddNumTask(used_threads);
        pool_->UnlockQueue();
        pool_->NotifyAll();
    }

    // organize the keys & values by clustering results
    void async_construction(
        torch::Tensor& clusters,        // key id of each clusters, (groups, n_centroids, max_cluster_size), cpu int tensor
        torch::Tensor& cluster_size,    // cluster size of all clusters list, (groups, n_centroids), cpu int tensor
        int start_bdx
    ) {
        clusters_ptr = static_cast<int*>(clusters.data_ptr<int>());
        cluster_size_ptr = static_cast<int*>(cluster_size.data_ptr<int>());
        process_groups = clusters.size(0);
        n_centroids = clusters.size(1);
        max_cluster_size = clusters.size(2);
        current_start_batch = start_bdx;

        // submit construct job
        pool_->LockQueue();
        pool_->QueueJobWOLock([this](void* para) { return this->para_construct(); }, nullptr);
        pool_->AddNumTask(1);
        pool_->UnlockQueue();
        pool_->NotifyAll();

        return;
    }

    void construction_sync() {
        // wait for construction finish
        pool_->Wait();
        return;
    }



    // organize part of keys & values by clustering results
    void update_kv_func(
        void* para
        // uint16* input_key_ptr,      // (batch_groups, update_seq_len, dim)
        // uint16* input_value_ptr,    // (batch_groups, update_seq_len, dim)
        // int* clusters_ptr,          // (batch_groups, update_n_centroids, max_cluster_size)
        // int* cluster_size_ptr       // (batch_groups, update_n_centroids)
    ) {
        int thread_idx = reinterpret_cast<std::intptr_t>(para);
        int _start = thread_idx * group_per_thread;
        int _end = std::min((thread_idx + 1) * group_per_thread, batch_groups);

        // process each attention group
        for (int idx = _start; idx < _end; ++idx) {
            auto cluster_descriptors_group = cluster_descriptors + idx * static_cast<int64_t>(final_n_centroids) + last_n_centroids;

            int* invlists = clusters_ptr + idx * n_centroids * max_cluster_size;
            int* invlists_size = cluster_size_ptr + idx * n_centroids;

            uint16_t* values = input_value_ptr + idx * input_seq_length * dim;
            uint16_t* keys = input_key_ptr + idx * input_seq_length * dim;
            uint16_t* parse_key = ivf_key_array ? ivf_key_array + idx * output_seq_length * dim : nullptr;
            uint16_t* parse_value = ivf_value_array ? ivf_value_array + idx * output_seq_length * dim : nullptr;
            
            // parse clusters
            const int disk_group = idx;
            const bool fused = disk_ && disk_->fused();
            int full_page = disk_ ? disk_->begin_copy(disk_layer_, disk_group) : 0;
            int start_idx = last_seq_lengths[idx];
            for (int i = 0; i < n_centroids; ++i) {
                int list_size = invlists_size[i];
                // calculate the number of blocks for this cluster
                const int block_num = (list_size + block_size - 1) / block_size;

                // initialize the cluster descriptor
                cluster_descriptors_group[i].inBlockCache = false;
                if (block_num > PRE_ALLOCATED_NUM) {
                    delete[] cluster_descriptors_group[i].GPUBlockIDs;
                    cluster_descriptors_group[i].GPUBlockIDs = new int[block_num];  // allocate larger memory
                }
                cluster_descriptors_group[i].CPUStartIndex = start_idx;
                cluster_descriptors_group[i].BlockNum = block_num;
                if (!pq_cache_.empty()) {
                    cluster_descriptors_group[i].PQPageBegin = pq_next_page_[disk_group];
                    pq_next_page_[disk_group] += block_num;
                }
                cluster_descriptors_group[i].LastBlockSize = list_size % block_size == 0 ? block_size : list_size % block_size;

                // organize keys & values by clusters
                if (pq_ && list_size)
                    pq_->organize(disk_group, idx, start_idx, invlists + i * max_cluster_size, list_size);
                if (fused) {
                    disk_->copy_cluster(disk_layer_, disk_group, start_idx, list_size,
                                        invlists + i * max_cluster_size, keys, values, full_page);
                } else {
                    for (int j = 0; j < list_size; ++j) {
                        int kv_id = invlists[i * max_cluster_size + j];
                        memcpy(parse_value + (start_idx + j) * dim, values + kv_id * dim, dim * sizeof(uint16_t));
                        memcpy(parse_key + (start_idx + j) * dim, keys + kv_id * dim, dim * sizeof(uint16_t));
                    }
                }

                start_idx += list_size;
            }
            if (disk_) disk_->end_copy(disk_layer_, disk_group);
            last_seq_lengths[idx] = start_idx;  // update current sequence length for this group
        }
    }

    // parallel organize batch_groups keys & values by clustering results
    void update_kv(
        torch::Tensor& update_keys,         // (batch_groups, update_seq_len, dim)
        torch::Tensor& update_values,       // (batch_groups, update_seq_len, dim)
        torch::Tensor& clusters,            // key id of each clusters, (batch_groups, update_n_centroids, max_cluster_size), cpu int tensor
        torch::Tensor& cluster_size,        // cluster size of all clusters list, (batch_groups, update_n_centroids), cpu int tensor
        torch::Tensor& searched_clusters    // new searched cluster ids
    ) {
        if (update_keys.dtype() == torch::kFloat16) {     // fp16
            input_key_ptr = reinterpret_cast<uint16_t*>(update_keys.data_ptr<at::Half>());
            input_value_ptr = reinterpret_cast<uint16_t*>(update_values.data_ptr<at::Half>());
        } else {    // bf16
            input_key_ptr = reinterpret_cast<uint16_t*>(update_keys.data_ptr<at::BFloat16>());
            input_value_ptr = reinterpret_cast<uint16_t*>(update_values.data_ptr<at::BFloat16>());
        }
        input_seq_length = update_keys.size(1);

        clusters_ptr = static_cast<int*>(clusters.data_ptr<int>());
        cluster_size_ptr = static_cast<int*>(cluster_size.data_ptr<int>());
        n_centroids = clusters.size(1);
        max_cluster_size = clusters.size(2);

        // submit update tasks
        pool_->LockQueue();
        for (int i = 0; i < num_threads; ++i) {
            pool_->QueueJobWOLock([this](void* para) { return this->update_kv_func(para); }, 
                                  reinterpret_cast<void*>(static_cast<std::intptr_t>(i)));
        }
        pool_->AddNumTask(num_threads);
        pool_->UnlockQueue();
        pool_->NotifyAll();
        pool_->Wait();  // sync

        last_n_centroids += n_centroids;    // update current number of clusters

        // update the searched clusters
        searched_clusters_ptr = static_cast<int64_t*>(searched_clusters.data_ptr<int64_t>());
        nprobe = searched_clusters.size(1);
    }



    void batch_access_pq_tokens(int head) {
        auto& cache = pq_cache_[head];
        cache.begin_access();
        const auto* desc = cluster_descriptors + int64_t(head) * final_n_centroids;
        const auto* query_clusters = searched_clusters_ptr + head * nprobe;
        const int base = head * buffer_size;
        auto& scores = token_scores_[head];
        const bool rank_tokens = token_keep_percent_ > 0;
        if (rank_tokens) token_page_overflow_[head] = 0;
        int considered = 0, candidate_vectors = 0, eligible_clusters = 0;
        float best = -std::numeric_limits<float>::infinity();
        for (; eligible_clusters < nprobe; ++eligible_clusters) {
            const auto& cluster = desc[query_clusters[eligible_clusters]];
            const int blocks = cluster.BlockNum;
            if (!rank_tokens && considered + blocks > buffer_size) break;
            if (blocks == 0) continue;
            considered += blocks;
            const int count = (blocks - 1) * block_size + cluster.LastBlockSize;
            if (size_t(candidate_vectors + count) > scores.size())
                scores.resize(candidate_vectors + count);
            auto* output = scores.data() + candidate_vectors;
            pq_->score_tokens(head, cluster.CPUStartIndex, count, output);
            if (rank_tokens) {
                std::replace_if(output, output + count, [](float score) { return std::isnan(score); },
                                -std::numeric_limits<float>::infinity());
            } else {
                best = std::max(best, *std::max_element(output, output + count));
            }
            candidate_vectors += count;
        }
        float cutoff = best - token_score_gap_;
        int ties_remaining = candidate_vectors;
        if (rank_tokens && candidate_vectors) {
            const int keep = (int64_t(candidate_vectors) * token_keep_percent_ + 99) / 100;
            auto& ranked = token_rank_scores_[head];
            ranked.assign(scores.begin(), scores.begin() + candidate_vectors);
            auto pivot = ranked.begin() + keep - 1;
            std::nth_element(ranked.begin(), pivot, ranked.end(), std::greater<float>());
            cutoff = *pivot;
            // Preserve the existing cluster/token order for scores tied at the cutoff.
            ties_remaining = keep - std::count_if(ranked.begin(), pivot,
                                                  [cutoff](float score) { return score > cutoff; });
        }
        int hits = 0, misses = 0, hit_vectors = 0, miss_vectors = 0, index = 0;
        for (int rank = 0; rank < eligible_clusters; ++rank) {
            const auto& cluster = desc[query_clusters[rank]];
            for (int block = 0; block < cluster.BlockNum; ++block) {
                const int size = block + 1 == cluster.BlockNum ? cluster.LastBlockSize : block_size;
                uint8_t mask = 0;
                int selected = 0;
                for (int lane = 0; lane < size; ++lane) {
                    const float score = scores[index++];
                    if (score < cutoff) continue;
                    if (rank_tokens && score == cutoff) {
                        if (!ties_remaining) continue;
                        --ties_remaining;
                    }
                    mask |= uint8_t(1u << lane);
                    ++selected;
                }
                if (!selected) continue;
                if (rank_tokens && hits + misses == buffer_size) {
                    token_page_overflow_[head] = 1;
                    return;
                }
                const int logical_page = cluster.PQPageBegin + block;
                const int slot = cache.slot(logical_page, mask);
                if (slot >= 0) {
                    cache.hit(slot);
                    hit_block_ids[base + hits] = slot;
                    hit_block_sizes[base + hits] = selected;
                    hit_block_sizes_cumsum[base + hits] = hit_vectors;
                    hit_vectors += selected;
                    ++hits;
                } else {
                    cache.miss(logical_page, selected, miss_vectors, mask);
                    miss_block_ids[base + misses] = cluster.CPUStartIndex + block * block_size;
                    miss_block_sizes[base + misses] = selected;
                    miss_block_sizes_cumsum[base + misses] = miss_vectors;
                    token_masks_[base + misses] = mask;
                    miss_vectors += selected;
                    ++misses;
                }
            }
        }
        hit_block_nums[head] = hits;
        miss_block_nums[head] = misses;
        pq_hits_[head] += hits;
        pq_misses_[head] += misses;
        token_counts_[head][0] += candidate_vectors;
        token_counts_[head][1] += hit_vectors + miss_vectors;
    }

    void batch_access_pq_pages(int head) {
        auto& cache = pq_cache_[head];
        cache.begin_access();
        const auto* desc = cluster_descriptors + int64_t(head) * final_n_centroids;
        const auto* query_clusters = searched_clusters_ptr + head * nprobe;
        const int base = head * buffer_size;
        int h = 0, m = 0, h_vectors = 0, m_vectors = 0, considered = 0;
        for (int rank = 0; rank < nprobe; ++rank) {
            const auto& cluster = desc[query_clusters[rank]];
            const int blocks = cluster.BlockNum;
            considered += blocks;
            if (considered > buffer_size) break;
            bool all_cached = true;
            for (int block = 0; block < blocks; ++block) {
                if (cache.slot(cluster.PQPageBegin + block) < 0) {
                    all_cached = false;
                    break;
                }
            }
            const auto* selection = all_cached || !pq_ ? nullptr : pq_->select_pages(
                head, rank, cluster.CPUStartIndex, blocks, cluster.LastBlockSize, block_size);
            size_t next = 0;
            for (int block = 0; block < blocks; ++block) {
                const bool selected = selection == nullptr ||
                    (next < selection->size() && (*selection)[next].index == block);
                if (selected && selection != nullptr) ++next;
                const int page = cluster.PQPageBegin + block;
                const int size = block + 1 == blocks ? cluster.LastBlockSize : block_size;
                const int slot_id = cache.slot(page);
                if (slot_id >= 0) {
                    cache.hit(slot_id);
                    hit_block_ids[base+h] = slot_id;
                    hit_block_sizes[base+h] = size;
                    hit_block_sizes_cumsum[base+h] = h_vectors;
                    h_vectors += size;
                    ++h;
                } else if (selected) {
                    cache.miss(page, size, m_vectors);
                    miss_block_ids[base+m] = cluster.CPUStartIndex + block * block_size;
                    miss_block_sizes[base+m] = size;
                    miss_block_sizes_cumsum[base+m] = m_vectors;
                    m_vectors += size;
                    ++m;
                }
            }
        }
        hit_block_nums[head] = h;
        miss_block_nums[head] = m;
        pq_hits_[head] += h;
        pq_misses_[head] += m;
    }

    void batch_access(void* para) {
        int thread_idx = reinterpret_cast<std::intptr_t>(para);
        int _start = thread_idx * group_per_thread;
        int _end = std::min((thread_idx + 1) * group_per_thread, batch_groups);

        for (int i = _start; i < _end; ++i) {
            if (!pq_cache_.empty()) {
                if (token_score_gap_ >= 0) batch_access_pq_tokens(i);
                else batch_access_pq_pages(i);
                continue;
            }
            // used for hit keys
            auto hit_block_ids_group = hit_block_ids + i * buffer_size;
            auto hit_block_sizes_group = hit_block_sizes + i * buffer_size;
            auto hit_block_sizes_cumsum_group = hit_block_sizes_cumsum + i * buffer_size;
            // used for missing keys
            auto miss_block_ids_group = miss_block_ids + i * buffer_size;
            auto miss_block_sizes_group = miss_block_sizes + i * buffer_size;
            auto miss_block_sizes_cumsum_group = miss_block_sizes_cumsum + i * buffer_size;
            // access buffer manager
            auto [hit_num, miss_num, hit_block_num, miss_block_num] = caches[i]->batch_access(searched_clusters_ptr + i * nprobe, nprobe, 
                                                                                              hit_block_ids_group,
                                                                                              hit_block_sizes_group, 
                                                                                              hit_block_sizes_cumsum_group,
                                                                                              miss_block_ids_group,
                                                                                              miss_block_sizes_group,
                                                                                              miss_block_sizes_cumsum_group, pq_.get(), i);
            // std::fill(hit_block_ids_group + hit_block_num, hit_block_ids_group + buffer_size, -1);
            // std::fill(hit_block_sizes_group + hit_block_num, hit_block_sizes_group + buffer_size, 0);
            // std::fill(hit_block_sizes_cumsum_group + hit_block_num, hit_block_sizes_cumsum_group + buffer_size, hit_block_sizes_cumsum_group[hit_block_num - 1]);
            // std::fill(miss_block_ids_group + miss_block_num, miss_block_ids_group + buffer_size, -1);
            // std::fill(miss_block_sizes_group + miss_block_num, miss_block_sizes_group + buffer_size, 0);
            // std::fill(miss_block_sizes_cumsum_group + miss_block_num, miss_block_sizes_cumsum_group + buffer_size, miss_block_sizes_cumsum_group[miss_block_num - 1]);

            hit_block_nums[i] = hit_block_num;
            miss_block_nums[i] = miss_block_num;
            if (pq_) {
                pq_hits_[i] += hit_block_num;
                pq_misses_[i] += miss_block_num;
            }
        }
    }

    void batch_update(void* para) {
        int thread_idx = reinterpret_cast<std::intptr_t>(para);
        int _start = thread_idx * group_per_thread;
        int _end = std::min((thread_idx + 1) * group_per_thread, batch_groups);

        for (int i = _start; i < _end; ++i) {
            auto update_cache_block_ids_group = update_cache_indices + i * buffer_size;
            auto update_block_sizes_group = update_block_sizes + i * buffer_size;
            auto update_buffer_indices_group = update_buffer_indices + i * buffer_size;
            if (!pq_cache_.empty()) {
                update_block_nums[i] = pq_cache_[i].update(update_buffer_indices_group, update_block_sizes_group,
                                                           update_cache_block_ids_group);
                continue;
            }
            auto [admiss_num, update_block_num] = caches[i]->batch_update(update_cache_block_ids_group,
                                                                          update_block_sizes_group,
                                                                          update_buffer_indices_group);
            // std::fill(update_cache_block_ids_group + update_block_num, update_cache_block_ids_group + buffer_size, -1);
            // std::fill(update_block_sizes_group + update_block_num, update_block_sizes_group + buffer_size, 0);
            // std::fill(update_buffer_indices_group + update_block_num, update_buffer_indices_group + buffer_size, 0);

            update_block_nums[i] = update_block_num;
        }
    }

    void para_batch_updata() {
        pool_->LockQueue();
        for (int i = 0; i < num_threads; ++i) {
            pool_->QueueJobWOLock([this](void* para) { this->batch_update(para); }, 
                                  reinterpret_cast<void*>(static_cast<std::intptr_t>(i)));
        }
        pool_->AddNumTask(num_threads);
        pool_->UnlockQueue();
        pool_->NotifyAll();
    }

    void para_batch_access() {
        const bool profile = disk_ && disk_->profile_lookup;
        auto begin = profile ? Clock::now() : Clock::time_point{};
        pool_->LockQueue();
        for (int i = 0; i < num_threads; ++i) {
            pool_->QueueJobWOLock([this, profile](void* para) {
                if (profile) {
                    const auto tid = reinterpret_cast<std::intptr_t>(para);
                    lookup_span_[tid].first = Clock::now();
                    batch_access(para);
                    lookup_span_[tid].second = Clock::now();
                } else {
                    batch_access(para);
                }
            }, reinterpret_cast<void*>(static_cast<std::intptr_t>(i)));
        }
        pool_->AddNumTask(num_threads);
        pool_->UnlockQueue();
        pool_->NotifyAll();
        if (profile) {
            ++disk_->page_pool_batches;
            disk_->lookup_elapsed(disk_->page_lookup_enqueue_s, begin);
            begin = Clock::now();
        }
        pool_->Wait();
        TORCH_CHECK(std::none_of(token_page_overflow_.begin(), token_page_overflow_.end(),
                                [](uint8_t overflow) { return overflow != 0; }),
                    "Selected token pages exceed the staging buffer; increase buffer_cluster_num");
        if (profile) {
            disk_->lookup_elapsed(disk_->page_lookup_wait_s, begin);
            auto first = Clock::time_point::max();
            auto last = Clock::time_point::min();
            for (const auto& [start, end] : lookup_span_) {
                first = std::min(first, start);
                last = std::max(last, end);
            }
            disk_->page_lookup_scan_s += std::chrono::duration<double>(last - first).count();
            begin = Clock::now();
        }

        pool_->LockQueue();
        pool_->QueueJobWOLock([this](void*) { para_batch_updata(); }, nullptr);
        pool_->AddNumTask(1);
        pool_->UnlockQueue();
        pool_->NotifyOne();
        if (profile) disk_->lookup_elapsed(disk_->page_update_enqueue_s, begin);
    }

    void sync() {
        pool_->Wait();
        return;
    }

};


namespace py = pybind11;


PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    py::class_<WaveBufferCPU>(m, "WaveBufferCPU")
        .def(py::init<int, int, int, int, int, int, int, int, int, int, MyThreadPool*>(),
             py::arg("batch_size"), py::arg("group_num"), py::arg("dim"), py::arg("nprobe"), py::arg("new_nprobe"),
             py::arg("block_size"), py::arg("final_n_centroids"), py::arg("buffer_size"), py::arg("capacity"), 
             py::arg("threads"), py::arg("pool"))
        .def("set_indices", &WaveBufferCPU::set_indices, 
            py::arg("hit_block_ids"), py::arg("hit_block_sizes"), py::arg("hit_block_sizes_cumsum"), py::arg("hit_block_nums"),
            py::arg("miss_block_ids"), py::arg("miss_block_sizes"), py::arg("miss_block_sizes_cumsum"), py::arg("miss_block_nums"),
            py::arg("update_buffer_indices"), py::arg("update_block_sizes"), py::arg("update_cache_indices"), py::arg("update_block_nums"), 
            py::arg("searched_clusters"))
        .def("set_kv", &WaveBufferCPU::set_kv, 
            py::arg("ivf_key"), py::arg("ivf_value"), py::arg("input_keys"), py::arg("input_values"))
        .def("async_construction", &WaveBufferCPU::async_construction, 
            py::arg("clusters"), py::arg("cluster_size"), py::arg("start_bdx"))
        .def("attach_buffered_disk", &WaveBufferCPU::attach_buffered_disk)
        .def("enable_pq", &WaveBufferCPU::enable_pq)
        .def("enable_token_pq", &WaveBufferCPU::enable_token_pq,
             py::arg("stride"), py::arg("queries_per_head"), py::arg("gap"),
             py::arg("keep_percent") = 0)
        .def("set_token_locations", &WaveBufferCPU::set_token_locations)
        .def("token_selection_stats", &WaveBufferCPU::token_selection_stats)
        .def("enable_page_cache", &WaveBufferCPU::enable_page_cache)
        .def("set_pq_input", &WaveBufferCPU::set_pq_input)
        .def("clear_pq_input", &WaveBufferCPU::clear_pq_input)
        .def("set_pq_query", &WaveBufferCPU::set_pq_query)
        .def("save_pq_codes", &WaveBufferCPU::save_pq_codes)
        .def("load_pq_codes", &WaveBufferCPU::load_pq_codes)
        .def("save_disk_locations", &WaveBufferCPU::save_disk_locations)
        .def("load_disk_index", &WaveBufferCPU::load_disk_index)
        .def("pq_stats", &WaveBufferCPU::pq_stats)
        .def("prepare_disk_reads", &WaveBufferCPU::prepare_disk_reads)
        .def("prepare_disk_write", &WaveBufferCPU::prepare_disk_write)
        .def("construction_sync", &WaveBufferCPU::construction_sync)
        .def("update_kv", &WaveBufferCPU::update_kv, 
            py::arg("update_keys"), py::arg("update_values"), py::arg("clusters"), py::arg("cluster_size"), py::arg("searched_clusters"))
        .def("batch_access", &WaveBufferCPU::para_batch_access)
        .def("sync", &WaveBufferCPU::sync);
    
    py::class_<BufferedDiskKV, std::shared_ptr<BufferedDiskKV>>(m, "BufferedDiskKV")
        .def(py::init<const std::string&, int, int, int, int, int, int>())
        .def("file_bytes", &BufferedDiskKV::file_bytes)
        .def("configure_lookup", &BufferedDiskKV::configure_lookup)
        .def("lookup_stats", [](const BufferedDiskKV& io) {
            py::dict result;
            result["read_map_s"] = io.read_map_s;
            result["read_dedup_s"] = io.read_dedup_s;
            result["read_sort_s"] = io.read_sort_s;
            result["read_ops_s"] = io.read_ops_s;
            result["page_lookup_enqueue_s"] = io.page_lookup_enqueue_s;
            result["page_lookup_wait_s"] = io.page_lookup_wait_s;
            result["page_lookup_scan_s"] = io.page_lookup_scan_s;
            result["page_update_enqueue_s"] = io.page_update_enqueue_s;
            result["page_pool_batches"] = io.page_pool_batches;
            return result;
        })
        .def("metadata_bytes", &BufferedDiskKV::metadata_bytes)
        .def("write_buffer_bytes", &BufferedDiskKV::write_buffer_bytes)
        .def("close", &BufferedDiskKV::close)
        .def("make_read_only", &BufferedDiskKV::make_read_only)
        .def("configure_host_read_cache", &BufferedDiskKV::configure_host_read_cache)
        .def("set_direct_io", &BufferedDiskKV::set_direct_io)
        .def("enable_async_prefill_writes", &BufferedDiskKV::enable_async_prefill_writes)
        .def("finish_prefill_writes", &BufferedDiskKV::finish_prefill_writes,
             py::call_guard<py::gil_scoped_release>())
        .def("async_prefill_write_stats", &BufferedDiskKV::async_prefill_write_stats)
        .def("capture_tokens", &BufferedDiskKV::capture_tokens)
        .def("finish_token_trace", &BufferedDiskKV::finish_token_trace)
        .def("token_io_stats", &BufferedDiskKV::token_io_stats)
        .def("host_read_stats", [](const BufferedDiskKV& aio) {
            const auto& cache = aio.host_cache_stats();
            py::dict result;
            result["capacity_bytes"] = cache.capacity();
            result["resident_bytes"] = cache.resident;
            result["peak_bytes"] = cache.peak;
            result["entries"] = cache.entry_count();
            result["hit_ops"] = cache.hit_ops;
            result["hit_bytes"] = cache.hit_bytes;
            result["miss_ops"] = cache.miss_ops;
            result["miss_bytes"] = cache.miss_bytes;
            result["eviction_ops"] = cache.eviction_ops;
            result["eviction_bytes"] = cache.eviction_bytes;
            result["kernel_evict_calls"] = cache.kernel_eviction_ops;
            result["probe_s"] = aio.host_ram_probe_s;
            result["fill_s"] = aio.host_ram_fill_s;
            result["kernel_evict_s"] = aio.host_kernel_evict_s;
            result["disk_s"] = aio.host_disk_s;
            return result;
        })
        .def("transfer", &BufferedDiskKV::write)
        .def("finish_construction", &BufferedDiskKV::finish_construction)
        .def("write_fused", &BufferedDiskKV::write_fused)
        .def("read", &BufferedDiskKV::read)
        .def("unpack", [](BufferedDiskKV& disk, uintptr_t k, uintptr_t v) {
            disk.unpack(reinterpret_cast<char*>(k), reinterpret_cast<char*>(v));
        })
        .def_readonly("operations", &BufferedDiskKV::operations)
        .def_readonly("submissions", &BufferedDiskKV::submissions)
        .def_readonly("logical_reads", &BufferedDiskKV::logical_reads)
        .def_readonly("read_ops", &BufferedDiskKV::read_ops)
        .def_readonly("write_ops", &BufferedDiskKV::write_ops)
        .def_readonly("read_bytes", &BufferedDiskKV::read_bytes)
        .def_readonly("write_bytes", &BufferedDiskKV::write_bytes)
        .def_readonly("packed_chunks", &BufferedDiskKV::packed_chunks)
        .def_readonly("plan_groups", &BufferedDiskKV::plan_groups)
        .def_readonly("full_pages_written", &BufferedDiskKV::full_pages_written)
        .def_readonly("tail_pages_written", &BufferedDiskKV::tail_pages_written)
        .def_readonly("submit_s", &BufferedDiskKV::submit_s)
        .def_readonly("getevents_s", &BufferedDiskKV::getevents_s)
        .def_readonly("construct_s", &BufferedDiskKV::construct_s);

    py::class_<MyThreadPool>(m, "MyThreadPool")
        .def(py::init<>());
    
    py::class_<ThreadPool>(m, "ThreadPool")
        .def(py::init<int>())
        .def("get", &ThreadPool::get, py::return_value_policy::reference);
}
