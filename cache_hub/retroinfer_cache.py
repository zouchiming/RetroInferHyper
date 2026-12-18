import json
import math
import os
import shutil
import time
from contextlib import contextmanager

import numpy as np
import torch
import retroinfer_kernels
from retroinfer_kernels import ThreadPool, WaveBufferCPU
from retroinfer_kernels import gather_copy_and_concat, gather_copy_and_scatter, gather_copy_vectors, batch_gemm_softmax

from .aligned_kv_pages import AlignedKVPages
from .hyperpage_kv import HyperPageKV, fingerprint
from .hyperpage_pq import fit_key_pq, encode_keys
from .compact_kv_pages import CompactKVPages
from .cache import KV_Cache
from .kmeans import segment_k_means
from .kv_iouring import LinuxAIO, IOCB_CMD_PREAD, IOCB_CMD_PWRITE
from weighted_flash_decoding import weighted_flash_decoding


class retroinfer_cache(KV_Cache):
    """
    A class representing the KV Cache of RetroInfer.
    """

    def __init__(
        self,
        valid_start,    # numpy array of valid start positions for each sample in the batch
        layer_num: int,
        batch_size: int,
        max_length: int,
        num_key_value_heads: int,
        num_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        layer_mapping: dict,
        max_new_length: int,
        static_pattern_start: int,
        static_pattern_end: int,
        core: int,
        n_centroids: int,
        n_segment: int,
        pages_per_cluster: int,     # 1 cluster = 2 pages = 2 * 8 vectors
        retrieval_budget: float,
        estimation_budget: float,
        cache_ratio: float,         # ratio of cache size to sequence length
        buffer_cluster_num: int,    # number of clusters in the buffer
        use_cuda_graph: bool,
        prefill_bsz: int,
        num_gpus: int,
        model_size: int
    ) -> None:
        super().__init__(layer_num, batch_size, max_length, num_key_value_heads, num_heads, head_dim, dtype, layer_mapping, prefill_bsz, num_gpus, model_size)
        self.device_list = sorted(set(self.layer_mapping.values()), key=lambda x: int(x.split(':')[-1]))

        # constant values
        self.RSQRT_DIM = 1.0 / math.sqrt(self.head_dim)
        self.DTYPE_MIN = torch.finfo(self.dtype).min

        self.valid_start_list = valid_start
        self._restore_kv_dir = os.environ.get("RI_KV_RESTORE_DIR")
        self._prof = {}
        self._gpu_events = {}
        self._wall_enabled = os.environ.get("RETROINFER_PROFILE_WALL") == "1"
        self._wall_phase = None
        self._wall_stack = []
        self._wall_totals = {}
        self._disk_read_pages = 0
        self._disk_read_ops = 0
        self._disk_write_ops = 0
        self._profile_layers = os.environ.get("RETROINFER_PROFILE_LAYERS") == "1"
        self._io_read_bytes = 0
        self._io_write_bytes = 0

        self.static_pattern_start = static_pattern_start
        self.static_pattern_end = static_pattern_end
        self.static_pattern_total = self.static_pattern_start + self.static_pattern_end

        self.group_size = self.num_heads // self.kv_head
        self.batch_groups = self.batch_size * self.kv_head

        self._disk_layout = os.environ.get("RETROINFER_KV_DISK_LAYOUT", "split")
        self._hyperpage = self._disk_layout == "hyperpage"
        self._paired_compact = self._disk_layout == "paired_compact"
        if self._disk_layout not in {"split", "paired_4k", "split_4k_16", "split_16", "hyperpage", "paired_compact"}:
            raise ValueError("Unsupported RETROINFER_KV_DISK_LAYOUT")
        self.page_size = 16 if self._disk_layout in {"split_4k_16", "split_16"} else 8
        # Retain the original clustering target and match buffer capacity in vectors.
        avg_cluster_size = pages_per_cluster * 8
        pages_per_cluster = math.ceil(avg_cluster_size / self.page_size)
        self.UPDATE_SEGMENT = 1024   # update segment size
        self.UPDATE_CENTROIDS = max(round(self.UPDATE_SEGMENT/avg_cluster_size) // 8 * 8, 8)  # must be divisible by 8
        self.UPDATE_NPROBE = max(round(self.UPDATE_CENTROIDS * retrieval_budget), 1)  # update retrieve zone size per segment
        self.UPDATE_ES = max(round(self.UPDATE_CENTROIDS * estimation_budget), 1)  # update estimation zone size per segment

        # whether to build index when prefilling, update index when decoding
        self.input_length = self.max_length - max_new_length
        actual_gen_len = max_new_length - 1  # exclude the first token generated during prefilling
        assert actual_gen_len >= 0, f"Decoding generation length({actual_gen_len}) should be larger than or equal to 0"
        if self.input_length <= 0:
            raise ValueError(f"input length({self.input_length}) should be larger than 0")
        elif self.input_length < self.static_pattern_total + self.UPDATE_SEGMENT:
            # input length is too short, no need to build index during prefilling
            self.build_index_when_prefilling = False
            # update index when decoding, depends on whether input + output length exceed UPDATE_SEGMENT 
            self.will_update_index = (self.input_length-self.static_pattern_total+actual_gen_len) > self.UPDATE_SEGMENT
            # set steady zone size, cpu kv cache size and index update parameters
            if self.will_update_index:
                self.static_stride = self.static_pattern_total + self.UPDATE_SEGMENT
                self.list_stride = ((self.input_length-self.static_pattern_total+actual_gen_len-1) // self.UPDATE_SEGMENT) * self.UPDATE_SEGMENT
                self.n_centroids_new = ((self.input_length-self.static_pattern_total+actual_gen_len-1) // self.UPDATE_SEGMENT) * self.UPDATE_CENTROIDS
                self.nprobe_new = ((self.input_length-self.static_pattern_total+actual_gen_len-1) // self.UPDATE_SEGMENT) * self.UPDATE_NPROBE
            else:
                # fall back to full attention, all KV stores in steady zone
                self.static_stride = self.input_length + actual_gen_len
                self.list_stride = 0
                self.n_centroids_new = 0
                self.nprobe_new = 0
        else:
            self.build_index_when_prefilling = True
            # update index when decoding, depends on whether output length exceed UPDATE_SEGMENT
            self.will_update_index = actual_gen_len > self.UPDATE_SEGMENT
            # set steady zone size, cpu kv cache size and index update parameters
            if self.will_update_index:
                self.static_stride = self.UPDATE_SEGMENT + self.static_pattern_total
                self.list_stride = ((actual_gen_len-1) // self.UPDATE_SEGMENT) * self.UPDATE_SEGMENT + self.input_length - self.static_pattern_total
                self.n_centroids_new = ((actual_gen_len-1) // self.UPDATE_SEGMENT) * self.UPDATE_CENTROIDS
                self.nprobe_new = ((actual_gen_len-1) // self.UPDATE_SEGMENT) * self.UPDATE_NPROBE
            else: 
                self.static_stride = actual_gen_len + self.static_pattern_total
                self.list_stride = self.input_length - self.static_pattern_total
                self.n_centroids_new = 0
                self.nprobe_new = 0

        if self._restore_kv_dir and (not self.build_index_when_prefilling or self.will_update_index):
            raise ValueError("Read-only restore requires an existing disk index and a decode without index appends")

        # steady zone keys & values
        self.steady_zone_keys = [
            torch.zeros((self.batch_size, self.kv_head, self.static_stride, self.head_dim), 
                        dtype=self.dtype, device=self.layer_mapping[str(ldx)]) 
            for ldx in range(self.layer_num)
        ]
        self.steady_zone_values = [
            torch.zeros((self.batch_size, self.kv_head, self.static_stride, self.head_dim), 
                        dtype=self.dtype, device=self.layer_mapping[str(ldx)]) 
            for ldx in range(self.layer_num)
        ]

        # index parameters
        self.n_segment = n_segment
        self.n_centroids = n_centroids if self.build_index_when_prefilling else 0
        assert self.n_centroids % math.lcm(8, self.n_segment) == 0, \
            f"n_centroids({self.n_centroids}) should be divisible by LCM of 8 and n_segment({self.n_segment})"
        # retrieve zone size (count by clusters)
        self.nprobe = max(round(self.n_centroids*retrieval_budget), 1)
        self.nprobe = min(self.nprobe, self.n_centroids)
        # estimation zone size (count by clusters)
        self.es_cluster_num = min(round(self.n_centroids*estimation_budget), self.n_centroids-self.nprobe)
        # retrieve zone + estimation zone size
        self.max_compute_cluster_num = self.es_cluster_num + self.nprobe
        assert self.max_compute_cluster_num <= self.n_centroids, \
            f"max_compute_cluster_num({self.max_compute_cluster_num}) should <= n_centroids({self.n_centroids})"
        print(f"Initial n_centroids: {self.n_centroids}, nprobe: {self.nprobe}, es_cluster_num: {self.es_cluster_num}")

        # CUDA graphs
        self.use_cuda_graph = use_cuda_graph
        if self.will_update_index:   # need update when decoding
            if self.use_cuda_graph:
                print("Index will be updated during decoding, so CUDA Graph will be disabled.")
            self.use_cuda_graph = False
        elif not self.build_index_when_prefilling:  # not build index during prefilling and not update during decoding
            if self.use_cuda_graph:
                print("Input + output length too small, fall back to full attention, so CUDA Graph will be disabled.")
            self.use_cuda_graph = False
        if self.use_cuda_graph:
            self.topk_cudagraphs = [torch.cuda.CUDAGraph() for _ in range(self.layer_num)]
            if self.es_cluster_num > 0:
                self.es_cudagraphs = [torch.cuda.CUDAGraph() for _ in range(self.layer_num)]
            self.attn_cudagraphs = [torch.cuda.CUDAGraph() for _ in range(self.layer_num)]
            self.update_cudagraphs = [torch.cuda.CUDAGraph() for _ in range(self.layer_num)]

        # calculate the GPU block cache size and compute buffer size (count by pages)
        cache_cluster_num = round((self.n_centroids + self.n_centroids_new) * cache_ratio) if cache_ratio > 0.0 \
                            else (self.nprobe + self.nprobe_new) * 3
        self.cache_size = cache_cluster_num * pages_per_cluster
        self.buffer_size = max(buffer_cluster_num, (self.nprobe + self.nprobe_new) * 4) * pages_per_cluster
        print(f"Cache pages: {self.cache_size}, Buffer pages: {self.buffer_size}")

        # whether to pre-allocate GPU cache and buffer before prefilling
        self.allocated = self.pre_allocate_decision()

        # initialize thread pool
        self.thread_pool = ThreadPool(core)
        thread_pool_pointer = self.thread_pool.get()
        # initialize the Wave Buffer
        self.wave_buffer = [WaveBufferCPU(
            self.batch_size, self.kv_head, self.head_dim, self.nprobe, self.nprobe_new, self.page_size, 
            self.n_centroids+self.n_centroids_new, self.buffer_size, self.cache_size, core, thread_pool_pointer)
            for _ in range(self.layer_num)
        ]

        # pin memory for hit cluster indices (unit == page)
        self.hit_unit_idices = [
            torch.zeros((self.batch_groups, self.buffer_size), dtype=torch.int32, pin_memory=True).contiguous()
            for _ in range(self.layer_num)
        ]
        self.hit_unit_sizes = [
            torch.zeros((self.batch_groups, self.buffer_size), dtype=torch.int32, pin_memory=True).contiguous()
            for _ in range(self.layer_num)
        ]
        self.hit_unit_sizes_cumsum = [
            torch.zeros((self.batch_groups, self.buffer_size), dtype=torch.int32, pin_memory=True).contiguous()
            for _ in range(self.layer_num)
        ]
        self.hit_num_units = [
            torch.zeros((self.batch_groups), dtype=torch.int32, pin_memory=True).contiguous()
            for _ in range(self.layer_num)
        ]
        # pin memory for missing cluster indices (unit == page)
        self.miss_unit_idices = [
            torch.zeros((self.batch_groups, self.buffer_size), dtype=torch.int32, pin_memory=True).contiguous()
            for _ in range(self.layer_num)
        ]
        self.miss_unit_sizes = [
            torch.zeros((self.batch_groups, self.buffer_size), dtype=torch.int32, pin_memory=True).contiguous()
            for _ in range(self.layer_num)
        ]
        self.miss_unit_sizes_cumsum = [
            torch.zeros((self.batch_groups, self.buffer_size), dtype=torch.int32, pin_memory=True).contiguous()
            for _ in range(self.layer_num)
        ]
        self.miss_num_units = [
            torch.zeros((self.batch_groups), dtype=torch.int32, pin_memory=True).contiguous()
            for _ in range(self.layer_num)
        ]
        # pin memory for cache update cluster indices (unit == page)
        self.update_buffer_indices = [
            torch.zeros((self.batch_groups, self.buffer_size), dtype=torch.int32, pin_memory=True).contiguous()
            for _ in range(self.layer_num)
        ]
        self.update_unit_sizes = [
            torch.zeros((self.batch_groups, self.buffer_size), dtype=torch.int32, pin_memory=True).contiguous()
            for _ in range(self.layer_num)
        ]
        self.update_cache_indices = [
            torch.zeros((self.batch_groups, self.buffer_size), dtype=torch.int32, pin_memory=True).contiguous()
            for _ in range(self.layer_num)
        ]
        self.update_num_units = [
            torch.zeros((self.batch_groups), dtype=torch.int32, pin_memory=True).contiguous()
            for _ in range(self.layer_num)
        ]
        # store searched TopK cluster IDs
        self.cluster_ids = torch.empty((self.batch_groups, self.nprobe), dtype=torch.int64, pin_memory=True).contiguous()

        for ldx in range(self.layer_num):
            self.wave_buffer[ldx].set_indices(
                self.hit_unit_idices[ldx], self.hit_unit_sizes[ldx], self.hit_unit_sizes_cumsum[ldx], self.hit_num_units[ldx],
                self.miss_unit_idices[ldx], self.miss_unit_sizes[ldx], self.miss_unit_sizes_cumsum[ldx], self.miss_num_units[ldx],
                self.update_buffer_indices[ldx], self.update_unit_sizes[ldx], self.update_cache_indices[ldx], self.update_num_units[ldx], 
                self.cluster_ids
            )

        if self.allocated:  # allocate GPU block cache and meta index
            self.cache_keys, self.cache_values = [], []
            self.centroids, self.value_sum, self.centroids_mask, self.cluster_size = [], [], [], []
            for ldx in range(self.layer_num):
                self.cache_keys.append(
                    torch.zeros((self.batch_size, self.kv_head, self.cache_size, self.page_size, self.head_dim),
                                dtype=self.dtype, device=self.layer_mapping[str(ldx)]).contiguous()
                )
                self.cache_values.append(
                    torch.zeros((self.batch_size, self.kv_head, self.cache_size, self.page_size, self.head_dim),
                                dtype=self.dtype, device=self.layer_mapping[str(ldx)]).contiguous()
                )
                self.centroids.append(
                    torch.zeros((self.batch_size*self.kv_head, self.n_centroids, self.head_dim), 
                                dtype=self.dtype, device=self.layer_mapping[str(ldx)]).contiguous()
                )
                self.value_sum.append(
                    torch.zeros((self.batch_size*self.kv_head, self.n_centroids, self.head_dim), 
                                dtype=self.dtype, device=self.layer_mapping[str(ldx)]).contiguous()
                )
                self.centroids_mask.append(
                    torch.zeros((self.batch_size*self.kv_head, self.n_centroids), 
                                dtype=torch.bool, device=self.layer_mapping[str(ldx)]).contiguous()
                )
                self.cluster_size.append(
                    torch.zeros((self.batch_size*self.kv_head, self.n_centroids),
                                dtype=self.dtype, device=self.layer_mapping[str(ldx)]).contiguous()
                )
            self.cache_stride = self.cache_size
            self.allocate_computation_buffer()
        else:  # allocate meta index in CPU, will move to GPU after prefilling
            self.centroids = [
                torch.zeros((self.batch_size*self.kv_head, self.n_centroids, self.head_dim), 
                            dtype=self.dtype, device="cpu").contiguous()
                for ldx in range(self.layer_num)
            ]
            self.value_sum = [
                torch.zeros((self.batch_size*self.kv_head, self.n_centroids, self.head_dim), 
                            dtype=self.dtype, device="cpu").contiguous()
                for ldx in range(self.layer_num)
            ]
            self.centroids_mask = [
                torch.zeros((self.batch_size*self.kv_head, self.n_centroids), 
                            dtype=torch.bool, device="cpu").contiguous()
                for ldx in range(self.layer_num)
            ]
            self.cluster_size = [
                torch.zeros((self.batch_size*self.kv_head, self.n_centroids),
                            dtype=self.dtype, device="cpu").contiguous()
                for ldx in range(self.layer_num)
            ]

        # layer-share cpu pin memory, transfer gpu keys & values to cpu for segmented clustering
        if self.build_index_when_prefilling and not self._restore_kv_dir:
            self.offload_keys = torch.empty(
                (self.prefill_bsz*self.kv_head, self.input_length-self.static_pattern_total, self.head_dim), 
                dtype=self.dtype, pin_memory=True
            ).contiguous()
            self.offload_values = torch.empty(
                (self.prefill_bsz*self.kv_head, self.input_length-self.static_pattern_total, self.head_dim), 
                dtype=self.dtype, pin_memory=True
            ).contiguous()

        # layer-share cpu pin memory, offload update keys & values to cpu for segmented clustering
        if self.will_update_index:
            self.offload_update_keys = torch.empty(
                (self.batch_size*self.kv_head, self.UPDATE_SEGMENT, self.head_dim), dtype=self.dtype, pin_memory=True
            ).contiguous()
            self.offload_update_values = torch.empty(
                (self.batch_size*self.kv_head, self.UPDATE_SEGMENT, self.head_dim), dtype=self.dtype, pin_memory=True
            ).contiguous()

        # Organized KV lives on disk, one page = page_size vectors.
        # Construction scatters one layer into a reusable buffer, then native AIO writes it.
        # Decode reads this step's missing pages into a pinned staging buffer,
        # then the existing GPU gather reads that buffer.
        self.disk_stride = self.list_stride
        ram_control = self._hyperpage and os.environ.get("RI_HP_STORAGE") == "ram"
        self.disk_kv = self.disk_stride > 0 and not ram_control
        if self._restore_kv_dir and not self.disk_kv:
            raise ValueError("Read-only restore requires disk-backed KV")
        self._disk_fds = []
        self._disk_pending = None
        self._group_filled = np.zeros((self.layer_num, self.batch_groups), dtype=np.int64)
        self._aligned_pages = None
        self._native_disk = None
        self._pq_keep = int(os.environ.get("RI_HP_PQ_KEEP", "100"))
        score_gap = os.environ.get("RI_HP_TOKEN_SCORE_GAP")
        token_keep = os.environ.get("RI_HP_TOKEN_KEEP_PERCENT")
        self._pq_token_gap = None if score_gap is None else float(score_gap)
        self._pq_token_keep = 0 if token_keep is None else int(token_keep)
        if token_keep is not None and (not 1 <= self._pq_token_keep <= 100 or score_gap is not None):
            raise ValueError("Set a token keep percentage from 1 to 100 or a score gap")
        self._token_pq = score_gap is not None or self._pq_token_keep > 0
        self._kv_direct_io = os.environ.get("RI_KV_DIRECT_IO") == "1"
        self._prefill_write_pending = os.environ.get("RI_KV_ASYNC_PREFILL") == "1"
        self._token_disk_layout = None
        if self._token_pq and (self._pq_keep != 100 or self.use_cuda_graph or not self.disk_kv or not self._hyperpage):
            raise ValueError("Token PQ requires eager disk-backed HyperPage without page percentage filtering")
        self._pq_protect = int(os.environ.get("RI_HP_PQ_PROTECT", "4"))
        self._pq_cache = os.environ.get("RI_HP_PQ_CACHE", "page")
        self._pq_page_only = os.environ.get("RI_HP_PAGE_CACHE_ONLY") == "1"
        if self._pq_page_only and self._pq_keep < 100:
            raise ValueError("Page-cache control expects PQ pruning disabled")
        if self._pq_cache not in ("page", "cluster"):
            raise ValueError("RI_HP_PQ_CACHE must be page or cluster")
        if not 1 <= self._pq_keep <= 100 or self._pq_protect < 0:
            raise ValueError("HyperPage PQ keep must be 1..100 and protect must be nonnegative")
        self._pq_books = [None] * self.layer_num if self._pq_keep < 100 or self._token_pq else None
        self._native_plan = None
        self._hyperpage_mode = None
        self.disk_dir = None
        self._aio = None
        if self._prefill_write_pending and not (self._kv_direct_io and self.disk_kv and self._hyperpage
                                                and not self._restore_kv_dir):
            raise ValueError("Async Prefill requires a writable Direct I/O HyperPage cache")
        if self.disk_kv:
            self.stage_stride = self.buffer_size * self.page_size
            self.disk_dir = os.path.join(
                os.environ.get("RETROINFER_DISK_DIR", "/root/autodl-tmp/retroinfer_disk"),
                f"{os.getpid()}_{id(self)}"
            )
            os.makedirs(self.disk_dir, exist_ok=True)
            try:
                native_type = getattr(retroinfer_kernels, "BufferedDiskKV", None)
                if (native_type is not None and not os.environ.get("RI_HP_TRACE")
                        and self._disk_layout in {"split", "paired_compact", "hyperpage"}
                        and (self._disk_layout == "split" or (self.page_size, self.head_dim) == (8, 128))):
                    self._native_disk = native_type(
                        self._disk_layout, self.layer_num, self.batch_groups, self.disk_stride,
                        self.n_centroids + self.n_centroids_new, self.head_dim, self.stage_stride
                    )
                if self._native_disk is not None and hasattr(self._native_disk, "configure_lookup"):
                    self._native_disk.configure_lookup(
                        os.environ.get("RI_SSD_LOOKUP_MODE") == "baseline",
                        os.environ.get("RI_SSD_LOOKUP_PROFILE") == "1",
                    )
                if self._kv_direct_io:
                    if self._native_disk is None or not self._hyperpage:
                        raise ValueError("Direct I/O requires native HyperPage")
                    self._native_disk.set_direct_io(True)
                if self._token_pq and self._native_disk is None:
                    raise ValueError("Token PQ requires native HyperPage")
                token_plan = os.environ.get("RI_HP_TOKEN_PLAN")
                if token_plan:
                    if not self._token_pq or self._restore_kv_dir or self.will_update_index:
                        raise ValueError("Token layout needs native token PQ HyperPage with a fixed index")
                    self._token_disk_layout = np.load(token_plan, mmap_mode="c", allow_pickle=False)
                    if (self._token_disk_layout.shape != (self.layer_num, self.batch_groups, self.disk_stride)
                            or self._token_disk_layout.dtype != np.int32):
                        raise ValueError("Invalid token layout dimensions")
                if self._restore_kv_dir:
                    if self._native_disk is None:
                        raise ValueError("Read-only restore requires the native buffered backend")
                    self._native_disk.make_read_only()
                self._aio = self._native_disk if self._native_disk is not None else LinuxAIO()
                self._disk_backend = "linux_aio"
                disk_shape = (self.batch_size, self.kv_head, self.disk_stride, self.head_dim)
                if self._restore_kv_dir or (self._native_disk is not None and self._disk_layout != "split"):
                    # Fused layouts write into the native buffer. Restored files need no write buffer.
                    disk_shape = (self.batch_size, self.kv_head, 0, self.head_dim)
                self._organize_keys = torch.zeros(disk_shape, dtype=self.dtype)
                self._organize_values = torch.zeros(disk_shape, dtype=self.dtype)
                nbytes = self._organize_keys.numel() * self._organize_keys.element_size()
                if self._native_disk is not None:
                    nbytes = self._native_disk.file_bytes()
                    if self._paired_compact:
                        self._hyperpage_mode = "paired_compact"
                    if self._hyperpage:
                        self._hyperpage_mode = os.environ.get("RI_HP_MODE", "sequential")
                        if self._hyperpage_mode not in {"padded", "sequential", "learned"}:
                            raise ValueError("Unsupported RI_HP_MODE")
                        if self.use_cuda_graph:
                            raise ValueError("HyperPage KV requires host I/O outside a CUDA graph")
                        if self._hyperpage_mode == "learned" and not self._restore_kv_dir:
                            path = os.environ.get("RI_HP_PLAN")
                            if not path:
                                raise ValueError("RI_HP_PLAN is required for a learned layout")
                            with open(path, encoding="utf-8") as handle:
                                self._native_plan = json.load(handle)["layout"]
                elif self._hyperpage:
                    mode = os.environ.get("RI_HP_MODE", "sequential")
                    if mode not in {"padded", "sequential", "learned"}:
                        raise ValueError("Unsupported RI_HP_MODE")
                    if self.use_cuda_graph:
                        raise ValueError("HyperPage KV requires host I/O outside a CUDA graph")
                    self._aligned_pages = HyperPageKV(
                        self.layer_num, self.batch_groups, self.disk_stride,
                        self.n_centroids + self.n_centroids_new, self.page_size,
                        self.head_dim, self.stage_stride, mode,
                        os.environ.get("RI_HP_PLAN"), os.environ.get("RI_HP_TRACE"),
                    )
                    nbytes = self._aligned_pages.file_bytes
                elif self._paired_compact:
                    self._aligned_pages = CompactKVPages(
                        self.layer_num, self.batch_groups, self.disk_stride,
                        self.page_size, self.head_dim, self.stage_stride,
                    )
                    nbytes = self._aligned_pages.file_bytes
                elif self._disk_layout in {"paired_4k", "split_4k_16"}:
                    self._aligned_pages = AlignedKVPages(
                        self.layer_num, self.batch_groups, self.disk_stride,
                        self.n_centroids + self.n_centroids_new, self.page_size,
                        self.head_dim, self.stage_stride,
                        split_files=self._disk_layout == "split_4k_16",
                    )
                    nbytes = self._aligned_pages.file_bytes
                for ldx in range(self.layer_num):
                    files = []
                    self._disk_fds.append(files)
                    kinds = ("kv",) if self._disk_layout in {"paired_4k", "hyperpage", "paired_compact"} else ("k", "v")
                    for kind in kinds:
                        path = os.path.join(self.disk_dir, f"{kind}_{ldx}.bin")
                        files.append(self._create_disk_file(path, nbytes))
                if self._prefill_write_pending:
                    self._native_disk.enable_async_prefill_writes()
            except Exception:
                self.close_disk_kv()
                raise
            self.stage_keys = torch.empty(
                (self.batch_size, self.kv_head, self.stage_stride, self.head_dim),
                dtype=self.dtype, pin_memory=True
            ).contiguous()
            self.stage_values = torch.empty(
                (self.batch_size, self.kv_head, self.stage_stride, self.head_dim),
                dtype=self.dtype, pin_memory=True
            ).contiguous()
            self._stage_addresses = (self.stage_keys.data_ptr(), self.stage_values.data_ptr())
            if self._native_disk is None:
                self._organized_numpy = tuple(
                    t.view(torch.uint16).view(self.batch_groups, self.disk_stride, self.head_dim).numpy()
                    for t in (self._organize_keys, self._organize_values)
                )
                self._stage_numpy = tuple(
                    t.view(torch.uint16).view(self.batch_groups, self.stage_stride, self.head_dim).numpy()
                    for t in (self.stage_keys, self.stage_values)
                )
                self._miss_columns = np.arange(self.buffer_size)
                self._miss_arrays = [
                    tuple(tensors[layer].numpy() for tensors in (
                        self.miss_num_units, self.miss_unit_idices,
                        self.miss_unit_sizes, self.miss_unit_sizes_cumsum,
                    ))
                    for layer in range(self.layer_num)
                ]
            # gather indexes this staging buffer, not the on-disk sequence
            self.list_keys = [self.stage_keys for _ in range(self.layer_num)]
            self.list_values = [self.stage_values for _ in range(self.layer_num)]
            self.list_stride = self.stage_stride
            print(
                f"RetroInfer KV on disk: {self.disk_dir} "
                f"(stride {self.disk_stride}, stage {self.stage_stride}, {self._disk_backend}, {self._disk_layout})"
            )
        else:
            self.stage_stride = 0
            self.disk_keys, self.disk_values = [], []
            self.list_keys, self.list_values = [], []
            for _ in range(self.layer_num):
                self.list_keys.append(
                    torch.empty((self.batch_size, self.kv_head, self.list_stride, self.head_dim),
                                dtype=self.dtype, pin_memory=True).contiguous()
                )
                self.list_values.append(
                    torch.empty((self.batch_size, self.kv_head, self.list_stride, self.head_dim),
                                dtype=self.dtype, pin_memory=True).contiguous()
                )

        if (self._pq_books is not None or self._pq_page_only) and (self._native_disk is None or not self._hyperpage):
            raise ValueError("PQ page selection requires the native buffered HyperPage backend")
        # set keys & values pointers in the wave buffer (construction fills the organize buffer)
        for ldx in range(self.layer_num):
            if self._native_disk is not None:
                self.wave_buffer[ldx].attach_buffered_disk(self._native_disk, ldx)
                if self._token_pq:
                    self.wave_buffer[ldx].enable_token_pq(self.disk_stride, self.group_size,
                                                         self._pq_token_gap or 0.0, self._pq_token_keep)
                elif self._pq_books is not None:
                    self.wave_buffer[ldx].enable_pq(self.disk_stride, self.group_size,
                                                    self._pq_keep, self._pq_protect,
                                                    self._pq_cache == "page")
                elif self._pq_page_only:
                    self.wave_buffer[ldx].enable_page_cache(self.disk_stride)
            if self._restore_kv_dir:
                continue
            kv_keys = self._organize_keys if self.disk_kv else self.list_keys[ldx]
            kv_values = self._organize_values if self.disk_kv else self.list_values[ldx]
            if self.build_index_when_prefilling:
                self.wave_buffer[ldx].set_kv(kv_keys, kv_values, self.offload_keys, self.offload_values)
            elif self.will_update_index:
                self.wave_buffer[ldx].set_kv(kv_keys, kv_values, self.offload_update_keys, self.offload_update_values)
            else:
                self.placeholder = torch.empty((self.kv_head, 0, self.head_dim), dtype=self.dtype, pin_memory=True)
                self.wave_buffer[ldx].set_kv(kv_keys, kv_values, self.placeholder, self.placeholder)

        # create multi-streams and events for async offloading
        self.copystream = torch.cuda.Stream()
        self.mainevents = {}
        self.copyevents = {}
        for device_idx in self.device_list:
            with torch.cuda.device(device_idx):
                self.mainevents[device_idx] = torch.cuda.Event()
                self.copyevents[device_idx] = torch.cuda.Event()
        
        # set decoding attention function
        self.attn_func = self.dense_attention


    def _sync_now(self):
        with self.measure_wall("cuda_sync"):
            torch.cuda.synchronize()
        return time.perf_counter()

    @contextmanager
    def measure_wall(self, name):
        """Measure exclusive host wall time without adding CUDA barriers."""
        if not self._wall_enabled or self._wall_phase is None:
            yield
            return
        entry = [time.perf_counter(), 0.0]
        stack = self._wall_stack
        stack.append(entry)
        try:
            yield
        finally:
            elapsed = time.perf_counter() - entry[0]
            stack.pop()
            if stack:
                stack[-1][1] += elapsed
            key = f"{self._wall_phase}_{name}"
            self._wall_totals[key] = self._wall_totals.get(key, 0.0) + elapsed - entry[1]

    @contextmanager
    def measure_phase(self, phase):
        if not self._wall_enabled:
            yield
            return
        self._wall_phase = phase
        try:
            with self.measure_wall("phase_control"):
                yield
        finally:
            self._wall_phase = None


    def _prof_add(self, key, start):
        self._prof[key] = self._prof.get(key, 0.0) + (self._sync_now() - start)


    @contextmanager
    def measure_gpu_stage(self, stage):
        if stage != "prefill_attention" and not self._profile_layers:
            yield
            return
        with self.measure_wall(stage.split("_", 1)[1]):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            yield
            end.record()
            self._gpu_events.setdefault(stage, []).append((start, end))


    def _construction_sync(self, layer_idx):
        start = self._sync_now()
        with self.measure_wall("organize_wait"):
            self.wave_buffer[layer_idx].construction_sync()
        self._prof_add("prefill_organize_wait", start)


    def _tensor_nbytes(self, tensors):
        total = 0
        if torch.is_tensor(tensors):
            return tensors.numel() * tensors.element_size()
        if isinstance(tensors, dict):
            tensors = tensors.values()
        if isinstance(tensors, (list, tuple)):
            for item in tensors:
                total += self._tensor_nbytes(item)
        return total


    def report_profile(self, prefill_s, decode_s, model_bytes):
        """Print critical-path breakdown plus disk and GPU resident bytes."""
        for stage, events in self._gpu_events.items():
            for _, end in events:
                end.synchronize()
            self._prof[stage] = sum(start.elapsed_time(end) for start, end in events) / 1000
        self._gpu_events.clear()
        disk_usage = dict.fromkeys(
            ("disk_key_bytes", "disk_value_bytes", "disk_pair_bytes", "disk_key_allocated", "disk_value_allocated", "disk_pair_allocated"), 0
        )
        for pair in self._disk_fds:
            kinds = ("pair",) if self._disk_layout in {"paired_4k", "hyperpage", "paired_compact"} else ("key", "value")
            for kind, fd in zip(kinds, pair):
                stat = os.fstat(fd)
                disk_usage[f"disk_{kind}_bytes"] += stat.st_size
                disk_usage[f"disk_{kind}_allocated"] += stat.st_blocks * 512
        gpu_centroids = self._tensor_nbytes(getattr(self, "centroids", []))
        gpu_centroids += self._tensor_nbytes(getattr(self, "value_sum", []))
        gpu_centroids += self._tensor_nbytes(getattr(self, "cluster_size", []))
        gpu_centroids += self._tensor_nbytes(getattr(self, "centroids_mask", []))
        gpu_cache = self._tensor_nbytes(getattr(self, "cache_keys", []))
        gpu_cache += self._tensor_nbytes(getattr(self, "cache_values", []))
        gpu_steady = self._tensor_nbytes(getattr(self, "steady_zone_keys", []))
        gpu_steady += self._tensor_nbytes(getattr(self, "steady_zone_values", []))
        gpu_exec = 0
        for name in (
            "execution_buffer_keys", "execution_buffer_values", "gemm_o", "softmax_o",
            "es_centroids", "es_value_sum", "norm", "sum", "dist", "cI", "cV",
        ):
            gpu_exec += self._tensor_nbytes(getattr(self, name, None))
        host_organize = self._tensor_nbytes(getattr(self, "_organize_keys", None))
        host_organize += self._tensor_nbytes(getattr(self, "_organize_values", None))
        host_stage = self._tensor_nbytes(getattr(self, "stage_keys", None))
        host_stage += self._tensor_nbytes(getattr(self, "stage_values", None))
        allocated = torch.cuda.memory_allocated()
        reserved = torch.cuda.memory_reserved()
        peak = torch.cuda.max_memory_allocated()
        print("PROFILE disk_backend {}".format(getattr(self, "_disk_backend", "none")))
        print(f"PROFILE disk_layout {self._disk_layout if self.disk_kv else 'none'}")
        print(f"PROFILE kv_page_vectors {self.page_size}")
        print(f"PROFILE kv_cache_vectors_per_head {self.cache_size * self.page_size}")
        print(f"PROFILE kv_stage_vectors_per_head {self.stage_stride}")
        print(f"PROFILE disk_read_pages {self._disk_read_pages}")
        print(f"PROFILE disk_read_ops {self._disk_read_ops}")
        print(f"PROFILE disk_write_ops {self._disk_write_ops}")
        for name, elapsed in sorted(self._wall_totals.items()):
            print(f"WALL {name} {elapsed:.6f}")
        print("PROFILE prefill_total_s {:.4f}".format(prefill_s))
        print("PROFILE decode_total_s {:.4f}".format(decode_s))
        for key in (
            "prefill_attention", "prefill_qkv", "prefill_out_projection", "prefill_mlp", "prefill_kmeans", "prefill_offload_wait", "prefill_organize_wait",
            "prefill_aio_write", "prefill_gpu_alloc",
            "decode_centroid", "decode_estimate", "decode_pagetable", "decode_aio_read",
            "decode_attn", "decode_admit", "decode_aio_update", "decode_qkv", "decode_output_mlp",
        ):
            print("PROFILE {:s} {:.4f}".format(key, self._prof.get(key, 0.0)))
        for key, value in disk_usage.items():
            print(f"PROFILE {key} {value}")
        print("PROFILE disk_bytes", sum(disk_usage[f"disk_{kind}_bytes"] for kind in ("key", "value", "pair")))
        print("PROFILE disk_allocated", sum(disk_usage[f"disk_{kind}_allocated"] for kind in ("key", "value", "pair")))
        if self._native_disk is not None:
            native = self._native_disk
            print("PROFILE disk_implementation cpp")
            print(f"PROFILE pq_keep_percent {self._pq_keep}")
            if self._pq_books is not None or self._pq_page_only:
                stats = [wave.pq_stats() for wave in self.wave_buffer]
                names = ("scored_clusters", "scored_pages", "kept_scored_pages", "score_worker_s",
                         "resident_bytes", "cache_hits", "logical_misses", "page_cache_metadata_bytes")
                cache_mode = "page_only" if self._pq_page_only else self._pq_cache
                print(f"PROFILE pq_cache_mode {cache_mode}")
                for name, value in zip(names, map(sum, zip(*stats))):
                    print(f"PROFILE pq_{name} {value}")
                print(f"PROFILE pq_protected_clusters {self._pq_protect}")
            if os.environ.get("RI_SSD_LOOKUP_PROFILE") == "1" and hasattr(native, "lookup_stats"):
                for name, value in native.lookup_stats().items():
                    print(f"PROFILE lookup_{name} {value}")
            print(f"PROFILE disk_packed_records {native.packed_chunks}")
            print(f"PROFILE host_page_map_bytes {native.metadata_bytes()}")
            print(f"PROFILE host_native_write_buffer_bytes {native.write_buffer_bytes()}")
            print(f"PROFILE wave_disk_construct_span_s {native.construct_s:.9f}")
            print(f"PROFILE disk_full_pages_written {native.full_pages_written}")
            print(f"PROFILE disk_tail_pages_written {native.tail_pages_written}")
            if self._hyperpage_mode is not None:
                print(f"PROFILE hyperpage_mode {self._hyperpage_mode}")
                print(f"PROFILE hyperpage_plan_groups {native.plan_groups}")
                print(f"PROFILE hyperpage_physical_pages {native.read_ops}")
                print(f"PROFILE hyperpage_logical_chunks {native.logical_reads}")
        if self._aligned_pages is not None:
            print(f"PROFILE disk_packed_records {int(self._aligned_pages.next_slot.sum())}")
            print(f"PROFILE host_page_map_bytes {sum(m.nbytes for m in self._aligned_pages.slots if m is not None)}")
        if (self._hyperpage or self._paired_compact) and self._aligned_pages is not None:
            print(f"PROFILE hyperpage_mode {self._aligned_pages.mode}")
            print(f"PROFILE hyperpage_plan_groups {self._aligned_pages.layout_hits}")
            print(f"PROFILE hyperpage_physical_pages {self._aligned_pages.read_count}")
            print(f"PROFILE hyperpage_logical_chunks {self._aligned_pages.logical_count}")
        if self._aio is not None:
            print(f"PROFILE aio_operations {self._aio.operations}")
            print(f"PROFILE aio_submissions {self._aio.submissions}")
        print("PROFILE io_write_bytes {:d}".format(self._io_write_bytes))
        print("PROFILE io_read_bytes {:d}".format(self._io_read_bytes))
        print("PROFILE model_bytes {:d}".format(model_bytes))
        print("PROFILE gpu_centroids_bytes {:d}".format(gpu_centroids))
        print("PROFILE gpu_block_cache_bytes {:d}".format(gpu_cache))
        print("PROFILE gpu_steady_bytes {:d}".format(gpu_steady))
        print("PROFILE gpu_exec_bytes {:d}".format(gpu_exec))
        print("PROFILE host_organize_bytes {:d}".format(host_organize))
        print("PROFILE host_stage_bytes {:d}".format(host_stage))
        print("PROFILE cuda_allocated {:d}".format(allocated))
        print("PROFILE cuda_reserved {:d}".format(reserved))
        print("PROFILE cuda_peak {:d}".format(peak))


    def _create_disk_file(self, path, nbytes):
        if self._restore_kv_dir:
            saved = os.path.join(self._restore_kv_dir, os.path.basename(path))
            fd = os.open(saved, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
            if os.fstat(fd).st_size == nbytes:
                return fd
            os.close(fd)
            raise ValueError(f"Checkpoint KV file has the wrong size: {saved}")
        if self.dtype not in (torch.bfloat16, torch.float16):
            raise TypeError(f"disk KV expects fp16 or bf16, got {self.dtype}")
        flags = os.O_RDWR | os.O_CREAT | os.O_TRUNC
        if self._kv_direct_io:
            flags |= os.O_DIRECT
        fd = os.open(path, flags, 0o644)
        try:
            os.ftruncate(fd, nbytes)
        except BaseException:
            os.close(fd)
            raise
        return fd


    def _write_disk_operations(self, ops, profile_key):
        start = self._sync_now()
        with self.measure_wall("aio_write"):
            self._aio.transfer(ops)
        self._prof_add(profile_key, start)
        self._io_write_bytes += sum(item[4] for item in ops)
        self._disk_write_ops += len(ops)

    def _write_aligned(self, layer, first_group, cluster_sizes, filled, profile_key):
        with self.measure_wall("pack_pages"):
            ops, buffers, updates = self._aligned_pages.pack(
                layer, first_group, cluster_sizes, filled, *self._organized_numpy, self._disk_fds[layer]
            )
        # The NumPy buffers must stay alive until Linux AIO finishes.
        try:
            self._write_disk_operations(ops, profile_key)
            self._aligned_pages.commit(layer, updates)
        finally:
            if self._hyperpage:
                for buffer in buffers:
                    buffer.close()

    def _prepare_fused_disk(self, layer, first_group, sizes, initial):
        with self.measure_wall("layout_prepare"):
            plans = []
            if initial and self._native_plan is not None:
                for row, counts in enumerate(sizes.numpy()):
                    group = first_group + row
                    entry = self._native_plan[f"{layer}_{group}"]
                    if entry["signature"] != fingerprint(counts):
                        raise ValueError(f"Learned plan does not match cluster sizes for layer {layer}, group {group}")
                    if self._token_disk_layout is None:
                        plans.append(entry["pages"])
            if self._token_disk_layout is not None:
                positions = self._token_disk_layout[layer, first_group:first_group + sizes.size(0)]
                self.wave_buffer[layer].set_token_locations(first_group, torch.from_numpy(positions))
            self.wave_buffer[layer].prepare_disk_write(first_group, sizes, self._hyperpage_mode, plans)

    def finish_prefill_writes(self):
        if self._prefill_write_pending:
            if self._disk_pending is not None:
                raise RuntimeError("Prepare the last Prefill layer before draining its writes")
            self._native_disk.finish_prefill_writes()
            self._prefill_write_pending = False

    def _write_fused_disk(self, layer, first_group, groups, profile_key):
        native = self._native_disk
        start = self._sync_now()
        with self.measure_wall("aio_write"):
            native.write_fused(layer, first_group, groups, self._disk_fds[layer][0])
        self._prof_add(profile_key, start)
        self._io_write_bytes = native.write_bytes
        self._disk_write_ops = native.write_ops

    def _flush_disk_construction(self, layer_idx):
        """Write the layer that just finished page organization."""
        if not self.disk_kv or self._disk_pending is None:
            return
        pending_layer, start_bdx, bsz, cluster_sizes = self._disk_pending
        if pending_layer != layer_idx:
            raise RuntimeError(f"disk flush layer {layer_idx} but pending layer is {pending_layer}")
        self._disk_pending = None
        first_group = start_bdx * self.kv_head
        group_count = bsz * self.kv_head
        if self._native_disk is not None:
            self._native_disk.finish_construction(layer_idx, first_group, group_count)
            if self._pq_books is not None:
                self.wave_buffer[layer_idx].clear_pq_input()
        if self._native_disk is not None and self._disk_layout != "split":
            self._write_fused_disk(layer_idx, first_group, group_count, "prefill_aio_write")
            return
        if self._aligned_pages is not None:
            self._write_aligned(layer_idx, first_group, cluster_sizes, np.zeros(group_count, dtype=np.int64),
                                "prefill_aio_write")
        else:
            row = self.kv_head * self.disk_stride * self.head_dim * self._organize_keys.element_size()
            offset = start_bdx * row
            nbytes = bsz * row
            k_fd, v_fd = self._disk_fds[layer_idx]
            self._write_disk_operations([
                (IOCB_CMD_PWRITE, k_fd, offset, self._organize_keys.data_ptr() + offset, nbytes),
                (IOCB_CMD_PWRITE, v_fd, offset, self._organize_values.data_ptr() + offset, nbytes),
            ], "prefill_aio_write")
        self._group_filled[layer_idx, first_group:first_group + group_count] = cluster_sizes.sum(axis=1)

    def _flush_disk_update(self, layer_idx, cluster_sizes):
        """Append newly clustered vectors to the existing layer files."""
        if not self.disk_kv:
            return
        if self._native_disk is not None and self._disk_layout != "split":
            self._write_fused_disk(layer_idx, 0, self.batch_groups, "decode_aio_update")
            return
        sizes = cluster_sizes.numpy()
        filled = self._group_filled[layer_idx]
        if self._aligned_pages is not None:
            self._write_aligned(layer_idx, 0, sizes, filled, "decode_aio_update")
        else:
            vector_bytes = self.head_dim * self._organize_keys.element_size()
            ops = []
            for tensor, fd in zip((self._organize_keys, self._organize_values), self._disk_fds[layer_idx]):
                for group, count in enumerate(sizes.sum(axis=1).tolist()):
                    offset = (group * self.disk_stride + int(filled[group])) * vector_bytes
                    ops.append((IOCB_CMD_PWRITE, fd, offset, tensor.data_ptr() + offset, count * vector_bytes))
            self._write_disk_operations(ops, "decode_aio_update")
        filled += sizes.sum(axis=1)

    def _stage_native_misses(self, layer):
        native = self._native_disk
        with self.measure_wall("prepare_read"):
            fds = self._disk_fds[layer]
            has_reads = self.wave_buffer[layer].prepare_disk_reads(fds[0], fds[-1], *self._stage_addresses)
        if not has_reads:
            return
        start = self._sync_now()
        with self.measure_wall("aio_read"):
            native.read()
        self._prof_add("decode_aio_read", start)
        self._io_read_bytes = native.read_bytes
        self._disk_read_pages = native.logical_reads
        self._disk_read_ops = native.read_ops
        with self.measure_wall("unpack_pages"):
            native.unpack(*self._stage_addresses)

    def _stage_misses(self, layer_idx):
        """Read this layer's cache misses into the existing pinned K/V buffers."""
        if not self.disk_kv:
            return
        if self._native_disk is not None:
            self._stage_native_misses(layer_idx)
            return
        with self.measure_wall("prepare_read"):
            nums, ids, lengths, starts = self._miss_arrays[layer_idx]
            width = int(nums.max())
            if not width:
                return
            groups, cols = np.nonzero(
                (self._miss_columns[:width] < nums[:, None]) & (lengths[:, :width] > 0)
            )
            source = ids[groups, cols]
            sizes = lengths[groups, cols]
            destinations = starts[groups, cols]
            if not sizes.size:
                return
            if np.any(destinations + sizes > self.stage_stride):
                raise RuntimeError("Disk KV staging buffer overflow")
            if self._hyperpage or self._paired_compact:
                ops, locations = self._aligned_pages.read_operations(
                    self._disk_fds[layer_idx], layer_idx, groups, source, sizes
                )
            elif self._aligned_pages is not None:
                ops = self._aligned_pages.read_operations(self._disk_fds[layer_idx], layer_idx, groups, source)
            else:
                vector_bytes = self.head_dim * self.stage_keys.element_size()
                file_offsets = ((groups * self.disk_stride + source) * vector_bytes).tolist()
                buffer_offsets = ((groups * self.stage_stride + destinations) * vector_bytes).tolist()
                sizes_bytes = (sizes * vector_bytes).tolist()
                ops = [
                    (IOCB_CMD_PREAD, fd, file_off, address + buf_off, nbytes)
                    for fd, address in zip(self._disk_fds[layer_idx], self._stage_addresses)
                    for file_off, buf_off, nbytes in zip(file_offsets, buffer_offsets, sizes_bytes)
                ]

        start = self._sync_now()
        with self.measure_wall("aio_read"):
            self._aio.transfer(ops)
        self._prof_add("decode_aio_read", start)
        self._io_read_bytes += sum(item[4] for item in ops)
        self._disk_read_pages += sizes.size
        self._disk_read_ops += len(ops)
        with self.measure_wall("unpack_pages"):
            if self._hyperpage or self._paired_compact:
                self._aligned_pages.unpack(groups, destinations, sizes, *self._stage_numpy, locations)
            elif self._aligned_pages is not None:
                self._aligned_pages.unpack(groups, destinations, sizes, *self._stage_numpy)
            ids[groups, cols] = destinations


    def close_disk_kv(self):
        if not getattr(self, "disk_dir", None):
            return
        total = 0
        if os.path.isdir(self.disk_dir):
            for dirpath, _, filenames in os.walk(self.disk_dir):
                for name in filenames:
                    try:
                        total += os.path.getsize(os.path.join(dirpath, name))
                    except OSError:
                        pass
        print(f"RetroInfer disk KV bytes: {total}")
        aio = getattr(self, "_aio", None)
        try:
            if aio is not None:
                try:
                    if self._prefill_write_pending and self._disk_pending is not None:
                        self.wave_buffer[self._disk_pending[0]].construction_sync()
                finally:
                    aio.close()
        finally:
            self._aio = None
            self._close_disk_files()
            if self._aligned_pages is not None:
                self._aligned_pages.close()
                self._aligned_pages = None

    def _close_disk_files(self):
        for pair in getattr(self, "_disk_fds", []):
            for fd in pair:
                try:
                    os.close(fd)
                except OSError:
                    pass
        self._disk_fds = []
        shutil.rmtree(self.disk_dir, ignore_errors=True)
        self.disk_dir = None


    def __del__(self):
        try:
            self.close_disk_kv()
        except Exception:
            pass


    def pre_allocate_decision(self):
        """Decide whether to pre-allocate GPU cache and buffers before prefilling"""
        # estimate GPU memory consumption for cache and buffers
        self.esitimate_gpu_memory = 2 * self.layer_num * self.batch_size * self.kv_head * (self.cache_size*self.page_size + self.n_centroids + self.static_stride) * self.head_dim * 2
        self.esitimate_gpu_memory += 2 * self.batch_size * self.kv_head * (self.buffer_size*self.page_size + self.static_stride) * self.head_dim * 2
        self.esitimate_gpu_memory += 2 * self.batch_size * self.kv_head * self.es_cluster_num * self.head_dim * 2
        self.esitimate_gpu_memory += 6 * self.batch_size * self.kv_head * self.group_size * self.n_centroids * 2
        self.esitimate_gpu_memory /= 1024 * 1024 * 1024
        # print(f"Estimate GPU memory consumption for cache and buffers: {self.esitimate_gpu_memory:.4f} GB")
        return self.free_memory > self.esitimate_gpu_memory*1.5
    
    
    def allocate_computation_buffer(self):
        """Allocate layer-share buffers, dict for different GPUs"""
        self.gemm_o_dict, self.softmax_o_dict, self.norm_dict, self.sum_dict, self.dist_dict = {}, {}, {}, {}, {}
        self.cI_dict, self.cV_dict = {}, {}
        self.es_centroids_dict, self.es_value_sum_dict, self.es_cluster_size_dict= {}, {}, {}
        self.execution_buffer_keys_dict, self.execution_buffer_values_dict, self.valid_lengths_dict = {}, {}, {}
        self.static_len_tensor_dict = {}
        if self.use_cuda_graph:
            self.query_buffer_dict = {}
            self.es_out_dict, self.es_lse_dict = {}, {}
            self.attn_out_dict = {}
        
        for device_idx in self.device_list:
            # for batch_gemm_softmax kernel
            self.gemm_o_dict[device_idx] = torch.zeros(
                (self.batch_size, self.kv_head, self.group_size, self.n_centroids), device=device_idx, dtype=self.dtype
            ).contiguous()
            self.softmax_o_dict[device_idx] = torch.zeros(
                (self.batch_size*self.kv_head, self.group_size, self.n_centroids), device=device_idx, dtype=self.dtype
            ).contiguous()
            self.norm_dict[device_idx] = torch.zeros(
                (self.batch_size*self.kv_head, self.group_size, (self.n_centroids+256-1)//256),
                device=device_idx, dtype=torch.float32
            ).contiguous()
            self.sum_dict[device_idx] = torch.zeros(
                (self.batch_size*self.kv_head, self.group_size, (self.n_centroids+256-1)//256),
                device=device_idx, dtype=torch.float32
            ).contiguous()
            self.dist_dict[device_idx] = torch.zeros(
                (self.batch_size*self.kv_head, self.n_centroids), device=device_idx, dtype=self.dtype
            ).contiguous()
            
            # for topk
            self.cI_dict[device_idx] = torch.zeros((self.batch_size*self.kv_head, self.max_compute_cluster_num),
                                                    device=device_idx, dtype=torch.int64).contiguous()
            self.cV_dict[device_idx] = torch.zeros((self.batch_size*self.kv_head, self.max_compute_cluster_num),
                                                    device=device_idx, dtype=self.dtype).contiguous()
            
            # estimation zone
            self.es_centroids_dict[device_idx] = torch.zeros(
                (self.batch_groups, self.es_cluster_num, 1, self.head_dim), dtype=self.dtype, device=device_idx
            ).contiguous()
            self.es_value_sum_dict[device_idx] = torch.zeros(
                (self.batch_groups, self.es_cluster_num, 1, self.head_dim), dtype=self.dtype, device=device_idx
            ).contiguous()
            self.es_cluster_size_dict[device_idx] = torch.zeros(
                (self.batch_groups, 1, 1, self.es_cluster_num), dtype=self.dtype, device=device_idx
            ).contiguous()
            
            # execution buffer
            self.execution_buffer_keys_dict[device_idx] = torch.zeros(
                (self.batch_groups, self.buffer_size*self.page_size+self.static_stride, 1, self.head_dim), 
                dtype=self.dtype, device=device_idx
            ).contiguous()
            self.execution_buffer_values_dict[device_idx] = torch.zeros(
                (self.batch_groups, self.buffer_size*self.page_size+self.static_stride, 1, self.head_dim), 
                dtype=self.dtype, device=device_idx
            ).contiguous()
            self.valid_lengths_dict[device_idx] = torch.zeros(
                (self.batch_groups), dtype=torch.int32, device=device_idx).contiguous()
            self.static_len_tensor_dict[device_idx] = torch.tensor(
                self.static_pattern_total, dtype=torch.int32, device=device_idx)
            
            # allocate buffers used when enable CUDA graphs
            if self.use_cuda_graph:
                self.query_buffer_dict[device_idx] = torch.zeros(
                    (self.batch_groups, 1, self.group_size, self.head_dim), dtype=self.dtype, device=device_idx
                ).contiguous()
                if self.es_cluster_num > 0:
                    self.es_out_dict[device_idx] = torch.zeros(
                        (self.batch_groups, 1, self.group_size, self.head_dim), dtype=self.dtype, device=device_idx
                    ).contiguous()
                    self.es_lse_dict[device_idx] = torch.zeros(
                        (self.batch_groups, self.group_size, 1), dtype=torch.float32, device=device_idx
                    ).contiguous()
                else:
                    self.es_out_dict[device_idx] = None
                    self.es_lse_dict[device_idx] = None
                self.attn_out_dict[device_idx] = torch.zeros(
                    (self.batch_size, 1, self.num_heads, self.head_dim), dtype=self.dtype, device=device_idx
                ).contiguous()
                
        self.execution_stride = self.buffer_size * self.page_size + self.static_stride

        # point to the buffer of current layer's device
        self.cI = self.cI_dict[self.layer_mapping[str(0)]]
        self.static_len_tensor = self.static_len_tensor_dict[self.layer_mapping[str(0)]]
        if self.use_cuda_graph:
            self.query_buffer = self.query_buffer_dict[self.layer_mapping[str(0)]]
            self.attn_out = self.attn_out_dict[self.layer_mapping[str(0)]]
        else:
            self.gemm_o = self.gemm_o_dict[self.layer_mapping[str(0)]]
            self.softmax_o = self.softmax_o_dict[self.layer_mapping[str(0)]]
            self.norm = self.norm_dict[self.layer_mapping[str(0)]]
            self.sum = self.sum_dict[self.layer_mapping[str(0)]]
            self.dist = self.dist_dict[self.layer_mapping[str(0)]]
            self.cV = self.cV_dict[self.layer_mapping[str(0)]]
            self.es_centroids = self.es_centroids_dict[self.layer_mapping[str(0)]]
            self.es_value_sum = self.es_value_sum_dict[self.layer_mapping[str(0)]]
            self.es_cluster_size = self.es_cluster_size_dict[self.layer_mapping[str(0)]]
            self.execution_buffer_keys = self.execution_buffer_keys_dict[self.layer_mapping[str(0)]]
            self.execution_buffer_values = self.execution_buffer_values_dict[self.layer_mapping[str(0)]]
            self.valid_lengths = self.valid_lengths_dict[self.layer_mapping[str(0)]]


    def prepare_cache(self):
        """Ensure GPU cache and buffers are allocated before decoding"""
        if self.build_index_when_prefilling:
            # sync the last batch of the last layer
            torch.cuda.synchronize()
            self._construction_sync(self.layer_num - 1)
            self._flush_disk_construction(self.layer_num - 1)
            # clear temp memory
            self.clusters_cpu, self.cluster_size_cpu = None, None
            self.temp_keys, self.temp_values = None, None
            torch.cuda.empty_cache()

        if not self.allocated:  # allocate GPU cache and buffers after prefilling
            alloc_start = self._sync_now()
            self.cache_keys, self.cache_values = [], []
            for ldx in range(self.layer_num):
                self.cache_keys.append(
                    torch.zeros((self.batch_size, self.kv_head, self.cache_size, self.page_size, self.head_dim),
                                dtype=self.dtype, device=self.layer_mapping[str(ldx)]).contiguous()
                )
                self.cache_values.append(
                    torch.zeros((self.batch_size, self.kv_head, self.cache_size, self.page_size, self.head_dim),
                                dtype=self.dtype, device=self.layer_mapping[str(ldx)]).contiguous()
                )
                # move meta index to GPU
                self.centroids[ldx] = self.centroids[ldx].to(self.layer_mapping[str(ldx)]).contiguous()
                self.value_sum[ldx] = self.value_sum[ldx].to(self.layer_mapping[str(ldx)]).contiguous()
                self.centroids_mask[ldx] = self.centroids_mask[ldx].to(self.layer_mapping[str(ldx)]).contiguous()
                self.cluster_size[ldx] = self.cluster_size[ldx].to(self.layer_mapping[str(ldx)]).contiguous()
            self.cache_stride = self.cache_size
            self.allocate_computation_buffer()
            self._prof_add("prefill_gpu_alloc", alloc_start)
    

    def _set_layer_pq_codes(self, layer, first_group, keys, fit):
        groups = keys.shape[0]
        last_group = first_group + groups
        if fit:
            with self.measure_wall("pq_train"):
                books = fit_key_pq(keys)
                if self._pq_books[layer] is None:
                    self._pq_books[layer] = torch.empty(
                        (self.batch_groups, *books.shape[1:]), dtype=torch.float32
                    )
                self._pq_books[layer][first_group:last_group].copy_(books.cpu())
        else:
            books = self._pq_books[layer][first_group:last_group].to(keys.device)
        with self.measure_wall("pq_encode"):
            codes = encode_keys(keys, books).cpu()
            self.wave_buffer[layer].set_pq_input(codes, self._pq_books[layer])

    def prefill_update_kv_cache(self, query_states, key_states, value_states, layer_idx, start_bdx): 
        """
        Update the key & value cache per layer during prefilling.
        Args:
            query_states: [bsz, seq_len, head_num, head_dim]
            key_states: [bsz, seq_len, group_num, head_dim]
            value_states: [bsz, seq_len, group_num, head_dim]
            layer_idx: layer index
            start_bdx: start batch index
        """    
        wall = self.measure_wall
        bsz, seq_len, group_num, head_dim = key_states.shape
        assert bsz <= self.prefill_bsz, f"Prefilling batch size ({bsz}) should <= {self.prefill_bsz}."
        assert seq_len <= self.input_length, f"seq_len({seq_len}) should <= input_length({self.input_length})"
        # assert group_num == self.kv_head, f"kv_head({self.kv_head}) should equal to group_num({group_num})"
        # assert head_dim == self.head_dim, f"head_dim({head_dim}) should equal to self.head_dim({self.head_dim})"

        valid_start = self.valid_start_list[start_bdx]
        
        if self.build_index_when_prefilling:
            # sync for the previous layer and batch finish their page organization
            if layer_idx > 0:
                self._construction_sync(layer_idx - 1)
                self._flush_disk_construction(layer_idx - 1)
            elif start_bdx > 0: # layer_idx == 0
                self._construction_sync(self.layer_num - 1)
                self._flush_disk_construction(self.layer_num - 1)
            
            with wall("kv_offload_schedule"):
                # store in `self` to avoid deleting when async offload to CPU, shape: (bsz*group_num, seq_len, dim)
                self.temp_keys = key_states[:, valid_start+self.static_pattern_start:seq_len-self.static_pattern_end, :, :].transpose(1, 2).reshape(bsz*self.kv_head, -1, self.head_dim).contiguous()
                self.temp_values = value_states[:, valid_start+self.static_pattern_start:seq_len-self.static_pattern_end, :, :].transpose(1, 2).reshape(bsz*self.kv_head, -1, self.head_dim).contiguous()
                self.mainevents[self.layer_mapping[str(layer_idx)]].record()

                # async offload keys & values to CPU
                valid_length = seq_len - self.static_pattern_total - valid_start
                with torch.cuda.stream(self.copystream):
                    self.mainevents[self.layer_mapping[str(layer_idx)]].wait()
                    if valid_length == self.offload_keys.shape[1]:
                        self.offload_keys[:bsz*self.kv_head, :, :].copy_(self.temp_keys, non_blocking=True)
                        self.offload_values[:bsz*self.kv_head, :, :].copy_(self.temp_values, non_blocking=True)
                    else:   # loop to preserve pinned for fast copy
                        for i in range(bsz*self.kv_head):
                            self.offload_keys[i, :valid_length, :].copy_(self.temp_keys[i], non_blocking=True)
                            self.offload_values[i, :valid_length, :].copy_(self.temp_values[i], non_blocking=True)
                    self.copyevents[self.layer_mapping[str(layer_idx)]].record()
            
                # copy steady zone KV
                end_bdx = start_bdx + bsz
                self.steady_zone_keys[layer_idx][start_bdx:end_bdx, :, :self.static_pattern_start, :] = \
                    key_states[:, valid_start:valid_start+self.static_pattern_start, :, :].transpose(1, 2)
                self.steady_zone_keys[layer_idx][start_bdx:end_bdx, :, self.static_pattern_start:self.static_pattern_total, :] = \
                    key_states[:, seq_len-self.static_pattern_end:seq_len, :, :].transpose(1, 2)
                self.steady_zone_values[layer_idx][start_bdx:end_bdx, :, :self.static_pattern_start, :] = \
                    value_states[:, valid_start:valid_start+self.static_pattern_start, :, :].transpose(1, 2)
                self.steady_zone_values[layer_idx][start_bdx:end_bdx, :, self.static_pattern_start:self.static_pattern_total, :] = \
                    value_states[:, seq_len-self.static_pattern_end:seq_len, :, :].transpose(1, 2)

            with wall("clustering"):
                # compute key mean, shape (bsz*group_num, 1, head_dim)
                mean_key = torch.mean(self.temp_keys, dim=1, keepdim=True)

                # segmented clustering
                kmeans_start = self._sync_now()
                _centroids, _value_sum, _clusters, _cluster_size = segment_k_means(
                    key=self.temp_keys-mean_key,    # centering to 0
                    value=self.temp_values,
                    num_centroids=self.n_centroids,
                    num_segments=self.n_segment,
                )
                self._prof_add("prefill_kmeans", kmeans_start)
                # assert _centroids.shape[-2] == _value_sum.shape[-2] == _cluster_size.shape[-1] == _clusters.shape[-2] == self.n_centroids

            with wall("index_materialization"):
                # copy meta index
                self.centroids[layer_idx][start_bdx*self.kv_head:end_bdx*self.kv_head, :, :].copy_(_centroids + mean_key)         # (bsz*group_num, n_centroids, dim)
                self.value_sum[layer_idx][start_bdx*self.kv_head:end_bdx*self.kv_head, :, :].copy_(_value_sum)                    # (bsz*group_num, n_centroids, dim)
                self.centroids_mask[layer_idx][start_bdx*self.kv_head:end_bdx*self.kv_head, :].copy_(_cluster_size == 0)          # (bsz*group_num, n_centroids)
                self.cluster_size[layer_idx][start_bdx*self.kv_head:end_bdx*self.kv_head, :].copy_(_cluster_size.to(self.dtype))  # (bsz*group_num, n_centroids)

                # cluster results will be used to organize the offload KV cache
                self.cluster_size_cpu = _cluster_size.cpu().contiguous()    # (bsz*group_num, n_centroids)
                self.clusters_cpu = _clusters.cpu().contiguous()            # (bsz*group_num, n_centroids, max_cluster_size)
            if self._pq_books is not None:
                self._set_layer_pq_codes(layer_idx, start_bdx * self.kv_head, self.temp_keys, fit=True)
        else:   # do not build index during prefilling
            assert valid_start == 0, f"Requests in the same batch should have the same length."
            end_bdx = start_bdx + bsz
            # copy input KV to steady zone
            self.steady_zone_keys[layer_idx][start_bdx:end_bdx, :, :seq_len, :].copy_(key_states.transpose(1, 2))
            self.steady_zone_values[layer_idx][start_bdx:end_bdx, :, :seq_len, :].copy_(value_states.transpose(1, 2))
            
        if (layer_idx == self.layer_num - 1) and (start_bdx + bsz == self.batch_size):
            self.context += seq_len

            if self.build_index_when_prefilling:
                if self.use_cuda_graph:
                    self.attn_func = self.sparse_attention_with_cudagraph
                else:
                    self.attn_func = self.sparse_attention
            else:
                self.static_pattern_total = seq_len

        return key_states[:, valid_start:, :, :], value_states[:, valid_start:, :, :]   # ignore mask tokens, shape: (bsz, seq_len, kv_head, dim)

    def sync(self, layer_idx, start_bdx):  
        """Wait async offloading on copystream -> organize KV on wave buffer"""
        wall = self.measure_wall
        if self.build_index_when_prefilling:
            with wall("offload_wait"):
                # wait for offload finish
                start = time.perf_counter()
                self.copyevents[self.layer_mapping[str(layer_idx)]].synchronize()
                self._prof["prefill_offload_wait"] = (
                    self._prof.get("prefill_offload_wait", 0.0) + time.perf_counter() - start
                )
            fused_disk = self._native_disk is not None and self._disk_layout != "split"
            if fused_disk:
                self._prepare_fused_disk(layer_idx, start_bdx * self.kv_head, self.cluster_size_cpu, initial=True)
            with wall("organize_submit"):
                # async organize kv
                self.wave_buffer[layer_idx].async_construction(
                    self.clusters_cpu,      # (bsz*group_num, n_centroids, max_cluster_size)
                    self.cluster_size_cpu,  # (bsz*group_num, n_centroids)
                    start_bdx
                )
                if self.disk_kv:
                    groups = int(self.clusters_cpu.shape[0])
                    sizes = None if fused_disk else self.cluster_size_cpu.numpy()
                    self._disk_pending = (layer_idx, start_bdx, groups // self.kv_head, sizes)


    def _update_kv_cache(self):
        """Update KV cache when generate tokens exceed UPDATE_SEGMENT"""
        self.nprobe += self.UPDATE_NPROBE
        self.cluster_ids = torch.empty((self.batch_groups, self.nprobe), dtype=torch.int64, pin_memory=True).contiguous()

        for ldx in range(self.layer_num):
            torch.cuda.set_device(self.layer_mapping[str(ldx)])
            # extract update segment, shape: (batch_size*kv_head, UPDATE_SEGMENT, head_dim)
            update_keys = self.steady_zone_keys[ldx][:, :, self.static_pattern_start:self.static_pattern_total-self.static_pattern_end, :].clone().reshape(self.batch_groups, self.UPDATE_SEGMENT, self.head_dim).contiguous()
            update_values = self.steady_zone_values[ldx][:, :, self.static_pattern_start:self.static_pattern_total-self.static_pattern_end, :].clone().reshape(self.batch_groups, self.UPDATE_SEGMENT, self.head_dim).contiguous()
            self.mainevents[self.layer_mapping[str(ldx)]].record()

            # move local window
            self.steady_zone_keys[ldx][:, :, self.static_pattern_start:self.static_pattern_start+self.static_pattern_end, :] = \
                self.steady_zone_keys[ldx][:, :, self.static_pattern_total-self.static_pattern_end:self.static_pattern_total, :]
            self.steady_zone_values[ldx][:, :, self.static_pattern_start:self.static_pattern_start+self.static_pattern_end, :] = \
                self.steady_zone_values[ldx][:, :, self.static_pattern_total-self.static_pattern_end:self.static_pattern_total, :]

            # async offload
            with torch.cuda.stream(self.copystream):
                self.mainevents[self.layer_mapping[str(ldx)]].wait()
                self.offload_update_keys.copy_(update_keys, non_blocking=True)
                self.offload_update_values.copy_(update_values, non_blocking=True)
                self.copyevents[self.layer_mapping[str(ldx)]].record()
            
            # compute key mean, shape (batch_size*kv_head, 1, head_dim)
            mean_key = torch.mean(update_keys, dim=1, keepdim=True)
            
            # segmented k-means
            _centroids, _value_sum, _clusters, _cluster_size = segment_k_means(
                key=update_keys-mean_key,   # centering to 0, (batch_size*kv_head, UPDATE_SEGMENT, dim)
                value=update_values,        # (batch_size*kv_head, UPDATE_SEGMENT, dim)
                num_centroids=self.UPDATE_CENTROIDS,
                num_segments=1,
            )
            _centroids += mean_key
            # assert _centroids.shape[-2] == _value_sum.shape[-2] == _cluster_size.shape[-1] == _clusters.shape[-2] == self.UPDATE_CENTROIDS

            # append to meta index
            self.centroids[ldx] = torch.cat((self.centroids[ldx], _centroids), dim=1)  # (batch_size*kv_head, new_n_centroids, dim)
            self.value_sum[ldx] = torch.cat((self.value_sum[ldx], _value_sum), dim=1)  # (batch_size*kv_head, new_n_centroids, dim)
            self.centroids_mask[ldx] = torch.cat((self.centroids_mask[ldx], _cluster_size == 0), dim=1) # (batch_size*kv_head, new_n_centroids)
            self.cluster_size[ldx] = torch.cat((self.cluster_size[ldx], _cluster_size.to(self.dtype)), dim=1) # (batch_size*kv_head, new_n_centroids)
            # assert self.centroids[ldx].shape[-2] == self.value_sum[ldx].shape[-2] == self.centroids_mask[ldx].shape[-1] == self.cluster_size[ldx].shape[-1] == self.n_centroids + self.UPDATE_CENTROIDS

            # update wave buffer
            cluster_size_cpu = _cluster_size.cpu().contiguous()
            self.copyevents[self.layer_mapping[str(ldx)]].synchronize()
            if self._native_disk is not None and self._disk_layout != "split":
                self._prepare_fused_disk(ldx, 0, cluster_size_cpu, initial=False)
            if self._pq_books is not None:
                self._set_layer_pq_codes(ldx, 0, update_keys, fit=self._pq_books[ldx] is None)
            self.wave_buffer[ldx].update_kv(
                self.offload_update_keys,           # (batch_size*kv_head, UPDATE_SEGMENT, dim)
                self.offload_update_values,         # (batch_size*kv_head, UPDATE_SEGMENT, dim)
                _clusters.cpu().contiguous(),       # (batch_size*kv_head, UPDATE_CENTROIDS, max_cluster_size)
                cluster_size_cpu,   # (batch_size*kv_head, UPDATE_CENTROIDS)
                self.cluster_ids                    # (batch_size*kv_head, new_nprobe)
            )
            if self._pq_books is not None:
                self.wave_buffer[ldx].clear_pq_input()
            self._flush_disk_update(ldx, cluster_size_cpu)
        
        # reset current device (layer 0)
        torch.cuda.set_device(self.layer_mapping[str(0)])
        # switch to sparse attention, and update index will disable cudagraph
        assert not self.use_cuda_graph, "CUDA Graph does not support index updating."
        self.attn_func = self.sparse_attention
        
        # update n_centroids, es_cluster_num
        self.n_centroids += self.UPDATE_CENTROIDS
        self.es_cluster_num += self.UPDATE_ES
        self.max_compute_cluster_num += (self.UPDATE_NPROBE + self.UPDATE_ES)
        
        # re-allocate layer-share buffers
        for device_idx in self.device_list:
            self.gemm_o_dict[device_idx] = torch.zeros(
                (self.batch_size, self.kv_head, self.group_size, self.n_centroids), device=device_idx, dtype=self.dtype
            ).contiguous()
            self.softmax_o_dict[device_idx] = torch.zeros(
                (self.batch_groups, self.group_size, self.n_centroids), device=device_idx, dtype=self.dtype
            ).contiguous()
            self.norm_dict[device_idx] = torch.zeros(
                (self.batch_groups, self.group_size, (self.n_centroids+256-1)//256), 
                device=device_idx, dtype=torch.float32
            ).contiguous()
            self.sum_dict[device_idx] = torch.zeros(
                (self.batch_groups, self.group_size, (self.n_centroids+256-1)//256),
                device=device_idx, dtype=torch.float32
            ).contiguous()
            self.dist_dict[device_idx] = torch.zeros(
                (self.batch_groups, self.n_centroids), device=device_idx, dtype=self.dtype
            ).contiguous()
            self.cI_dict[device_idx] = torch.zeros(
                (self.batch_groups, self.max_compute_cluster_num), device=device_idx, dtype=torch.int64
            ).contiguous()
            self.cV_dict[device_idx] = torch.zeros(
                (self.batch_groups, self.max_compute_cluster_num), device=device_idx, dtype=self.dtype
            ).contiguous()
            self.es_centroids_dict[device_idx] = torch.zeros(
                (self.batch_groups, self.es_cluster_num, 1, self.head_dim), dtype=self.dtype, device=device_idx
            ).contiguous()
            self.es_value_sum_dict[device_idx] = torch.zeros(
                (self.batch_groups, self.es_cluster_num, 1, self.head_dim), dtype=self.dtype, device=device_idx
            ).contiguous()
            self.es_cluster_size_dict[device_idx] = torch.zeros(
                (self.batch_groups, 1, 1, self.es_cluster_num), dtype=self.dtype, device=device_idx
            ).contiguous()
        
        # set pointers to current device (layer 0)
        self.gemm_o = self.gemm_o_dict[self.layer_mapping[str(0)]]
        self.softmax_o = self.softmax_o_dict[self.layer_mapping[str(0)]]
        self.norm = self.norm_dict[self.layer_mapping[str(0)]]
        self.sum = self.sum_dict[self.layer_mapping[str(0)]]
        self.dist = self.dist_dict[self.layer_mapping[str(0)]]
        self.cI = self.cI_dict[self.layer_mapping[str(0)]]
        self.cV = self.cV_dict[self.layer_mapping[str(0)]]
        self.es_centroids = self.es_centroids_dict[self.layer_mapping[str(0)]]
        self.es_value_sum = self.es_value_sum_dict[self.layer_mapping[str(0)]]
        self.es_cluster_size = self.es_cluster_size_dict[self.layer_mapping[str(0)]]
        
        # reset static pattern length
        self.static_pattern_total = self.static_pattern_start + self.static_pattern_end

        print(f"nprobe: {self.nprobe}, es_cluster_num: {self.es_cluster_num}, max_compute_cluster_num: {self.max_compute_cluster_num}, n_centroids: {self.n_centroids}")


    def decode_update_kv_cache(
        self,
        key_states,         # (bsz, seq_len(=1), group_num, dim)
        value_states,       # (bsz, seq_len(=1), group_num, dim)
        layer_idx
    ):
        # index update when generate tokens exceed UPDATE_SEGMENT
        if self.static_pattern_total == self.static_pattern_start + self.static_pattern_end + self.UPDATE_SEGMENT:
            self._update_kv_cache()

        # append newly generated token to the steady zone
        self.steady_zone_keys[layer_idx][:, :, self.static_pattern_total, :] = key_states[:, 0, :, :]
        self.steady_zone_values[layer_idx][:, :, self.static_pattern_total, :] = value_states[:, 0, :, :]

        if layer_idx == self.layer_num - 1:
            self.context += 1
            self.static_pattern_total += 1

        return None, None   # not use the return value


    def dense_attention(self, queries, layer_idx, static_len):
        """
        Full Attention
        Args:
            queries: query vector, shape: (batch_size, 1, head_num, dim), gpu torch tensor
            layer_idx: layer index
            static_len: valid length of steady zone
        """
        attn_out = weighted_flash_decoding(
                queries.view(self.batch_groups, 1, self.group_size, self.head_dim), 
                self.steady_zone_keys[layer_idx].view(self.batch_groups, -1, 1, self.head_dim),
                self.steady_zone_values[layer_idx].view(self.batch_groups, -1, 1, self.head_dim),
                previous_out=None, previous_lse=None,
                cache_seqlens=static_len,
                return_softmax_lse=False
            )
        return attn_out.view(self.batch_size, 1, self.num_heads, self.head_dim)

    
    def sparse_attention(self, queries, layer_idx, static_len):
        """
        Sparse Attention
        Args:
            queries: query vector, shape: (batch_size, 1, head_num, dim), gpu torch tensor
            layer_idx: layer index
            static_len: valid length of steady zone
        """
        wall = self.measure_wall
        self.static_len_tensor.fill_(static_len)

        # Softmax(QC^T) -> [batch_size*group_num, group_size, n_centroids]
        part = self._sync_now()
        with wall("centroid"):
            batch_gemm_softmax(queries, self.centroids[layer_idx], self.gemm_o, self.norm, self.sum, self.softmax_o,
                               self.batch_groups, self.group_size, self.n_centroids, self.head_dim, self.RSQRT_DIM, 0)
            torch.sum(self.softmax_o, dim=1, out=self.dist)  # Merge groups -> [batch_size*group_num, n_centroids]
            self.dist.masked_fill_(self.centroids_mask[layer_idx], self.DTYPE_MIN)  # mask empty clusters
            torch.topk(self.dist, self.max_compute_cluster_num, dim=-1, largest=True, sorted=True, out=(self.cV, self.cI))
            self.cluster_ids.copy_(self.cI[..., :self.nprobe])  # copy the topk cluster ids to the CPU pin memory
        self._prof_add("decode_centroid", part)

        # estimation zone attention computation
        part = self._sync_now()
        with wall("estimate"):
            if self.es_cluster_num > 0:
                gather_copy_vectors(
                    self.centroids[layer_idx], self.es_centroids,
                    self.value_sum[layer_idx], self.es_value_sum,
                    self.cluster_size[layer_idx], self.es_cluster_size,
                    self.cI, self.batch_groups, self.n_centroids, self.es_cluster_num,
                    self.max_compute_cluster_num, self.nprobe, self.es_cluster_num
                )
            
                es_out, es_lse = weighted_flash_decoding(
                                    queries.view(self.batch_groups, 1, self.group_size, self.head_dim),
                                    self.es_centroids,       # [batch_size*group_num, es_cluster_num, 1, dim]
                                    self.es_value_sum,       # [batch_size*group_num, es_cluster_num, 1, dim]
                                    self.es_cluster_size,    # [batch_size*group_num, 1, 1, es_cluster_num]
                                    previous_out=None, previous_lse=None,
                                    return_softmax_lse=True
                                )
            else:
                es_out, es_lse = None, None
        self._prof_add("decode_estimate", part)
        
        if self._pq_books is not None:
            with wall("pq_query"):
                host_query = queries.reshape(self.batch_groups, self.group_size, self.head_dim).cpu().float()
                self.wave_buffer[layer_idx].set_pq_query(host_query)

        # access cache and submit cache update jobs to thread pool
        part = self._sync_now()
        with wall("page_table"):
            self.wave_buffer[layer_idx].batch_access()
        self._prof_add("decode_pagetable", part)
        # disk -> pinned staging, then the gather below copies staging -> GPU
        self._stage_misses(layer_idx)

        # assemble the execution buffer
        part = self._sync_now()
        with wall("gather_attention"):
            gather_copy_and_concat(
                self.steady_zone_keys[layer_idx], self.list_keys[layer_idx], self.cache_keys[layer_idx], self.execution_buffer_keys,
                self.steady_zone_values[layer_idx], self.list_values[layer_idx], self.cache_values[layer_idx], self.execution_buffer_values,
                self.miss_unit_idices[layer_idx], self.miss_unit_sizes[layer_idx], self.miss_unit_sizes_cumsum[layer_idx], self.miss_num_units[layer_idx],
                self.hit_unit_idices[layer_idx], self.hit_unit_sizes[layer_idx], self.hit_unit_sizes_cumsum[layer_idx], self.hit_num_units[layer_idx],
                self.valid_lengths, self.batch_groups, self.static_stride, self.list_stride, self.cache_stride, self.execution_stride,
                self.buffer_size, self.static_len_tensor
            )

            # attention for retrieve zone and steady zone, merge the estimation zone results at the same time
            attn_out = weighted_flash_decoding(
                queries.view(self.batch_groups, 1, self.group_size, self.head_dim),
                self.execution_buffer_keys,    # (batch_size*group_num, execution_stride, 1, dim)
                self.execution_buffer_values,  # (batch_size*group_num, execution_stride, 1, dim)
                previous_out=es_out,
                previous_lse=es_lse,
                cache_seqlens=self.valid_lengths,  # valid lengths of retrieve zone + steady zone for each group
                return_softmax_lse=False
            )
        self._prof_add("decode_attn", part)

        # admit pages from execution buffer to GPU block cache
        part = self._sync_now()
        with wall("cache_admission"):
            self.wave_buffer[layer_idx].sync()  # wait for update LRU finish
            gather_copy_and_scatter(
                self.execution_buffer_keys, self.cache_keys[layer_idx],
                self.execution_buffer_values, self.cache_values[layer_idx],
                self.update_buffer_indices[layer_idx], self.update_unit_sizes[layer_idx],
                self.update_cache_indices[layer_idx], self.update_num_units[layer_idx],
                self.batch_groups, self.execution_stride, self.cache_stride,
                self.buffer_size, self.static_len_tensor
            )
        self._prof_add("decode_admit", part)
        
        return attn_out.view(self.batch_size, 1, self.num_heads, self.head_dim)


    def sparse_attention_with_cudagraph(self, queries, layer_idx, static_len):
        """
        Sparse Attention with CUDA graph
        Args:
            queries: query vector, shape: (batch_size, 1, head_num, dim), gpu torch tensor
            layer_idx: layer index
            static_len: valid length of steady zone
        """
        self.static_len_tensor.fill_(static_len)
        self.query_buffer.copy_(queries.view(self.batch_groups, 1, self.group_size, self.head_dim), non_blocking=True)
        
        # get topk clusters
        self.topk_cudagraphs[layer_idx].replay()
        self.cluster_ids.copy_(self.cI[..., :self.nprobe])  # GPU -> CPU pin memory

        # estimation zone attention computation
        if self.es_cluster_num > 0:
            self.es_cudagraphs[layer_idx].replay()
        
        # access cache and submit cache update jobs to thread pool
        self.wave_buffer[layer_idx].batch_access()
        self._stage_misses(layer_idx)

        # compute attention for retrieve zone and steady zone, merge estimation zone results
        self.attn_cudagraphs[layer_idx].replay()

        self.wave_buffer[layer_idx].sync()  # wait for update LRU finish
        # admit pages from execution buffer to GPU cache
        self.update_cudagraphs[layer_idx].replay()

        return self.attn_out
    

    def capture_cuda_graph(self):
        """Capture CUDA Graph"""
        if not self.use_cuda_graph:
            return
        
        print("Capture CUDA graph ...")
        for layer_idx in range(self.layer_num):
            with torch.cuda.device(self.layer_mapping[str(layer_idx)]):
                capture_stream = torch.cuda.Stream(device=self.layer_mapping[str(layer_idx)])

                # TopK search CUDA graph
                torch.cuda.synchronize()
                with torch.cuda.graph(self.topk_cudagraphs[layer_idx], stream=capture_stream):
                    batch_gemm_softmax(
                        self.query_buffer_dict[self.layer_mapping[str(layer_idx)]], 
                        self.centroids[layer_idx], 
                        self.gemm_o_dict[self.layer_mapping[str(layer_idx)]], 
                        self.norm_dict[self.layer_mapping[str(layer_idx)]], 
                        self.sum_dict[self.layer_mapping[str(layer_idx)]], 
                        self.softmax_o_dict[self.layer_mapping[str(layer_idx)]],
                        self.batch_groups, self.group_size, self.n_centroids, self.head_dim, 
                        self.RSQRT_DIM, 0
                    )
                    torch.sum(self.softmax_o_dict[self.layer_mapping[str(layer_idx)]], dim=1, 
                              out=self.dist_dict[self.layer_mapping[str(layer_idx)]])
                    self.dist_dict[self.layer_mapping[str(layer_idx)]].masked_fill_(self.centroids_mask[layer_idx], self.DTYPE_MIN)
                    torch.topk(self.dist_dict[self.layer_mapping[str(layer_idx)]], self.max_compute_cluster_num, 
                               dim=-1, largest=True, sorted=True, 
                               out=(self.cV_dict[self.layer_mapping[str(layer_idx)]], self.cI_dict[self.layer_mapping[str(layer_idx)]]))

                # Estimation zone CUDA graph
                if self.es_cluster_num > 0:
                    torch.cuda.synchronize()
                    with torch.cuda.graph(self.es_cudagraphs[layer_idx], stream=capture_stream):
                        gather_copy_vectors(
                            self.centroids[layer_idx], self.es_centroids_dict[self.layer_mapping[str(layer_idx)]], 
                            self.value_sum[layer_idx], self.es_value_sum_dict[self.layer_mapping[str(layer_idx)]], 
                            self.cluster_size[layer_idx], self.es_cluster_size_dict[self.layer_mapping[str(layer_idx)]],
                            self.cI_dict[self.layer_mapping[str(layer_idx)]], 
                            self.batch_groups, self.n_centroids, self.es_cluster_num, 
                            self.max_compute_cluster_num, self.nprobe, self.es_cluster_num
                        )
                        # TODO: add output API in this kernel
                        es_out, es_lse = weighted_flash_decoding(
                                            self.query_buffer_dict[self.layer_mapping[str(layer_idx)]], 
                                            self.es_centroids_dict[self.layer_mapping[str(layer_idx)]],
                                            self.es_value_sum_dict[self.layer_mapping[str(layer_idx)]],
                                            self.es_cluster_size_dict[self.layer_mapping[str(layer_idx)]],
                                            previous_out=None, previous_lse=None,
                                            return_softmax_lse=True
                                        )
                        self.es_out_dict[self.layer_mapping[str(layer_idx)]].copy_(es_out, non_blocking=True)
                        self.es_lse_dict[self.layer_mapping[str(layer_idx)]].copy_(es_lse, non_blocking=True)

                # Retrieval and Steady zone CUDA graph
                torch.cuda.synchronize()
                with torch.cuda.graph(self.attn_cudagraphs[layer_idx], stream=capture_stream):
                    gather_copy_and_concat(
                        self.steady_zone_keys[layer_idx], self.list_keys[layer_idx], self.cache_keys[layer_idx], 
                        self.execution_buffer_keys_dict[self.layer_mapping[str(layer_idx)]], 
                        self.steady_zone_values[layer_idx], self.list_values[layer_idx], self.cache_values[layer_idx], 
                        self.execution_buffer_values_dict[self.layer_mapping[str(layer_idx)]],
                        self.miss_unit_idices[layer_idx], self.miss_unit_sizes[layer_idx], self.miss_unit_sizes_cumsum[layer_idx], self.miss_num_units[layer_idx],
                        self.hit_unit_idices[layer_idx], self.hit_unit_sizes[layer_idx], self.hit_unit_sizes_cumsum[layer_idx], self.hit_num_units[layer_idx],
                        self.valid_lengths_dict[self.layer_mapping[str(layer_idx)]], self.batch_groups, self.static_stride, self.list_stride, self.cache_stride,
                        self.execution_stride, self.buffer_size, self.static_len_tensor_dict[self.layer_mapping[str(layer_idx)]]
                    )
                    # TODO: add output API in this kernel
                    attn_out = weighted_flash_decoding(
                                    self.query_buffer_dict[self.layer_mapping[str(layer_idx)]], 
                                    self.execution_buffer_keys_dict[self.layer_mapping[str(layer_idx)]],
                                    self.execution_buffer_values_dict[self.layer_mapping[str(layer_idx)]],
                                    previous_out=self.es_out_dict[self.layer_mapping[str(layer_idx)]],
                                    previous_lse=self.es_lse_dict[self.layer_mapping[str(layer_idx)]],
                                    cache_seqlens=self.valid_lengths_dict[self.layer_mapping[str(layer_idx)]],
                                    return_softmax_lse=False
                                )
                    self.attn_out_dict[self.layer_mapping[str(layer_idx)]].copy_(attn_out.view(self.batch_size, 1, self.num_heads, self.head_dim), non_blocking=True)
                        
                # Cache update CUDA graph
                torch.cuda.synchronize()
                with torch.cuda.graph(self.update_cudagraphs[layer_idx], stream=capture_stream):
                    gather_copy_and_scatter(
                        self.execution_buffer_keys_dict[self.layer_mapping[str(layer_idx)]], self.cache_keys[layer_idx], 
                        self.execution_buffer_values_dict[self.layer_mapping[str(layer_idx)]], self.cache_values[layer_idx],
                        self.update_buffer_indices[layer_idx], self.update_unit_sizes[layer_idx], 
                        self.update_cache_indices[layer_idx], self.update_num_units[layer_idx], 
                        self.batch_groups, self.execution_stride, self.cache_stride, self.buffer_size, 
                        self.static_len_tensor_dict[self.layer_mapping[str(layer_idx)]]
                    )
                
                torch.cuda.synchronize()
