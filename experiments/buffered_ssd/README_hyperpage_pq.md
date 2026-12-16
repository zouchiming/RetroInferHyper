# HyperPage with RAM-resident PQ codes

The existing whole-cluster retrieval shortlist and estimation-zone attention
remain in place. Prefill trains 16 per-head subquantizers on a sample of the
layer's keys, with 16 centroids each. Codes store two assignments per byte,
so each 128-dimensional key uses 8 bytes of RAM code data. WaveBuffer writes
the codes in its logical cluster order while writing original K/V to HyperPage.
Appended keys reuse the layer's codebooks. Protected top-ranked clusters keep
all their pages. Other clusters keep the highest-scoring logical pages, using
the maximum approximate inner product over the keys on a page and the query
heads associated with that KV head. A shared physical page is still deduplicated
by the HyperPage reader. Final attention uses the original stored K/V of the
selected pages, together with the unchanged estimation and steady zones.

The normal PQ configuration uses a per-logical-page GPU LRU. It can reuse
selected pages from partially fetched clusters. Cached pages in the shortlist
may be kept in addition to the selected pages. Keep percentages apply to
eligible clusters and round up. They are not global read quotas. The optional
cluster-cache variant never admits a partially fetched cluster as complete.
The page-cache-only control retains all shortlisted pages without building
PQ codes. With PQ disabled and no control flag the original HyperPage cache
path is used.

Build WaveBuffer and set RETROINFER_DISK_DIR to a writable SSD directory.
RI_MODEL may point to a local model. The following commands run from the
repository root with the RetroInfer dependencies installed.

    export PYTHONPATH="$PWD"
    export RETROINFER_DISK_DIR=/mnt/ssd/retroinfer-kv
    TMPDIR="$RETROINFER_DISK_DIR" python experiments/buffered_ssd/test_hyperpage_pq_native.py

    python experiments/buffered_ssd/benchmark_hyperpage_pq.py \
        --repo "$PWD" --plans "$PWD/experiments/plans" --out /tmp/hyperpage-pq-warm \
        --contexts 30000,60000 --keep 100,75,50 --page-cache-control --repeats 3

    python experiments/buffered_ssd/benchmark_hyperpage_pq.py \
        --repo "$PWD" --plans "$PWD/experiments/plans" --out /tmp/hyperpage-pq-cold \
        --contexts 60000 --keep 100,75,50 --page-cache-control --cold-start --repeats 2

The normal run checks that all KV descriptors are buffered and records both
AIO request bytes and /proc/self/io read bytes. Cold-start setup applies
fdatasync and POSIX_FADV_DONTNEED only to this test's KV files, before decode.
It records the setup time separately, subtracts it from reported decode time
and requires observable backing reads. Decode itself can warm the page cache.
The benchmark checks the NIAH needle answer and records the generated token
hash. Two additional positions can be exercised with --layout sequential
--needles 4831965,6159043 --depths 20,80 --contexts 30000 --repeats 1.
