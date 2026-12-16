# RetroInfer KV checkpoint and fresh-process decode

The restart benchmark supports split KV, paired compact KV, learned HyperPage,
and HyperPage with the existing page-level GPU cache and PQ50. It runs native
buffered Linux AIO and records actual backing reads with /proc/self/io.

The producer performs Prefill, writes the full KV files, and persists the
attention state as per-layer tensor shards. The state includes the steady
zone, cluster sizes and representatives, HyperPage maps where needed, the
logical PQ codes and codebooks for PQ50, the context position, and the first
sampled token. The producer flushes the files and writes a completeness
manifest. The driver waits for the producer process to exit.

Each fresh decoder loads the model and checkpoint metadata, opens the KV
files read-only, and runs decode without prefill. No full KV tensor is loaded
into RAM. mincore checks initial OS page-cache residency. The benchmark retries
eviction and rejects a cold start with more than 1 MiB of residual KV pages. Each trial also requires
observable backing reads during the timed decode. Model load, cache structures
initialization, metadata restore, and initial per-file eviction are separately
timed. The benchmark requires that decode not append to the persisted index.

The cold-start policy evicts the benchmark KV files only at startup. The
step-evict policy also evicts those files between decode steps, while keeping
the original GPU cache behavior. This models loss of KV file page-cache reuse
across tokens. It is not a cgroup memory limit. The policy time includes
between-step eviction and reports that overhead separately. Sampled resident
file bytes within a step are measured separately. No global drop_caches call
is used.

Build the modified WaveBuffer extension with the repository dependencies.
From the repository root run:

    export PYTHONPATH="$PWD:$PYTHONPATH"
    export RI_MODEL=/path/to/Llama-3-8B-Instruct-Gradient-1048k
    python experiments/buffered_ssd/run_kv_restart_matrix.py \
        --repo "$PWD" --output /path/on/ssd/restart-results \
        --contexts 30000,60000 --cold-repeats 2 \
        --pressure-context 60000 --pressure-repeats 1

The output directory must be new. The driver writes producer and decoder logs,
the checkpoint manifest, and restart_results.jsonl. One checkpoint per case
is reused across repetitions. The driver reclaims its temporary checkpoint
payload after successful trials unless --keep-checkpoints is supplied.
