"""Log-driven packing of RetroInfer's cold, paired K/V records into 4 KiB pages.

RetroInfer supplies a logical offset for each cluster chunk. Only the final,
partial chunk may share a physical page. Slot addressing is transparent to the
wave buffer and does not change cluster membership or the attention input.
"""

from collections import Counter, defaultdict
import hashlib
import json
import mmap
from pathlib import Path
import time

import numpy as np

from .kv_iouring import IOCB_CMD_PREAD, IOCB_CMD_PWRITE


PAGE_BYTES = 4096
CAPACITY = 8
HEAD_DIM = 128
LANES = np.arange(CAPACITY)


def fingerprint(sizes):
    return hashlib.sha256(np.asarray(sizes, dtype='<i8').tobytes()).hexdigest()


def chunk_positions(sizes, filled=0):
    """Return logical offsets of whole chunks and (offset, size) of tails."""
    sizes = np.asarray(sizes, dtype=np.int64)
    starts = filled + np.cumsum(sizes) - sizes
    whole_counts, tails = np.divmod(sizes, CAPACITY)
    whole = [int(start + delta * CAPACITY) for start, count in zip(starts, whole_counts)
             for delta in range(count)]
    tail = {int(start + count * CAPACITY): int(size)
            for start, count, size in zip(starts, whole_counts, tails) if size}
    return np.asarray(whole, dtype=np.int64), tail


def sequential_bins(tails):
    """Pack tails in logical order, choosing the smallest free space that fits."""
    bins = []
    free = [[] for _ in range(CAPACITY + 1)]
    for offset, size in tails.items():
        room = next((n for n in range(size, CAPACITY) if free[n]), CAPACITY)
        if room == CAPACITY:
            index = len(bins)
            bins.append([])
        else:
            index = free[room].pop()
        bins[index].append(offset)
        if room > size:
            free[room - size].append(index)
    return bins


def improve_bins(tails, bins, scopes, passes=4, candidate_limit=16):
    """Accept only equal-size inter-page swaps that reduce training page reads."""
    bins = [page.copy() for page in bins]
    membership = {item: (page, slot) for page, items in enumerate(bins) for slot, item in enumerate(items)}
    masks = defaultdict(int)
    incident = defaultdict(list)
    for scope, members in enumerate(scopes):
        for item in members:
            masks[item] |= 1 << scope
            incident[item].append(members)

    def mask(items, exclude=None):
        result = 0
        for item in items:
            if item != exclude:
                result |= masks.get(item, 0)
        return result

    page_masks = [mask(items) for items in bins]
    initial = sum(bits.bit_count() for bits in page_masks)
    swaps = 0
    for _ in range(passes):
        changed = False
        for item in sorted(incident, key=lambda offset: (-masks[offset].bit_count(), offset)):
            src, a = membership[item]
            candidate_pages = Counter(membership[peer][0] for scope in incident[item] for peer in sorted(scope)
                                      if membership[peer][0] != src)
            own = mask(bins[src], exclude=item)
            best = None
            best_gain = 0
            for dst, _ in candidate_pages.most_common(candidate_limit):
                for b, partner in enumerate(bins[dst]):
                    if tails[partner] != tails[item]:
                        continue
                    after_src = own | masks.get(partner, 0)
                    after_dst = mask(bins[dst], exclude=partner) | masks[item]
                    gain = (page_masks[src].bit_count() + page_masks[dst].bit_count()
                            - after_src.bit_count() - after_dst.bit_count())
                    if gain > best_gain:
                        best = dst, b, partner, after_src, after_dst
                        best_gain = gain
            if best is not None:
                dst, b, partner, page_masks[src], page_masks[dst] = best
                bins[src][a], bins[dst][b] = partner, item
                membership[partner], membership[item] = (src, a), (dst, b)
                swaps += 1
                changed = True
        if not changed:
            break
    return bins, dict(sequential=initial, learned=sum(bits.bit_count() for bits in page_masks), swaps=swaps)


class HyperPageKV:
    """Positioned direct I/O with deduplication within each attention-layer fetch."""

    def __init__(self, layers, groups, stride, clusters, page_size, head_dim, stage_stride,
                 mode, plan_path=None, trace_path=None):
        if (page_size, head_dim) != (CAPACITY, HEAD_DIM):
            raise ValueError('4-KiB HyperPage KV needs 8 paired 16-bit, 128-dimensional vectors per page')
        self.mode = mode
        self.plan = json.loads(Path(plan_path).read_text())['layout'] if plan_path else {}
        if mode == 'learned' and not self.plan:
            raise ValueError('RI_HP_PLAN is required for a learned layout')
        self.trace_path = Path(trace_path) if trace_path else None
        self.trace = [[] for _ in range(layers)] if trace_path else None
        self.sizes = {} if trace_path else None
        self.groups, self.stride = groups, stride
        self.slots_per_group = (stride + (CAPACITY - 1) * clusters) // CAPACITY
        self.file_bytes = groups * self.slots_per_group * PAGE_BYTES
        self.slots = [None] * layers
        self.next_slot = np.zeros((layers, groups), dtype=np.int64)
        self.layout_hits = 0
        self.read_count = 0
        self.logical_count = 0
        # No more reads than logical chunks, and each chunk has at least one vector.
        self.read_buffer = mmap.mmap(-1, groups * stage_stride * PAGE_BYTES)
        self.records = np.ndarray((groups * stage_stride, 2, CAPACITY, HEAD_DIM),
                                  dtype=np.uint16, buffer=self.read_buffer)
        self.read_address = self.records.ctypes.data

    def choose_bins(self, layer, group, original, tails, initial):
        if self.mode == 'padded':
            return [[item] for item in tails]
        if self.mode != 'learned' or not initial:
            return sequential_bins(tails)
        entry = self.plan[f'{layer}_{group}']
        if entry['signature'] != fingerprint(original):
            raise ValueError(f'Learned plan does not match cluster sizes for layer {layer}, group {group}')
        bins = entry['pages']
        assigned = [item for page in bins for item in page]
        if len(assigned) != len(tails) or set(assigned) != tails.keys() or any(
            not page or sum(tails[item] for item in page) > CAPACITY for page in bins
        ):
            raise ValueError(f'Invalid learned plan for layer {layer}, group {group}')
        self.layout_hits += 1
        return bins

    def pack(self, layer, first_group, sizes, filled, keys, values, fds):
        """Return aligned write requests and metadata to publish after I/O."""
        if self.slots[layer] is None:
            self.slots[layer] = np.full((self.groups, self.stride), -1, dtype=np.int32)
        ops, buffers, updates = [], [], []
        for index, original in enumerate(sizes):
            group = first_group + index
            start = int(filled[index])
            if self.sizes is not None and start == 0:
                self.sizes[f's_{layer}_{group}'] = original.copy()
            whole, tails = chunk_positions(original, start)
            bins = self.choose_bins(layer, group, original, tails, initial=(start == 0))
            count = whole.size + len(bins)
            if count == 0:
                continue
            first_slot = int(self.next_slot[layer, group])
            if first_slot + count > self.slots_per_group or start + int(original.sum()) > self.stride:
                raise ValueError('Packed KV exceeds the reserved head range')
            buffer = mmap.mmap(-1, count * PAGE_BYTES)
            records = np.ndarray((count, 2, CAPACITY, HEAD_DIM), dtype=np.uint16, buffer=buffer)
            positions = whole[:, None] + LANES
            records[:whole.size, 0] = keys[group, positions]
            records[:whole.size, 1] = values[group, positions]
            logical = whole.tolist()
            addresses = ((first_slot + np.arange(whole.size)) * CAPACITY).tolist()
            tail_pages, tail_lanes, tail_sources = [], [], []
            for page, members in enumerate(bins, start=whole.size):
                lane = 0
                for source in members:
                    width = tails[source]
                    logical.append(source)
                    addresses.append((first_slot + page) * CAPACITY + lane)
                    tail_pages.extend([page] * width)
                    tail_lanes.extend(range(lane, lane + width))
                    tail_sources.extend(range(source, source + width))
                    lane += width
            if tail_sources:
                records[tail_pages, 0, tail_lanes] = keys[group, tail_sources]
                records[tail_pages, 1, tail_lanes] = values[group, tail_sources]
            offset = (group * self.slots_per_group + first_slot) * PAGE_BYTES
            ops.append((IOCB_CMD_PWRITE, fds[0], offset, records.ctypes.data, records.nbytes))
            buffers.append(buffer)
            updates.append((group, logical, addresses, count))
        return ops, buffers, updates

    def commit(self, layer, updates):
        for group, logical, addresses, count in updates:
            self.slots[layer][group, logical] = addresses
            self.next_slot[layer, group] += count

    def read_operations(self, fds, layer, groups, source, sizes):
        locations = self.slots[layer][groups, source]
        pages, lanes = np.divmod(locations, CAPACITY)
        if np.any(locations < 0) or np.any(lanes + sizes > CAPACITY):
            raise ValueError('Read range has no complete packed KV chunk')
        physical, indices = np.unique(groups * self.slots_per_group + pages, return_inverse=True)
        if physical.size > self.records.shape[0]:
            raise ValueError('HyperPage KV staging buffer overflow')
        self.read_count += physical.size
        self.logical_count += locations.size
        if self.trace is not None:
            self.trace[layer].append(np.stack((groups, source), axis=1))
        ops = [(IOCB_CMD_PREAD, fds[0], int(page) * PAGE_BYTES,
                self.read_address + i * PAGE_BYTES, PAGE_BYTES)
               for i, page in enumerate(physical)]
        return ops, (indices, lanes)

    def unpack(self, groups, destinations, sizes, keys, values, locations):
        indices, lanes = locations
        request, within = np.nonzero(LANES < sizes[:, None])
        data = self.records[indices[request], :, lanes[request] + within]
        positions = destinations[request] + within
        keys[groups[request], positions] = data[:, 0]
        values[groups[request], positions] = data[:, 1]

    def close(self):
        if self.trace_path is not None:
            arrays = self.sizes.copy()
            for layer, calls in enumerate(self.trace):
                arrays[f'b_{layer}'] = np.cumsum([0, *(len(call) for call in calls)])
                arrays[f'r_{layer}'] = np.concatenate(calls) if calls else np.empty((0, 2), dtype=np.int64)
            np.savez_compressed(self.trace_path, **arrays)
        self.records = None
        self.read_buffer.close()


def learn_layout(trace_paths, output):
    """Fit a page assignment to training continuations of one fixed prefix."""
    start = time.perf_counter()
    traces = [np.load(path, allow_pickle=False) for path in trace_paths]
    try:
        layout = {}
        totals = Counter()
        for name in sorted(key for key in traces[0].files if key.startswith('s_')):
            layer, group = map(int, name.split('_')[1:])
            sizes = traces[0][name]
            if any(not np.array_equal(sizes, trace[name]) for trace in traces[1:]):
                raise ValueError(f'Training traces do not share a fixed cluster map ({name})')
            _, tails = chunk_positions(sizes)
            scopes = []
            for trace in traces:
                rows = trace[f'r_{layer}']
                boundaries = trace[f'b_{layer}']
                for left, right in zip(boundaries, boundaries[1:]):
                    members = set(rows[left:right][rows[left:right, 0] == group, 1].tolist()) & tails.keys()
                    if members:
                        scopes.append(members)
            bins = sequential_bins(tails)
            learned, stats = improve_bins(tails, bins, scopes)
            totals.update(stats)
            totals.update(dict(tail_pages=len(bins), tails=len(tails), groups=1))
            layout[f'{layer}_{group}'] = dict(signature=fingerprint(sizes), pages=learned)
        result = dict(layout=layout, stats=dict(totals, fit_seconds=time.perf_counter()-start,
                                                 training_trajectories=len(traces)))
        with Path(output).open('w', encoding='utf-8') as handle:
            json.dump(result, handle, separators=(',', ':'))
        print(json.dumps(result['stats']), flush=True)
    finally:
        for trace in traces:
            trace.close()
