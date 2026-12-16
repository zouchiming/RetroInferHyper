"""Train 16 independent 4-bit key quantizers for each KV head."""

import torch

SUBSPACES = 16
CENTROIDS = 16
SUBDIM = 8


def _subvectors(keys):
    heads, length, dim = keys.shape
    if dim != SUBSPACES * SUBDIM:
        raise ValueError("HyperPage PQ expects 128-dimensional keys")
    return (
        keys.reshape(heads, length, SUBSPACES, SUBDIM)
        .transpose(1, 2)
        .reshape(heads * SUBSPACES, length, SUBDIM)
        .float()
    )


def _nearest(points, book, bias):
    # The key norm is constant across the centroids for each assignment.
    return torch.baddbmm(bias, points, book.transpose(1, 2)).argmax(dim=-1)


@torch.no_grad()
def fit_key_pq(keys, samples=2048, iterations=4):
    count = min(keys.shape[1], samples)
    if count <= 0:
        raise ValueError("Cannot fit PQ on empty keys")
    sample_ids = torch.arange(count, device=keys.device) * keys.shape[1] // count
    points = _subvectors(keys[:, sample_ids])
    seeds = torch.arange(CENTROIDS, device=keys.device) * count // CENTROIDS
    book = points[:, seeds].contiguous()
    for _ in range(iterations):
        assignments = _nearest(points, book, -0.5 * book.square().sum(-1).unsqueeze(1))
        members = torch.nn.functional.one_hot(assignments, CENTROIDS).to(points.dtype).transpose(1, 2)
        totals = members.sum(-1, keepdim=True)
        means = torch.bmm(members, points) / totals.clamp_min(1)
        book = torch.where(totals > 0, means, book)
    return book.reshape(keys.shape[0], SUBSPACES, CENTROIDS, SUBDIM).contiguous()


@torch.no_grad()
def encode_keys(keys, books, chunk_size=4096):
    heads, length, _ = keys.shape
    book = books.reshape(heads * SUBSPACES, CENTROIDS, SUBDIM)
    bias = -0.5 * book.square().sum(-1).unsqueeze(1)
    encoded = torch.empty((heads, length, SUBSPACES // 2), dtype=torch.uint8, device=keys.device)
    for offset in range(0, length, chunk_size):
        data = _subvectors(keys[:, offset:offset + chunk_size])
        assignments = _nearest(data, book, bias)
        codes = assignments.reshape(heads, SUBSPACES, -1).transpose(1, 2).to(torch.uint8)
        encoded[:, offset:offset + data.shape[1]] = codes[..., ::2] | (codes[..., 1::2] << 4)
    return encoded
