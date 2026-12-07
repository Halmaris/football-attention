"""Exact coalition predictions for the single-layer GRU with learned-query pooling."""
from __future__ import annotations

from math import sqrt

import numpy as np
import torch

from .faithful_model import FaithfulPreShotGRUAttention


@torch.no_grad()
def all_gru_coalitions(model, batch, *, chunk=2048):
    if not isinstance(model, FaithfulPreShotGRUAttention) or model.training:
        raise ValueError('Expected an aligned GRU-attention checkpoint in evaluation mode')
    mask = batch['valid_mask']
    if len(mask) != 1:
        raise ValueError('Expected one sequence')
    emb = model.input_norm(model.embed_events(batch)[0, mask[0]])
    n, width = emb.shape
    if n > 19:
        raise ValueError('Exact enumeration supports at most 19 visible events')
    pool = model.pool
    heads = pool.n_heads
    query = pool.query_projection(pool.query).reshape(heads, pool.d_head) / sqrt(pool.d_head)
    # Index S is a bit mask. Appending event j to each subset of 0..j-1 preserves order.
    capacity = max(1, 1 << max(n - 1, 0))
    state = emb.new_empty(capacity, width)
    pooled = emb.new_empty(capacity, heads, pool.d_head)
    log_mass = emb.new_empty(capacity, heads)
    state[0].zero_()
    pooled[0].zero_()
    log_mass[0].fill_(float('-inf'))
    values = np.empty(1 << n, dtype=np.float64)
    values[0] = model(dict(batch, valid_mask=torch.zeros_like(mask))).item()
    for j in range(n):
        offset = 1 << j
        for start in range(0, offset, chunk):
            end = min(start + chunk, offset)
            parents = slice(start, end)
            children = slice(start + offset, end + offset)
            x = emb[j].expand(end - start, 1, width)
            _, hidden = model.gru(x, state[parents].unsqueeze(0).contiguous())
            last = hidden[0]
            keys = pool.key_projection(last).reshape(-1, heads, pool.d_head)
            scores = (keys * query).sum(-1)
            projected = pool.value_projection(last).reshape_as(keys)
            mass = torch.logaddexp(log_mass[parents], scores)
            mean = (log_mass[parents] - mass).exp().unsqueeze(-1) * pooled[parents]
            mean += (scores - mass).exp().unsqueeze(-1) * projected
            z = pool.output_norm(pool.output_projection(mean.flatten(1)))
            values[children] = model.regression_head(z + pool.feed_forward(z)).flatten().cpu().numpy()
            if j + 1 < n:
                state[children] = last
                pooled[children] = mean
                log_mass[children] = mass
    return values
