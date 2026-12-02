"""One batched forward pass over rows at different cache lengths.

Each row is laid out right-aligned. Its cached keys and values are left-padded
to the longest cache, and its new tokens are left-padded to the longest new
chunk. A mask marks every real column. Padding is masked out of attention, so
every row computes what it would have computed alone, up to float rounding.
"""

import torch
from transformers import DynamicCache

from custom_lllm_infereence_engine.engine.executor.forward import forward_cached
from custom_lllm_infereence_engine.engine.memory import KVCacheManager


def run_batch(
    model: torch.nn.Module,
    kv: KVCacheManager,
    rows: list[tuple[str, list[int]]],
) -> list[torch.Tensor]:
    """Run one step for ``rows`` and commit their new KV.

    Each entry is ``(seq_id, tokens)``. Every sequence must already have been
    ``prepare``d for ``len(tokens)``. Returns one last-position logits vector
    per row, in order.
    """
    if not rows:
        return []
    spec = kv.spec
    device = kv.device
    batch = len(rows)
    counts = [len(tokens) for _, tokens in rows]
    lengths = [kv.length(seq) for seq, _ in rows]
    new_max = max(counts)
    past_max = max(lengths)
    gathered = [
        kv.gather(seq) if length else None for (seq, _), length in zip(rows, lengths)
    ]

    input_ids = torch.zeros(batch, new_max, dtype=torch.long, device=device)
    mask = torch.zeros(batch, past_max + new_max, dtype=torch.long, device=device)
    cache = None
    if past_max:
        shape = (spec.num_layers, batch, spec.num_kv_heads, past_max, spec.head_dim)
        keys = torch.zeros(shape, dtype=spec.compute_dtype, device=device)
        values = torch.zeros(shape, dtype=spec.compute_dtype, device=device)
    for row, ((_, tokens), count, length) in enumerate(zip(rows, counts, lengths)):
        input_ids[row, new_max - count :] = torch.tensor(tokens, device=device)
        mask[row, past_max + new_max - count :] = 1
        if length:
            mask[row, past_max - length : past_max] = 1
            keys[:, row, :, past_max - length :] = gathered[row][0]
            values[:, row, :, past_max - length :] = gathered[row][1]
    if past_max:
        cache = DynamicCache()
        for layer in range(spec.num_layers):
            cache.update(keys[layer], values[layer], layer)

    logits, out = forward_cached(model, input_ids, mask, cache)

    results = []
    for row, ((seq, tokens), count) in enumerate(zip(rows, counts)):
        start = past_max + new_max - count
        new_keys = torch.stack([layer.keys[row, :, start:] for layer in out.layers])
        new_values = torch.stack([layer.values[row, :, start:] for layer in out.layers])
        kv.commit(seq, tokens, new_keys, new_values)
        results.append(logits[row])
    return results
