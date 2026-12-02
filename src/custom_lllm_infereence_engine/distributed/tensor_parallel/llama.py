"""Sharded Llama forward: heads and MLP columns split across ranks, all-reduce to combine.

The layout is the standard Megatron split. Query, key and value projections
are split by head, the output projection by its input rows. Gate and up
projections are split by intermediate column, and down by its input rows.
Embeddings, norms and the LM head are replicated. Every rank computes the same
logits as the single-process model within float tolerance.

Scope: a full-sequence forward with no KV cache. That is the parity reference.
Sharded decoding with a cache belongs with the distributed cache, which is staged.
"""

import math

import torch
import torch.distributed as dist
import torch.nn.functional as F
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb


def shard_slices(total: int, world_size: int, rank: int) -> slice:
    """Contiguous slice of ``total`` items for ``rank``. Uneven splits are rejected earlier."""
    if total % world_size:
        raise ValueError(f"{total} is not divisible by world size {world_size}")
    size = total // world_size
    return slice(rank * size, (rank + 1) * size)


def validate_tensor_parallel(config, world_size: int) -> None:
    """Explicitly reject layouts that would give ranks unequal shards."""
    if type(world_size) is not int or world_size < 1:
        raise ValueError("world_size must be a positive integer")
    heads = config.num_attention_heads
    kv_heads = getattr(config, "num_key_value_heads", None) or heads
    intermediate = config.intermediate_size
    for name, value in (
        ("num_attention_heads", heads),
        ("num_key_value_heads", kv_heads),
        ("intermediate_size", intermediate),
    ):
        if value % world_size:
            raise ValueError(
                f"{name}={value} does not split evenly across {world_size} ranks"
            )


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    variance = x.float().pow(2).mean(-1, keepdim=True)
    normed = x.float() * torch.rsqrt(variance + eps)
    return weight * normed.to(x.dtype)


class TensorParallelLlama:
    """One rank's view of a Llama model. Weights are sliced from a full state dict."""

    def __init__(self, model: torch.nn.Module, rank: int, world_size: int) -> None:
        config = model.config
        validate_tensor_parallel(config, world_size)
        if dist.is_initialized() and dist.get_world_size() != world_size:
            raise ValueError("world_size does not match the initialized process group")
        self.config = config
        self.rank = rank
        self.world_size = world_size
        self.head_dim = (
            getattr(config, "head_dim", None)
            or config.hidden_size // config.num_attention_heads
        )
        self.local_heads = config.num_attention_heads // world_size
        self.local_kv_heads = (
            getattr(config, "num_key_value_heads", None) or config.num_attention_heads
        ) // world_size
        self.eps = config.rms_norm_eps
        self.rotary = model.model.rotary_emb
        self.embed = model.model.embed_tokens
        self.final_norm = model.model.norm
        self.lm_head = model.lm_head
        self.layers = []
        head_rows = slice(
            rank * self.local_heads * self.head_dim,
            (rank + 1) * self.local_heads * self.head_dim,
        )
        kv_rows = slice(
            rank * self.local_kv_heads * self.head_dim,
            (rank + 1) * self.local_kv_heads * self.head_dim,
        )
        mlp_cols = shard_slices(config.intermediate_size, world_size, rank)
        with torch.no_grad():
            for layer in model.model.layers:
                attn = layer.self_attn
                mlp = layer.mlp
                self.layers.append(
                    {
                        "input_norm": layer.input_layernorm.weight.detach(),
                        "post_norm": layer.post_attention_layernorm.weight.detach(),
                        "q": attn.q_proj.weight[head_rows].detach().clone(),
                        "k": attn.k_proj.weight[kv_rows].detach().clone(),
                        "v": attn.v_proj.weight[kv_rows].detach().clone(),
                        "o": attn.o_proj.weight[:, head_rows].detach().clone(),
                        "gate": mlp.gate_proj.weight[mlp_cols].detach().clone(),
                        "up": mlp.up_proj.weight[mlp_cols].detach().clone(),
                        "down": mlp.down_proj.weight[:, mlp_cols].detach().clone(),
                    }
                )

    @torch.inference_mode()
    def forward(
        self, input_ids: torch.Tensor, fail_before_collective: bool = False
    ) -> torch.Tensor:
        """Logits ``[batch, seq, vocab]``, identical on every rank."""
        batch, seq = input_ids.shape
        position_ids = (
            torch.arange(seq, device=input_ids.device).unsqueeze(0).expand(batch, seq)
        )
        hidden = self.embed(input_ids)
        cos, sin = self.rotary(hidden, position_ids)
        for index, layer in enumerate(self.layers):
            residual = hidden
            normed = _rms_norm(hidden, layer["input_norm"], self.eps)
            q = (
                F.linear(normed, layer["q"])
                .view(batch, seq, self.local_heads, self.head_dim)
                .transpose(1, 2)
            )
            k = (
                F.linear(normed, layer["k"])
                .view(batch, seq, self.local_kv_heads, self.head_dim)
                .transpose(1, 2)
            )
            v = (
                F.linear(normed, layer["v"])
                .view(batch, seq, self.local_kv_heads, self.head_dim)
                .transpose(1, 2)
            )
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            group = self.local_heads // self.local_kv_heads
            k = k.repeat_interleave(group, dim=1)
            v = v.repeat_interleave(group, dim=1)
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            attn = attn.transpose(1, 2).reshape(
                batch, seq, self.local_heads * self.head_dim
            )
            partial = F.linear(attn, layer["o"])
            if fail_before_collective and index == 0:
                raise RuntimeError(f"simulated failure on rank {self.rank}")
            hidden = residual + self._all_reduce(partial)

            residual = hidden
            normed = _rms_norm(hidden, layer["post_norm"], self.eps)
            gated = F.silu(F.linear(normed, layer["gate"])) * F.linear(
                normed, layer["up"]
            )
            hidden = residual + self._all_reduce(F.linear(gated, layer["down"]))

        hidden = _rms_norm(hidden, self.final_norm.weight.detach(), self.eps)
        return self.lm_head(hidden)

    def _all_reduce(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.world_size == 1 or not dist.is_initialized():
            return tensor
        reduced = tensor.contiguous().clone()
        dist.all_reduce(reduced, op=dist.ReduceOp.SUM)
        return reduced
