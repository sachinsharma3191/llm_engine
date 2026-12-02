"""Tensor parallel reference for Llama-family decoder models (Gloo, CPU)."""

from .llama import TensorParallelLlama, shard_slices, validate_tensor_parallel

__all__ = ["TensorParallelLlama", "shard_slices", "validate_tensor_parallel"]
