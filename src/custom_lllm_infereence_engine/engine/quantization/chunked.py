"""Quantizing a large tensor a few channels at a time.

The motivation is peak memory: quantizing a whole tensor materializes a
grouped copy of all of it at once, so a big weight matrix briefly costs
several times its own size. Processing a slice at a time caps that.

What it will not do
-------------------
Per-tensor quantization is **rejected**, not chunked. A per-tensor scale is
defined over the whole tensor; computing one per chunk would silently turn it
into per-chunk quantization, which is a different numerical method wearing
the same name. Per-channel and per-group scales are already local to a
channel, so splitting on channel boundaries leaves every scale, zero point
and code bit-identical to the whole-tensor result — which the tests assert
rather than assume.

Chunks are therefore always whole channels along the configured
``channel_axis``, never a split through the middle of one.
"""

from dataclasses import dataclass

import torch

from custom_lllm_infereence_engine.engine.quantization.config import (
    QuantizationConfig,
    QuantizationGranularity,
)
from custom_lllm_infereence_engine.engine.quantization.quantizers.tensor import (
    QuantizedTensor,
)

DEFAULT_CHUNK_CHANNELS = 64


@dataclass(frozen=True)
class ChunkedQuantizedTensor:
    """A tensor encoded as several independently quantized channel slices."""

    chunks: tuple[QuantizedTensor, ...]

    original_shape: torch.Size
    original_dtype: torch.dtype

    channel_axis: int
    chunk_channels: int

    @property
    def num_chunks(self) -> int:
        return len(self.chunks)

    @property
    def num_parameters(self) -> int:
        return self.original_shape.numel()

    @property
    def data_memory_bytes(self) -> int:
        return sum(chunk.data_memory_bytes for chunk in self.chunks)

    @property
    def metadata_memory_bytes(self) -> int:
        return sum(chunk.metadata_memory_bytes for chunk in self.chunks)

    @property
    def total_memory_bytes(self) -> int:
        return self.data_memory_bytes + self.metadata_memory_bytes

    @property
    def original_memory_bytes(self) -> int:
        element_size = torch.empty((), dtype=self.original_dtype).element_size()
        return self.num_parameters * element_size

    @property
    def compression_ratio(self) -> float:

        if self.total_memory_bytes == 0:
            return 0.0

        return self.original_memory_bytes / self.total_memory_bytes

    @property
    def num_groups(self) -> int:
        return sum(chunk.num_groups for chunk in self.chunks)

    @property
    def padding_elements(self) -> int:
        return sum(chunk.padding_elements for chunk in self.chunks)


class ChunkedQuantization:
    """Quantize and reconstruct one channel slice at a time."""

    @staticmethod
    def supports(config: QuantizationConfig | None) -> bool:
        """Whether this config can be chunked without changing its meaning."""

        if config is None:
            return False

        return config.granularity in (
            QuantizationGranularity.PER_CHANNEL,
            QuantizationGranularity.PER_GROUP,
        )

    @staticmethod
    def rejection_reason(config: QuantizationConfig | None) -> str | None:
        """Why a config cannot be chunked, or None when it can."""

        if config is None:
            return (
                "Chunking needs a granularity config; the legacy per-tensor "
                "path has a single scale over the whole tensor"
            )

        if config.granularity is QuantizationGranularity.PER_TENSOR:
            return (
                "Per-tensor quantization cannot be chunked: its scale spans "
                "the whole tensor, and computing one per chunk would be "
                "per-chunk quantization under another name"
            )

        return None

    # ------------------------------------------------------------------
    # Encoding
    # ------------------------------------------------------------------

    @staticmethod
    @torch.no_grad()
    def quantize(
        quantizer,
        weights: torch.Tensor,
        chunk_channels: int = DEFAULT_CHUNK_CHANNELS,
    ) -> ChunkedQuantizedTensor:
        """Encode ``weights`` in slices of ``chunk_channels`` channels."""

        config = getattr(quantizer, "config", None)

        reason = ChunkedQuantization.rejection_reason(config)

        if reason is not None:
            raise ValueError(reason)

        if chunk_channels < 1:
            raise ValueError("chunk_channels must be at least 1")

        if weights.ndim == 0:
            raise ValueError("Scalar tensors have no channels to chunk")

        axis = config.channel_axis % weights.ndim

        channels = weights.shape[axis]

        chunks = []

        for start in range(0, channels, chunk_channels):

            # narrow() is a view, so the slice costs nothing until the
            # quantizer copies it.
            slice_width = min(chunk_channels, channels - start)

            chunk = weights.narrow(axis, start, slice_width)

            chunks.append(quantizer.quantize(chunk))

        return ChunkedQuantizedTensor(
            chunks=tuple(chunks),
            original_shape=weights.shape,
            original_dtype=weights.dtype,
            channel_axis=axis,
            chunk_channels=chunk_channels,
        )

    # ------------------------------------------------------------------
    # Decoding
    # ------------------------------------------------------------------

    @staticmethod
    @torch.no_grad()
    def dequantize(
        quantizer,
        chunked: ChunkedQuantizedTensor,
    ) -> torch.Tensor:
        """Reassemble the chunks into the original shape."""

        pieces = [quantizer.dequantize(chunk) for chunk in chunked.chunks]

        restored = torch.cat(pieces, dim=chunked.channel_axis)

        if restored.shape != chunked.original_shape:
            raise ValueError(
                f"Reassembled shape {tuple(restored.shape)} does not match "
                f"the original {tuple(chunked.original_shape)}"
            )

        return restored

    # ------------------------------------------------------------------
    # Verification
    # ------------------------------------------------------------------

    @staticmethod
    @torch.no_grad()
    def is_equivalent(
        quantizer,
        weights: torch.Tensor,
        chunk_channels: int = DEFAULT_CHUNK_CHANNELS,
    ) -> bool:
        """Whether chunking reproduces the whole-tensor result exactly.

        It should, for every config this class accepts: the scales are local
        to a channel and chunks never split one.
        """

        whole = quantizer.dequantize(quantizer.quantize(weights))

        chunked = ChunkedQuantization.dequantize(
            quantizer,
            ChunkedQuantization.quantize(quantizer, weights, chunk_channels),
        )

        return torch.equal(whole, chunked)
