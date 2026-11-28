import torch


def symmetric_quantize(weights, bits):

    qmax = (2 ** (bits - 1)) - 1
    qmin = -qmax

    max_value = weights.abs().max()

    # torch.where rather than `max_value.item() != 0`: reading the value back
    # would synchronize the device on every quantize call.
    scale = torch.where(
        max_value == 0,
        torch.ones_like(max_value),
        max_value / qmax,
    )

    quantized = torch.round(weights / scale)

    quantized = torch.clamp(
        quantized,
        qmin,
        qmax,
    )

    return quantized, scale


def affine_quantize(weights, bits):

    qmin = 0
    qmax = (2**bits) - 1

    # The quantized range must be able to represent zero, otherwise the
    # zero point clamps to an end of the range and the offset is lost.
    min_value = weights.min().clamp(max=0.0)
    max_value = weights.max().clamp(min=0.0)

    scale = (max_value - min_value) / qmax

    # Guarded without .item() so the path stays synchronization-free.
    scale = torch.where(
        scale == 0,
        torch.ones_like(scale),
        scale,
    )

    zero_point = torch.round(-min_value / scale).clamp(qmin, qmax)

    quantized = torch.round(weights / scale + zero_point).clamp(qmin, qmax)

    return quantized, scale, zero_point


def pack_int4(values):

    values = values.reshape(-1).to(torch.int16)

    # Convert signed values to 4-bit two's complement.
    values = values & 0x0F

    if values.numel() % 2:
        values = torch.cat(
            [
                values,
                torch.zeros(1, device=values.device, dtype=torch.int16),
            ]
        )

    values = values.reshape(-1, 2)

    packed = values[:, 0] | (values[:, 1] << 4)

    return packed.to(torch.uint8)


def unpack_int4(data, count):

    data = data.to(torch.int16)

    low = data & 0x0F
    high = (data >> 4) & 0x0F

    values = torch.stack(
        [low, high],
        dim=1,
    ).reshape(-1)

    # Convert two's complement to signed integers.
    values = torch.where(
        values >= 8,
        values - 16,
        values,
    )

    return values[:count].float()


def pack_uint4(values):

    values = values.reshape(-1).to(torch.uint8)

    if values.numel() % 2:
        values = torch.cat(
            [
                values,
                torch.zeros(1, device=values.device, dtype=torch.uint8),
            ]
        )

    values = values.reshape(-1, 2)

    return (values[:, 0] | (values[:, 1] << 4)).to(torch.uint8)


def unpack_uint4(data, count):

    data = data.to(torch.int16)

    low = data & 0x0F
    high = (data >> 4) & 0x0F

    return (
        torch.stack(
            [low, high],
            dim=1,
        )
        .reshape(-1)[:count]
        .float()
    )
