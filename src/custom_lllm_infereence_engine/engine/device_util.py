"""Device comparison that treats ``mps`` and ``mps:0`` (and ``cuda`` and ``cuda:0``) as one device.

PyTorch reports a parameter's device with an index (``mps:0``), but configuration
usually names the bare device (``mps``). Strict equality then rejects a model
that is on the right device. Compare the type, and the index with a missing
index read as 0.
"""

import torch


def same_device(first: torch.device | str, second: torch.device | str) -> bool:
    a = torch.device(first)
    b = torch.device(second)
    return a.type == b.type and (a.index or 0) == (b.index or 0)
