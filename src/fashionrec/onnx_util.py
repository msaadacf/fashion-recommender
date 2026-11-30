"""One place for ONNX export, using PyTorch's torch.export-based exporter (the default since 2.9)."""
from __future__ import annotations

from pathlib import Path

import torch


def export_batched(module: torch.nn.Module, args: tuple, path: str | Path,
                   input_names: list[str], output_names: list[str]) -> None:
    """Export `module` with a dynamic batch size (dim 0 of every input) into a single .onnx file.

    The example inputs must have a batch of at least 2: torch.export treats a size of 1 as a constant.
    """
    assert all(a.shape[0] >= 2 for a in args), "use a batch of 2 or more in the example inputs"
    batch = torch.export.Dim("batch")
    kw = dict(input_names=input_names, output_names=output_names, dynamic_shapes=tuple({0: batch} for _ in args),
              opset_version=18, dynamo=True, verbose=False)
    try:
        torch.onnx.export(module.eval(), args, str(path), external_data=False, **kw)   # one self-contained file
    except TypeError:   # PyTorch older than 2.7 has no external_data option (and writes one file anyway)
        torch.onnx.export(module.eval(), args, str(path), **kw)
