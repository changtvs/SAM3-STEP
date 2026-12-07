"""Utilities for converting fine-tuned SAM3 training checkpoints for inference."""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import torch


def trim_finetuned_checkpoint(
    input_checkpoint_path: str | Path,
    output_checkpoint_path: str | Path,
) -> None:
    """Strip optimizer state and normalize key prefixes for SAM3 detector inference.

    SAM3 training checkpoints store weights under `ckpt['model']` (optionally prefixed
    with `module.` when trained with DistributedDataParallel). `build_sam3_image_model`
    expects detector weights prefixed with `detector.`.

    Args:
        input_checkpoint_path: Path to the raw training checkpoint (`.pt`).
        output_checkpoint_path: Destination path for the streamlined detector checkpoint.
    """
    input_path = Path(input_checkpoint_path)
    output_path = Path(output_checkpoint_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(input_path, map_location="cpu")
    raw_state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt

    clean_state_dict = OrderedDict()
    for key, value in raw_state_dict.items():
        if key.startswith("detector."):
            name = key
        elif key.startswith("module."):
            name = key.replace("module.", "detector.", 1)
        else:
            name = f"detector.{key}"
        clean_state_dict[name] = value

    torch.save(clean_state_dict, output_path)
    print(f"Saved streamlined model-only checkpoint to: {output_path}")
