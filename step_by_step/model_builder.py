"""Factory helpers for loading the SAM3 image segmentation model and processor."""

from __future__ import annotations

import os
from pathlib import Path

import sam3
import torch
from sam3 import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor


def get_bpe_path() -> str:
    """Return the path to SAM3's bundled BPE vocabulary file."""
    sam3_root = os.path.dirname(sam3.__file__)
    return os.path.join(sam3_root, "assets", "bpe_simple_vocab_16e6.txt.gz")


def get_image_model(checkpoint_path: str | Path | None = None):
    """Build the SAM3 image detector model from an optional checkpoint path."""
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    ckpt_str = str(checkpoint_path) if checkpoint_path is not None else None
    image_model = build_sam3_image_model(bpe_path=get_bpe_path(), checkpoint_path=ckpt_str)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return image_model


def get_image_processor(checkpoint_path: str | Path | None = None) -> Sam3Processor:
    """Create a `Sam3Processor` wrapping a loaded SAM3 image detector model."""
    image_model = get_image_model(checkpoint_path=checkpoint_path)
    return Sam3Processor(image_model)
