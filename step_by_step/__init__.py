"""SAM3-STEP: A Hybrid Framework for Video Panoptic Segmentation."""

from step_by_step.panoptic_map import PanopticMap
from step_by_step.semantics import SUPPORTED_DATASETS
from step_by_step.sequence import (
    get_sequence_gt_panoptic_map_paths,
    get_sequence_image_paths,
    get_sequence_panoptic_map_paths,
    resolve_sequence_dir,
    resolve_sequences,
    test_sequences,
    train_sequences,
    val_sequences,
)

__version__ = "1.0.0"

__all__ = [
    "PanopticMap",
    "SUPPORTED_DATASETS",
    "__version__",
    "get_sequence_gt_panoptic_map_paths",
    "get_sequence_image_paths",
    "get_sequence_panoptic_map_paths",
    "resolve_sequence_dir",
    "resolve_sequences",
    "test_sequences",
    "train_sequences",
    "val_sequences",
]
