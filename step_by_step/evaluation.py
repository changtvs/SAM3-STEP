"""Evaluation entry points for STEP pixel-level (STQ, AQ, SQ) and instance-level (PAT, PQ, TQ) metrics."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image

from step_by_step.evaluation_metrics import step_metrics
from step_by_step.panoptic_map import PanopticMap
from step_by_step.semantics import get_classes, get_void_semantic_id, normalize_dataset_name
from step_by_step.sequence import (
    get_sequence_gt_panoptic_map_paths,
    get_sequence_panoptic_map_paths,
    resolve_sequence_dir,
)


def get_evaluation_path_pairs(
    sequence: str,
    pred_root: str | Path,
    gt_root: str | Path,
) -> list[tuple[Path, Path]]:
    """Match predicted `.npz` (or `.png`) panoptic maps with ground-truth `.png` maps for `sequence`."""
    pred_dir = resolve_sequence_dir(pred_root, sequence)
    gt_dir = resolve_sequence_dir(gt_root, sequence)

    pred_paths: dict[str, Path] = {}
    for pred_path in get_sequence_panoptic_map_paths(pred_dir):
        pred_paths[pred_path.stem] = pred_path
    if not pred_paths:
        # Also allow evaluating exported RGB PNG predictions directly
        for png_path in sorted(pred_dir.glob("*.png")):
            pred_paths[png_path.stem] = png_path

    gt_paths = {p.stem: p for p in get_sequence_gt_panoptic_map_paths(gt_dir)}
    all_names = sorted(set(pred_paths.keys()) | set(gt_paths.keys()))

    evaluation_path_pairs = [
        (pred_paths[name], gt_paths[name])
        for name in all_names
        if name in pred_paths and name in gt_paths
    ]

    if len(pred_paths) < len(all_names):
        print(f"Warning [{sequence}]: missing {len(all_names) - len(pred_paths)} predictions")
    if len(gt_paths) < len(all_names):
        print(f"Warning [{sequence}]: {len(all_names) - len(gt_paths)} predictions have no GT map")
    return evaluation_path_pairs


def to_evaluatable_panoptic_map(rgb: np.ndarray) -> np.ndarray:
    """Pack a 3-channel STEP RGB image (`R=semantic, G/B=instance`) into a single `int64` ID map."""
    rgb = np.asarray(rgb, dtype=np.int64)
    return (rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2]


def load_evaluation_pair(
    pred_path: Path,
    gt_path: Path,
    void_id: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Load a `(prediction, ground_truth)` packed panoptic map pair."""
    if pred_path.suffix.lower() == ".npz":
        pred = np.array(PanopticMap.load(pred_path, void_id=void_id).rgb_image, dtype=np.uint8)
    else:
        pred = np.array(Image.open(pred_path).convert("RGB"), dtype=np.uint8)
    gt = np.array(Image.open(gt_path).convert("RGB"), dtype=np.uint8)
    return to_evaluatable_panoptic_map(pred), to_evaluatable_panoptic_map(gt)


def evaluate_sequence(
    sequence: str,
    pred_root: str | Path,
    gt_root: str | Path,
    dataset: str = "kitti_step",
) -> dict[str, Any]:
    """Evaluate a single sequence and return STQ and PAT metric dictionaries."""
    return evaluate_sequences([sequence], pred_root, gt_root, dataset=dataset)


def evaluate_sequences(
    sequences: Sequence[str],
    pred_root: str | Path,
    gt_root: str | Path,
    dataset: str = "kitti_step",
) -> dict[str, Any]:
    """Evaluate multiple sequences under STQ/AQ/IoU (Weber et al., 2021) and PAT/PQ/TQ (Hurtado et al., 2025).

    Supports both `'kitti_step'` (19 classes, 2 'thing', void=255) and `'vipseg'`
    (124 classes, 58 'thing', void=124).

    Note:
        In the returned `'summary'` dictionary, `'IoU'` corresponds to STEP Segmentation
        Quality (`SQ` in Weber et al., 2021), while `'SQ'` and `'RQ'` denote the sub-components
        of Panoptic Quality (`PQ = SQ_pq * RQ_pq`).
    """
    ds = normalize_dataset_name(dataset)
    classes = get_classes(dataset=ds)
    void_id = get_void_semantic_id(ds)
    n_classes = sum(1 for name in classes if name != "void")
    things_list = [
        class_entry["label"]
        for class_name, class_entry in classes.items()
        if class_name != "void" and class_entry["track_instance"]
    ]
    ignore_label = void_id
    bit_shift = 16

    stq_metric = step_metrics.STQ_PAT(n_classes, things_list, ignore_label, bit_shift, 2**24)
    for sequence_id, sequence in enumerate(sequences):
        for pred_path, gt_path in get_evaluation_path_pairs(sequence, pred_root, gt_root):
            pred, gt = load_evaluation_pair(pred_path, gt_path, void_id=void_id)
            stq_metric.update_state(gt, pred, sequence_id)

    return stq_metric.result()
