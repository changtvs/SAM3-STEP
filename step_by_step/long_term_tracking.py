"""Stage 3: Mid-Term Tracklet Recovery (Section 3.3 of the SAM3-STEP paper).

Reconstructs short-term tracklets from Stage 2 `.npz` outputs, filters candidate tracklet
pairs across temporal occlusion gaps `w < g_{ij} <= g_max` using scale-consistency (`rho_ij >= tau_rho`)
and spatial-proximity (`d_ij <= tau_d`) geometric gates (Eq. 4), scores candidate links by
direct SAM3 pair/sequence mask propagation IoU (`s_ij >= tau_mt`, Eq. 5), and greedily links
fragmented tracklets under one-to-one predecessor/successor constraints.
"""

from __future__ import annotations

import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch

from step_by_step.semantics import get_thing_class_ids
from step_by_step.sequence import resolve_sequence_dir

THING_CLASS_IDS = {11, 13}  # KITTI-STEP: 11 = person, 13 = car


def list_image_paths(image_dir: Path) -> list[Path]:
    """Return sorted RGB frame paths (`.png`, `.jpg`, `.jpeg`) in `image_dir`."""
    exts = ("*.png", "*.jpg", "*.jpeg")
    paths: list[Path] = []
    for ext in exts:
        paths.extend(image_dir.glob(ext))
    return sorted(paths)


@dataclass
class InstanceObservation:
    """Single-frame mask observation belonging to a short-term tracklet."""

    frame_idx: int
    class_id: int
    short_track_id: int
    mask: np.ndarray
    area: int
    centroid_yx: Tuple[float, float]
    bbox_yxyx: Tuple[int, int, int, int]


@dataclass
class Tracklet:
    """Temporally ordered sequence of non-overlapping masks sharing a short-term track ID."""

    short_track_id: int
    class_id: int
    observations: List[InstanceObservation] = field(default_factory=list)
    long_track_id: Optional[int] = None

    @property
    def start_frame(self) -> int:
        return self.observations[0].frame_idx

    @property
    def end_frame(self) -> int:
        return self.observations[-1].frame_idx

    @property
    def length(self) -> int:
        return len(self.observations)

    @property
    def start_obs(self) -> InstanceObservation:
        return self.observations[0]

    @property
    def end_obs(self) -> InstanceObservation:
        return self.observations[-1]

    @property
    def mean_area(self) -> float:
        return float(np.mean([obs.area for obs in self.observations]))


@dataclass
class BucketConfig:
    """Gap-interval bucket configuration for candidate gating and SAM3 propagation.

    Attributes:
        name: Identifier for the temporal gap interval (e.g., `'middle'`).
        min_gap: Minimum frame gap `g_min` (typically `w + 1`).
        max_gap: Maximum frame gap `g_max`.
        score_threshold: Association quality threshold `tau_mt` (Eq. 5).
        num_src_anchors: Number of tail anchor frames sampled from the source tracklet.
        num_dst_anchors: Number of head anchor frames sampled from the destination tracklet.
        src_strategy: Anchor selection strategy on the source tracklet (`'tail'`, `'largest'`, etc.).
        dst_strategy: Anchor selection strategy on the destination tracklet (`'head'`, `'largest'`, etc.).
        propagation_mode: `'pair'` (direct two-frame propagation skipping `g_ij - 1` frames, Eq. 5)
            or `'sequence'` (full intermediate-frame video propagation).
        use_area_ratio_gate: Enable scale-consistency gate `rho_ij >= tau_rho` (Eq. 4).
        use_center_dist_gate: Enable spatial-proximity gate `d_ij <= tau_d` (Eq. 4).
        max_center_dist_override: Bucket-specific `tau_d` override.
        min_area_ratio_override: Bucket-specific `tau_rho` override.
    """

    name: str
    min_gap: int
    max_gap: int
    score_threshold: float
    num_src_anchors: int
    num_dst_anchors: int
    src_strategy: str
    dst_strategy: str

    propagation_mode: str = "sequence"

    use_area_ratio_gate: bool = True
    use_center_dist_gate: bool = True
    max_center_dist_override: Optional[float] = None
    min_area_ratio_override: Optional[float] = None


@dataclass
class LongTermConfig:
    """Configuration for Mid-Term Tracklet Recovery (Section 3.3)."""

    thing_class_ids: Iterable[int] = field(default_factory=lambda: set(THING_CLASS_IDS))
    prefer_alpha: bool = False

    min_area_ratio: float = 0.25
    max_center_dist: float = 0.35
    min_tracklet_length_for_far: int = 2

    use_geometry_score_bonus: bool = False
    geometry_score_weight: float = 0.10

    score_weight_iou: float = 1.0
    score_weight_box: float = 0.0

    bidirectional_scoring: bool = False
    bidirectional_mode: str = "max"

    buckets: Tuple[BucketConfig, ...] = (
        BucketConfig(
            name="middle",
            min_gap=8,
            max_gap=25,
            score_threshold=0.70,
            num_src_anchors=1,
            num_dst_anchors=1,
            src_strategy="tail",
            dst_strategy="head",
            propagation_mode="pair",
            use_area_ratio_gate=True,
            use_center_dist_gate=True,
            max_center_dist_override=0.60,
            min_area_ratio_override=0.40,
        ),
    )


# =========================================================
# .npz Panoptic Map I/O & Channel Encoding
# =========================================================


def load_npz_panoptic_map(npz_path: Path) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Load `data` (`[H, W, 4]`) and `metadata` from a `.npz` panoptic map archive."""
    loaded = np.load(npz_path, allow_pickle=True)

    if "data" not in loaded:
        raise KeyError(f"'data' key missing in {npz_path}")

    data = loaded["data"]
    if data.ndim != 3 or data.shape[-1] < 4:
        raise ValueError(f"Expected data shape [H, W, 4+] in {npz_path}, got {data.shape}")

    metadata: Dict[str, Any] = {}
    if "metadata" in loaded:
        metadata_raw = loaded["metadata"]
        metadata = (
            metadata_raw.item()
            if getattr(metadata_raw, "shape", None) == ()
            else {"metadata": metadata_raw}
        )

    return data, metadata


def save_npz_panoptic_map(npz_path: Path, data: np.ndarray, metadata: Dict[str, Any]) -> None:
    """Write `data` and `metadata` to a compressed `.npz` panoptic map archive."""
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(npz_path, data=data.astype(np.uint8), metadata=metadata)


def decode_instance_id_from_rgb(data: np.ndarray) -> np.ndarray:
    """Decode 16-bit KITTI-STEP instance IDs (`G * 256 + B`) from `[H, W, 4]` panoptic data."""
    return data[..., 1].astype(np.uint16) * 256 + data[..., 2].astype(np.uint16)


def get_instance_channel(data: np.ndarray, prefer_alpha: bool = False) -> np.ndarray:
    """Extract the active per-pixel instance ID plane."""
    if prefer_alpha and data.shape[-1] >= 4:
        alpha = data[..., 3].astype(np.int32)
        if np.any(alpha > 0):
            return alpha
    return decode_instance_id_from_rgb(data).astype(np.int32)


def set_instance_ids_inplace(data: np.ndarray, mask: np.ndarray, instance_id: int) -> None:
    """Write a 16-bit `instance_id` back into the STEP G/B channels in place."""
    if instance_id < 0 or instance_id > 65535:
        raise ValueError(f"instance_id must be in [0, 65535], got {instance_id}")

    data[..., 1][mask] = (instance_id // 256) & 0xFF
    data[..., 2][mask] = instance_id % 256

    if data.shape[-1] >= 4:
        data[..., 3][mask] = np.uint8(instance_id % 256)


# =========================================================
# Mask & Geometry Primitives
# =========================================================


def mask_to_bbox(mask: np.ndarray) -> Tuple[int, int, int, int]:
    """Compute tight bounding box `(y_min, x_min, y_max, x_max)` of a non-empty binary mask."""
    ys, xs = np.where(mask)
    return int(ys.min()), int(xs.min()), int(ys.max()), int(xs.max())


def mask_centroid(mask: np.ndarray) -> Tuple[float, float]:
    """Compute centroid `(mean_y, mean_x)` of a non-empty binary mask."""
    ys, xs = np.where(mask)
    return float(ys.mean()), float(xs.mean())


def compute_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    """Compute binary mask Intersection-over-Union (IoU)."""
    mask_a = np.asarray(mask_a, dtype=bool)
    mask_b = np.asarray(mask_b, dtype=bool)

    if mask_a.shape != mask_b.shape:
        raise ValueError(f"Mask shapes differ: {mask_a.shape} vs {mask_b.shape}")

    intersection = np.logical_and(mask_a, mask_b).sum()
    union = np.logical_or(mask_a, mask_b).sum()
    if union == 0:
        return 0.0
    return float(intersection / union)


def bbox_iou(b1: Tuple[int, int, int, int], b2: Tuple[int, int, int, int]) -> float:
    """Compute axis-aligned bounding-box IoU for `(y0, x0, y1, x1)` boxes."""
    ay0, ax0, ay1, ax1 = b1
    by0, bx0, by1, bx1 = b2

    iy0 = max(ay0, by0)
    ix0 = max(ax0, bx0)
    iy1 = min(ay1, by1)
    ix1 = min(ax1, bx1)

    ih = max(0, iy1 - iy0 + 1)
    iw = max(0, ix1 - ix0 + 1)
    intersection = ih * iw
    if intersection == 0:
        return 0.0

    area_a = (ay1 - ay0 + 1) * (ax1 - ax0 + 1)
    area_b = (by1 - by0 + 1) * (bx1 - bx0 + 1)
    union = area_a + area_b - intersection
    return float(intersection / max(union, 1))


def normalized_center_distance(
    c1: Tuple[float, float],
    c2: Tuple[float, float],
    shape_hw: Tuple[int, int],
) -> float:
    """Compute normalized centroid distance `d_ij` relative to frame dimensions `(H, W)`."""
    h, w = shape_hw
    dy = (c1[0] - c2[0]) / max(h, 1)
    dx = (c1[1] - c2[1]) / max(w, 1)
    return float(np.sqrt(dy * dy + dx * dx))


# =========================================================
# Tracklet Extraction & Candidate Gating
# =========================================================


def extract_tracklets_from_npz_sequence(
    npz_paths: Iterable[Path],
    thing_class_ids: Iterable[int] = THING_CLASS_IDS,
    prefer_alpha: bool = False,
) -> Tuple[List[Tracklet], List[np.ndarray], List[Dict[str, Any]], List[Path]]:
    """Reconstruct short-term tracklets from a sequence of Stage 2 `.npz` panoptic maps."""
    thing_class_ids_set = set(thing_class_ids)
    tracklets_by_key: Dict[Tuple[int, int], Tracklet] = {}
    frames_data: List[np.ndarray] = []
    metadata_list: List[Dict[str, Any]] = []
    ordered_paths = sorted(Path(p) for p in npz_paths)

    for frame_idx, npz_path in enumerate(ordered_paths):
        data, metadata = load_npz_panoptic_map(npz_path)
        frames_data.append(data)
        metadata_list.append(metadata)

        semantic = data[..., 0].astype(np.int32)
        instance_ids = get_instance_channel(data, prefer_alpha=prefer_alpha)

        for class_id in sorted(thing_class_ids_set):
            class_mask = semantic == class_id
            if not np.any(class_mask):
                continue

            local_ids = np.unique(instance_ids[class_mask])
            local_ids = local_ids[local_ids > 0]

            for local_id in local_ids:
                mask = class_mask & (instance_ids == int(local_id))
                area = int(mask.sum())
                if area <= 0:
                    continue

                obs = InstanceObservation(
                    frame_idx=int(frame_idx),
                    class_id=int(class_id),
                    short_track_id=int(local_id),
                    mask=mask,
                    area=area,
                    centroid_yx=mask_centroid(mask),
                    bbox_yxyx=mask_to_bbox(mask),
                )

                key = (int(class_id), int(local_id))
                if key not in tracklets_by_key:
                    tracklets_by_key[key] = Tracklet(
                        short_track_id=int(local_id),
                        class_id=int(class_id),
                    )
                tracklets_by_key[key].observations.append(obs)

    tracklets = list(tracklets_by_key.values())
    for tracklet in tracklets:
        tracklet.observations.sort(key=lambda obs: obs.frame_idx)

    tracklets.sort(key=lambda tr: (tr.class_id, tr.start_frame, tr.short_track_id))
    return tracklets, frames_data, metadata_list, ordered_paths


def _select_anchor_observations(
    tracklet: Tracklet,
    strategy: str,
    num_frames: int,
) -> List[InstanceObservation]:
    """Select representative boundary or interior anchor frames from `tracklet`."""
    obs = tracklet.observations
    if not obs:
        return []

    n = len(obs)
    candidate_indices: List[int] = []

    if strategy == "tail":
        candidate_indices.extend(range(max(0, n - num_frames), n))
    elif strategy == "head":
        candidate_indices.extend(range(0, min(n, num_frames)))
    elif strategy == "middle_tail":
        candidate_indices.extend(range(max(0, n - num_frames), n))
        if n >= 3:
            candidate_indices.append(n // 2)
    elif strategy == "head_middle":
        candidate_indices.extend(range(0, min(n, num_frames)))
        if n >= 3:
            candidate_indices.append(n // 2)
    elif strategy == "largest":
        candidate_indices.extend(
            sorted(range(n), key=lambda i: obs[i].area, reverse=True)[:num_frames]
        )
    elif strategy == "tail_largest":
        candidate_indices.extend(range(max(0, n - num_frames), n))
        candidate_indices.extend(sorted(range(n), key=lambda i: obs[i].area, reverse=True)[:1])
    elif strategy == "head_largest":
        candidate_indices.extend(range(0, min(n, num_frames)))
        candidate_indices.extend(sorted(range(n), key=lambda i: obs[i].area, reverse=True)[:1])
    else:
        raise ValueError(f"Unknown anchor selection strategy: {strategy}")

    unique_indices = sorted({i for i in candidate_indices if 0 <= i < n})
    return [obs[i] for i in unique_indices]


def _get_bucket_for_gap(gap: int, config: LongTermConfig) -> Optional[BucketConfig]:
    for bucket in config.buckets:
        if bucket.min_gap <= gap <= bucket.max_gap:
            return bucket
    return None


def _basic_candidate_gate(
    src: Tracklet,
    dst: Tracklet,
    image_shape_hw: Tuple[int, int],
    config: LongTermConfig,
) -> Optional[Dict[str, float | str]]:
    """Apply class, temporal-gap, scale-ratio (`rho_ij`), and centroid-distance (`d_ij`) gates (Eq. 4)."""
    if src.class_id != dst.class_id:
        return None

    if dst.start_frame <= src.end_frame:
        return None

    gap = dst.start_frame - src.end_frame
    bucket = _get_bucket_for_gap(gap, config)
    if bucket is None:
        return None

    if bucket.name == "far" and (
        src.length < config.min_tracklet_length_for_far
        or dst.length < config.min_tracklet_length_for_far
    ):
        return None

    area_ratio = min(src.mean_area, dst.mean_area) / max(src.mean_area, dst.mean_area)
    min_area_ratio = (
        bucket.min_area_ratio_override
        if bucket.min_area_ratio_override is not None
        else config.min_area_ratio
    )
    if bucket.use_area_ratio_gate and area_ratio < min_area_ratio:
        return None

    center_dist = normalized_center_distance(
        src.end_obs.centroid_yx,
        dst.start_obs.centroid_yx,
        image_shape_hw,
    )
    max_center_dist = (
        bucket.max_center_dist_override
        if bucket.max_center_dist_override is not None
        else config.max_center_dist
    )
    if bucket.use_center_dist_gate and center_dist > max_center_dist:
        return None

    return {
        "gap": float(gap),
        "area_ratio": float(area_ratio),
        "center_dist": float(center_dist),
        "bucket_threshold": float(bucket.score_threshold),
        "bucket_name": bucket.name,
        "use_area_ratio_gate": float(bucket.use_area_ratio_gate),
        "use_center_dist_gate": float(bucket.use_center_dist_gate),
    }


# =========================================================
# SAM3 Mask Propagation Across Occlusion Gaps
# =========================================================


def propagate_mask_with_tracker(
    tracker: Any,
    video_path: str | Path,
    seed_frame_idx: int,
    seed_mask: np.ndarray,
    target_frame_indices: Sequence[int],
    num_frames_total: int,
    obj_id: int = 1,
) -> Dict[int, np.ndarray]:
    """Propagate `seed_mask` across all intermediate frames spanning `seed_frame_idx` to `target_frame_indices`."""
    target_frame_indices = sorted(
        {int(t) for t in target_frame_indices if int(t) != int(seed_frame_idx)}
    )
    if not target_frame_indices:
        return {}

    left_targets = [t for t in target_frame_indices if t < seed_frame_idx]
    right_targets = [t for t in target_frame_indices if t > seed_frame_idx]

    start_frame = max(0, min([seed_frame_idx] + target_frame_indices))
    end_frame_exclusive = min(num_frames_total, max([seed_frame_idx] + target_frame_indices) + 1)

    tracker.init_video(
        video_path=video_path,
        start_frame=int(start_frame),
        end_frame=int(end_frame_exclusive),
    )

    anchor_local_idx = int(seed_frame_idx - start_frame)
    seed_mask_torch = torch.from_numpy(np.asarray(seed_mask, dtype=bool)).bool()
    merged_segments: Dict[int, np.ndarray] = {}

    if right_targets:
        tracker.reset()
        tracker.add_seed(anchor_local_idx, int(obj_id), seed_mask_torch)
        right_len = max(right_targets) - seed_frame_idx
        forward_segments = tracker.propagate(
            start_frame_idx=anchor_local_idx,
            length=int(right_len + 1),
            reverse=False,
        )
        for local_t, objs in forward_segments.items():
            global_t = int(start_frame + local_t)
            if global_t in right_targets and int(obj_id) in objs:
                merged_segments[global_t] = np.asarray(objs[int(obj_id)], dtype=bool)

    if left_targets:
        tracker.reset()
        tracker.add_seed(anchor_local_idx, int(obj_id), seed_mask_torch)
        left_len = seed_frame_idx - min(left_targets)
        backward_segments = tracker.propagate(
            start_frame_idx=anchor_local_idx,
            length=int(left_len + 1),
            reverse=True,
        )
        for local_t, objs in backward_segments.items():
            global_t = int(start_frame + local_t)
            if global_t in left_targets and int(obj_id) in objs:
                merged_segments[global_t] = np.asarray(objs[int(obj_id)], dtype=bool)

    return merged_segments


def _copy_image_to_pair_dir(src_path: Path, dst_path: Path) -> None:
    """Copy a frame into a temporary two-frame video directory (portable across filesystems)."""
    shutil.copy2(src_path, dst_path)


def propagate_mask_with_pair_video(
    tracker: Any,
    image_paths: Sequence[Path],
    seed_frame_idx: int,
    seed_mask: np.ndarray,
    target_frame_indices: Sequence[int],
    obj_id: int = 1,
) -> Dict[int, np.ndarray]:
    """Direct two-frame propagation skipping `g_ij - 1` occluded intermediate frames (Eq. 5).

    Constructs a temporary two-frame sequence (`[seed_frame, target_frame]`) and runs SAM3
    video propagation directly across the pair to prevent mask drift during full occlusions.
    """
    seed_frame_idx = int(seed_frame_idx)
    target_frame_indices = sorted(
        {int(t) for t in target_frame_indices if int(t) != seed_frame_idx}
    )
    if not target_frame_indices:
        return {}

    if seed_frame_idx < 0 or seed_frame_idx >= len(image_paths):
        raise IndexError(
            f"seed_frame_idx={seed_frame_idx} outside image_paths length={len(image_paths)}"
        )

    seed_mask_torch = torch.from_numpy(np.asarray(seed_mask, dtype=bool)).bool()
    merged_segments: Dict[int, np.ndarray] = {}

    for target_frame_idx in target_frame_indices:
        if target_frame_idx < 0 or target_frame_idx >= len(image_paths):
            continue

        if target_frame_idx > seed_frame_idx:
            first_global = seed_frame_idx
            second_global = target_frame_idx
            local_seed_idx = 0
            local_target_idx = 1
            reverse = False
        else:
            first_global = target_frame_idx
            second_global = seed_frame_idx
            local_seed_idx = 1
            local_target_idx = 0
            reverse = True

        with tempfile.TemporaryDirectory(prefix="sam_pair_video_") as tmp_dir_name:
            tmp_dir = Path(tmp_dir_name)
            suffix = image_paths[first_global].suffix.lower()
            if suffix not in {".png", ".jpg", ".jpeg"}:
                suffix = ".png"
            _copy_image_to_pair_dir(image_paths[first_global], tmp_dir / f"000000{suffix}")
            _copy_image_to_pair_dir(image_paths[second_global], tmp_dir / f"000001{suffix}")

            tracker.init_video(
                video_path=tmp_dir,
                start_frame=0,
                end_frame=2,
            )
            tracker.reset()
            tracker.add_seed(local_seed_idx, int(obj_id), seed_mask_torch)

            segments = tracker.propagate(
                start_frame_idx=int(local_seed_idx),
                length=2,
                reverse=bool(reverse),
            )

            if local_target_idx in segments and int(obj_id) in segments[local_target_idx]:
                merged_segments[int(target_frame_idx)] = np.asarray(
                    segments[local_target_idx][int(obj_id)],
                    dtype=bool,
                )

    return merged_segments


def _score_anchor_sets_with_sam(
    seed_anchors: List[InstanceObservation],
    target_anchors: List[InstanceObservation],
    tracker: Any,
    video_path: str | Path,
    image_paths: Sequence[Path],
    num_frames_total: int,
    config: LongTermConfig,
    propagation_mode: str,
    direction_name: str,
) -> Dict[str, Any]:
    """Compute the best anchor-to-anchor association score `s_ij` in one propagation direction."""
    best: Dict[str, Any] = {
        "score": -1.0,
        "sam_iou": 0.0,
        "bbox_iou": 0.0,
        "src_frame": None,
        "dst_frame": None,
        "method": "none",
        "propagation_mode": propagation_mode,
        "direction": direction_name,
    }

    if not seed_anchors or not target_anchors:
        return best

    target_frames = sorted({obs.frame_idx for obs in target_anchors})
    target_by_frame = {obs.frame_idx: obs for obs in target_anchors}

    for seed_obs in seed_anchors:
        if propagation_mode == "sequence":
            propagated_masks = propagate_mask_with_tracker(
                tracker=tracker,
                video_path=video_path,
                seed_frame_idx=int(seed_obs.frame_idx),
                seed_mask=seed_obs.mask,
                target_frame_indices=target_frames,
                num_frames_total=int(num_frames_total),
                obj_id=1,
            )
        elif propagation_mode == "pair":
            propagated_masks = propagate_mask_with_pair_video(
                tracker=tracker,
                image_paths=image_paths,
                seed_frame_idx=int(seed_obs.frame_idx),
                seed_mask=seed_obs.mask,
                target_frame_indices=target_frames,
                obj_id=1,
            )
        else:
            raise ValueError(
                f"Unknown propagation_mode='{propagation_mode}'. Expected 'sequence' or 'pair'."
            )

        for target_frame in target_frames:
            if target_frame not in propagated_masks:
                continue

            target_obs = target_by_frame[target_frame]
            pred_mask = np.asarray(propagated_masks[target_frame], dtype=bool)
            sam_iou = compute_iou(pred_mask, target_obs.mask)

            if np.any(pred_mask):
                pred_bbox = mask_to_bbox(pred_mask)
                box_iou = bbox_iou(pred_bbox, target_obs.bbox_yxyx)
            else:
                box_iou = 0.0

            score = config.score_weight_iou * sam_iou + config.score_weight_box * box_iou

            if config.use_geometry_score_bonus:
                center_dist = normalized_center_distance(
                    seed_obs.centroid_yx,
                    target_obs.centroid_yx,
                    pred_mask.shape,
                )
                area_ratio = min(seed_obs.area, target_obs.area) / max(seed_obs.area, target_obs.area)
                geometry_score = 0.5 * (1.0 - min(center_dist, 1.0)) + 0.5 * area_ratio
                score += config.geometry_score_weight * geometry_score

            if score > best["score"]:
                best = {
                    "score": float(score),
                    "sam_iou": float(sam_iou),
                    "bbox_iou": float(box_iou),
                    "src_frame": int(seed_obs.frame_idx),
                    "dst_frame": int(target_obs.frame_idx),
                    "method": f"sam_{propagation_mode}_{direction_name}",
                    "propagation_mode": propagation_mode,
                    "direction": direction_name,
                }

    return best


def _score_tracklet_pair_with_sam(
    src: Tracklet,
    dst: Tracklet,
    bucket: BucketConfig,
    tracker: Any,
    video_path: str | Path,
    image_paths: Sequence[Path],
    num_frames_total: int,
    config: LongTermConfig,
) -> Dict[str, Any]:
    """Evaluate association quality `s_ij` between earlier tracklet `src` and later tracklet `dst`."""
    src_anchors = _select_anchor_observations(
        src,
        bucket.src_strategy,
        bucket.num_src_anchors,
    )
    dst_anchors = _select_anchor_observations(
        dst,
        bucket.dst_strategy,
        bucket.num_dst_anchors,
    )

    forward_best = _score_anchor_sets_with_sam(
        seed_anchors=src_anchors,
        target_anchors=dst_anchors,
        tracker=tracker,
        video_path=video_path,
        image_paths=image_paths,
        num_frames_total=num_frames_total,
        config=config,
        propagation_mode=bucket.propagation_mode,
        direction_name="forward",
    )

    if not config.bidirectional_scoring:
        return forward_best

    backward_best = _score_anchor_sets_with_sam(
        seed_anchors=dst_anchors,
        target_anchors=src_anchors,
        tracker=tracker,
        video_path=video_path,
        image_paths=image_paths,
        num_frames_total=num_frames_total,
        config=config,
        propagation_mode=bucket.propagation_mode,
        direction_name="backward",
    )

    if config.bidirectional_mode == "max":
        best = forward_best if forward_best["score"] >= backward_best["score"] else backward_best
    elif config.bidirectional_mode == "min":
        if forward_best["score"] <= backward_best["score"]:
            best = dict(forward_best)
            best["score"] = float(forward_best["score"])
        else:
            best = dict(backward_best)
            best["score"] = float(backward_best["score"])

        best["method"] = "sam_bidirectional_min"
        best["direction"] = "bidirectional_min"
    else:
        raise ValueError(
            f"Unknown bidirectional_mode={config.bidirectional_mode}. Expected 'max' or 'min'."
        )

    best["forward_score"] = float(forward_best["score"])
    best["backward_score"] = float(backward_best["score"])
    best["forward_sam_iou"] = float(forward_best["sam_iou"])
    best["backward_sam_iou"] = float(backward_best["sam_iou"])
    return best


# =========================================================
# Greedy One-to-One Tracklet Association
# =========================================================


def build_candidate_edges(
    tracklets: List[Tracklet],
    image_shape_hw: Tuple[int, int],
    tracker: Any,
    video_path: str | Path,
    image_paths: Sequence[Path],
    num_frames_total: int,
    config: LongTermConfig,
) -> List[Dict[str, Any]]:
    """Build and sort candidate association edges `(T_i, T_j)` exceeding `tau_mt`."""
    candidate_edges: List[Dict[str, Any]] = []

    for src_idx, src in enumerate(tracklets):
        for dst_idx, dst in enumerate(tracklets):
            if src_idx == dst_idx:
                continue

            gate = _basic_candidate_gate(src, dst, image_shape_hw, config)
            if gate is None:
                continue

            bucket = _get_bucket_for_gap(int(gate["gap"]), config)
            if bucket is None:
                continue

            pair_score = _score_tracklet_pair_with_sam(
                src=src,
                dst=dst,
                bucket=bucket,
                tracker=tracker,
                video_path=video_path,
                image_paths=image_paths,
                num_frames_total=num_frames_total,
                config=config,
            )

            if pair_score["score"] < bucket.score_threshold:
                continue

            candidate_edges.append(
                {
                    "src_idx": int(src_idx),
                    "dst_idx": int(dst_idx),
                    "score": float(pair_score["score"]),
                    "bucket": bucket.name,
                    "gap": int(gate["gap"]),
                    "sam_iou": float(pair_score["sam_iou"]),
                    "bbox_iou": float(pair_score["bbox_iou"]),
                    "src_frame": pair_score["src_frame"],
                    "dst_frame": pair_score["dst_frame"],
                    "area_ratio": float(gate["area_ratio"]),
                    "center_dist": float(gate["center_dist"]),
                    "method": pair_score["method"],
                    "propagation_mode": pair_score["propagation_mode"],
                    "forward_score": float(pair_score.get("forward_score", -1.0)),
                    "backward_score": float(pair_score.get("backward_score", -1.0)),
                    "forward_sam_iou": float(pair_score.get("forward_sam_iou", -1.0)),
                    "backward_sam_iou": float(pair_score.get("backward_sam_iou", -1.0)),
                }
            )

    candidate_edges.sort(key=lambda x: x["score"], reverse=True)
    return candidate_edges


def greedy_link_tracklets_from_edges(
    tracklets: List[Tracklet],
    candidate_edges: List[Dict[str, Any]],
) -> Dict[int, int]:
    """Greedily link tracklet pairs in descending `s_ij` order with <=1 predecessor & successor."""
    links: Dict[int, int] = {}
    used_outgoing = set()
    used_incoming = set()

    for edge in candidate_edges:
        src_idx = int(edge["src_idx"])
        dst_idx = int(edge["dst_idx"])

        if src_idx in used_outgoing or dst_idx in used_incoming:
            continue

        cur = dst_idx
        forms_cycle = False
        while cur in links:
            cur = links[cur]
            if cur == src_idx:
                forms_cycle = True
                break

        if forms_cycle:
            continue

        links[src_idx] = dst_idx
        used_outgoing.add(src_idx)
        used_incoming.add(dst_idx)

    return links


def assign_long_track_ids(
    tracklets: List[Tracklet],
    links: Dict[int, int],
) -> List[List[int]]:
    """Resolve linked tracklet chains into unified global `long_track_id`s."""
    incoming_count = {idx: 0 for idx in range(len(tracklets))}
    for _, dst_idx in links.items():
        incoming_count[dst_idx] += 1

    roots = [idx for idx in range(len(tracklets)) if incoming_count[idx] == 0]
    chains: List[List[int]] = []
    visited = set()
    next_long_id = 1

    for root in roots:
        chain = [root]
        visited.add(root)
        cur = root

        while cur in links:
            nxt = links[cur]
            if nxt in visited:
                break
            chain.append(nxt)
            visited.add(nxt)
            cur = nxt

        for idx in chain:
            tracklets[idx].long_track_id = int(next_long_id)

        chains.append(chain)
        next_long_id += 1

    for idx, tracklet in enumerate(tracklets):
        if tracklet.long_track_id is None:
            tracklet.long_track_id = int(next_long_id)
            chains.append([idx])
            next_long_id += 1

    return chains


def rewrite_sequence_with_long_track_ids(
    frames_data: List[np.ndarray],
    tracklets: List[Tracklet],
) -> List[np.ndarray]:
    """Write recovered `long_track_id`s back into the G/B channels of each frame's masks."""
    updated_frames = [frame.copy() for frame in frames_data]

    for tracklet in tracklets:
        if tracklet.long_track_id is None:
            raise ValueError("Tracklets must have long_track_id assigned before rewriting")

        for obs in tracklet.observations:
            set_instance_ids_inplace(
                updated_frames[obs.frame_idx],
                obs.mask,
                int(tracklet.long_track_id),
            )

    return updated_frames


def write_long_term_npz_sequence(
    updated_frames: List[np.ndarray],
    metadata_list: List[Dict[str, Any]],
    input_paths: List[Path],
    output_dir: Path,
) -> None:
    """Save updated per-frame `.npz` panoptic maps."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for frame, metadata, input_path in zip(updated_frames, metadata_list, input_paths):
        save_npz_panoptic_map(output_dir / input_path.name, frame, metadata)


def summarize_tracklets(
    tracklets: List[Tracklet],
    candidate_edges: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Return summary statistics on extracted short-term tracklets and recovered links."""
    if not tracklets:
        return {"num_tracklets": 0, "num_long_tracks": 0}

    lengths = [tracklet.length for tracklet in tracklets]
    long_ids = [tracklet.long_track_id for tracklet in tracklets if tracklet.long_track_id is not None]

    summary: Dict[str, Any] = {
        "num_tracklets": len(tracklets),
        "num_long_tracks": len(set(long_ids)) if long_ids else 0,
        "mean_tracklet_length": float(np.mean(lengths)),
        "median_tracklet_length": float(np.median(lengths)),
        "max_tracklet_length": int(np.max(lengths)),
        "num_singletons": int(np.sum(np.asarray(lengths) == 1)),
    }

    if candidate_edges is not None:
        bucket_counts: Dict[str, int] = {}
        for edge in candidate_edges:
            bucket_counts[edge["bucket"]] = bucket_counts.get(edge["bucket"], 0) + 1
        summary["candidate_edges_per_bucket"] = bucket_counts

    return summary


# =========================================================
# Main Entry Points
# =========================================================


def run_long_term_tracking_on_npz_sequence(
    input_dir: Path,
    output_dir: Path,
    tracker: Any,
    video_path: str | Path,
    num_frames_total: Optional[int] = None,
    config: Optional[LongTermConfig] = None,
) -> Dict[str, Any]:
    """Run Mid-Term Tracklet Recovery on a single sequence directory of `.npz` panoptic maps."""
    if config is None:
        config = LongTermConfig()

    input_paths = sorted(Path(input_dir).glob("*.npz"))
    if not input_paths:
        raise FileNotFoundError(f"No .npz files found in {input_dir}")

    if num_frames_total is None:
        num_frames_total = len(input_paths)

    image_paths = list_image_paths(Path(video_path))
    if not image_paths:
        raise FileNotFoundError(
            f"No image files found in video_path={video_path}. "
            f"Checked extensions: .png, .jpg, .jpeg"
        )

    if len(image_paths) < num_frames_total:
        raise ValueError(
            f"Found fewer images ({len(image_paths)}) than num_frames_total ({num_frames_total}) "
            f"in video_path={video_path}"
        )

    tracklets, frames_data, metadata_list, ordered_paths = extract_tracklets_from_npz_sequence(
        npz_paths=input_paths,
        thing_class_ids=config.thing_class_ids,
        prefer_alpha=config.prefer_alpha,
    )

    image_shape_hw = frames_data[0].shape[:2]

    candidate_edges = build_candidate_edges(
        tracklets=tracklets,
        image_shape_hw=image_shape_hw,
        tracker=tracker,
        video_path=video_path,
        image_paths=image_paths,
        num_frames_total=int(num_frames_total),
        config=config,
    )

    links = greedy_link_tracklets_from_edges(tracklets, candidate_edges)
    chains = assign_long_track_ids(tracklets, links)
    updated_frames = rewrite_sequence_with_long_track_ids(frames_data, tracklets)
    write_long_term_npz_sequence(updated_frames, metadata_list, ordered_paths, output_dir)

    return {
        "summary": summarize_tracklets(tracklets, candidate_edges),
        "candidate_edges": candidate_edges,
        "links": links,
        "chains": chains,
        "tracklets": tracklets,
        "num_links": len(links),
        "num_chains": len(chains),
    }


def run_long_term_tracking(
    sequence: str,
    short_term_root: str | Path,
    images_root: str | Path,
    long_term_root: str | Path,
    tracker: Any,
    config: Optional[LongTermConfig] = None,
    dataset: str = "kitti_step",
) -> Dict[str, Any]:
    """Run Stage 3 (Mid-Term Tracklet Recovery) on `sequence`."""
    input_dir = Path(short_term_root) / sequence
    output_dir = Path(long_term_root) / sequence
    video_path = resolve_sequence_dir(images_root, sequence)

    if config is None:
        config = LongTermConfig(thing_class_ids=get_thing_class_ids(dataset))

    num_frames_total = len(list_image_paths(video_path))

    return run_long_term_tracking_on_npz_sequence(
        input_dir=input_dir,
        output_dir=output_dir,
        tracker=tracker,
        video_path=video_path,
        num_frames_total=num_frames_total,
        config=config,
    )
