"""Stage 2: Short-Term Instance Tracking (Section 3.2 of the SAM3-STEP paper).

Propagates per-frame 'thing' instance masks bidirectionally within a local temporal
window `[t - w, t + w]` using the native SAM3 video tracker, aligns temporal projections
against frame-level semantic masks via IoU verification (`>= tau_st`, Eq. 3), and greedily
chains overlapping assignments into locally consistent tracklets.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Sequence

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from step_by_step.panoptic_map import PanopticMap
from step_by_step.semantics import get_thing_class_ids, get_void_semantic_id
from step_by_step.sequence import resolve_sequence_dir

DEFAULT_THING_CLASS_IDS = {11, 13}  # KITTI-STEP: 11 = person, 13 = car


def list_image_paths(image_dir: Path) -> list[Path]:
    """Return sorted RGB frame paths (`.png`, `.jpg`, `.jpeg`) in `image_dir`."""
    exts = ("*.png", "*.jpg", "*.jpeg")
    paths: list[Path] = []
    for ext in exts:
        paths.extend(image_dir.glob(ext))
    return sorted(paths)


# =========================================================
# Panoptic Map I/O
# =========================================================


def load_panoptic_maps(
    sequence: str,
    semantic_root: str | Path,
    void_id: int | None = None,
) -> list[PanopticMap]:
    """Load all per-frame `.npz` `PanopticMap` objects for a sequence."""
    sequence_dir = Path(semantic_root) / sequence
    npz_paths = sorted(sequence_dir.glob("*.npz"))
    loaded_panoptic_maps = [PanopticMap.load(npz_path, void_id=void_id) for npz_path in npz_paths]
    print(f"Loaded {len(loaded_panoptic_maps)} panoptic maps from '{sequence_dir}'")
    return loaded_panoptic_maps


# =========================================================
# SAM3 Video Tracker Wrapper
# =========================================================


class Sam3VideoTracker:
    """Thin stateful wrapper around `Sam3TrackerPredictor` supporting sub-window loading."""

    def __init__(self, predictor: Any, device: str = "cuda") -> None:
        self.predictor = predictor
        self.device = device
        self.state = None
        self.video_path: str | None = None

    def init_video(self, video_path: str | Path, start_frame: int, end_frame: int) -> None:
        """Initialize SAM3 video state on the frame slice `[start_frame, end_frame)`."""
        self.video_path = str(video_path)
        self.state = self.predictor.init_state(
            video_path=self.video_path,
            start_frame=int(start_frame),
            end_frame=int(end_frame),
        )

    def reset(self) -> None:
        """Clear previously seeded masks and tracking state on the active window."""
        if self.state is None:
            raise RuntimeError("init_video() must be called before reset().")

        if hasattr(self.predictor, "reset_state"):
            self.predictor.reset_state(self.state)
        else:
            try:
                self.predictor._reset_tracking_results(self.state)
            except Exception:
                pass

    def add_seed(self, frame_idx: int, obj_id: int, mask_bool_hw: torch.Tensor) -> None:
        """Register an anchor mask seed at window-local frame index `frame_idx`."""
        if self.state is None:
            raise RuntimeError("init_video() must be called before add_seed().")

        if mask_bool_hw.ndim != 2:
            raise ValueError(f"Expected 2D mask [H, W], got {tuple(mask_bool_hw.shape)}")

        mask = mask_bool_hw.bool().to(self.device).float()
        self.predictor.add_new_mask(
            self.state,
            frame_idx=int(frame_idx),
            obj_id=int(obj_id),
            mask=mask,
        )

    def propagate(
        self,
        start_frame_idx: int,
        length: int,
        reverse: bool = False,
    ) -> Dict[int, Dict[int, np.ndarray]]:
        """Propagate seeded masks across up to `length` frames forward or backward.

        Returns:
            Mapping `segments[local_frame_idx][obj_id] -> bool[H, W]`.
        """
        if self.state is None:
            raise RuntimeError("init_video() must be called before propagate().")

        segments: Dict[int, Dict[int, np.ndarray]] = {}

        with torch.inference_mode():
            for (
                out_frame_idx,
                out_obj_ids,
                _low_res,
                out_video_res_masks,
                _obj_scores,
            ) in self.predictor.propagate_in_video(
                self.state,
                start_frame_idx=int(start_frame_idx),
                max_frame_num_to_track=int(length),
                reverse=bool(reverse),
                propagate_preflight=True,
            ):
                t = int(out_frame_idx)

                if isinstance(out_video_res_masks, torch.Tensor):
                    masks = out_video_res_masks.detach()
                    if masks.ndim == 4 and masks.shape[1] == 1:
                        masks = masks[:, 0]
                    masks = (masks > 0.0).bool().cpu().numpy()
                else:
                    masks = np.asarray(out_video_res_masks)
                    if masks.ndim == 4 and masks.shape[1] == 1:
                        masks = masks[:, 0]
                    masks = masks > 0

                segments[t] = {}
                for j, obj_id in enumerate(out_obj_ids):
                    segments[t][int(obj_id)] = masks[j].astype(bool)

        return segments


def build_sam3_video_tracker(device: str = "cuda") -> Sam3VideoTracker:
    """Instantiate the frozen SAM3 video tracker model."""
    from sam3.model_builder import build_sam3_video_model

    sam3_video_model = build_sam3_video_model()
    predictor = sam3_video_model.tracker
    predictor.backbone = sam3_video_model.detector.backbone

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return Sam3VideoTracker(predictor=predictor, device=device)


# =========================================================
# Local Bidirectional Window Propagation
# =========================================================


def track_mask_bidirectional(
    tracker: Sam3VideoTracker,
    video_path: str | Path,
    anchor_frame_idx: int,
    anchor_mask: torch.Tensor,
    window_size: int,
    num_frames_total: int,
    obj_id: int = 1,
    window_already_loaded: bool = False,
    loaded_start_frame: int | None = None,
    loaded_end_frame_exclusive: int | None = None,
) -> Dict[int, Dict[int, np.ndarray]]:
    """Propagate an anchor mask `window_size` (`w`) frames backward and forward.

    Returns:
        Mapping `merged_segments[global_frame_idx][obj_id] -> bool[H, W]`.
    """
    if not window_already_loaded:
        left_len = min(window_size, anchor_frame_idx)
        right_len = min(window_size, num_frames_total - 1 - anchor_frame_idx)

        start_frame = anchor_frame_idx - left_len
        end_frame_exclusive = anchor_frame_idx + right_len + 1

        tracker.init_video(
            video_path,
            start_frame=start_frame,
            end_frame=end_frame_exclusive,
        )
    else:
        if loaded_start_frame is None or loaded_end_frame_exclusive is None:
            raise ValueError(
                "When window_already_loaded=True, loaded_start_frame and "
                "loaded_end_frame_exclusive must both be specified."
            )

        start_frame = int(loaded_start_frame)
        end_frame_exclusive = int(loaded_end_frame_exclusive)

        left_len = anchor_frame_idx - start_frame
        right_len = (end_frame_exclusive - 1) - anchor_frame_idx

    anchor_local_idx = anchor_frame_idx - start_frame
    merged_segments: Dict[int, Dict[int, np.ndarray]] = {}

    # Forward pass: [anchor_frame_idx .. anchor_frame_idx + right_len]
    tracker.reset()
    tracker.add_seed(anchor_local_idx, obj_id, anchor_mask)
    forward_segments = tracker.propagate(
        start_frame_idx=anchor_local_idx,
        length=right_len + 1,
        reverse=False,
    )
    for local_t, objs in forward_segments.items():
        merged_segments[start_frame + local_t] = objs

    # Backward pass: [anchor_frame_idx - left_len .. anchor_frame_idx]
    tracker.reset()
    tracker.add_seed(anchor_local_idx, obj_id, anchor_mask)
    backward_segments = tracker.propagate(
        start_frame_idx=anchor_local_idx,
        length=left_len + 1,
        reverse=True,
    )
    for local_t, objs in backward_segments.items():
        merged_segments[start_frame + local_t] = objs

    return merged_segments


# =========================================================
# Per-Frame 'Thing' Object Extraction
# =========================================================


def get_raw_instance_ids_from_panoptic_map(panoptic_map: PanopticMap) -> np.ndarray:
    """Return per-frame raw instance IDs from channel A (`0` = crowd/stuff/ignore)."""
    return panoptic_map.data[:, :, 3].astype(np.int32)


def extract_thing_objects_from_frame(
    panoptic_map: PanopticMap,
    frame_idx: int,
    class_id: int,
) -> list[dict[str, Any]]:
    """Extract all trackable 'thing' instance masks of `class_id` from a single frame.

    Pixels with `raw_instance_id == 0` in the alpha channel correspond to crowd/stuff
    regions and are excluded from instance tracking.
    """
    masks = panoptic_map.get_semantic_masks(class_id)
    raw_instance_ids = get_raw_instance_ids_from_panoptic_map(panoptic_map)

    objects: list[dict[str, Any]] = []
    for raw_instance_id, mask in enumerate(masks, start=1):
        mask_np = np.asarray(mask, dtype=bool)
        if mask_np.ndim != 2:
            raise ValueError(
                f"Expected 2D mask, got {mask_np.shape} "
                f"(frame_idx={frame_idx}, class_id={class_id}, raw_instance_id={raw_instance_id})"
            )

        mask_np = mask_np & (raw_instance_ids > 0)
        area = int(mask_np.sum())
        if area <= 0:
            continue

        objects.append(
            {
                "frame_idx": int(frame_idx),
                "class_id": int(class_id),
                "instance_local_idx": int(raw_instance_id),
                "mask": mask_np,
                "area": area,
                "track_id": None,
                "expanded": False,
                "assigned_iou": -1.0,
                "assigned_by_track": None,
            }
        )

    return objects


def extract_all_thing_objects_from_frame(
    panoptic_map: PanopticMap,
    frame_idx: int,
    thing_class_ids: set[int],
) -> list[dict[str, Any]]:
    """Extract all trackable 'thing' instances across `thing_class_ids` for one frame."""
    all_objects: list[dict[str, Any]] = []
    for class_id in panoptic_map.semantic_ids:
        if int(class_id) not in thing_class_ids:
            continue
        all_objects.extend(
            extract_thing_objects_from_frame(
                panoptic_map=panoptic_map,
                frame_idx=frame_idx,
                class_id=int(class_id),
            )
        )
    return all_objects


def build_frame_objects(
    loaded_panoptic_maps: list[PanopticMap],
    thing_class_ids: set[int],
) -> dict[int, list[dict[str, Any]]]:
    """Index trackable 'thing' objects per frame across an entire sequence."""
    frame_objects: dict[int, list[dict[str, Any]]] = {}
    for frame_idx, panoptic_map in enumerate(loaded_panoptic_maps):
        frame_objects[frame_idx] = extract_all_thing_objects_from_frame(
            panoptic_map=panoptic_map,
            frame_idx=frame_idx,
            thing_class_ids=thing_class_ids,
        )
    return frame_objects


def find_object_in_frame(
    frame_objects: dict[int, list[dict[str, Any]]],
    frame_idx: int,
    class_id: int,
    instance_local_idx: int,
) -> dict[str, Any] | None:
    """Look up a specific object entry by `(frame_idx, class_id, instance_local_idx)`."""
    for obj in frame_objects.get(frame_idx, []):
        if (
            obj["class_id"] == int(class_id)
            and obj["instance_local_idx"] == int(instance_local_idx)
        ):
            return obj
    return None


# =========================================================
# IoU Verification & Greedy Tracklet Chaining
# =========================================================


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


def match_propagated_mask_to_objects(
    propagated_mask: np.ndarray,
    objects: list[dict[str, Any]],
    min_iou: float = 0.1,
    only_unassigned: bool = True,
) -> dict[str, Any] | None:
    """Select the highest-IoU candidate object exceeding `min_iou` (`tau_st`, Eq. 3)."""
    propagated_mask = np.asarray(propagated_mask, dtype=bool)

    best_obj = None
    best_iou = -1.0

    for obj in objects:
        if only_unassigned and obj["track_id"] is not None:
            continue

        iou = compute_iou(propagated_mask, obj["mask"])
        if iou > best_iou:
            best_iou = iou
            best_obj = obj

    if best_obj is None or best_iou < min_iou:
        return None

    return {
        "matched_object": best_obj,
        "best_iou": float(best_iou),
    }


def score_propagated_mask_against_objects(
    propagated_mask: np.ndarray,
    objects: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Score all candidate objects by IoU with `propagated_mask` in descending order."""
    scored = [
        {"object": obj, "iou": float(compute_iou(propagated_mask, obj["mask"]))}
        for obj in objects
    ]
    scored.sort(key=lambda x: x["iou"], reverse=True)
    return scored


def clear_track_assignment_from_object(obj: dict[str, Any]) -> None:
    """Reset track assignment metadata on a superseded object."""
    obj["track_id"] = None
    obj["assigned_iou"] = -1.0
    obj["assigned_by_track"] = None
    obj["expanded"] = False


def assign_global_track_from_anchor(
    tracker: Sam3VideoTracker,
    video_path: str | Path,
    loaded_panoptic_maps: list[PanopticMap],
    frame_objects: dict[int, list[dict[str, Any]]],
    anchor_obj: dict[str, Any],
    window_size: int,
    num_frames_total: int,
    global_track_id: int,
    min_iou: float = 0.1,
    tracker_obj_id: int = 1,
) -> dict[str, Any]:
    """Expand a tracklet from `anchor_obj` via chained bidirectional window propagation.

    Conflicts across overlapping propagation windows are resolved deterministically
    by keeping the assignment with the highest propagated-anchor IoU (Section 3.2).
    """
    class_id = anchor_obj["class_id"]
    anchor_obj["track_id"] = int(global_track_id)

    track_debug: dict[str, Any] = {
        "track_id": int(global_track_id),
        "class_id": int(class_id),
        "anchor_frame_idx": int(anchor_obj["frame_idx"]),
        "anchor_instance_local_idx": int(anchor_obj["instance_local_idx"]),
        "matches": {},
    }

    queue = [anchor_obj]

    while queue:
        seed_obj = queue.pop(0)
        if seed_obj["expanded"]:
            continue
        seed_obj["expanded"] = True

        seed_frame_idx = int(seed_obj["frame_idx"])
        seed_mask = torch.from_numpy(seed_obj["mask"]).bool()

        segments = track_mask_bidirectional(
            tracker=tracker,
            video_path=video_path,
            anchor_frame_idx=seed_frame_idx,
            anchor_mask=seed_mask,
            window_size=window_size,
            num_frames_total=num_frames_total,
            obj_id=tracker_obj_id,
        )

        for frame_idx in sorted(segments.keys()):
            if tracker_obj_id not in segments[frame_idx]:
                continue

            propagated_mask = np.asarray(segments[frame_idx][tracker_obj_id], dtype=bool)

            # In the initial anchor frame, bind directly to the seed object itself
            if frame_idx == seed_frame_idx and frame_idx == track_debug["anchor_frame_idx"]:
                seed_obj["track_id"] = int(global_track_id)
                seed_obj["assigned_by_track"] = int(global_track_id)

                if int(frame_idx) not in track_debug["matches"]:
                    seed_obj["assigned_iou"] = 1.0
                    track_debug["matches"][int(frame_idx)] = {
                        "instance_local_idx": int(seed_obj["instance_local_idx"]),
                        "match_iou": 1.0,
                        "mask": seed_obj["mask"],
                        "propagated_mask": propagated_mask,
                    }
                continue

            target_objects = [
                obj for obj in frame_objects.get(frame_idx, []) if obj["class_id"] == class_id
            ]
            candidate_objects = [
                obj
                for obj in target_objects
                if obj["track_id"] is None or obj["track_id"] == int(global_track_id)
            ]

            match = match_propagated_mask_to_objects(
                propagated_mask=propagated_mask,
                objects=candidate_objects,
                min_iou=min_iou,
                only_unassigned=False,
            )
            if match is None:
                continue

            matched_obj = match["matched_object"]
            new_iou = float(match["best_iou"])

            # Rule 1: At most one object per (track_id, frame_idx); highest IoU wins
            existing_match = track_debug["matches"].get(int(frame_idx), None)
            if existing_match is not None:
                existing_iou = float(existing_match["match_iou"])
                if new_iou <= existing_iou:
                    continue

                old_obj = find_object_in_frame(
                    frame_objects=frame_objects,
                    frame_idx=int(frame_idx),
                    class_id=int(class_id),
                    instance_local_idx=int(existing_match["instance_local_idx"]),
                )
                if old_obj is not None and old_obj is not matched_obj:
                    clear_track_assignment_from_object(old_obj)

            # Rule 2: Reassign an object from another track only if the new IoU is strictly higher
            current_track_id = matched_obj["track_id"]
            current_best_iou = float(matched_obj["assigned_iou"])

            if current_track_id is None:
                matched_obj["track_id"] = int(global_track_id)
                matched_obj["assigned_iou"] = new_iou
                matched_obj["assigned_by_track"] = int(global_track_id)
            elif current_track_id == int(global_track_id):
                if new_iou > current_best_iou:
                    matched_obj["assigned_iou"] = new_iou
                    matched_obj["assigned_by_track"] = int(global_track_id)
            else:
                if new_iou <= current_best_iou:
                    continue
                matched_obj["track_id"] = int(global_track_id)
                matched_obj["assigned_iou"] = new_iou
                matched_obj["assigned_by_track"] = int(global_track_id)
                matched_obj["expanded"] = False

            track_debug["matches"][int(frame_idx)] = {
                "instance_local_idx": int(matched_obj["instance_local_idx"]),
                "match_iou": float(match["best_iou"]),
                "mask": matched_obj["mask"],
                "propagated_mask": propagated_mask,
            }

            if not matched_obj["expanded"]:
                queue.append(matched_obj)

    return track_debug


def run_global_tracking(
    tracker: Sam3VideoTracker,
    video_path: str | Path,
    loaded_panoptic_maps: list[PanopticMap],
    frame_objects: dict[int, list[dict[str, Any]]],
    window_size: int,
    num_frames_total: int,
    min_iou: float = 0.1,
    start_track_id: int = 1,
) -> list[dict[str, Any]]:
    """Greedily iterate through all frames and chain unassigned instances into tracklets."""
    all_tracks: list[dict[str, Any]] = []
    next_track_id = int(start_track_id)

    for frame_idx in range(len(loaded_panoptic_maps)):
        for obj in frame_objects.get(frame_idx, []):
            if obj["track_id"] is not None:
                continue

            track_debug = assign_global_track_from_anchor(
                tracker=tracker,
                video_path=video_path,
                loaded_panoptic_maps=loaded_panoptic_maps,
                frame_objects=frame_objects,
                anchor_obj=obj,
                window_size=window_size,
                num_frames_total=num_frames_total,
                global_track_id=next_track_id,
                min_iou=min_iou,
                tracker_obj_id=1,
            )
            all_tracks.append(track_debug)
            next_track_id += 1

    return all_tracks


# =========================================================
# Debugging & Visualization Utilities
# =========================================================


def show_two_masks_on_image(
    image_path: str | Path,
    mask_a: np.ndarray,
    mask_b: np.ndarray,
    title: str = "",
) -> None:
    """Overlay two boolean masks (e.g., propagated vs. semantic mask) on an RGB frame."""
    img = np.array(Image.open(image_path).convert("RGB"))
    plt.figure(figsize=(10, 6))
    plt.imshow(img)
    plt.imshow(np.asarray(mask_a, dtype=bool), alpha=0.4, cmap="Blues")
    plt.imshow(np.asarray(mask_b, dtype=bool), alpha=0.4, cmap="Reds")
    plt.title(title)
    plt.axis("off")
    plt.show()


def visualize_track(image_paths: Sequence[Path], track: dict[str, Any]) -> None:
    """Visualize every matched frame of a short-term tracklet."""
    for frame_idx in sorted(track["matches"].keys()):
        match_info = track["matches"][frame_idx]
        show_two_masks_on_image(
            image_paths[frame_idx],
            match_info["propagated_mask"],
            match_info["mask"],
            title=(
                f"Track {track['track_id']} | Frame {frame_idx} | "
                f"local_idx={match_info['instance_local_idx']} | "
                f"Match-IoU={match_info['match_iou']:.3f}"
            ),
        )


# =========================================================
# Writing Tracked Panoptic Maps
# =========================================================


def clone_panoptic_map(pm: PanopticMap) -> PanopticMap:
    """Return a deep copy of a `PanopticMap`."""
    return PanopticMap(
        height=pm.data.shape[0],
        width=pm.data.shape[1],
        data=pm.data.copy(),
        raw_instance_counts=defaultdict(int, dict(pm.raw_instance_counts)),
        semantic_ids=set(pm.semantic_ids),
        void_id=pm.void_id,
    )


def write_global_track_ids_to_panoptic_maps(
    loaded_panoptic_maps: list[PanopticMap],
    frame_objects: dict[int, list[dict[str, Any]]],
    thing_class_ids: set[int],
) -> list[PanopticMap]:
    """Encode short-term `track_id`s into the 16-bit G/B instance channels of `PanopticMap`s."""
    output_maps = [clone_panoptic_map(pm) for pm in loaded_panoptic_maps]

    for frame_idx, objects in frame_objects.items():
        pm = output_maps[frame_idx]

        for obj in objects:
            class_id = int(obj["class_id"])
            if class_id not in thing_class_ids:
                continue

            track_id = obj["track_id"]
            if track_id is None:
                continue

            mask = np.asarray(obj["mask"], dtype=bool)
            semantic_mask = pm.data[:, :, 0] == class_id
            final_mask = mask & semantic_mask
            if final_mask.sum() == 0:
                continue

            pm.set_instance_by_mask(final_mask, int(track_id))

    return output_maps


def save_panoptic_maps_as_npz(
    panoptic_maps: list[PanopticMap],
    output_dir: Path,
    frame_stems: Sequence[str] | None = None,
) -> None:
    """Save a sequence of `PanopticMap` objects as compressed `.npz` archives."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for frame_idx, pm in enumerate(panoptic_maps):
        stem = frame_stems[frame_idx] if frame_stems is not None else f"{frame_idx:06d}"
        pm.save(output_dir / f"{stem}.npz")


# =========================================================
# Main Entry Point
# =========================================================


def run_short_term_tracking(
    sequence: str,
    semantic_root: str | Path,
    images_root: str | Path,
    short_term_root: str | Path,
    window_size: int = 5,
    min_iou: float = 0.6,
    device: str = "cuda",
    thing_class_ids: set[int] | None = None,
    tracker: Sam3VideoTracker | None = None,
    dataset: str = "kitti_step",
) -> None:
    """Run Stage 2 (Short-Term Instance Tracking) on a single sequence.

    Args:
        sequence: Sequence identifier (e.g., `'val/0002'` or `'val/1029_OPfjoAQxvcQ'`).
        semantic_root: Directory containing Stage 1 `.npz` semantic panoptic maps.
        images_root: Root directory containing RGB sequence frames.
        short_term_root: Output root directory for short-term tracked `.npz` maps.
        window_size: Local bidirectional propagation half-window `w` (`[t - w, t + w]`).
        min_iou: Verification IoU threshold `tau_st` (Eq. 3).
        device: Compute device for the SAM3 video tracker (default: `'cuda'`).
        thing_class_ids: Optional set of trackable semantic IDs (derived from `dataset` if `None`).
        tracker: Optional pre-built `Sam3VideoTracker` instance to reuse across sequences.
        dataset: Target dataset taxonomy (`'kitti_step'` or `'vipseg'`).
    """
    void_id = get_void_semantic_id(dataset)
    semantic_seq_dir = Path(semantic_root) / sequence
    npz_paths = sorted(semantic_seq_dir.glob("*.npz"))
    frame_stems = [p.stem for p in npz_paths]
    loaded_panoptic_maps = load_panoptic_maps(sequence, semantic_root, void_id=void_id)

    video_path = resolve_sequence_dir(images_root, sequence)
    image_paths = list_image_paths(video_path)
    num_frames_total = len(image_paths)

    if num_frames_total == 0:
        raise FileNotFoundError(f"No images found in {video_path}")

    owns_tracker = tracker is None
    if tracker is None:
        tracker = build_sam3_video_tracker(device=device)

    active_thing_ids = (
        thing_class_ids if thing_class_ids is not None else get_thing_class_ids(dataset)
    )

    frame_objects = build_frame_objects(
        loaded_panoptic_maps=loaded_panoptic_maps,
        thing_class_ids=active_thing_ids,
    )

    run_global_tracking(
        tracker=tracker,
        video_path=video_path,
        loaded_panoptic_maps=loaded_panoptic_maps,
        frame_objects=frame_objects,
        window_size=window_size,
        num_frames_total=num_frames_total,
        min_iou=min_iou,
        start_track_id=1,
    )

    tracked_panoptic_maps = write_global_track_ids_to_panoptic_maps(
        loaded_panoptic_maps=loaded_panoptic_maps,
        frame_objects=frame_objects,
        thing_class_ids=active_thing_ids,
    )

    save_panoptic_maps_as_npz(
        panoptic_maps=tracked_panoptic_maps,
        output_dir=Path(short_term_root) / sequence,
        frame_stems=frame_stems,
    )

    if owns_tracker:
        del tracker
