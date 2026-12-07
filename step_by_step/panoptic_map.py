"""32-bit RGBA panoptic map container supporting KITTI-STEP (void=255) and VIPSeg (void=124)."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

EXPLICIT_VOID_RAW_ID = 4
VOID_SEMANTIC_ID = 255
VIPSEG_VOID_SEMANTIC_ID = 124


class PanopticMap:
    """Per-frame panoptic segmentation map stored as a 4-channel `uint8` array.

    Channel layout (little-endian `uint32` view `0xAABBGGRR`):
      - `R` (bits 0..7):   Semantic class ID (`void_id`: `255` for KITTI-STEP, `124` for VIPSeg).
      - `G` (bits 8..15):  Global track/instance ID high byte (`instance_id // 256`, `0` for stuff).
      - `B` (bits 16..23): Global track/instance ID low byte  (`instance_id % 256`, `0` for stuff).
      - `A` (bits 24..31): Per-frame raw instance index (`1..N` for trackable instances,
                           `0` for stuff/crowd/transient void, `4` for explicitly predicted void).
    """

    def __init__(
        self,
        height: int,
        width: int,
        data: np.ndarray | None = None,
        raw_instance_counts: dict[int, int] | None = None,
        semantic_ids: set[int] | None = None,
        void_id: int = VOID_SEMANTIC_ID,
    ) -> None:
        self.void_id = int(void_id)
        self.data = (
            data
            if data is not None
            else np.full((height, width, 4), [self.void_id, 0, 0, 0], dtype=np.uint8)
        )
        self.view = self.data.view(np.uint32).reshape(height, width)

        self.raw_instance_counts: defaultdict[int, int] = (
            defaultdict(int, raw_instance_counts)
            if raw_instance_counts is not None
            else defaultdict(int)
        )
        self.semantic_ids: set[int] = set(semantic_ids) if semantic_ids else set()

    @classmethod
    def create(
        cls,
        path: str | Path,
        void_id: int = VOID_SEMANTIC_ID,
    ) -> tuple[PanopticMap, Image.Image]:
        """Open an input RGB frame and allocate an empty (`void_id`-initialized) `PanopticMap`."""
        image = Image.open(path)
        width, height = image.size
        return cls(height, width, void_id=void_id), image

    @classmethod
    def load_gt(
        cls,
        gt_path: str | Path,
        void_id: int = VOID_SEMANTIC_ID,
    ) -> PanopticMap:
        """Load a ground-truth STEP-encoded PNG panoptic map."""
        img = Image.open(gt_path).convert("RGBA")
        data = np.array(img, dtype=np.uint8)
        height, width, _ = data.shape

        semantic_ids = set(np.unique(data[:, :, 0]).tolist())

        g_channel = data[:, :, 1].astype(np.uint32)
        b_channel = data[:, :, 2].astype(np.uint32)
        instance_ids = (g_channel << 8) | b_channel
        semantic_map = data[:, :, 0]

        raw_instance_counts: defaultdict[int, int] = defaultdict(int)
        sem_inst_stacked = np.stack((semantic_map, instance_ids), axis=-1).reshape(-1, 2)
        unique_pairs = np.unique(sem_inst_stacked, axis=0)

        for sem_id, inst_id in unique_pairs:
            if inst_id > 0:
                raw_instance_counts[int(sem_id)] += 1

        return cls(
            height=height,
            width=width,
            data=data,
            raw_instance_counts=raw_instance_counts,
            semantic_ids=semantic_ids,
            void_id=void_id,
        )

    def increment_raw_instance_count(self, semantic_id: int) -> int:
        """Increment and return the 1-based per-frame raw instance counter for `semantic_id`."""
        self.raw_instance_counts[semantic_id] += 1
        return self.raw_instance_counts[semantic_id]

    # --- Semantic ID Methods ---

    def add_semantic_mask(
        self, mask: np.ndarray, semantic_id: int, is_instance: bool = False
    ) -> None:
        """Assign `semantic_id` (and a per-frame raw instance ID if `is_instance`) to `mask` pixels."""
        if not np.any(mask):
            return
        raw_instance_id = self.increment_raw_instance_count(semantic_id) if is_instance else 0
        set_val = ((raw_instance_id & 0xFF) << 24) | (semantic_id & 0xFF)
        self.view[mask] = (self.view[mask] & 0x00FFFF00) | set_val
        self.semantic_ids.add(int(semantic_id))

    def add_explicit_void(self, mask: np.ndarray) -> None:
        """Mark `mask` pixels as explicitly predicted `'void'` (distinct from unallocated gaps)."""
        if not np.any(mask):
            return
        set_val = ((EXPLICIT_VOID_RAW_ID & 0xFF) << 24) | (self.void_id & 0xFF)
        self.view[mask] = (self.view[mask] & 0x00FFFF00) | set_val

    def get_semantic_masks(self, semantic_id: int) -> list[np.ndarray]:
        """Return boolean masks for all instances of a 'thing' class, or the single mask of a 'stuff' class."""
        if semantic_id in self.raw_instance_counts:
            return [
                (self.view & 0xFF0000FF) == (((raw_instance_id & 0xFF) << 24) | (semantic_id & 0xFF))
                for raw_instance_id in range(1, self.raw_instance_counts[semantic_id] + 1)
            ]
        return [(self.view & 0x000000FF) == (semantic_id & 0xFF)]

    def get_all_semantic_masks(self) -> list[dict[str, Any]]:
        """Return a list of dictionaries describing every semantic/instance mask in the frame."""
        masks: list[dict[str, Any]] = []
        for semantic_id in self.semantic_ids:
            for raw_instance_id, mask in enumerate(self.get_semantic_masks(semantic_id)):
                masks.append(
                    {
                        "mask": mask,
                        "semantic_id": semantic_id,
                        "raw_instance_id": raw_instance_id,
                    }
                )
        return masks

    def get_void(self) -> np.ndarray:
        """Return boolean mask of all void pixels (both transient unallocated gaps and explicit void)."""
        return (self.view & 0x000000FF) == (self.void_id & 0xFF)

    def get_explicit_void(self) -> np.ndarray:
        """Return boolean mask of pixels explicitly predicted as the `'void'` concept."""
        return (self.view & 0xFF0000FF) == (
            ((EXPLICIT_VOID_RAW_ID & 0xFF) << 24) | (self.void_id & 0xFF)
        )

    def get_regular_void(self) -> np.ndarray:
        """Return boolean mask of transient unallocated void gaps (`semantic_id=void_id, raw_id=0`)."""
        return (self.view & 0xFF0000FF) == (self.void_id & 0xFF)

    # --- Instance ID Methods ---

    def get_mask_by_ids(self, semantic_id: int, instance_id: int) -> np.ndarray:
        """Return boolean mask where both `semantic_id` and 16-bit `instance_id` match."""
        target_value = (
            ((instance_id & 0xFF) << 16)
            | (((instance_id >> 8) & 0xFF) << 8)
            | (semantic_id & 0xFF)
        )
        return (self.view & 0x00FFFFFF) == target_value

    def set_instance_by_mask(self, mask: np.ndarray, instance_id: int) -> None:
        """Write a 16-bit `instance_id` into the G (high byte) and B (low byte) channels."""
        new_bits = ((instance_id & 0xFF) << 16) | (((instance_id >> 8) & 0xFF) << 8)
        self.view[mask] = (self.view[mask] & 0xFF0000FF) | new_bits

    @property
    def rgb_image(self) -> np.ndarray:
        """Return the `H x W x 3` STEP RGB array (`[semantic_id, inst_high, inst_low]`)."""
        return self.data[:, :, :3]

    def get_labeled_visualization(
        self,
        classes_dict: dict[str, dict[str, Any]],
        draw_text: bool = True,
        distinguish_raw_instances: bool = False,
    ) -> Image.Image:
        """Render a human-readable colorized PIL image with optional class and track labels."""
        rng = np.random.RandomState(42)
        max_label = max(max(v["label"] for v in classes_dict.values()) + 1, self.void_id + 1, 256)
        semantic_palette = rng.randint(60, 255, (max_label, 3), dtype=np.uint8)
        semantic_palette[self.void_id] = [255, 0, 0]

        semantic_ids = self.view & 0xFF
        color_map = semantic_palette[semantic_ids]
        vis_pil = Image.fromarray(color_map, mode="RGB").convert("RGBA")
        draw = ImageDraw.Draw(vis_pil)

        label_to_info = {v["label"]: (k, v["track_instance"]) for k, v in classes_dict.items()}
        bit_mask = 0xFFFFFFFF if distinguish_raw_instances else 0x00FFFFFF
        unique_packed_ids = np.unique(self.view & bit_mask)

        for packed_id in unique_packed_ids:
            sem_id = int(packed_id & 0xFF)
            inst_high = int((packed_id >> 8) & 0xFF)
            inst_low = int((packed_id >> 16) & 0xFF)
            inst_id = (inst_high * 256) + inst_low
            raw_inst_id = int((packed_id >> 24) & 0xFF)

            if sem_id == self.void_id or sem_id not in label_to_info:
                continue

            class_name, track_inst = label_to_info[sem_id]
            if track_inst:
                display_text = (
                    f"{class_name}_{inst_id}_({raw_inst_id})"
                    if distinguish_raw_instances
                    else f"{class_name}_{inst_id}"
                )
            else:
                display_text = class_name

            mask = (self.view & bit_mask) == packed_id
            coords = np.argwhere(mask)
            if len(coords) == 0:
                continue
            y_mid, x_mid = np.median(coords, axis=0).astype(int)
            if draw_text:
                for dx, dy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
                    draw.text((int(x_mid + dx), int(y_mid + dy)), display_text, fill="black")
                draw.text((int(x_mid), int(y_mid)), display_text, fill="white")

        return vis_pil.convert("RGB")

    def get_labeled_thing_visualization(
        self,
        classes_dict: dict[str, dict[str, Any]] | None = None,
        image: Image.Image | np.ndarray | None = None,
        mode: str = "instance",
        palette: dict[int, list[int]] | None = None,
    ) -> Image.Image:
        """Render a fast LUT-based instance or semantic overlay with persistent cross-frame colors.

        Args:
            classes_dict: Optional class dictionary (used to resolve `void_id` if provided).
            image: Optional background RGB image (`PIL.Image` or `np.ndarray`) for alpha-blending.
            mode: `'instance'` (color uniquely by 16-bit track ID) or `'semantic'` (color by class ID).
            palette: Optional mutable `{id: [R, G, B]}` dictionary shared across frames to keep
                colors temporally consistent across a video sequence.
        """
        if mode not in ("instance", "semantic"):
            raise ValueError(f"mode must be 'instance' or 'semantic', got '{mode}'")

        del classes_dict  # Retained for API compatibility
        if palette is None:
            palette = {}

        sem_ids_map = self.view & 0xFF
        if mode == "semantic":
            target_ids_map = sem_ids_map
            ignore_val = self.void_id
        else:
            inst_high = ((self.view & 0x00FFFFFF) >> 8) & 0xFF
            inst_low = ((self.view & 0x00FFFFFF) >> 16) & 0xFF
            target_ids_map = (inst_high * 256) + inst_low
            ignore_val = 0

        unique_targets = np.unique(target_ids_map)

        new_ids = [int(tid) for tid in unique_targets if int(tid) not in palette]
        if new_ids:
            rng = np.random.RandomState(42)
            for tid in new_ids:
                if tid == ignore_val or (mode == "instance" and tid == 0):
                    palette[tid] = [0, 0, 0]
                else:
                    palette[tid] = rng.randint(60, 255, 3, dtype=np.uint8).tolist()

        max_id = int(unique_targets.max()) if unique_targets.size > 0 else 0
        lut = np.zeros((max_id + 1, 3), dtype=np.uint8)
        for tid in unique_targets:
            lut[int(tid)] = palette[int(tid)]

        color_map = lut[target_ids_map]

        if image is not None:
            if isinstance(image, np.ndarray):
                base_image = Image.fromarray(image).convert("RGBA")
            else:
                base_image = image.convert("RGBA")
        else:
            base_image = Image.fromarray(color_map, mode="RGB").convert("RGBA")

        overlay = Image.fromarray(color_map, mode="RGB").convert("RGBA")
        overlay.putalpha(160)

        vis_pil = Image.alpha_composite(base_image, overlay)
        return vis_pil.convert("RGB")

    def save(self, path: str | Path) -> None:
        """Save compressed `.npz` panoptic map with metadata (including `void_id`)."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        metadata = {
            "raw_instance_counts": dict(self.raw_instance_counts),
            "semantic_ids": list(self.semantic_ids),
            "void_id": int(self.void_id),
        }
        np.savez_compressed(out_path, data=self.data, metadata=metadata)

    def save_as_png(self, path: str | Path) -> None:
        """Export standard 3-channel STEP RGB `.png` panoptic map."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(self.data[:, :, :3], mode="RGB").save(out_path)

    @classmethod
    def load(cls, path: str | Path, void_id: int | None = None) -> PanopticMap:
        """Load a `PanopticMap` from a `.npz` archive created by `save()`."""
        with np.load(path, allow_pickle=True) as loader:
            data = loader["data"]
            metadata = loader["metadata"].item() if "metadata" in loader else {}
            raw_instance_counts = metadata.get("raw_instance_counts", {})
            semantic_ids = set(metadata.get("semantic_ids", np.unique(data[:, :, 0]).tolist()))

            if void_id is not None:
                resolved_void_id = int(void_id)
            elif "void_id" in metadata:
                resolved_void_id = int(metadata["void_id"])
            else:
                # Backwards-compatible fallback for archives saved without `void_id` metadata
                present_sem_ids = set(np.unique(data[:, :, 0]).tolist())
                if VIPSEG_VOID_SEMANTIC_ID in present_sem_ids and VOID_SEMANTIC_ID not in present_sem_ids:
                    resolved_void_id = VIPSEG_VOID_SEMANTIC_ID
                else:
                    resolved_void_id = VOID_SEMANTIC_ID

            height, width = data.shape[:2]
            return cls(
                height,
                width,
                data=data,
                raw_instance_counts=raw_instance_counts,
                semantic_ids=semantic_ids,
                void_id=resolved_void_id,
            )
