"""Stage 1 (SAM3 Exhaustive Semantic Segmentation) and Stage 4 (Superpixel Void Filling).

Implements:
  - Exhaustive concept prompting and confidence-ordered overlap resolution (Section 3.1.2).
  - Superpixel oversegmentation (HHTS, ETPS, SEEDS, SLIC) and void refinement (Section 3.4).
  - Seamless support for both KITTI-STEP (19 classes, void=255) and VIPSeg (124 classes, void=124).
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from step_by_step.panoptic_map import PanopticMap
from step_by_step.semantics import (
    get_classes,
    get_prompts,
    get_thing_class_ids,
    get_void_semantic_id,
    normalize_dataset_name,
)
from step_by_step.sequence import get_sequence_image_paths, resolve_sequence_dir


def get_mask_for_panoptic_map(
    panoptic_map: PanopticMap,
    mask: np.ndarray,
    min_fill_ratio: float = 0.75,
) -> np.ndarray:
    """Apply the fill-ratio criterion (Eq. 1) against currently unallocated void pixels.

    A candidate mask `m_{c,j}` is accepted into the frame map if at least `min_fill_ratio`
    (`tau_f`) of its original geometry lies inside the remaining unallocated region `M_void`.
    """
    void = panoptic_map.get_void()
    total = int(mask.sum())
    if total == 0:
        return np.zeros_like(mask, dtype=bool)

    free = int((mask & void).sum())
    fill_ratio = float(free) / float(total)
    if fill_ratio >= min_fill_ratio:
        return mask & void
    return np.zeros_like(mask, dtype=bool)


def segment_semantic(
    sequence: str,
    images_root: str | Path,
    output_root: str | Path,
    image_processor=None,
    checkpoint_path: str | Path | None = None,
    prompt_confidence: float = 0.3,
    include_void: bool = False,
    include_crowd: bool = True,
    min_fill_ratio: float = 0.75,
    write_visualization: bool = False,
    dataset: str = "kitti_step",
) -> None:
    """Run exhaustive SAM3 prompting and deterministic overlap resolution on a sequence.

    Args:
        sequence: Sequence identifier (e.g., `'val/0002'` or `'val/1029_OPfjoAQxvcQ'`).
        images_root: Root directory containing input RGB frames.
        output_root: Output root directory where `.npz` panoptic maps will be saved.
        image_processor: Pre-initialized `Sam3Processor` (reused across sequences if provided).
        checkpoint_path: Optional fine-tuned SAM3 detector checkpoint path. Downloads default
            HuggingFace weights if both `image_processor` and `checkpoint_path` are `None`.
        prompt_confidence: Global confidence threshold `sigma` (`sc,j >= sigma`).
        include_void: Include explicit `'void'` text prompt (`C_void`).
        include_crowd: Include `'<thing> crowd'` prompts (`C_crowd`).
        min_fill_ratio: Overlap resolution fill-ratio threshold `tau_f` (Eq. 1).
        write_visualization: If True, save colorized PNG previews alongside `.npz` files.
        dataset: Target dataset taxonomy (`'kitti_step'` or `'vipseg'`).
    """
    ds = normalize_dataset_name(dataset)
    void_id = get_void_semantic_id(ds)
    images_root = Path(images_root)
    output_root = Path(output_root)

    if image_processor is None:
        from sam3.model_builder import download_ckpt_from_hf
        from step_by_step.model_builder import get_image_processor

        if checkpoint_path is None:
            checkpoint_path = download_ckpt_from_hf()
        image_processor = get_image_processor(checkpoint_path=checkpoint_path)

    classes = get_classes(dataset=ds) if write_visualization else None
    prompts = get_prompts(
        confidence=prompt_confidence,
        include_void=include_void,
        include_crowd=include_crowd,
        dataset=ds,
    )
    output_dir = output_root / sequence
    output_dir.mkdir(parents=True, exist_ok=True)

    seq_img_dir = resolve_sequence_dir(images_root, sequence)
    for sequence_image_path in tqdm(
        get_sequence_image_paths(seq_img_dir),
        desc=f"Segmenting {sequence}",
    ):
        output_path = output_dir / f"{sequence_image_path.stem}.npz"
        if output_path.exists():
            continue

        panoptic_map, image = PanopticMap.create(path=sequence_image_path, void_id=void_id)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            state = image_processor.set_image(image)

            prompted_masks = []
            for prompt in prompts:
                image_processor.set_confidence_threshold(prompt["prompt_confidence"])
                state = image_processor.set_text_prompt(state=state, prompt=prompt["prompt_text"])

                masks_t = state.get("masks", None)
                if masks_t is None:
                    image_processor.reset_all_prompts(state)
                    continue
                masks = (masks_t > 0)[:, 0].to(torch.uint8).cpu().numpy().astype(bool)
                del masks_t

                scores_t = state.get("scores", None)
                if scores_t is None:
                    image_processor.reset_all_prompts(state)
                    continue
                scores = scores_t.detach().to(dtype=torch.float32).cpu().numpy()
                del scores_t

                for mask, score in zip(masks, scores):
                    prompted_masks.append(
                        {
                            "mask": mask,
                            "score": float(score),
                            "label": int(prompt["label"]),
                            "track_instance": bool(prompt["track_instance"]),
                        }
                    )

                image_processor.reset_all_prompts(state)

            prompted_masks.sort(key=lambda x: x["score"], reverse=True)
            for prompted_mask in prompted_masks:
                accepted_mask = get_mask_for_panoptic_map(
                    panoptic_map,
                    prompted_mask["mask"],
                    min_fill_ratio=min_fill_ratio,
                )
                if prompted_mask["label"] == void_id:
                    panoptic_map.add_explicit_void(accepted_mask)
                else:
                    panoptic_map.add_semantic_mask(
                        accepted_mask,
                        prompted_mask["label"],
                        prompted_mask["track_instance"],
                    )

            panoptic_map.save(output_path)
            if write_visualization and classes is not None:
                panoptic_map.get_labeled_visualization(
                    classes, distinguish_raw_instances=True
                ).save(f"{output_path}-vis.png")


def fill_void(
    input_panoptic_map: PanopticMap,
    segmentation: np.ndarray,
    min_coverage: float = 0.5,
    ignore_thing_classes: bool = True,
    thing_class_ids: set[int] | None = None,
    dataset: str = "kitti_step",
) -> PanopticMap:
    """Resolve transient void gaps via superpixel-guided stuff mask dilation (Section 3.4, Eq. 6).

    For each superpixel intersecting unallocated transient void (`M_void`), if a single
    dominant 'stuff' class covers at least `min_coverage` (`tau_r`) of the superpixel,
    that class is dilated across the unallocated pixels inside the superpixel.
    """
    height, width = input_panoptic_map.data.shape[:2]
    output_panoptic_map = PanopticMap(
        height,
        width,
        data=input_panoptic_map.data.copy(),
        raw_instance_counts=input_panoptic_map.raw_instance_counts.copy(),
        semantic_ids=input_panoptic_map.semantic_ids.copy(),
        void_id=input_panoptic_map.void_id,
    )

    void = input_panoptic_map.get_regular_void()
    if not np.any(void):
        return output_panoptic_map

    active_labels = np.unique(segmentation[void])
    semantic_map = input_panoptic_map.view & 0xFF
    if ignore_thing_classes:
        ignore_ids = (
            thing_class_ids
            if thing_class_ids is not None
            else get_thing_class_ids(dataset)
        )
    else:
        ignore_ids = set()

    for label in active_labels:
        sp_mask = segmentation == label
        regular_void_in_sp_mask = np.logical_and(void, sp_mask)
        allocated_in_sp_mask = np.logical_and(~void, sp_mask)

        semantics_in_sp = semantic_map[allocated_in_sp_mask]
        if ignore_ids:
            semantics_in_sp = semantics_in_sp[~np.isin(semantics_in_sp, list(ignore_ids))]

        if len(semantics_in_sp) == 0:
            continue

        unique_semantics, counts = np.unique(semantics_in_sp, return_counts=True)
        idx_max = int(np.argmax(counts))
        majority_semantic_id = int(unique_semantics[idx_max])
        highest_count = int(counts[idx_max])
        total_pixels = int(sp_mask.sum())
        best_coverage = highest_count / total_pixels

        if best_coverage < min_coverage:
            continue

        output_panoptic_map.add_semantic_mask(
            regular_void_in_sp_mask,
            majority_semantic_id,
            is_instance=False,
        )

    return output_panoptic_map


def refine_segmentation(
    sequence: str,
    input_root: str | Path,
    images_root: str | Path,
    oversegmentation_root: str | Path,
    output_root: str | Path,
    min_coverage: float = 0.5,
    ignore_thing_classes: bool = True,
    write_visualization: bool = False,
    dataset: str = "kitti_step",
) -> None:
    """Apply superpixel void refinement across all frames of a video sequence."""
    ds = normalize_dataset_name(dataset)
    void_id = get_void_semantic_id(ds)
    thing_ids = get_thing_class_ids(ds)

    input_dir = Path(input_root) / sequence
    if not input_dir.exists():
        print(f"Warning: input directory '{input_dir}' does not exist")
        return

    oversegmentation_dir = Path(oversegmentation_root) / sequence
    if not oversegmentation_dir.exists():
        print(f"Warning: oversegmentation directory '{oversegmentation_dir}' does not exist")
        return

    output_dir = Path(output_root) / sequence
    output_dir.mkdir(parents=True, exist_ok=True)

    classes = get_classes(dataset=ds) if write_visualization else None
    seq_img_dir = resolve_sequence_dir(images_root, sequence)

    for sequence_image_path in tqdm(
        get_sequence_image_paths(seq_img_dir),
        desc=f"Refining {sequence}",
    ):
        input_path = input_dir / f"{sequence_image_path.stem}.npz"
        if not input_path.exists():
            print(f"Warning: input panoptic map '{input_path}' does not exist")
            continue

        oversegmentation_path = oversegmentation_dir / f"{sequence_image_path.stem}.npz"
        if not oversegmentation_path.exists():
            print(f"Warning: oversegmentation '{oversegmentation_path}' does not exist")
            continue

        output_path = output_dir / f"{sequence_image_path.stem}.npz"
        if output_path.exists():
            continue

        input_panoptic_map = PanopticMap.load(input_path, void_id=void_id)
        with np.load(oversegmentation_path) as data:
            oversegmentation_labels = data["arr_0"]

        output_panoptic_map = fill_void(
            input_panoptic_map,
            oversegmentation_labels,
            min_coverage=min_coverage,
            ignore_thing_classes=ignore_thing_classes,
            thing_class_ids=thing_ids,
            dataset=ds,
        )

        output_panoptic_map.save(output_path)
        if write_visualization and classes is not None:
            output_panoptic_map.get_labeled_visualization(
                classes, distinguish_raw_instances=True
            ).save(f"{output_path}-vis.png")


def get_seeds_superpixels(image: Image.Image, sp_count: int) -> np.ndarray:
    """Compute SEEDS superpixels via OpenCV (`opencv-contrib-python`)."""
    if not hasattr(cv2, "ximgproc"):
        raise ImportError(
            "cv2.ximgproc is required for SEEDS superpixels. "
            "Install `opencv-contrib-python` instead of `opencv-python`."
        )
    img_bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    height, width, channels = img_bgr.shape
    seeds = cv2.ximgproc.createSuperpixelSEEDS(
        width, height, channels, int(sp_count), 4, 2, 5
    )
    img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    seeds.iterate(img_hsv, num_iterations=10)
    return seeds.getLabels()


def get_slic_superpixels(image: Image.Image, sp_count: int) -> np.ndarray:
    """Compute SLIC superpixels via OpenCV (`opencv-contrib-python`)."""
    if not hasattr(cv2, "ximgproc"):
        raise ImportError(
            "cv2.ximgproc is required for SLIC superpixels. "
            "Install `opencv-contrib-python` instead of `opencv-python`."
        )
    img_bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    img_lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)

    region_size = max(1, int(np.sqrt((img_bgr.shape[0] * img_bgr.shape[1]) / sp_count)))
    slic = cv2.ximgproc.createSuperpixelSLIC(
        img_lab,
        algorithm=cv2.ximgproc.SLIC,
        region_size=region_size,
        ruler=10.0,
    )
    slic.iterate(num_iterations=10)
    slic.enforceLabelConnectivity(min_element_size=max(1, int(region_size / 2)))
    return slic.getLabels()


def get_hhts_superpixels(image: Image.Image, sp_count: int) -> np.ndarray:
    """Compute HHTS superpixels (`sp_count=-1` enables HHTS auto-termination)."""
    try:
        import hhts_py
    except ImportError as exc:
        raise ImportError(
            "hhts_py is not installed. Build and install it with: `pip install ./hhts_py`"
        ) from exc

    img_bgr = np.ascontiguousarray(cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR))
    return hhts_py.compute_with_params(
        img_bgr,
        superpixels=int(sp_count),
        splitThreshold=0.0,
        histogramBins=16,
        minSegmentSize=64,
        colorChannels=int(hhts_py.RGB | hhts_py.HSV | hhts_py.LAB),
        applyBlur=True,
    )


def get_etps_superpixels(image: Image.Image, sp_count: int) -> np.ndarray:
    """Compute ETPS superpixels via optional `etps_py` bindings."""
    try:
        import etps_py
    except ImportError as exc:
        raise ImportError(
            "etps_py is not installed. Build and install it with: `pip install ./etps_py`"
        ) from exc

    img_bgr = np.ascontiguousarray(cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR))
    return etps_py.superpixels(img_bgr, int(sp_count))


def get_superpixels(image: Image.Image, method: str, sp_count: int) -> np.ndarray | None:
    """Dispatch superpixel extraction to `'hhts'`, `'etps'`, `'seeds'`, or `'slic'`."""
    if method == "hhts":
        return get_hhts_superpixels(image, sp_count)
    if method == "etps":
        return get_etps_superpixels(image, sp_count)
    if method == "seeds":
        return get_seeds_superpixels(image, sp_count)
    if method == "slic":
        return get_slic_superpixels(image, sp_count)

    raise ValueError(
        f"Unknown superpixel method '{method}'. Expected one of: hhts, etps, seeds, slic."
    )


def get_labels_visualization(labels: np.ndarray) -> Image.Image:
    """Colorize an integer superpixel label map with a deterministic random palette."""
    max_label = int(labels.max())
    rng = np.random.RandomState(42)
    palette = rng.randint(0, 255, size=(max_label + 1, 3), dtype=np.uint8)
    color_image = palette[labels]
    return Image.fromarray(color_image, mode="RGB")


def oversegment_sequence(
    sequence: str,
    images_root: str | Path,
    output_root: str | Path,
    method: str = "hhts",
    sp_count: int = -1,
    write_visualization: bool = False,
) -> None:
    """Precompute and cache `.npz` superpixel label maps for all frames of a sequence."""
    output_dir = Path(output_root) / sequence
    output_dir.mkdir(parents=True, exist_ok=True)

    seq_img_dir = resolve_sequence_dir(images_root, sequence)
    for sequence_image_path in tqdm(
        get_sequence_image_paths(seq_img_dir),
        desc=f"Oversegmenting {sequence} ({method})",
    ):
        output_path = output_dir / f"{sequence_image_path.stem}.npz"
        if output_path.exists():
            continue

        image = Image.open(sequence_image_path).convert("RGB")
        labels = get_superpixels(image, method=method, sp_count=sp_count)
        if labels is None:
            continue
        np.savez_compressed(output_path, labels)

        if write_visualization:
            get_labels_visualization(labels).save(f"{output_path}-vis.png")
