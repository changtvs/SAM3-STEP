"""Convert KITTI-STEP or VIPSeg panoptic maps into COCO-format datasets for SAM3 fine-tuning.

Implements the taxonomy alignment data preparation described in Section 3.1.1 of the
SAM3-STEP paper across four vocabulary configurations:
  - `C`            (`include_void=False, include_crowd=False`)
  - `C_void`       (`include_void=True,  include_crowd=False`)
  - `C_crowd`      (`include_void=False, include_crowd=True`)
  - `C_void,crowd` (`include_void=True,  include_crowd=True`)
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from PIL import Image
from pycocotools import mask as mask_util
from tqdm import tqdm

from step_by_step.semantics import (
    get_class_labels,
    get_thing_class_ids,
    get_void_semantic_id,
    is_thing_class,
    normalize_dataset_name,
)
from step_by_step.sequence import resolve_sequence_dir

CANONICAL_KITTI_CATEGORIES: list[dict[str, Any]] = [
    {"id": 0, "name": "road", "supercategory": "flat"},
    {"id": 1, "name": "sidewalk", "supercategory": "flat"},
    {"id": 2, "name": "building", "supercategory": "construction"},
    {"id": 3, "name": "wall", "supercategory": "construction"},
    {"id": 4, "name": "fence", "supercategory": "construction"},
    {"id": 5, "name": "pole", "supercategory": "object"},
    {"id": 6, "name": "traffic light", "supercategory": "object"},
    {"id": 7, "name": "traffic sign", "supercategory": "object"},
    {"id": 8, "name": "vegetation", "supercategory": "nature"},
    {"id": 9, "name": "terrain", "supercategory": "nature"},
    {"id": 10, "name": "sky", "supercategory": "sky"},
    {"id": 11, "name": "person", "supercategory": "human"},
    {"id": 12, "name": "rider", "supercategory": "human"},
    {"id": 13, "name": "car", "supercategory": "vehicle"},
    {"id": 14, "name": "truck", "supercategory": "vehicle"},
    {"id": 15, "name": "bus", "supercategory": "vehicle"},
    {"id": 16, "name": "train", "supercategory": "vehicle"},
    {"id": 17, "name": "motorcycle", "supercategory": "vehicle"},
    {"id": 18, "name": "bicycle", "supercategory": "vehicle"},
]

CROWD_KITTI_CATEGORIES: list[dict[str, Any]] = [
    {"id": 31, "name": "person crowd", "supercategory": "human"},
    {"id": 33, "name": "car crowd", "supercategory": "vehicle"},
]

VOID_KITTI_CATEGORY: dict[str, Any] = {"id": 255, "name": "void", "supercategory": "void"}

# Backwards-compatible default category table
kitti_categories: list[dict[str, Any]] = CANONICAL_KITTI_CATEGORIES + CROWD_KITTI_CATEGORIES


def get_crowd_category_offset(dataset: str = "kitti_step") -> int:
    """Return an offset for synthetic crowd category IDs that avoids canonical ID collisions."""
    ds = normalize_dataset_name(dataset)
    return 20 if ds == "kitti_step" else 200


def get_coco_categories(
    dataset: str = "kitti_step",
    include_void: bool = False,
    include_crowd: bool = False,
) -> list[dict[str, Any]]:
    """Build the COCO `categories` table for `dataset` (`'kitti_step'` or `'vipseg'`)."""
    ds = normalize_dataset_name(dataset)
    if ds == "kitti_step":
        categories = list(CANONICAL_KITTI_CATEGORIES)
        if include_crowd:
            categories.extend(CROWD_KITTI_CATEGORIES)
        if include_void:
            categories.append(VOID_KITTI_CATEGORY)
        return categories

    class_labels = get_class_labels(ds)
    crowd_offset = get_crowd_category_offset(ds)
    categories = []
    crowd_categories = []
    void_category = None

    for name, label_id in class_labels.items():
        if name == "void":
            void_category = {"id": int(label_id), "name": "void", "supercategory": "void"}
            continue
        thing = is_thing_class(name, dataset=ds)
        supercat = "thing" if thing else "stuff"
        categories.append({"id": int(label_id), "name": name, "supercategory": supercat})
        if thing and include_crowd:
            crowd_categories.append(
                {
                    "id": int(label_id) + crowd_offset,
                    "name": f"{name} crowd",
                    "supercategory": supercat,
                }
            )

    if include_crowd:
        categories.extend(crowd_categories)
    if include_void and void_category is not None:
        categories.append(void_category)
    return categories


def get_kitti_coco_categories(
    include_void: bool = False,
    include_crowd: bool = False,
) -> list[dict[str, Any]]:
    """Return the COCO category list for KITTI-STEP."""
    return get_coco_categories(
        dataset="kitti_step",
        include_void=include_void,
        include_crowd=include_crowd,
    )


def _encode_binary_mask_rle(binary_mask: np.ndarray) -> dict[str, Any]:
    """Encode a 2D boolean mask into a JSON-serializable COCO RLE dict."""
    try:
        from sam3.train import masks_ops

        mask_t = torch.from_numpy(binary_mask).unsqueeze(0)
        return masks_ops.rle_encode(mask_t)[0]
    except ImportError:
        rle = mask_util.encode(np.asfortranarray(binary_mask.astype(np.uint8)))
        rle["counts"] = rle["counts"].decode("utf-8")
        return rle


def image_to_annotations(
    panoptic_map_path: str | Path,
    include_void: bool = False,
    include_crowd: bool = False,
    dataset: str = "kitti_step",
) -> list[dict[str, Any]]:
    """Extract COCO RLE instance/stuff annotations from a single STEP-encoded RGB PNG map."""
    ds = normalize_dataset_name(dataset)
    void_id = get_void_semantic_id(ds)
    thing_ids = get_thing_class_ids(ds)
    crowd_offset = get_crowd_category_offset(ds)

    panoptic_map = np.array(Image.open(panoptic_map_path).convert("RGB"))
    panoptic_id_map = (
        panoptic_map[:, :, 0].astype(np.uint32)
        + panoptic_map[:, :, 1].astype(np.uint32) * 256
        + panoptic_map[:, :, 2].astype(np.uint32) * (256**2)
    )
    annotation_panoptic_map_ids, annotation_sizes = np.unique(panoptic_id_map, return_counts=True)

    annotations: list[dict[str, Any]] = []
    for packed_id, size in zip(annotation_panoptic_map_ids, annotation_sizes):
        semantic_id = int(np.uint8(packed_id % 256))
        instance_id = int(packed_id // 256)

        if semantic_id == void_id and not include_void:
            continue

        # Trackable 'thing' pixels with instance_id == 0 denote crowd regions
        is_crowd_region = semantic_id in thing_ids and instance_id == 0
        if is_crowd_region and include_crowd:
            semantic_id = semantic_id + crowd_offset

        rle_encoded = _encode_binary_mask_rle(panoptic_id_map == packed_id)
        bbox = mask_util.toBbox(rle_encoded).astype(int).tolist()
        area = int(mask_util.area(rle_encoded))
        assert area == size

        annotations.append(
            {
                "category_id": semantic_id,
                "bbox": bbox,
                "area": area,
                "iscrowd": 0,
                "segmentation": rle_encoded,
            }
        )
    return annotations


def sequence_to_annotations(
    images_directory: Path,
    panoptic_maps_directory: Path,
    sequence_name: str,
    image_type: str = "png",
    include_void: bool = False,
    include_crowd: bool = False,
    dataset: str = "kitti_step",
) -> list[dict[str, Any]]:
    """Convert all frames in a sequence into COCO image and annotation records."""
    seq_img_dir = resolve_sequence_dir(images_directory, sequence_name)
    seq_gt_dir = resolve_sequence_dir(panoptic_maps_directory, sequence_name)

    image_names = {p.stem for p in seq_img_dir.glob(f"*.{image_type}")}
    panoptic_map_names = {p.stem for p in seq_gt_dir.glob("*.png")}

    intersection = sorted(image_names & panoptic_map_names)
    missing_images = sorted(panoptic_map_names - image_names)
    missing_panoptic_maps = sorted(image_names - panoptic_map_names)

    if missing_images:
        print(f"Warning: missing {len(missing_images)} images in '{seq_img_dir}'")
    if missing_panoptic_maps:
        print(f"Warning: missing {len(missing_panoptic_maps)} panoptic maps in '{seq_gt_dir}'")

    sequence_annotations: list[dict[str, Any]] = []
    for name in intersection:
        image_path = seq_img_dir / f"{name}.{image_type}"
        panoptic_map_path = seq_gt_dir / f"{name}.png"
        annotations = image_to_annotations(
            panoptic_map_path,
            include_void=include_void,
            include_crowd=include_crowd,
            dataset=dataset,
        )
        with Image.open(image_path) as img:
            width, height = img.size
        sequence_annotations.append(
            {
                "image": {
                    "width": width,
                    "height": height,
                    "file_name": image_path.name,
                    "source_path": image_path,
                },
                "annotations": annotations,
            }
        )
    return sequence_annotations


def build_coco_subset(
    subset_directory: Path,
    images_directory: Path,
    panoptic_maps_directory: Path,
    sequences: Sequence[str],
    image_type: str = "png",
    include_void: bool = False,
    include_crowd: bool = False,
    dataset: str = "kitti_step",
) -> None:
    """Build a single COCO split directory (`train`, `valid`, or `test`) with `_annotations.coco.json`."""
    ds = normalize_dataset_name(dataset)
    subset_directory.mkdir(parents=True, exist_ok=True)

    next_image_id = 0
    next_annotation_id = 0
    dataset_label = "KITTI-STEP" if ds == "kitti_step" else "VIPSeg"
    subset_annotations: dict[str, Any] = {
        "info": {"description": f"{dataset_label} in COCO format", "version": "1.0", "year": 2026},
        "images": [],
        "categories": get_coco_categories(
            dataset=ds,
            include_void=include_void,
            include_crowd=include_crowd,
        ),
        "annotations": [],
    }

    for sequence in tqdm(sequences, desc=f"Building {subset_directory.name}"):
        seq_records = sequence_to_annotations(
            images_directory=images_directory,
            panoptic_maps_directory=panoptic_maps_directory,
            sequence_name=sequence,
            image_type=image_type,
            include_void=include_void,
            include_crowd=include_crowd,
            dataset=ds,
        )
        for record in seq_records:
            image_id = next_image_id
            sequence_file_name = record["image"]["file_name"]
            source_path = record["image"]["source_path"]
            sequence_prefix = sequence.replace("/", "_")
            file_name = f"{sequence_prefix}_{sequence_file_name}"

            subset_annotations["images"].append(
                {
                    "id": image_id,
                    "width": record["image"]["width"],
                    "height": record["image"]["height"],
                    "file_name": file_name,
                }
            )
            shutil.copyfile(source_path, subset_directory / file_name)
            for annotation in record["annotations"]:
                annotation["id"] = next_annotation_id
                annotation["image_id"] = image_id
                subset_annotations["annotations"].append(annotation)
                next_annotation_id += 1
            next_image_id += 1

    with open(subset_directory / "_annotations.coco.json", "w", encoding="utf-8") as f:
        json.dump(subset_annotations, f)


def build_coco_dataset(
    dataset_directory: str | Path,
    images_directory: str | Path,
    panoptic_maps_directory: str | Path,
    train_sequences: Sequence[str],
    val_sequences: Sequence[str],
    test_sequences: Sequence[str] = (),
    image_type: str = "png",
    include_void: bool = False,
    include_crowd: bool = False,
    dataset: str = "kitti_step",
) -> None:
    """Build `train`, `valid`, and optional `test` COCO splits for SAM3 detector fine-tuning.

    Args:
        dataset_directory: Output directory where `train/`, `valid/`, and `test/` will be created.
        images_directory: Root directory containing RGB sequence frames.
        panoptic_maps_directory: Root directory containing STEP-encoded RGB ground-truth PNG maps.
        train_sequences: Sequence IDs for training.
        val_sequences: Sequence IDs for validation.
        test_sequences: Optional sequence IDs for testing.
        image_type: Frame image file extension without dot (`'png'` for KITTI-STEP, `'jpg'` for VIPSeg).
        include_void: Whether to include explicit `'void'` annotations (`C_void`).
        include_crowd: Whether to separate crowd regions into `'<thing> crowd'` categories (`C_crowd`).
        dataset: Target dataset taxonomy (`'kitti_step'` or `'vipseg'`).
    """
    dataset_dir = Path(dataset_directory)
    images_dir = Path(images_directory)
    panoptic_dir = Path(panoptic_maps_directory)

    print(f"Building train subset ({dataset})...")
    build_coco_subset(
        dataset_dir / "train",
        images_dir,
        panoptic_dir,
        train_sequences,
        image_type=image_type,
        include_void=include_void,
        include_crowd=include_crowd,
        dataset=dataset,
    )
    print(f"Building valid subset ({dataset})...")
    build_coco_subset(
        dataset_dir / "valid",
        images_dir,
        panoptic_dir,
        val_sequences,
        image_type=image_type,
        include_void=include_void,
        include_crowd=include_crowd,
        dataset=dataset,
    )
    if test_sequences:
        print(f"Building test subset ({dataset})...")
        build_coco_subset(
            dataset_dir / "test",
            images_dir,
            panoptic_dir,
            test_sequences,
            image_type=image_type,
            include_void=include_void,
            include_crowd=include_crowd,
            dataset=dataset,
        )
