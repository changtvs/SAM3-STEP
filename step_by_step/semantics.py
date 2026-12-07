"""Semantic taxonomy definitions and text prompt builders for KITTI-STEP and VIPSeg."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

SUPPORTED_DATASETS = ("kitti_step", "vipseg")

KITTI_STEP_THING_CLASSES: frozenset[str] = frozenset({"person", "car"})

VIPSEG_THING_CLASSES: frozenset[str] = frozenset(
    {
        "door",
        "ladder",
        "window",
        "goal",
        "sculpture",
        "flag",
        "parasol_or_umbrella",
        "tent",
        "roadblock",
        "car",
        "bus",
        "truck",
        "bicycle",
        "motorcycle",
        "ship_or_boat",
        "raft",
        "airplane",
        "person",
        "cat",
        "dog",
        "horse",
        "cattle",
        "other_animal",
        "skateboard",
        "ball",
        "box",
        "traveling_case_or_trolley_case",
        "basket",
        "bag_or_package",
        "plate",
        "tub_or_bowl_or_pot",
        "bottle_or_cup",
        "barrel",
        "fishbowl",
        "bed",
        "pillow",
        "table_or_desk",
        "chair_or_seat",
        "bench",
        "sofa",
        "gun",
        "commode",
        "roaster",
        "refrigerator",
        "washing_machine",
        "Microwave_oven",
        "fan",
        "painting_or_poster",
        "mirror",
        "flower_pot_or_vase",
        "clock",
        "screen_or_television",
        "computer",
        "printer",
        "Mobile_phone",
        "keyboard",
        "instrument",
        "train",
    }
)


def normalize_dataset_name(dataset: str = "kitti_step") -> str:
    """Normalize dataset identifier to `'kitti_step'` or `'vipseg'`."""
    key = dataset.strip().lower().replace("-", "_")
    if key in {"kitti_step", "kitti", "kittistep"}:
        return "kitti_step"
    if key == "vipseg":
        return "vipseg"
    raise ValueError(
        f"Unsupported dataset '{dataset}'. Expected one of: {SUPPORTED_DATASETS}."
    )


def get_notebooks_resource_path(filename: str) -> Path:
    """Locate taxonomy JSON resource files in the repository's `notebooks/` directory."""
    project_root = Path(__file__).resolve().parent.parent
    path = project_root / "notebooks" / filename

    if not path.exists():
        raise FileNotFoundError(f"Could not find resource '{filename}'. Expected at: {path}")

    return path


def get_class_labels(dataset: str = "kitti_step") -> dict[str, int]:
    """Load the `{class_name: semantic_id}` mapping for `'kitti_step'` or `'vipseg'`."""
    ds = normalize_dataset_name(dataset)
    filename = (
        "kitti_step_class_labels.json" if ds == "kitti_step" else "vipseg_class_labels.json"
    )
    with open(get_notebooks_resource_path(filename), "r", encoding="utf-8") as f:
        return json.load(f)


def get_void_semantic_id(dataset: str = "kitti_step") -> int:
    """Return the void semantic label ID (`255` for KITTI-STEP, `124` for VIPSeg)."""
    return int(get_class_labels(dataset)["void"])


def map_cityscapes_to_kitti_step_class(
    cityscapes_class_name: str,
    cityscapes_class_is_void: bool,
) -> str:
    """Map a Cityscapes class name to its corresponding KITTI-STEP canonical class."""
    if cityscapes_class_is_void:
        return "void"
    if cityscapes_class_name == "on rails":
        return "train"
    return cityscapes_class_name


def get_kitti_step_class_instance_annotation_available(kitti_step_class_name: str) -> bool:
    """Return True if `kitti_step_class_name` is a trackable KITTI-STEP 'thing' class."""
    return kitti_step_class_name in KITTI_STEP_THING_CLASSES


def get_vipseg_class_instance_annotation_available(vipseg_class_name: str) -> bool:
    """Return True if `vipseg_class_name` is one of the 58 trackable VIPSeg 'thing' classes."""
    return vipseg_class_name in VIPSEG_THING_CLASSES


def is_thing_class(class_name: str, dataset: str = "kitti_step") -> bool:
    """Return True if `class_name` is a trackable 'thing' category in `dataset`."""
    ds = normalize_dataset_name(dataset)
    if ds == "kitti_step":
        return get_kitti_step_class_instance_annotation_available(class_name)
    return get_vipseg_class_instance_annotation_available(class_name)


def get_thing_class_ids(dataset: str = "kitti_step") -> set[int]:
    """Return the set of integer semantic IDs corresponding to trackable 'thing' classes."""
    class_labels = get_class_labels(dataset)
    return {
        int(label)
        for name, label in class_labels.items()
        if name != "void" and is_thing_class(name, dataset=dataset)
    }


def get_class_prompts(class_name: str, confidence: float = 0.5) -> list[dict[str, Any]]:
    """Build a default single-concept prompt entry for `class_name`."""
    return [
        {
            "text": class_name,
            "confidence": confidence,
        }
    ]


def get_classes(
    confidence: float = 0.5,
    include_crowd: bool = False,
    dataset: str = "kitti_step",
) -> dict[str, dict[str, Any]]:
    """Load the dataset class dictionary with semantic IDs, trackability flags, and prompts."""
    ds = normalize_dataset_name(dataset)
    class_labels = get_class_labels(ds)

    if ds == "vipseg":
        classes: dict[str, dict[str, Any]] = {}
        for class_name, class_label in class_labels.items():
            track_inst = is_thing_class(class_name, dataset=ds)
            classes[class_name] = {
                "label": int(class_label),
                "track_instance": track_inst,
                "prompts": get_class_prompts(class_name, confidence),
            }
            if track_inst and include_crowd:
                crowd_name = f"{class_name} crowd"
                classes[crowd_name] = {
                    "label": int(class_label),
                    "track_instance": False,
                    "prompts": get_class_prompts(crowd_name, confidence),
                }
        return classes

    # KITTI-STEP: enrich with Cityscapes class definitions
    with open(
        get_notebooks_resource_path("cityscapes_class_definitions.json"), "r", encoding="utf-8"
    ) as f:
        cityscapes_class_definitions = json.load(f)

    classes = {
        kitti_step_class_name: {
            "label": int(kitti_step_class_label),
            "track_instance": get_kitti_step_class_instance_annotation_available(
                kitti_step_class_name
            ),
            "prompts": [],
        }
        for kitti_step_class_name, kitti_step_class_label in class_labels.items()
    }

    for cityscapes_group_name, cityscapes_group in cityscapes_class_definitions.items():
        if cityscapes_group_name == "void":
            continue
        for cityscapes_class_name, cityscapes_class in cityscapes_group.items():
            has_instances = bool(cityscapes_class["instance_annotation_available"])
            is_void = bool(cityscapes_class["is_void"])

            kitti_step_class_name = map_cityscapes_to_kitti_step_class(
                cityscapes_class_name, is_void
            )
            classes[kitti_step_class_name]["prompts"] += get_class_prompts(
                cityscapes_class_name, confidence
            )

            if has_instances and include_crowd:
                crowd_class_name = f"{cityscapes_class_name} crowd"
                crowd_class = classes[kitti_step_class_name].copy()
                crowd_class["track_instance"] = False
                crowd_class["prompts"] = get_class_prompts(crowd_class_name, confidence)
                classes[crowd_class_name] = crowd_class

    return classes


def get_prompts(
    confidence: float = 0.5,
    include_void: bool = False,
    include_crowd: bool = False,
    dataset: str = "kitti_step",
) -> list[dict[str, Any]]:
    """Generate the exhaustive list of concept prompts for a target dataset & vocabulary variant.

    Supports all four vocabulary configurations described in Section 3.1.1 of the paper:
      - `C`:            `include_void=False, include_crowd=False` (KITTI-STEP: 19, VIPSeg: 124)
      - `C_void`:       `include_void=True,  include_crowd=False` (KITTI-STEP: 20, VIPSeg: 125)
      - `C_crowd`:      `include_void=False, include_crowd=True`  (KITTI-STEP: 21, VIPSeg: 182)
      - `C_void,crowd`: `include_void=True,  include_crowd=True`  (KITTI-STEP: 22, VIPSeg: 183)
    """
    ds = normalize_dataset_name(dataset)
    class_labels = get_class_labels(ds)

    prompts: list[dict[str, Any]] = []
    for class_name, class_label in class_labels.items():
        if class_name == "void" and not include_void:
            continue

        track_instance = is_thing_class(class_name, dataset=ds)
        prompts.append(
            {
                "label": int(class_label),
                "track_instance": track_instance,
                "prompt_text": class_name,
                "prompt_confidence": confidence,
            }
        )

        if track_instance and include_crowd:
            prompts.append(
                {
                    "label": int(class_label),
                    "track_instance": False,
                    "prompt_text": f"{class_name} crowd",
                    "prompt_confidence": confidence,
                }
            )

    return prompts
