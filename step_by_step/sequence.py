"""Sequence definitions, split-file loaders, and directory discovery for KITTI-STEP & VIPSeg."""

from __future__ import annotations

from pathlib import Path

from step_by_step.semantics import normalize_dataset_name


def resolve_sequence_dir(root: str | Path, sequence: str) -> Path:
    """Resolve `<root>/<sequence>`, falling back to `<root>/<seq_name>` for flat dataset layouts.

    KITTI-STEP organizes frames under `<images_root>/<split>/<seq_id>` (e.g. `images/val/0002`),
    whereas VIPSeg stores all video folders flat under `<images_root>/<video_id>` (e.g.
    `VIPSeg_720P/images/1029_OPfjoAQxvcQ`) while split files supply `<split>/<video_id>`.
    """
    root_path = Path(root)
    nested = root_path / sequence
    if nested.exists():
        return nested

    leaf = root_path / Path(sequence).name
    if leaf.exists():
        return leaf

    return nested


def get_sequence_image_paths(path: str | Path) -> list[Path]:
    """Return sorted frame image paths (`.png`, `.jpg`, `.jpeg`) in a sequence directory."""
    seq_dir = Path(path)
    image_paths: list[Path] = []
    for ext in ("*.png", "*.jpg", "*.jpeg"):
        image_paths.extend(seq_dir.glob(ext))
    return sorted(image_paths)


def get_sequence_gt_panoptic_map_paths(path: str | Path) -> list[Path]:
    """Return sorted ground-truth panoptic `.png` map paths in a sequence directory."""
    return sorted(Path(path).glob("*.png"))


def get_sequence_panoptic_map_paths(path: str | Path) -> list[Path]:
    """Return sorted intermediate panoptic `.npz` map paths in a sequence directory."""
    return sorted(Path(path).glob("*.npz"))


train_sequences: list[str] = [
    "train/0000",
    "train/0001",
    "train/0003",
    "train/0004",
    "train/0005",
    "train/0009",
    "train/0011",
    "train/0012",
    "train/0015",
    "train/0017",
    "train/0019",
    "train/0020",
]

val_sequences: list[str] = [
    "val/0002",
    "val/0006",
    "val/0007",
    "val/0008",
    "val/0010",
    "val/0013",
    "val/0014",
    "val/0016",
    "val/0018",
]

test_sequences: list[str] = [f"test/{idx:04d}" for idx in range(29)]


def load_split_file_sequences(
    split_file: str | Path,
    split_prefix: str | None = None,
) -> list[str]:
    """Read sequence IDs from a text file (one video ID per line, e.g. `VIPSeg/val.txt`)."""
    split_path = Path(split_file)
    if not split_path.is_file():
        raise FileNotFoundError(f"Split file not found: {split_path}")

    inferred_prefix = split_prefix
    if inferred_prefix is None and split_path.stem.lower() in {"train", "val", "valid", "test"}:
        stem = split_path.stem.lower()
        inferred_prefix = "val" if stem == "valid" else stem

    sequences: list[str] = []
    with open(split_path, "r", encoding="utf-8") as f:
        for raw_line in f:
            entry = raw_line.strip()
            if not entry:
                continue
            if "/" in entry or inferred_prefix is None:
                sequences.append(entry)
            else:
                sequences.append(f"{inferred_prefix}/{entry}")
    return sequences


def find_vipseg_split_dir(
    dataset_root: str | Path | None = None,
    images_root: str | Path | None = None,
) -> Path | None:
    """Locate the VIPSeg root directory containing `train.txt`, `val.txt`, or `test.txt`."""
    candidates: list[Path] = []
    if dataset_root is not None:
        candidates.append(Path(dataset_root))
    if images_root is not None:
        img_path = Path(images_root)
        candidates.extend([img_path, img_path.parent, img_path.parent.parent])

    for candidate in candidates:
        if any((candidate / f"{split}.txt").is_file() for split in ("train", "val", "test")):
            return candidate
    return None


def get_vipseg_split_sequences(
    split: str,
    dataset_root: str | Path | None = None,
    images_root: str | Path | None = None,
) -> list[str]:
    """Load VIPSeg `'train'`, `'val'`, or `'test'` sequences from `<vipseg_root>/<split>.txt`."""
    split_dir = find_vipseg_split_dir(dataset_root=dataset_root, images_root=images_root)
    if split_dir is None:
        hint = dataset_root or images_root or "<VIPSeg_root>"
        raise FileNotFoundError(
            f"Could not locate VIPSeg '{split}.txt' near '{hint}'. "
            "Place train.txt/val.txt/test.txt in your VIPSeg root directory, pass `--dataset-root`, "
            "or pass the split file path directly via `--sequences path/to/val.txt`."
        )
    split_file = split_dir / f"{split}.txt"
    return load_split_file_sequences(split_file, split_prefix=split)


def resolve_sequences(
    sequence_config: list[str] | str,
    dataset: str = "kitti_step",
    dataset_root: str | Path | None = None,
    images_root: str | Path | None = None,
    default_split: str | None = None,
) -> list[str]:
    """Resolve sequence lists, `.txt` split files, or split shorthands (`train`, `val`, `test`, `all`)."""
    ds = normalize_dataset_name(dataset)

    if isinstance(sequence_config, list):
        resolved: list[str] = []
        for item in sequence_config:
            resolved.extend(
                resolve_sequences(
                    str(item),
                    dataset=ds,
                    dataset_root=dataset_root,
                    images_root=images_root,
                    default_split=default_split,
                )
            )
        return resolved

    if isinstance(sequence_config, str):
        # Support passing a path to a .txt split file directly
        candidate_path = Path(sequence_config)
        if sequence_config.endswith(".txt") and candidate_path.is_file():
            return load_split_file_sequences(candidate_path)

        key = sequence_config.lower().replace(" ", "")

        if ds == "kitti_step":
            if key == "train":
                return list(train_sequences)
            if key == "val":
                return list(val_sequences)
            if key == "test":
                return list(test_sequences)
            if key in {"train+val", "val+train"}:
                return list(train_sequences) + list(val_sequences)
            if key in {"all", "train+val+test"}:
                return list(train_sequences) + list(val_sequences) + list(test_sequences)
        else:
            if key in {"train", "val", "test"}:
                return get_vipseg_split_sequences(
                    key, dataset_root=dataset_root, images_root=images_root
                )
            if key in {"train+val", "val+train"}:
                return get_vipseg_split_sequences(
                    "train", dataset_root=dataset_root, images_root=images_root
                ) + get_vipseg_split_sequences(
                    "val", dataset_root=dataset_root, images_root=images_root
                )
            if key in {"all", "train+val+test"}:
                return (
                    get_vipseg_split_sequences(
                        "train", dataset_root=dataset_root, images_root=images_root
                    )
                    + get_vipseg_split_sequences(
                        "val", dataset_root=dataset_root, images_root=images_root
                    )
                    + get_vipseg_split_sequences(
                        "test", dataset_root=dataset_root, images_root=images_root
                    )
                )

        if "/" in sequence_config:
            return [sequence_config]

        # Support bare sequence IDs (e.g. "0006" -> "val/0006" when default_split="val")
        if default_split and default_split.lower() in {"train", "val", "test"}:
            return [f"{default_split.lower()}/{sequence_config}"]

        if ds == "vipseg":
            return [sequence_config]

    raise ValueError(
        f"Invalid sequences config: {sequence_config}. "
        "Use a list of sequence IDs, a `.txt` split file path, or one of: "
        "'train', 'val', 'test', 'train+val', 'all'."
    )
