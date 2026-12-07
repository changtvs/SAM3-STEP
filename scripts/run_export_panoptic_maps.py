"""CLI for exporting `.npz` panoptic maps to standard 3-channel STEP RGB `.png` files."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tqdm import tqdm

from step_by_step.panoptic_map import PanopticMap
from step_by_step.semantics import SUPPORTED_DATASETS, get_void_semantic_id, normalize_dataset_name
from step_by_step.sequence import get_sequence_image_paths, resolve_sequence_dir, resolve_sequences


def export_sequence(
    sequence: str,
    images_root: str | Path,
    panoptic_maps_root: str | Path,
    export_root: str | Path,
    dataset: str = "kitti_step",
) -> None:
    """Convert all `.npz` panoptic maps of `sequence` into RGB `.png` benchmark submission files."""
    void_id = get_void_semantic_id(dataset)
    export_dir = Path(export_root) / sequence
    export_dir.mkdir(parents=True, exist_ok=True)

    panoptic_maps_dir = resolve_sequence_dir(panoptic_maps_root, sequence)
    if not panoptic_maps_dir.exists():
        print(f"Warning: panoptic maps directory '{panoptic_maps_dir}' does not exist")
        return

    seq_img_dir = resolve_sequence_dir(images_root, sequence)
    for sequence_image_path in tqdm(
        get_sequence_image_paths(seq_img_dir),
        desc=f"Exporting {sequence}",
    ):
        export_path = export_dir / f"{sequence_image_path.stem}.png"
        if export_path.exists():
            continue

        panoptic_map_path = panoptic_maps_dir / f"{sequence_image_path.stem}.npz"
        if not panoptic_map_path.exists():
            print(f"Warning: panoptic map '{panoptic_map_path}' does not exist")
            continue

        PanopticMap.load(panoptic_map_path, void_id=void_id).save_as_png(export_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export `.npz` panoptic predictions to STEP RGB `.png` format.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--dataset",
        choices=list(SUPPORTED_DATASETS),
        default="kitti_step",
        help="Target dataset taxonomy (`kitti_step` or `vipseg`).",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=None,
        help="Optional VIPSeg root containing `train.txt`/`val.txt`/`test.txt`.",
    )
    parser.add_argument(
        "--panoptic-maps-root",
        type=Path,
        required=True,
        help="Root directory containing predicted `*.npz` panoptic maps.",
    )
    parser.add_argument(
        "--images-root",
        type=Path,
        required=True,
        help="Root directory containing sequence image folders.",
    )
    parser.add_argument(
        "--export-root",
        type=Path,
        required=True,
        help="Destination directory for exported `<split>/<seq>/*.png` RGB maps.",
    )
    parser.add_argument(
        "--sequences",
        nargs="+",
        default=["test"],
        help="Split shorthand (`train`, `val`, `test`, `all`), `.txt` split file, or sequence IDs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset = normalize_dataset_name(args.dataset)
    sequences = resolve_sequences(
        args.sequences,
        dataset=dataset,
        dataset_root=args.dataset_root,
        images_root=args.images_root,
    )

    print(
        f"Exporting {len(sequences)} sequence(s) ({dataset}) from "
        f"{args.panoptic_maps_root} -> {args.export_root}"
    )
    for sequence in sequences:
        export_sequence(
            sequence,
            args.images_root,
            args.panoptic_maps_root,
            args.export_root,
            dataset=dataset,
        )


if __name__ == "__main__":
    main()
