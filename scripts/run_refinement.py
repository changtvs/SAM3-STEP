"""CLI for Stage 4: Superpixel Void Filling post-processing."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from step_by_step.segmentation import refine_segmentation
from step_by_step.semantics import SUPPORTED_DATASETS, normalize_dataset_name
from step_by_step.sequence import resolve_sequences


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Stage 4 (Superpixel Void Filling) on panoptic `.npz` maps.",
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
        "--input-root",
        type=Path,
        required=True,
        help="Input directory containing `.npz` panoptic maps (from Stage 1, 2, or 3).",
    )
    parser.add_argument(
        "--images-root",
        type=Path,
        required=True,
        help="Root directory containing sequence image folders.",
    )
    parser.add_argument(
        "--oversegmentation-root",
        type=Path,
        required=True,
        help="Directory containing precomputed `.npz` superpixel label maps.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        required=True,
        help="Destination directory for refined `.npz` panoptic maps.",
    )
    parser.add_argument(
        "--sequences",
        nargs="+",
        default=["val"],
        help="Split shorthand (`train`, `val`, `test`, `train+val`, `all`), `.txt` split file, or sequence IDs.",
    )
    parser.add_argument(
        "--min-coverage",
        type=float,
        default=0.55,
        help="Minimum dominant 'stuff' class ratio tau_r (`0.60` for C, `0.55` for C_void_crowd).",
    )
    parser.add_argument(
        "--dilate-things",
        action="store_true",
        help="Allow dilating trackable 'thing' classes during refinement (`C'` ablation).",
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Save colorized PNG previews next to refined `.npz` files.",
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
        f"Refining {len(sequences)} sequence(s) ({dataset}, tau_r={args.min_coverage}) "
        f"-> {args.output_root}"
    )
    for sequence in sequences:
        refine_segmentation(
            sequence=sequence,
            input_root=args.input_root,
            images_root=args.images_root,
            oversegmentation_root=args.oversegmentation_root,
            output_root=args.output_root,
            min_coverage=args.min_coverage,
            ignore_thing_classes=not args.dilate_things,
            write_visualization=args.visualize,
            dataset=dataset,
        )


if __name__ == "__main__":
    main()
