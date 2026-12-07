"""CLI for precomputing superpixel oversegmentations (HHTS, ETPS, SEEDS, SLIC)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from step_by_step.segmentation import oversegment_sequence
from step_by_step.semantics import SUPPORTED_DATASETS, normalize_dataset_name
from step_by_step.sequence import resolve_sequences


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Precompute superpixel oversegmentations for Stage 4 void refinement.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--dataset",
        choices=list(SUPPORTED_DATASETS),
        default="kitti_step",
        help="Target dataset (`kitti_step` or `vipseg`).",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=None,
        help="Optional VIPSeg root containing `train.txt`/`val.txt`/`test.txt`.",
    )
    parser.add_argument(
        "--images-root",
        type=Path,
        required=True,
        help="Root directory containing sequence image folders.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        required=True,
        help="Destination directory for `.npz` superpixel label maps.",
    )
    parser.add_argument(
        "--sequences",
        nargs="+",
        default=["val"],
        help="Split shorthand (`train`, `val`, `test`, `train+val`, `all`), `.txt` split file, or sequence IDs.",
    )
    parser.add_argument(
        "--method",
        choices=["hhts", "etps", "seeds", "slic"],
        default="hhts",
        help="Superpixel oversegmentation algorithm.",
    )
    parser.add_argument(
        "--sp-count",
        type=int,
        default=-1,
        help="Target number of superpixels (`-1` enables HHTS auto-termination).",
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Save random-colorized superpixel visualization PNGs.",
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
        f"Running {args.method} (sp_count={args.sp_count}, dataset={dataset}) on "
        f"{len(sequences)} sequence(s) -> {args.output_root}"
    )
    for sequence in sequences:
        oversegment_sequence(
            sequence=sequence,
            images_root=args.images_root,
            output_root=args.output_root,
            method=args.method,
            sp_count=args.sp_count,
            write_visualization=args.visualize,
        )


if __name__ == "__main__":
    main()
