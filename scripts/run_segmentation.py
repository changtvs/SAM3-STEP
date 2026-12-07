"""CLI for Stage 1: SAM3 Exhaustive Semantic Segmentation and Overlap Resolution."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from step_by_step.segmentation import segment_semantic
from step_by_step.semantics import SUPPORTED_DATASETS, normalize_dataset_name
from step_by_step.sequence import resolve_sequences


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Stage 1 (SAM3 Exhaustive Semantic Segmentation) on video sequences.",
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
        "--images-root",
        type=Path,
        required=True,
        help="Root directory containing sequence image folders.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        required=True,
        help="Destination directory for `.npz` semantic panoptic maps.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Path to fine-tuned SAM3 detector checkpoint (`.pt`). Uses HuggingFace default if omitted.",
    )
    parser.add_argument(
        "--sequences",
        nargs="+",
        default=["val"],
        help="Split shorthand (`train`, `val`, `test`, `train+val`, `all`), `.txt` split file, or sequence IDs.",
    )
    parser.add_argument(
        "--prompt-confidence",
        type=float,
        default=0.35,
        help="Global confidence threshold sigma (`0.15` for C, `0.35` for C_void_crowd).",
    )
    parser.add_argument(
        "--min-fill-ratio",
        type=float,
        default=0.65,
        help="Overlap resolution fill-ratio threshold tau_f (Eq. 1).",
    )
    parser.add_argument(
        "--include-void",
        action="store_true",
        help="Include explicit `'void'` text prompt (`C_void` / `C_void,crowd`).",
    )
    parser.add_argument(
        "--include-crowd",
        action="store_true",
        help="Include `'<thing> crowd'` prompts (`C_crowd` / `C_void,crowd`).",
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Save colorized PNG previews next to `.npz` files.",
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

    from sam3.model_builder import download_ckpt_from_hf
    from step_by_step.model_builder import get_image_processor

    ckpt_path = args.checkpoint if args.checkpoint is not None else download_ckpt_from_hf()
    image_processor = get_image_processor(checkpoint_path=ckpt_path)

    print(
        f"Running semantic segmentation ({dataset}) on {len(sequences)} sequence(s) -> {args.output_root}"
    )
    for sequence in sequences:
        segment_semantic(
            sequence=sequence,
            images_root=args.images_root,
            output_root=args.output_root,
            image_processor=image_processor,
            prompt_confidence=args.prompt_confidence,
            include_void=args.include_void,
            include_crowd=args.include_crowd,
            min_fill_ratio=args.min_fill_ratio,
            write_visualization=args.visualize,
            dataset=dataset,
        )


if __name__ == "__main__":
    main()
