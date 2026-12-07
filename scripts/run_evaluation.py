"""CLI for evaluating predicted panoptic maps under STEP (STQ, AQ, SQ) and PAT (PAT, PQ, TQ)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from step_by_step.evaluation import evaluate_sequences
from step_by_step.semantics import SUPPORTED_DATASETS, normalize_dataset_name
from step_by_step.sequence import resolve_sequences


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate one or more prediction directories on KITTI-STEP or VIPSeg (STQ & PAT).",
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
        "--pred-roots",
        type=Path,
        nargs="+",
        required=True,
        help="One or more prediction root directories containing `*.npz` (or `*.png`) maps.",
    )
    parser.add_argument(
        "--gt-root",
        type=Path,
        required=True,
        help="Ground-truth root directory containing STEP-encoded `*.png` panoptic maps.",
    )
    parser.add_argument(
        "--sequences",
        nargs="+",
        default=["val"],
        help="Split shorthand (`train`, `val`, `train+val`), `.txt` split file, or sequence IDs.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to save full summary and per-sequence metrics as JSON.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset = normalize_dataset_name(args.dataset)
    sequences = resolve_sequences(
        args.sequences,
        dataset=dataset,
        dataset_root=args.dataset_root,
        images_root=args.gt_root,
    )

    all_results = {}
    header = (
        f"{'Prediction Directory':<45} | {'PAT':>6} {'PQ':>6} {'TQ':>6} | "
        f"{'STQ':>6} {'AQ':>6} {'SQ':>6}"
    )
    print(header)
    print("-" * len(header))

    for pred_root in args.pred_roots:
        res = evaluate_sequences(sequences, pred_root, args.gt_root, dataset=dataset)
        all_results[str(pred_root)] = res
        s = res["summary"]
        name = pred_root.name or str(pred_root)
        print(
            f"{name[:45]:<45} | "
            f"{s['PAT'] * 100:6.2f} {s['PQ'] * 100:6.2f} {s['TQ'] * 100:6.2f} | "
            f"{s['STQ'] * 100:6.2f} {s['AQ'] * 100:6.2f} {s['IoU'] * 100:6.2f}"
        )

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=2)
        print(f"\nSaved detailed evaluation results to: {args.output_json}")


if __name__ == "__main__":
    main()
