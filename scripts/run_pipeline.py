"""End-to-end CLI runner for the 4-stage SAM3-STEP Video Panoptic Segmentation pipeline.

Supports both KITTI-STEP (`--dataset kitti_step`) and VIPSeg (`--dataset vipseg`), with
built-in presets matching Table 1 of the SAM3-STEP paper:
  - `C`:            Canonical vocabulary (sigma=0.15, tau_f=0.65, w=7, tau_st=0.80,
                    g_max=25, tau_mt=0.70, tau_rho=0.40, tau_d=0.60, tau_r=0.60)
  - `C_void_crowd`: Extended void + crowd vocabulary (sigma=0.35, tau_f=0.65, w=5, tau_st=0.60,
                    g_max=30, tau_mt=0.80, tau_rho=0.30, tau_d=0.60, tau_r=0.55)
"""

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from step_by_step.semantics import SUPPORTED_DATASETS, get_thing_class_ids, normalize_dataset_name
from step_by_step.sequence import resolve_sequences

PAPER_PRESETS: dict[str, dict[str, Any]] = {
    "C": {
        "include_void": False,
        "include_crowd": False,
        "prompt_confidence": 0.15,
        "min_fill_ratio": 0.65,
        "window_size": 7,
        "short_term_iou": 0.80,
        "min_gap": 8,
        "max_gap": 25,
        "mid_term_iou": 0.70,
        "min_area_ratio": 0.40,
        "max_center_dist": 0.60,
        "superpixel_method": "hhts",
        "superpixel_count": -1,
        "min_coverage": 0.60,
    },
    "C_void_crowd": {
        "include_void": True,
        "include_crowd": True,
        "prompt_confidence": 0.35,
        "min_fill_ratio": 0.65,
        "window_size": 5,
        "short_term_iou": 0.60,
        "min_gap": 6,
        "max_gap": 30,
        "mid_term_iou": 0.80,
        "min_area_ratio": 0.30,
        "max_center_dist": 0.60,
        "superpixel_method": "hhts",
        "superpixel_count": -1,
        "min_coverage": 0.55,
    },
}

ALL_STAGES = ["semantic", "oversegment", "short_term", "mid_term", "refinement"]


def _cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the SAM3-STEP Video Panoptic Segmentation pipeline.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--dataset",
        choices=list(SUPPORTED_DATASETS),
        default="kitti_step",
        help="Target benchmark taxonomy (`kitti_step` or `vipseg`).",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=None,
        help="Optional VIPSeg root containing `train.txt`/`val.txt`/`test.txt` (auto-detected if omitted).",
    )
    parser.add_argument(
        "--preset",
        choices=sorted(PAPER_PRESETS.keys()),
        default="C_void_crowd",
        help="Paper hyperparameter preset (Table 1). Individual flags override preset values.",
    )
    parser.add_argument(
        "--images-root",
        type=Path,
        default=Path("data/KITTI_STEP/images"),
        help="Root directory containing sequence image folders.",
    )
    parser.add_argument(
        "--gt-root",
        type=Path,
        default=Path("data/KITTI_STEP/panoptic_maps"),
        help="Root directory containing ground-truth STEP PNG panoptic maps (for `--evaluate`).",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs/sam3_step"),
        help="Directory where intermediate and final stage outputs will be stored.",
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
        "--stages",
        nargs="+",
        choices=ALL_STAGES,
        default=ALL_STAGES,
        help="Pipeline stages to execute in order.",
    )
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Evaluate final predictions against `--gt-root` (STQ, AQ, SQ, PAT, PQ, TQ).",
    )
    parser.add_argument(
        "--export-png",
        action="store_true",
        help="Export final `.npz` predictions as standard STEP RGB `.png` files.",
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Write human-readable colorized visualization PNGs during segmentation/refinement.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Torch device for SAM3 inference.",
    )

    # Optional hyperparameter overrides
    parser.add_argument("--prompt-confidence", type=float, default=None, help="Override sigma.")
    parser.add_argument("--min-fill-ratio", type=float, default=None, help="Override tau_f.")
    parser.add_argument("--include-void", dest="include_void", action="store_true", default=None)
    parser.add_argument("--no-void", dest="include_void", action="store_false")
    parser.add_argument("--include-crowd", dest="include_crowd", action="store_true", default=None)
    parser.add_argument("--no-crowd", dest="include_crowd", action="store_false")
    parser.add_argument("--window-size", type=int, default=None, help="Override short-term window w.")
    parser.add_argument("--short-term-iou", type=float, default=None, help="Override tau_st.")
    parser.add_argument("--min-gap", type=int, default=None, help="Override g_min (defaults to w + 1).")
    parser.add_argument("--max-gap", type=int, default=None, help="Override g_max.")
    parser.add_argument("--mid-term-iou", type=float, default=None, help="Override tau_mt.")
    parser.add_argument("--min-area-ratio", type=float, default=None, help="Override tau_rho.")
    parser.add_argument("--max-center-dist", type=float, default=None, help="Override tau_d.")
    parser.add_argument(
        "--superpixel-method",
        choices=["hhts", "etps", "seeds", "slic"],
        default=None,
        help="Superpixel algorithm for Stage 4.",
    )
    parser.add_argument(
        "--superpixel-count",
        type=int,
        default=None,
        help="Target superpixel count (-1 enables HHTS auto-termination).",
    )
    parser.add_argument("--min-coverage", type=float, default=None, help="Override tau_r.")

    return parser.parse_args()


def resolve_params(args: argparse.Namespace) -> dict[str, Any]:
    params = dict(PAPER_PRESETS[args.preset])
    override_keys = [
        "prompt_confidence",
        "min_fill_ratio",
        "include_void",
        "include_crowd",
        "window_size",
        "short_term_iou",
        "min_gap",
        "max_gap",
        "mid_term_iou",
        "min_area_ratio",
        "max_center_dist",
        "superpixel_method",
        "superpixel_count",
        "min_coverage",
    ]
    for key in override_keys:
        val = getattr(args, key)
        if val is not None:
            params[key] = val

    if args.window_size is not None and args.min_gap is None:
        params["min_gap"] = int(params["window_size"]) + 1
    return params


def main() -> None:
    args = parse_args()
    dataset = normalize_dataset_name(args.dataset)
    params = resolve_params(args)

    sequences = resolve_sequences(
        args.sequences,
        dataset=dataset,
        dataset_root=args.dataset_root,
        images_root=args.images_root,
    )

    semantic_root = args.output_root / "01_semantic"
    overseg_root = (
        args.output_root
        / f"00_oversegmentation_{params['superpixel_method']}_s{params['superpixel_count']}"
    )
    short_term_root = args.output_root / "02_short_term"
    mid_term_root = args.output_root / "03_mid_term"
    refined_root = args.output_root / "04_refined"

    print(
        f"SAM3-STEP Pipeline | dataset={dataset} | preset={args.preset} | sequences={len(sequences)}"
    )
    print(f"Hyperparameters: {params}")

    current_panoptic_root = semantic_root

    # Stage 1: Semantic Segmentation
    if "semantic" in args.stages:
        from sam3.model_builder import download_ckpt_from_hf
        from step_by_step.model_builder import get_image_processor
        from step_by_step.segmentation import segment_semantic

        ckpt_path = args.checkpoint if args.checkpoint is not None else download_ckpt_from_hf()
        image_processor = get_image_processor(checkpoint_path=ckpt_path)
        for seq in sequences:
            segment_semantic(
                sequence=seq,
                images_root=args.images_root,
                output_root=semantic_root,
                image_processor=image_processor,
                prompt_confidence=params["prompt_confidence"],
                include_void=params["include_void"],
                include_crowd=params["include_crowd"],
                min_fill_ratio=params["min_fill_ratio"],
                write_visualization=args.visualize,
                dataset=dataset,
            )
        del image_processor
        _cleanup_cuda()
        current_panoptic_root = semantic_root

    # Stage 4a: Precompute Superpixels
    if "oversegment" in args.stages:
        from step_by_step.segmentation import oversegment_sequence

        for seq in sequences:
            oversegment_sequence(
                sequence=seq,
                images_root=args.images_root,
                output_root=overseg_root,
                method=params["superpixel_method"],
                sp_count=params["superpixel_count"],
                write_visualization=args.visualize,
            )

    # Stage 2: Short-Term Instance Tracking
    if "short_term" in args.stages:
        from step_by_step.short_term_tracking import (
            build_sam3_video_tracker,
            run_short_term_tracking,
        )

        tracker = build_sam3_video_tracker(device=args.device)
        for seq in sequences:
            out_dir = short_term_root / seq
            if out_dir.exists() and any(out_dir.glob("*.npz")):
                print(f"[skip short_term] {seq}")
                continue
            run_short_term_tracking(
                sequence=seq,
                semantic_root=current_panoptic_root,
                images_root=args.images_root,
                short_term_root=short_term_root,
                window_size=params["window_size"],
                min_iou=params["short_term_iou"],
                device=args.device,
                tracker=tracker,
                dataset=dataset,
            )
            _cleanup_cuda()
        del tracker
        _cleanup_cuda()
        current_panoptic_root = short_term_root

    # Stage 3: Mid-Term Tracklet Recovery
    if "mid_term" in args.stages:
        from step_by_step.long_term_tracking import (
            BucketConfig,
            LongTermConfig,
            run_long_term_tracking,
        )
        from step_by_step.short_term_tracking import build_sam3_video_tracker

        lt_input_root = short_term_root if short_term_root.exists() else current_panoptic_root
        lt_config = LongTermConfig(
            thing_class_ids=get_thing_class_ids(dataset),
            bidirectional_scoring=False,
            score_weight_iou=1.0,
            score_weight_box=0.0,
            use_geometry_score_bonus=False,
            buckets=(
                BucketConfig(
                    name="middle",
                    min_gap=params["min_gap"],
                    max_gap=params["max_gap"],
                    score_threshold=params["mid_term_iou"],
                    num_src_anchors=1,
                    num_dst_anchors=1,
                    src_strategy="tail",
                    dst_strategy="head",
                    propagation_mode="pair",
                    use_area_ratio_gate=True,
                    use_center_dist_gate=True,
                    min_area_ratio_override=params["min_area_ratio"],
                    max_center_dist_override=params["max_center_dist"],
                ),
            ),
        )
        tracker = build_sam3_video_tracker(device=args.device)
        for seq in sequences:
            out_dir = mid_term_root / seq
            if out_dir.exists() and any(out_dir.glob("*.npz")):
                print(f"[skip mid_term] {seq}")
                continue
            run_long_term_tracking(
                sequence=seq,
                short_term_root=lt_input_root,
                images_root=args.images_root,
                long_term_root=mid_term_root,
                tracker=tracker,
                config=lt_config,
                dataset=dataset,
            )
            _cleanup_cuda()
        del tracker
        _cleanup_cuda()
        current_panoptic_root = mid_term_root

    # Stage 4b: Superpixel Void Filling
    if "refinement" in args.stages:
        from step_by_step.segmentation import refine_segmentation

        ref_input_root = (
            mid_term_root
            if mid_term_root.exists()
            else (short_term_root if short_term_root.exists() else semantic_root)
        )
        for seq in sequences:
            refine_segmentation(
                sequence=seq,
                input_root=ref_input_root,
                images_root=args.images_root,
                oversegmentation_root=overseg_root,
                output_root=refined_root,
                min_coverage=params["min_coverage"],
                write_visualization=args.visualize,
                dataset=dataset,
            )
        current_panoptic_root = refined_root

    if args.export_png:
        from scripts.run_export_panoptic_maps import export_sequence

        export_root = args.output_root / "step_png_export"
        for seq in sequences:
            export_sequence(
                seq,
                args.images_root,
                current_panoptic_root,
                export_root,
                dataset=dataset,
            )
        print(f"Exported STEP RGB PNG maps to: {export_root}")

    if args.evaluate:
        from step_by_step.evaluation import evaluate_sequences

        eval_res = evaluate_sequences(
            sequences, current_panoptic_root, args.gt_root, dataset=dataset
        )
        summary = eval_res["summary"]
        print("\nEvaluation Summary (%):")
        print(
            f"  STQ: {summary['STQ'] * 100:6.2f} | AQ: {summary['AQ'] * 100:6.2f} | "
            f"SQ (IoU): {summary['IoU'] * 100:6.2f}"
        )
        print(
            f"  PAT: {summary['PAT'] * 100:6.2f} | PQ: {summary['PQ'] * 100:6.2f} | "
            f"TQ:       {summary['TQ'] * 100:6.2f}"
        )


if __name__ == "__main__":
    main()
