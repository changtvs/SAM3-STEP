# SAM3-STEP: A Hybrid Framework for Video Panoptic Segmentation

Official implementation of **SAM3-STEP: A Hybrid Framework for Video Panoptic Segmentation**  
*Daniel Edgar Wutz\*, Thomas Vincent Chang\*, Marc Erich Latoschik, and Bartosz von Rymon Lipinski*  
(\*Equal contribution — Nuremberg Institute of Technology & University of Würzburg)

---

## Overview

**SAM3-STEP** adapts the promptable [Segment Anything Model 3 (SAM3)](https://github.com/facebookresearch/sam3) foundation model to the **Segmenting and Tracking Every Pixel (STEP)** task without training a dedicated end-to-end video panoptic architecture. Dataset-specific learning is restricted to frame-level taxonomy alignment of SAM3's image detector while keeping its native video propagation module frozen.

The framework operates across four modular, sequential stages with built-in support for both **KITTI-STEP** (`--dataset kitti_step`: 19 canonical classes, 2 `thing`, `void = 255`) and **VIPSeg** (`--dataset vipseg`: 124 canonical classes, 58 `thing`, `void = 124`):

1. **Semantic Segmentation (`step_by_step/segmentation.py`)** — Exhaustively prompts a taxonomy-aligned SAM3 image detector across all target classes $\Gamma$ ($\sigma$ confidence threshold) and enforces pixel-wise mutual exclusivity via confidence-ordered fill-ratio overlap resolution ($\tau_f$).
2. **Short-Term Instance Tracking (`step_by_step/short_term_tracking.py`)** — Propagates per-frame `thing` masks bidirectionally within a local temporal window $[t - w, t + w]$ using the frozen SAM3 video tracker, aligns projections to frame-level masks via IoU verification ($\tau_{st}$), and chains overlapping matches into locally consistent tracklets.
3. **Mid-Term Tracklet Recovery (`step_by_step/long_term_tracking.py`)** — Reconnects fragmented tracklets across prolonged occlusions ($w < g_{ij} \le g_{\max}$) using scale-consistency ($\tau_\rho$) and spatial-proximity ($\tau_d$) gates followed by direct two-frame SAM3 mask propagation ($\tau_{mt}$) and greedy one-to-one linking.
4. **Superpixel Void Filling (`step_by_step/segmentation.py`)** — Resolves remaining unlabeled boundary gaps (`transient voids`) by dilating surrounding `stuff` masks guided by auto-terminating [HHTS](https://ieeexplore.ieee.org/document/10655714) high-detail superpixels ($\tau_r$).

---

## Benchmark Results & Configurations

### Proposed Hyperparameter Presets (Table 1)

| Preset | Vocabulary $\Gamma$ | $\sigma$ | $\tau_f$ | $w$ | $\tau_{st}$ | $g_{\min}$ | $g_{\max}$ | $\tau_{mt}$ | $\tau_\rho$ | $\tau_d$ | $\tau_r$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`C`** | $\mathcal{C}$ (canonical) | 0.15 | 0.65 | 7 | 0.80 | 8 | 25 | 0.70 | 0.40 | 0.60 | 0.60 |
| **`C_void_crowd`** | $\mathcal{C}_{\text{void,crowd}}$ | 0.35 | 0.65 | 5 | 0.60 | 6 | 30 | 0.80 | 0.30 | 0.60 | 0.55 |

### Quantitative Performance

| Benchmark Split | Configuration | PAT (%) | PQ (%) | TQ (%) | STQ (%) | AQ (%) | SQ (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **KITTI-STEP val** | `C` | 68.65 | 59.94 | 80.33 | **77.20** | **79.13** | **75.31** |
| **KITTI-STEP val** | `C_void_crowd` | **69.72** | **61.38** | **80.70** | 76.70 | 78.73 | 74.72 |
| **KITTI-STEP test** | `C` | — | — | — | 67.72 | **71.52** | 64.13 |
| **KITTI-STEP test** | `C_void_crowd` | — | — | — | **67.94** | 71.39 | **64.67** |
| **VIPSeg val** | `C_void_crowd` | — | — | — | 49.79 | 38.50 | 64.30 |

---

## Installation

### Prerequisites
- Linux or WSL2 with an NVIDIA GPU and CUDA-compatible driver (tested with **Python 3.11**, **CUDA 12.6**, and **PyTorch 2.7.0**)
- C++17 compiler, CMake $\ge 3.18$, and OpenCV C++ development headers (`libopencv-dev` on Ubuntu/Debian or `conda install -c conda-forge opencv pybind11 cmake ninja`) for building the `hhts_py` C++ superpixel extension

### 1. Clone Repository & Apply SAM3 Patch

Clone the repository with submodules and run `tools/apply_patches.py` to initialize `submodules/sam3`, `submodules/hhts`, and `submodules/etps` and apply the local SAM3 sub-window frame-slicing / PNG support patch (`sam3_patch/start_frame.patch`):

```bash
git clone --recurse-submodules https://github.com/changtvs/SAM3-STEP.git
cd SAM3-STEP
git submodule update --init --recursive
python tools/apply_patches.py
```

### 2. Create Conda Environment & Install Python Dependencies

```bash
conda create -n sam3-step python=3.11 -y
conda activate sam3-step
python -m pip install -U pip

# Install PyTorch matching your CUDA runtime (tested with PyTorch 2.7.0 + CUDA 12.6)
python -m pip install torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 \
    --index-url https://download.pytorch.org/whl/cu126

# Install remaining Python dependencies (pins numpy==1.26.4 & opencv-contrib-python-headless),
# the patched SAM3 submodule, and the SAM3-STEP package
python -m pip install -r requirements.txt
python -m pip install -e ./submodules/sam3
python -m pip install -e .
```

### 3. Build C++ Superpixel Extensions (Release Mode)

On Ubuntu or WSL Ubuntu, install the OpenCV C++ development package before building HHTS. It provides the headers, libraries, and `OpenCVConfig.cmake` used by CMake. The Python OpenCV wheel installed above provides the `cv2` bindings.

```bash
sudo apt update
sudo apt install libopencv-dev
```

SAM3-STEP uses the [accelerated HHTS implementation](https://github.com/changtvs/HHTS) in `submodules/hhts/` for Stage 4 Superpixel Void Filling. The Python wrapper in `hhts_py/` builds the pinned C++ source from this submodule. From the repository root, run the following commands inside the active Conda environment:

```bash
git submodule update --init --recursive -- submodules/hhts
CMAKE_ARGS="-DCMAKE_BUILD_TYPE=Release" \
CMAKE_BUILD_PARALLEL_LEVEL=16 \
python -m pip install --no-build-isolation --no-deps --force-reinstall ./hhts_py
```

*(Optional)* Compile **ETPS** if you wish to run the superpixel method ablation study (`--method etps`):

```bash
CMAKE_ARGS="-DCMAKE_BUILD_TYPE=Release" \
CMAKE_BUILD_PARALLEL_LEVEL=16 \
python -m pip install --no-build-isolation --no-deps --force-reinstall ./etps_py
```

Verify your installation:

```bash
python - <<'PY'
import torch, cv2
from hhts_py import compute, compute_with_params, RGB, HSV, LAB
print("torch:", torch.__version__, "| cuda:", torch.version.cuda, "| available:", torch.cuda.is_available())
print("cv2:", cv2.__version__)
from importlib.metadata import version
print("hhts-py:", version("hhts-py"))  # Expected: 1.0.0
PY
```

### 4. Hugging Face Authentication & Cache (Cluster / Zero-Shot Weights)

When SAM3 base weights (including the frozen video tracker) are downloaded automatically from Hugging Face, request access to the gated [SAM3 weights](https://huggingface.co/facebook/sam3) with your Hugging Face account, then authenticate with a read token and optionally redirect the cache away from quota-limited `$HOME` directories on shared HPC clusters:

```bash
# Run from the repository root in the shell used for training or inference.
export HF_HOME="$PWD/hf_cache"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_TOKEN="YOUR_HUGGINGFACE_TOKEN"  # or run: hf auth login
```

---

## Dataset Preparation

All STEP panoptic maps (ground truth and exported predictions) use the 3-channel RGB encoding:
- `R`: semantic class ID (`0..18` with `255 = void` on KITTI-STEP; `0..123` with `124 = void` on VIPSeg)
- `G = instance_id // 256`, `B = instance_id % 256` (`instance_id = 0` for `stuff` classes and `crowd` regions)

### KITTI-STEP (`--dataset kitti_step`)

Organize [KITTI-STEP](http://www.cvlibs.net/datasets/kitti/eval_step.php) under `data/KITTI_STEP/`:

```text
data/KITTI_STEP/
├── images/
│   ├── train/0000/000000.png ...
│   ├── val/0002/000000.png ...
│   └── test/0000/000000.png ...
└── panoptic_maps/
    ├── train/0000/000000.png ...
    └── val/0002/000000.png ...
```

### VIPSeg (`--dataset vipseg`)

Organize [VIPSeg](https://github.com/VIPSeg-Dataset/VIPSeg-Dataset) (`VIPSeg_720P`) under `data/VIPSeg/` with split files (`train.txt`, `val.txt`, `test.txt`) and STEP-encoded RGB panoptic maps:

```text
data/VIPSeg/
├── train.txt
├── val.txt
├── test.txt
└── VIPSeg_720P/
    ├── images/
    │   └── <video_id>/00000001.jpg ...
    └── panoptic_maps/
        └── <video_id>/00000001.png ...   (or nested under train/val/<video_id>/)
```

> Both split-nested (`<root>/val/<seq>`) and flat (`<root>/<seq>`) image and ground-truth layouts are resolved automatically by `step_by_step.sequence.resolve_sequence_dir`.

---

## Taxonomy Alignment (Frame-Level Fine-Tuning)

Run these commands from the repository root with the Conda environment active. Install SAM3's training dependencies:

```bash
(cd submodules/sam3 && python -m pip install -e ".[train]")
```

If your cluster workflow sends notifications using the Linux `mail` command, install it with `sudo apt install mailutils` on Ubuntu. The training command below works without email.

See [`notebooks/finetuning.ipynb`](notebooks/finetuning.ipynb) for the complete step-by-step workflow:

1. **Convert panoptic maps to COCO format** across any of the four paper vocabularies ($\mathcal{C}$, $\mathcal{C}_{\text{void}}$, $\mathcal{C}_{\text{crowd}}$, $\mathcal{C}_{\text{void,crowd}}$) for `kitti_step` or `vipseg`:
   ```python
   from step_by_step.coco_preparation import build_coco_dataset
   from step_by_step.sequence import train_sequences, val_sequences

   build_coco_dataset(
       dataset_directory="data/kitti_step_coco_C_void_crowd",
       images_directory="data/KITTI_STEP/images",
       panoptic_maps_directory="data/KITTI_STEP/panoptic_maps",
       train_sequences=train_sequences,
       val_sequences=val_sequences,
       image_type="png",       # "jpg" for VIPSeg
       include_void=True,      # False for C / C_crowd
       include_crowd=True,     # False for C / C_void
       dataset="kitti_step",   # or "vipseg"
   )
   ```
2. **Fine-tune SAM3's image detector** following the official [SAM3 Training Guide](https://github.com/facebookresearch/sam3/blob/main/README_TRAIN.md) for 20 epochs (`batch_size=1`, `bfloat16`, AdamW with `weight_decay=0.1`, inverse square-root schedule, base learning rates `8e-5` transformer / `2.5e-5` vision backbone / `5e-6` language encoder) while keeping the video tracker untouched.
   The [training YAML](configs/training/kitti_step_C_void_crowd.yaml) is configured for KITTI-STEP with the `C_void_crowd` vocabulary. Copy it into SAM3's Hydra config directory and start training on one GPU:

   ```bash
   export SAM3_STEP_ROOT="$(pwd)"
   cp configs/training/kitti_step_C_void_crowd.yaml submodules/sam3/sam3/train/configs/
   (cd submodules/sam3 && python sam3/train/train.py -c configs/kitti_step_C_void_crowd.yaml --use-cluster 0 --num-gpus 1)
   ```

   For a one-epoch test, make a copy with `trainer.max_epochs: 1` and a fresh `paths.experiment_log_dir` so SAM3 does not resume a previous run. Pass the copy's filename after `-c configs/`. One epoch still processes the training split. For another vocabulary or dataset, point the YAML at its converted COCO directory (`train/` and `valid/`) and choose a separate output directory. The JSON files directly under `configs/` configure tracking experiments.

3. **Trim the training checkpoint** into a lightweight detector-only `.pt` file for inference:
   ```python
   from step_by_step.checkpoint_trimming import trim_finetuned_checkpoint

   trim_finetuned_checkpoint(
       "outputs/sam3_train_kitti_step_C_void_crowd/checkpoints/checkpoint_20.pt",
       "checkpoints/sam3_kitti_step_C_void_crowd.pt",
   )
   ```
   For a one-epoch run, trim `checkpoints/checkpoint_1.pt` under the experiment log directory you selected. Pass the trimmed file's path to `--checkpoint` during inference.

---

## Running SAM3-STEP Inference

For deterministic behavior across runs, set `export PYTHONHASHSEED=0` in your shell prior to launching experiments.

### Option A: End-to-End Pipeline CLI (`scripts/run_pipeline.py`)

Run all four stages with the paper's `C_void_crowd` or `C` hyperparameter preset from Table 1:

```bash
# KITTI-STEP validation with C_void_crowd preset + STQ & PAT evaluation
python -m scripts.run_pipeline \
    --dataset kitti_step \
    --preset C_void_crowd \
    --images-root data/KITTI_STEP/images \
    --gt-root data/KITTI_STEP/panoptic_maps \
    --checkpoint checkpoints/sam3_kitti_step_C_void_crowd.pt \
    --output-root outputs/kitti_val_C_void_crowd \
    --sequences val \
    --evaluate

# KITTI-STEP test benchmark with C preset + RGB PNG export
python -m scripts.run_pipeline \
    --dataset kitti_step \
    --preset C \
    --images-root data/KITTI_STEP/images \
    --checkpoint checkpoints/sam3_kitti_step_C.pt \
    --output-root outputs/kitti_test_C \
    --sequences test \
    --export-png

# VIPSeg validation transfer with C_void_crowd preset
python -m scripts.run_pipeline \
    --dataset vipseg \
    --dataset-root data/VIPSeg \
    --preset C_void_crowd \
    --images-root data/VIPSeg/VIPSeg_720P/images \
    --gt-root data/VIPSeg/VIPSeg_720P/panoptic_maps \
    --checkpoint checkpoints/sam3_vipseg_C_void_crowd.pt \
    --output-root outputs/vipseg_val_C_void_crowd \
    --sequences val \
    --evaluate
```

With `--evaluate`, the pipeline prints percentages for the last selected panoptic stage after all selected sequences finish. To save metrics or compare stages from an existing run, use the standalone evaluator below.

Any individual hyperparameter (`--prompt-confidence`, `--min-fill-ratio`, `--window-size`, `--short-term-iou`, `--max-gap`, `--mid-term-iou`, `--min-area-ratio`, `--max-center-dist`, `--superpixel-method`, `--superpixel-count`, `--min-coverage`) or subset of `--stages` (`semantic`, `oversegment`, `short_term`, `mid_term`, `refinement`) can be overridden via CLI flags.

### Option B: Stage-by-Stage Execution & Parameter Sweeps

Each modular stage can also be executed independently — ideal when caching Stage 1 semantic maps and HHTS superpixels once before running tracking/refinement parameter sweeps:

```bash
# 1. Exhaustive SAM3 Semantic Segmentation
python -m scripts.run_segmentation \
    --dataset kitti_step \
    --images-root data/KITTI_STEP/images \
    --output-root outputs/versioned_outputs/semantic-C_void_crowd+c35+v1+cr1+f65 \
    --checkpoint checkpoints/sam3_kitti_step_C_void_crowd.pt \
    --sequences val \
    --prompt-confidence 0.35 \
    --min-fill-ratio 0.65 \
    --include-void \
    --include-crowd

# 2. Precompute HHTS Superpixels (-1 = auto-termination; or e.g. 1000)
python -m scripts.run_oversegmentation \
    --dataset kitti_step \
    --images-root data/KITTI_STEP/images \
    --output-root outputs/versioned_outputs/oversegmentation-hhts+s-1 \
    --sequences val \
    --method hhts \
    --sp-count -1

# 3. Run Short-Term Tracking -> Mid-Term Recovery -> Superpixel Refinement (+ Evaluation)
python -m step_by_step.experiments.run_tracking_experiments \
    --config configs/kitti_step_C_void_crowd.json

# Consolidate per-run CSV logs into outputs/experiments/results.csv
python -m step_by_step.experiments.aggregate_results \
    --experiments-root outputs/experiments
```

### SLURM Cluster Execution (`jobs/`)

Ready-to-use SLURM job templates are provided in [`jobs/`](jobs/) and configured via environment variables (`DATASET`, `DATA_ROOT`, `IMAGES_ROOT`, `OUTPUT_ROOT`, `CHECKPOINT_PATH`, `SEQUENCES`, `CONFIG_PATH`):
- `sbatch jobs/job_segmentation.sh` — Stage 1 fine-tuned semantic segmentation
- `sbatch jobs/job_segmentation_hf.sh` — Stage 1 zero-shot HuggingFace baseline
- `sbatch jobs/job_oversegment.sh` — Stage 4a superpixel precomputation
- `sbatch jobs/job_tracking.sh` — Stages 2–4 experiment/ablation runner (`CONFIG_PATH=...`)
- `sbatch jobs/job_refinement.sh` — Standalone Stage 4b superpixel void refinement

---

## Experiment Configuration Reference (`configs/`)

Ready-to-use configurations are provided in [`configs/kitti_step_C.json`](configs/kitti_step_C.json), [`configs/kitti_step_C_void_crowd.json`](configs/kitti_step_C_void_crowd.json), and [`configs/vipseg_C_void_crowd.json`](configs/vipseg_C_void_crowd.json).

- **Parameter Sweeps:** `run_tracking_experiments.py` evaluates the Cartesian product `input_versions × short_term_configs × long_term_configs × refinement_configs` across all stages listed in `"pipeline"` (any subset of `["short_term", "long_term", "refinement"]`).
- **Top-Level Fields:**
  - `experiment_name`: Identifier written to summary and per-sequence CSV logs.
  - `dataset`: `"kitti_step"` (default) or `"vipseg"`.
  - `split` / `sequences`: Split shorthand (`"val"`, `"test"`, `"train"`, `"train+val"`), a `.txt` split file path, or an explicit list of sequence IDs (e.g. `["val/0002", "val/0006"]` or `["0002", "0006"]`).
  - `evaluate`: Set `true` on `val` splits and `false` on `test` splits (where ground truth is unavailable).
  - `skip_existing`: Skips a sequence when its output directory contains at least as many `.npz` files as input frames. After an interrupted run, check frame names and remove any incomplete files before resuming.
- **Stage Config Fields & Naming Convention:**
  - `short_term_configs`: `name` (e.g. `"w7+iou80"`), `window_size` ($w$), `min_iou` ($\tau_{st}$; alias `iou_threshold` also accepted).
  - `long_term_configs`: `name` (e.g. `"gap8-25+t70+bi0+a1x1+gAC-ar40-cd60"`), `min_gap` ($g_{\min}$), `max_gap` ($g_{\max}$), `threshold` ($\tau_{mt}$), `propagation_mode` (`"pair"` or `"sequence"`), `use_area_ratio_gate` / `min_area_ratio` ($\tau_\rho$), `use_center_dist_gate` / `max_center_dist` ($\tau_d$), `num_src_anchors` / `num_dst_anchors`, `src_strategy` / `dst_strategy`, `bidirectional`.
  - `refinement_configs`: `name`, `oversegmentation_version` (or `oversegmentation_root`), `min_coverage` ($\tau_r$), `ignore_thing_classes`.
  - *Naming tip:* Encode only stage parameters in `"name"` — `run_tracking_experiments.py` automatically prepends `stracking-`, `ltracking-`, and `refinement-` along with the upstream input version.

---

## Standalone Evaluation, Visualization & Benchmark Export

Evaluate one or more prediction directories (`.npz` or STEP RGB `.png`) against ground-truth annotations:

```bash
python -m scripts.run_evaluation \
    --dataset kitti_step \
    --pred-roots outputs/kitti_val_C_void_crowd/04_refined \
    --gt-root data/KITTI_STEP/panoptic_maps \
    --sequences val \
    --output-json outputs/kitti_val_C_void_crowd/metrics.json
```

For a single training sequence, evaluate the saved tracking stages directly. For example, if the pipeline ran on `train/0012` under `outputs/tracking_train_0012_smoke`:

```bash
python -m scripts.run_evaluation \
    --dataset kitti_step \
    --pred-roots outputs/tracking_train_0012_smoke/02_short_term outputs/tracking_train_0012_smoke/03_mid_term \
    --gt-root data/KITTI_STEP/panoptic_maps \
    --sequences train/0012 \
    --output-json outputs/tracking_train_0012_smoke/metrics.json
```

The experiment runner also writes summary CSVs to `csv_runs/` and sequence-level CSVs to `csv_runs_per_sequence/` under its configured experiments directory when evaluation is enabled.

The standalone evaluator's terminal table shows percentages. The JSON contains summary and per-sequence scores on a 0-1 scale. Its `IoU` field corresponds to the SQ column in the terminal (the semantic component of STQ).

Export internal `.npz` panoptic maps to standard 3-channel STEP RGB `.png` files for official benchmark server submission:

```bash
python -m scripts.run_export_panoptic_maps \
    --dataset kitti_step \
    --panoptic-maps-root outputs/kitti_test_C/04_refined \
    --images-root data/KITTI_STEP/images \
    --export-root outputs/kitti_test_C/step_png_export \
    --sequences test
```

For qualitative video rendering with temporally persistent colors blended onto RGB frames, use `PanopticMap.get_labeled_thing_visualization(image=..., mode="instance", palette=shared_palette)` (or `mode="semantic"`).

---

## Repository Structure

```text
├── configs/                        # JSON configs for KITTI-STEP (C, C_void_crowd) & VIPSeg
│   └── training/                   # SAM3 detector training YAML
├── etps_py/                        # Optional pybind11 wrapper for ETPS superpixels
├── hhts_py/                        # pybind11 wrapper for accelerated HHTS superpixels
├── jobs/                           # Parameterized SLURM batch script templates (seg, overseg, tracking, refine)
├── notebooks/
│   ├── cityscapes_class_definitions.json
│   ├── kitti_step_class_labels.json
│   ├── vipseg_class_labels.json    # 124 VIPSeg classes + void (124)
│   └── finetuning.ipynb            # COCO dataset conversion, SAM3 fine-tuning notes & checkpoint trimming
├── sam3_patch/
│   └── start_frame.patch           # Sub-window frame slicing & PNG support patch for SAM3
├── scripts/
│   ├── run_pipeline.py             # End-to-end 4-stage pipeline CLI with Table 1 presets
│   ├── run_segmentation.py         # Stage 1 CLI: Exhaustive SAM3 semantic segmentation
│   ├── run_oversegmentation.py     # Stage 4a CLI: Superpixel extraction (HHTS, ETPS, SEEDS, SLIC)
│   ├── run_refinement.py           # Stage 4b CLI: Superpixel-guided void filling
│   ├── run_evaluation.py           # STQ (STQ, AQ, SQ) and PAT (PAT, PQ, TQ) evaluation CLI
│   └── run_export_panoptic_maps.py # Export .npz maps to standard STEP RGB .png format
├── step_by_step/                   # Core SAM3-STEP Python library
│   ├── checkpoint_trimming.py      # Strip optimizer state & normalize SAM3 detector weight keys
│   ├── coco_preparation.py         # Convert STEP/VIPSeg maps to COCO format (C, C_void, C_crowd, C_void,crowd)
│   ├── evaluation.py               # Sequence evaluation entry points
│   ├── evaluation_metrics/         # Streaming STQ & PAT metric implementation
│   ├── experiments/                # Grid-search experiment runner & CSV result aggregator
│   ├── long_term_tracking.py       # Stage 3: Mid-Term Tracklet Recovery
│   ├── model_builder.py            # SAM3 image detector & processor loader
│   ├── panoptic_map.py             # 32-bit RGBA PanopticMap data structure & LUT visualization
│   ├── segmentation.py             # Stage 1 prompting/overlap resolution & Stage 4 superpixel void filling
│   ├── semantics.py                # KITTI-STEP & VIPSeg class mappings and text prompt generation
│   ├── sequence.py                 # Split definitions, VIPSeg .txt loaders & flat/nested path resolution
│   └── short_term_tracking.py      # Stage 2: Bidirectional Short-Term Instance Tracking
├── submodules/
│   ├── sam3/                       # Facebook Research SAM3 (git submodule)
│   ├── hhts/                       # Accelerated HHTS C++ library (git submodule)
│   └── etps/                       # ETPS superpixels (git submodule, optional)
└── tools/
    └── apply_patches.py            # Initializes git submodules and applies sam3_patch/*.patch
```

---

## License

The SAM3-STEP codebase in this repository is licensed under the [Apache License 2.0](LICENSE).

External submodules, pretrained weights, and benchmarks remain subject to their respective upstream licenses, including [SAM3](https://github.com/facebookresearch/sam3) (`submodules/sam3`), [ETPS](https://bitbucket.org/mboben/spixel) (`submodules/etps`), [KITTI-STEP](http://www.cvlibs.net/datasets/kitti/eval_step.php), and [VIPSeg](https://github.com/VIPSeg-Dataset/VIPSeg-Dataset).

---

## Citation

If you find **SAM3-STEP** useful in your research, please cite our paper:

```bibtex
@inproceedings{wutz2026sam3step,
  title     = {{SAM3-STEP}: A Hybrid Framework for Video Panoptic Segmentation},
  author    = {Wutz, Daniel Edgar and Chang, Thomas Vincent and Latoschik, Marc Erich and von Rymon Lipinski, Bartosz},
  year      = {2026}
}
```

## Acknowledgements

This work is funded by the Federal Ministry of Education and Research (BMBF Germany, No. 01IS23007B) and the Bavarian Academic Forum (Joint Academic Partnership Digitalisation). We thank the authors of [SAM3](https://github.com/facebookresearch/sam3), [HHTS](https://ieeexplore.ieee.org/document/10655714), [STEP](https://github.com/google-research/deeplab2), [VIPSeg](https://github.com/VIPSeg-Dataset/VIPSeg-Dataset), and [MAPT / PAT](https://ieeexplore.ieee.org/document/11246537) for making their models, benchmarks, and metrics publicly available.
