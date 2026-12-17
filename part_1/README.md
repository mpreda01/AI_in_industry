# Part 1: semantic segmentation and monocular depth estimation

From a single RGB image of the [Synscapes](https://synscapes.on.liu.se/) driving dataset, the models predict a
semantic segmentation map (19 classes) and a dense depth map. Encoder: ResNet-18, trained from scratch on 256x256 crops.

| Model | Config | Description |
| --- | --- | --- |
| Segmentation baseline | `configs/baseline_semseg.yaml` | DeepLabV3+ (ASPP + decoder with a 1/4 skip) |
| Depth baseline | `configs/baseline_depth.yaml` | the same network with one depth output |
| Joint | `configs/joint.yaml` | one shared ASPP and decoder, 19 + 1 output channels |
| Branched | `configs/branched.yaml` | shared encoder, one ASPP and decoder per task |
| AdaBins_1 | `configs/adaptive_depth.yaml` | adaptive bins from the decoder features (first-round design) |
| AdaBins_2 | `configs/adaptive_depth_handout.yaml` | adaptive bins from the bottleneck, each bin projected to a depth value |

The ablation study removes one component at a time (ASPP, decoder skip, transformer blocks, positional embedding,
chamfer loss) and compares L1 with SILog, 3 seeds per configuration. Depth is evaluated on full frames and on stitched
256x256 tiles (the training size). Every validation and test result is in `results/ablation/`; cleaned runs and
checkpoints are on [Hugging Face](https://huggingface.co/datasets/MZR1/ai_in_industry_part1_results).

## Organization

| Path | Content |
| --- | --- |
| `source/` | models, datasets, losses, metrics, training (`scripts/train.py`) and evaluation (`scripts/diagnose_resolution.py`) |
| `configs/` | one file per experiment (base models and ablations); `config.yaml` documents every key |
| `cluster/` | SLURM scripts: environment, dataset download and preprocessing, training and evaluation jobs |
| `results/` | `ablation/` (evaluations and training curves), `dataset/` (preprocessing records), `training/` (first round) |
| `doc/` | `training_system.md`, `dataset.md`, `resolution_diagnosis.md`, `backup.md`, the presentation |
| `img/` | training plots of the first round |
| `tests/` | unit and end-to-end tests (CPU) |

## How to use

From `part_1/`, with Python 3.11-3.13 and `pip install -r requirements.txt` (paths in configs and arguments are absolute;
the configs hold the paths of the original setup, override them as below):

```bash
# dataset: download and preprocess Synscapes as in doc/dataset.md
python -m source.scripts.train --config "$PWD/configs/branched.yaml" experiment.seed=42 \
    paths.dataset_root=<abs path to processed data> paths.output_dir=<abs path for runs>
python -m source.scripts.diagnose_resolution --run-dir <run> --checkpoint <run>/checkpoints/last-epoch49.ckpt \
    --modes full tiled --split val --out <result.json>
python -m pytest -q
```

On a SLURM cluster, `cluster/train.sbatch` and `cluster/diagnose_resolution.sbatch` run the same commands as jobs (set
the folders in `cluster/env.sh` first). Details in `doc/training_system.md` and `doc/resolution_diagnosis.md`.
