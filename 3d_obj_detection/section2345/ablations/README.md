# Ablations A–D and PointPainting (P) of the stage-2 refinement

All runs: same data, sampling, network, losses, optimiser and 100-epoch schedule (learning rate halved at
epochs 30, 60, 90) as the two reference runs on Leonardo: `baseline100` (template, `config_100ep.yaml`) and
`residual100` (full proposal-relative model, `config_residual.yaml`). With default options the code is
identical to the one of `residual100`, so A0 need not be re-run; re-running it on Euler only measures the
run-to-run (and hardware) noise. Report the best epoch (by moderate AP@0.7, as the checkpoint) **and** the final
epoch, because the best epoch is picked on val.

## A: what makes the proposal-relative model work?

The proposal-relative model changes several things at once (`residual.py`). Every row changes one option of the
full model (A0), except the template, which is the existing run.

| run | input points | box target | heading target | size target |
|---|---|---|---|---|
| template (`baseline100`, existing) | camera frame | absolute box | absolute | meters |
| A1_absolute_input | camera frame | correction, offsets in camera axes | wrapped to ±π/2 | log ratio |
| A2_centered_input | translated to the proposal, **not rotated** | correction, offsets in camera axes | wrapped to ±π/2 | log ratio |
| **full model (`residual100`, existing; A0 = optional re-run)** | proposal frame (translated + rotated) | correction, offsets in proposal axes | wrapped to ±π/2 | log ratio |
| A3_no_heading_wrap | proposal frame | correction | **wrapped to ±π** (flip penalised) | log ratio |
| A4_absolute_size (optional) | proposal frame | correction | wrapped to ±π/2 | **meters** |

How to read it:
- template → A1: the effect of predicting a correction (the "head start": zero output = the proposal), without
  any invariance of the input.
- A1 → A2 → A0: translation invariance, then rotation invariance of the input.
- A0 vs A3: the effect of not penalising the 180° heading ambiguity.
- A0 vs A4: whether the template's size collapse comes from badly scaled size targets.

There is no "proposal-frame input + absolute targets" run: in the proposal frame the network cannot see where
the proposal is in the scene, so it cannot predict an absolute position.

The options are `data` keys (defaults = the full model, so older configs are unchanged):
`input_frame: absolute | centered | canonical`, `heading_period: pi | 2pi`, `size_encoding: log | absolute`.

## B: which per-point inputs does stage 2 need?

All on top of the full model. `data.point_features` lists the per-point features after the 3 coordinates
(`dataset.POINT_FEATURES`); `model.channel_in` must equal their channel count (checked by `train.py`).

| run | point_features | channels |
|---|---|---|
| B1_xyz_only | none (coordinates only) | 0 |
| B2_light_features | seg (stage-1 car score), intensity, range / 70 m | 3 |
| **full model (`residual100`)** | stage1 (128-dim PointNet++ features) | 128 |
| B3_stage1_plus | stage1 + seg + intensity + range | 131 |

`range` matters because the proposal-frame input removes the distance from the sensor, and with it the
expected point density of the car.

## C: how the points of a proposal are collected (RoI pooling, `utils/task2.py`)

Full model, one setting changed (reference: delta 1 m, 512 points).

| config | change | question |
|---|---|---|
| C1_delta0 | `delta: 0.0` | no margin: less clutter, but parts of the car outside a misplaced proposal are lost; proposals with no point inside are discarded |
| C2_delta2 | `delta: 2.0` | more context, more clutter, fewer of the fixed points on the car |
| C3_points128 | `max_points: 128` | coarser shape, cheaper |
| C4_points1024 | `max_points: 1024` | more detail on near cars, about 2x compute |

## D: what the confidence score is trained to predict (`utils/task4.py`)

| config | change |
|---|---|
| D1_soft_iou | `loss.cls_target: soft_iou`: BCE target = clip((IoU - 0.25) / 0.5, 0, 1) over all proposals, instead of 1 for IoU >= 0.6 and 0 for IoU <= 0.45 (default `binary`) |

Soft targets give lower scores overall, so the fixed `t_score: 0.3` may drop good boxes: re-evaluate the best checkpoint at `t_score: 0.1` as well.

## P: PointPainting with part 1 (`painting/`)

Part 1's branched DeepLabV3+ (Synscapes) runs on each KITTI left image; every stage-1 point gets the 19 class
probabilities of the pixel it projects to (`painting/paint_points.py` -> `project2_<split>_paint.h5`, next to the
original h5 files, which are not modified). `painting/check_part1_on_kitti.py` measures part 1 on KITTI against LiDAR.
Both runs use the C1 setting (delta 0); compare with C1_delta0 and C1_delta0_seed2.

| config | per-point input | channel_in |
|---|---|---|
| P1_paint_car | stage-1 features + P(car) | 129 |
| P2_paint19 | stage-1 features + 19 class probabilities | 147 |

## How to run (Euler, from `problem2_and_3/`)

One-time setup:
1. `bash ablations/setup_euler.sh` on a login node: venv on top of the cluster's torch module, with
   `pointnet2_ops` compiled for the 2080 Ti / A100 / 3090 / 4090 GPUs. Everything goes under
   `STAGE2_ROOT` (default `$SCRATCH/stage2`, see `ablations/env_euler.sh`).
   If the compile is interrupted, rebuild as a CPU job: `sbatch ablations/build_pointnet2_euler.sh`.
   GPU check without data: `PYTHONPATH=..:. python tests/test_model_gpu.py` on a GPU node.
2. Copy the stage-1 data from Leonardo into `$STAGE2_ROOT/data`: `project2_{train,val,minival}.h5` and
   `.txt` from `/leonardo_work/EUHPC_D35_212/kitti/project2_stage1/` (about 35 GB).

Then:
```bash
PYTHONPATH=..:. python tests/test_ablation.py      # CPU, no data
bash ablations/submit_euler.sh --smoke              # every config: 20 train batches + 20 val frames
bash ablations/submit_euler.sh                      # A1-A4, B1-B3: 100 epochs each, one RTX 4090 each (--gpus=rtx_4090:1)
bash ablations/submit_euler.sh ablations/A1_*.yaml  # or a subset (A0 only when named)
sbatch ablations/train_euler.sh --resume $SCRATCH/stage2/runs/<run_name>   # continue a run stopped at 24 h
```
Logs: `problem2_and_3/logs/`. Runs, checkpoints and offline wandb logs: `$SCRATCH/stage2/runs/<run_name>/`.
