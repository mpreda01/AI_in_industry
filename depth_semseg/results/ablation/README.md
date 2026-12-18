# Part 1 results: evaluations and training curves

Raw results of the Part 1 study on Synscapes (depth estimation and semantic segmentation): the 5 base models, the
ablation variants and the test-set evaluation. Every number is per run (seeds 42, 43, 44 for each configuration); no
averages. No dataset images and no paths are included. A run is identified by its folder name
`<configuration>_seed<seed>_<start time>`.

## Files

- `evaluations.csv`: one row per evaluation and mode, made after training with `part_1/source/scripts/diagnose_resolution.py`.
- `curves.csv`: one row per run and epoch, from the training log (`csv/version_0/metrics.csv` of each run).

Common columns: `run`, `configuration`, `seed`, `train_commit` (git commit the run was trained with).

## evaluations.csv

| Column | Meaning |
| --- | --- |
| `split` | `val` (2500 validation images) or `test` (2500 test images) |
| `checkpoint`, `checkpoint_epoch` | checkpoint file and its epoch (0-based; 49 = last of 50 epochs) |
| `mode` | `full`: whole frame (1440x704) in one pass; `tiled`: overlapping tiles of `tile` x `tile` pixels every `stride` pixels, predictions averaged where tiles overlap and stitched back to the full frame; `full_areapool`: whole frame, adaptive model only, latent grid pooled by area instead of bilinear resize (diagnosis only) |
| `num_images`, `images_with_valid_depth` | images evaluated; images with at least one valid depth pixel |
| `evaluated_at` | time of the evaluation (some checkpoints were evaluated more than once, with identical results) |
| `depth_*` | depth metrics, computed per image over valid pixels (ground truth > 0; depths clamped at 0.01 m) and averaged over images |
| `semseg_*` | segmentation: `semseg_mean_iou` and the IoU of each of the 19 classes, in %, over the whole split |

Depth metrics: `si_log_rmse` = 100 x scale-invariant RMSE of log depth (lower is better); `delta1` / `delta2` / `delta3` =
% of pixels with max(pred/gt, gt/pred) < 1.25 / 1.25^2 / 1.25^3; `mae`, `rmse` in metres; `rel` = mean |pred - gt| / gt;
`rel_squared` = mean (pred - gt)^2 / gt^2; `log_mae`, `log_rmse` on natural-log depth; `inv_mae`, `inv_rmse` in 1/m.

## curves.csv

One row per run and epoch. `loss_train/*` columns are logged every 50 training steps and averaged here over the logged
steps of the epoch (`train_rows` = how many); every other column is the validation result of that epoch, logged once,
on full frames: `loss_val/*`, `metrics_task_depth/*` (as above), `metrics_task_semseg/*` (mean IoU and per class, %),
`metrics_summary/*` (checkpoint-selection score: depth 50 - SI-logRMSE, segmentation mIoU - 50, both floored at 0;
total = their mean). `last_step` = last optimizer step of the epoch.
