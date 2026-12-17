# Input-resolution diagnosis (depth and segmentation)

The adaptive-bins model (`adaptive_depth`) resizes its 1/4-resolution decoder features to a fixed 16x16 grid
(`LatentsExtractor`, bilinear, no antialiasing); the 256 grid cells become the 256 latents, one per bin. On the 256x256
training crops (features 64x64) each cell summarizes a 4x4 area; on the 1440x704 validation frames (features 360x176)
bilinear resizing samples only a few feature points per cell, from a non-square area. The tool measures how much of
the validation error comes from this difference in input size, on one checkpoint, without retraining. Every model is
trained on random 256x256 crops; the `tiled` mode evaluates any model, depth and segmentation, on inputs of that size.

## Modes

All modes use the validation split (2500 images) by default, or the test split (2500 images) with `--split test`, the
validation transforms and `MetricsDepth` / `MetricsSemseg`, as validation during training does. Tasks: every task of
the run by default (`--tasks depth semseg` to choose).

| Mode | Input to the model | Models |
| --- | --- | --- |
| `full` | full frames, as in validation; must reproduce the metrics logged for the checkpoint epoch | all |
| `tiled` | overlapping square tiles (default: training-crop size, stride half a tile), predicted separately; depth values and segmentation logits averaged where tiles overlap, class = arg max | all |
| `full_areapool` | full frames, latent grid area-averaged (`adaptive_avg_pool2d`) instead of bilinearly resized; inference only, same weights; depth only | models with a `LatentsExtractor` |

Reading: `tiled` and `full_areapool` much better than `full` on the adaptive model, while `tiled` costs little on a
convolutional model (`baseline_depth`), means the adaptive model depends on input size through the latent sampling.

## Run on the cluster

```bash
RUN=/scratch.hpc/marco.zocco2/industry/runs/<run>
sbatch /scratch.hpc/marco.zocco2/AI_in_industry/part_1/cluster/diagnose_resolution.sbatch \
    "$RUN" "$RUN"/checkpoints/<checkpoint>
```

`<checkpoint>`: `best-epochNN.ckpt` (best by the training monitor, full-frame validation), `last-epochNN.ckpt` (latest
epoch, kept when `trainer.save_last_checkpoint` is true) or `epochNN.ckpt` (every N epochs, kept when
`trainer.checkpoint_every_n_epochs` is set). The epoch is read from the file name.

Optional arguments: `--split test` (default `val`; see below), `--modes full tiled full_areapool` (default: every mode
the model supports), `--tasks depth semseg` (default: every task of the run), `--tile N`, `--stride N`. The job refuses
a run directory outside `industry/runs`, any other checkpoint file, and uncommitted
changes in the repo. It only reads the run directory.

Output: `industry/diagnostics/<run>_<checkpoint>_<time>_job<id>.json` (an existing file is never overwritten) with, per mode,
the depth metrics (`metrics`, difference to the metrics logged at the checkpoint epoch in `minus_logged`), the
segmentation metrics (`semseg_metrics`, `semseg_minus_logged`; mean and per-class IoU), the number of images and the
time; plus the tasks, the tile settings and the commit, host and device of the diagnosis. Job log:
`industry/logs/ai_in_industry_diagnose_<job>.log`; one line per mode is printed there as well.

Test split (`--split test`): for the final evaluation, once the configuration is frozen. No comparison with logged
metrics (training logs validation only), so the JSON has no `minus_logged` / `semseg_minus_logged` and no logged values;
`split` is `test`, and the output name carries `_test`:
`industry/diagnostics/<run>_<checkpoint>_test_<time>_job<id>.json`.
Each checkpoint is evaluated on the test split once: the tool refuses a second test evaluation of the same run and
checkpoint when the output folder already holds one (checked before loading the model), and refuses `--limit-batches`
with the test split. Two test jobs for the same checkpoint submitted at the same time are not caught (neither result
exists yet); submit each checkpoint once.

Locally (any machine with the dataset): `python -m source.scripts.diagnose_resolution --run-dir <abs> --checkpoint
<abs> --out <abs .json>` from `part_1/`.
