# Stage-1 data generation (Leonardo)

Recreates the course's `project2_{train,val,minival}.h5/.txt` from raw KITTI with OpenPCDet's pretrained
PointRCNN (stage 1 only: PointNet++ backbone, point head, proposal NMS). Format and design: `../STAGE1_PLAN_LEONARDO.md`.

## Locations

| what | path |
|---|---|
| raw KITTI (`training/`, `testing/`, original zips) | `$WORK/kitti` |
| generated data (`config.yaml -> data.root_dir`) | `$WORK/kitti/project2_stage1` |
| venv, OpenPCDet clone (+ infos), checkpoint | `$WORK/pcdet/{venv,OpenPCDet,ckpt}` |

`$WORK = /leonardo_work/EUHPC_D35_212`, account `EUHPC_D35_212`.

## Steps (in order)

| step | command | where |
|---|---|---|
| environment + OpenPCDet build + checkpoint | `bash setup_env.sh` | login node (internet) |
| OpenPCDet KITTI infos | `sbatch create_infos.sh` | serial partition |
| GT conversion unit test | `python -I test_gt_roundtrip.py --split val` | login node |
| pretrained model sanity check | `sbatch eval_pretrained.sh` | 1 A100 |
| extraction (val, then train; resumable) | `sbatch extract_stage1.sh` | 1 A100 |
| minival (250 random val frames, seed 0) | `python -I make_minival.py --root $WORK/kitti/project2_stage1` | login node |
| verification + plots | `sbatch check_h5.sh val minival train` | 1 A100 |

Activate the environment with
`module load python/3.11.7 cuda/12.2 gcc/12.2.0 && source $WORK/pcdet/venv/bin/activate`.

## Notes / deviations from the course data

- Cars only: every point's box is decoded with the Car mean size and proposals are ranked by the Car logit,
  i.e. the Pedestrian/Cyclist logits are ignored before NMS (NMS 0.85, 300 proposals train / 100 val).
- `detections` column 14 = sigmoid(Car logit); columns 2-6 (alpha, projected 2D box) are filled, 0-1 are 0.
- `target` = the `Car` rows of `label_2` (columns truncated..rotation_y) + score 1. `Van`/`DontCare` are not included,
  as in the course data.
- `features` are stored as float16; `seg` = sigmoid(Car logit) per point.
- Points: camera-FOV filter + range `[0, 70.4] x [-40, 40] x [-3, 1]` m (LiDAR frame), then 16,384 sampled with
  `np.random.seed(int(frame_id))`.
- The checkpoint was trained on the train split, so train proposals are better than val proposals.
- Local patch to the OpenPCDet clone: Argoverse-2 import made optional (see `setup_env.sh`).
- Pretrained check (OpenPCDet eval on val): Car 3D AP@0.7 R11 easy/mod/hard = 88.66 / 78.58 / 77.69
  (model zoo: 78.70 moderate).
