# Ablation results (validation AP, stage-2 refinement)

Output of `ablations/collect_results.py`, run on 2026-12-17 on Euler over all full (non-smoke) runs in
`$STAGE2_RUNS` (`/cluster/scratch/rasali/stage2/runs`), read from their offline wandb logs.
`best` = epoch with the highest moderate AP@0.7 (the saved checkpoint), `last` = final epoch (100).
Resumed runs (A4, E4) have their wandb folders merged by epoch. A0 was not re-run on Euler: the reference
full model is `residual100` (Leonardo), and the template is `baseline100`.

Checkpoints (`epochXX-m_map70_*.ckpt` = best, `last.ckpt`) and each run's `config.yaml` are copied to
`problem2_and_3/checkpoints/<run>/` (not in git).

```
run                                          epoch   AP@0.5 (e / m / h)     AP@0.7 (e / m / h)
G0_1212-0005_A1_absolute_input_e8266     best  88   86.0 / 75.0 / 74.4     43.6 / 30.9 / 29.9
                                         last 100   85.8 / 74.8 / 74.2     39.6 / 28.0 / 27.3
G0_1212-0007_A2_centered_input_7217b     best  41   93.5 / 87.8 / 87.4     79.2 / 71.9 / 65.9
                                         last 100   92.1 / 87.7 / 87.2     74.7 / 69.8 / 64.8
G0_1212-1000_A3_no_heading_wrap_a8a18    best  43   93.6 / 87.8 / 87.3     79.9 / 72.6 / 66.9
                                         last 100   91.9 / 87.6 / 87.1     76.7 / 70.0 / 65.1
G0_1212-1419_A4_absolute_size_dd148      best  73   93.1 / 87.6 / 87.1     79.2 / 72.3 / 66.6
                                         last 100   91.9 / 87.4 / 87.0     76.9 / 71.5 / 65.9
G0_1212-2053_B1_xyz_only_7727d           best  87   93.3 / 87.8 / 87.3     77.8 / 71.1 / 65.7
                                         last 100   92.0 / 87.5 / 87.1     76.3 / 70.0 / 65.2
G0_1213-0147_B2_light_features_2f55f     best  58   93.9 / 88.1 / 87.4     79.8 / 72.4 / 66.3
                                         last 100   91.3 / 87.5 / 87.2     77.8 / 70.2 / 65.4
G0_1213-0516_B3_stage1_plus_55f60        best  42   93.2 / 87.7 / 87.3     80.0 / 72.5 / 66.6
                                         last 100   92.3 / 87.5 / 87.0     78.8 / 71.0 / 65.9
G0_1213-1312_D1_soft_iou_52a4d           best  94   90.5 / 87.1 / 86.9     80.9 / 72.4 / 67.0
                                         last 100   90.1 / 86.9 / 86.8     79.8 / 71.5 / 66.7
G0_1213-1557_C1_delta0_0e48f             best  95   92.6 / 87.5 / 87.2     83.7 / 72.8 / 67.5
                                         last 100   91.8 / 87.5 / 87.0     82.9 / 72.3 / 67.0
G0_1213-2152_C2_delta2_fd76d             best  57   92.9 / 87.5 / 87.2     77.8 / 70.7 / 65.2
                                         last 100   91.7 / 87.3 / 87.0     74.3 / 69.1 / 64.0
G0_1214-0112_C3_points128_b30b4          best  65   91.3 / 87.1 / 86.8     78.9 / 71.5 / 66.2
                                         last 100   91.4 / 87.1 / 86.9     77.3 / 71.0 / 65.5
G0_1214-0446_C4_points1024_94205         best  66   93.2 / 87.7 / 87.3     80.9 / 72.5 / 66.9
                                         last 100   92.5 / 87.4 / 87.1     77.8 / 71.1 / 66.0
G0_1214-1237_C1_delta0_seed2_35784       best  45   93.4 / 87.7 / 87.2     80.2 / 72.6 / 66.7
                                         last 100   91.7 / 87.5 / 87.1     81.5 / 71.8 / 66.6
G0_1214-1343_P1_paint_car_f6abe          best  61   93.7 / 88.1 / 87.6     83.0 / 73.0 / 67.4
                                         last 100   92.9 / 87.8 / 87.3     82.1 / 72.2 / 67.1
G0_1214-2211_P2_paint19_74276            best  63   92.6 / 87.7 / 87.2     81.8 / 72.5 / 66.9
                                         last 100   91.1 / 87.1 / 86.9     79.6 / 71.3 / 66.4
G0_1215-0412_E1_pedestrian_141cf         best  42   82.7 / 75.7 / 67.6     57.4 / 52.0 / 45.1
                                         last 100   74.4 / 73.9 / 66.0     49.0 / 49.0 / 42.6
G0_1215-0535_E3_cyclist_08e18            best  86   85.6 / 73.2 / 66.6     77.5 / 60.3 / 54.9
                                         last 100   85.9 / 67.7 / 60.5     71.6 / 54.8 / 48.5
G0_1216-0152_E2_pedestrian_paint_b9cd7   best  46   82.2 / 76.0 / 67.9     60.1 / 53.8 / 46.7
                                         last 100   75.1 / 67.8 / 66.3     54.5 / 49.5 / 43.3
G0_1216-0152_E4_cyclist_paint_2dc2b      best  59   86.0 / 60.4 / 60.0     76.4 / 57.0 / 50.4
                                         last 100   85.5 / 67.7 / 60.3     72.4 / 55.0 / 48.3
```
