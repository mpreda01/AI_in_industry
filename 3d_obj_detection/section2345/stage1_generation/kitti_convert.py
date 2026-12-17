"""
Conversions between OpenPCDet's LiDAR-frame boxes and the course's KITTI camera-frame (K, 15) rows.

Course row layout (numeric part of a KITTI label line, see problem2_and_3/dataset.py and utils/eval.py):
    0 truncated, 1 occluded, 2 alpha, 3-6 bbox2d (l, t, r, b), 7 h, 8 w, 9 l, 10 x, 11 y, 12 z, 13 ry, 14 score
(x, y, z) is the bottom-face center in the rectified cam-0 frame.
"""
import numpy as np
from pcdet.utils import box_utils

N_COLS = 15


def limit_period(angle):
    """Wrap angles to [-pi, pi)."""
    return (angle + np.pi) % (2 * np.pi) - np.pi


def read_label_2(label_path, keep=('Car',)):
    """Rows of label_2 whose type is in `keep`, as (K, 15) float32 with score column = 1."""
    rows = []
    with open(label_path) as f:
        for line in f:
            tok = line.split()
            if len(tok) >= 15 and tok[0] in keep:
                rows.append([float(v) for v in tok[1:15]] + [1.0])
    return np.asarray(rows, dtype=np.float32).reshape(-1, N_COLS)


def lidar_boxes_to_rows(boxes_lidar, scores, calib, image_shape):
    """
    boxes_lidar: (K, 7) OpenPCDet [x, y, z, dx, dy, dz, heading], box center in LiDAR frame
    scores:      (K,)   confidence in [0, 1]
    returns      (K, 15) course rows (truncated/occluded = 0, alpha and 2D box filled)
    """
    boxes_lidar = np.asarray(boxes_lidar, dtype=np.float64).reshape(-1, 7)
    rows = np.zeros((len(boxes_lidar), N_COLS), dtype=np.float32)
    if len(boxes_lidar) == 0:
        return rows
    cam = box_utils.boxes3d_lidar_to_kitti_camera(boxes_lidar, calib)  # [x, y, z, l, h, w, ry], bottom center
    cam[:, 6] = limit_period(cam[:, 6])
    rows[:, 2] = limit_period(-np.arctan2(-boxes_lidar[:, 1], boxes_lidar[:, 0]) + cam[:, 6])  # alpha, as OpenPCDet
    rows[:, 3:7] = box_utils.boxes3d_kitti_camera_to_imageboxes(cam, calib, image_shape=image_shape)
    rows[:, 7] = cam[:, 4]     # h
    rows[:, 8] = cam[:, 5]     # w
    rows[:, 9] = cam[:, 3]     # l
    rows[:, 10:13] = cam[:, 0:3]
    rows[:, 13] = cam[:, 6]
    rows[:, 14] = scores
    return rows


def rows_to_lidar_boxes(rows, calib):
    """Inverse of lidar_boxes_to_rows for the 7 box parameters: (K, 15) rows -> (K, 7) OpenPCDet LiDAR boxes."""
    rows = np.asarray(rows, dtype=np.float64).reshape(-1, N_COLS)
    cam = np.concatenate([rows[:, 10:13], rows[:, 9:10], rows[:, 7:8], rows[:, 8:9], rows[:, 13:14]], axis=1)
    return box_utils.boxes3d_kitti_camera_to_lidar(cam, calib)
