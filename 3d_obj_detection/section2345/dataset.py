# Course: Computer Vision and Artificial Intelligence for Autonomous Cars, ETH Zurich
# Material for Project 2

import os
import numpy as np
import torch
from torch.utils.data import Dataset
import h5py

from utils.task2 import roi_pool
from utils.task3 import sample_proposals

# Ablation B (ablations/README.md): per-point features fed to stage 2 besides the coordinates, from
# `data.point_features` (default [stage1], the template's input). Name -> number of channels.
POINT_FEATURES = {
    'stage1': 128,      # stage-1 PointNet++ decoder features (h5 'features')
    'seg': 1,           # stage-1 car probability (h5 'seg')
    'intensity': 1,     # LiDAR reflectance (h5 'intensity')
    'range': 1,         # distance of the point from the camera (~ the LiDAR) / 70 m: lost by the proposal-frame input,
                        # it tells the network how sparse the car is expected to be
    # PointPainting with part 1 (painting/paint_points.py, file project2_<split>_paint.h5)
    'paint': 19,        # part-1 class probabilities of the pixel the point projects to (Cityscapes classes)
    'paint_car': 1,     # only P(car)
    'paint_people': 4,  # only P(person), P(rider), P(motorcycle), P(bicycle): for Pedestrian / Cyclist
}
PAINT_CAR = 13          # index of 'car' among the 19 painted classes
PAINT_PEOPLE = [11, 12, 17, 18]
RANGE_SCALE = 70.0      # stage-1 keeps points up to 70.4 m forward

def point_feature_names(config):
    names = list(config.get('point_features', ['stage1']))
    unknown = set(names) - set(POINT_FEATURES)
    assert not unknown, f'data.point_features: unknown {sorted(unknown)}, choose from {list(POINT_FEATURES)}'
    return names

def feature_channels(config):
    '''Number of per-point feature channels given `data` config: must equal model.channel_in.'''
    return sum(POINT_FEATURES[n] for n in point_feature_names(config))

class DatasetLoader(Dataset):
    def __init__(self, config, split):
        self.config, self.split = config, split
        root_dir = config['root_dir']
        assert(os.path.isdir(root_dir))

        t_path = os.path.join(root_dir, f'project2_{split}.txt')
        self.frames = open(t_path).read().splitlines()

        h5_path = os.path.join(root_dir, f'project2_{split}.h5')
        self.hf = h5py.File(h5_path, 'r')
        # data.cls (default Car): for Pedestrian / Cyclist the proposals, labels and stage-1 seg come from
        # project2_<split>_<cls>.h5 (stage1_generation/extract_stage1.py --cls); points and features from self.hf
        self.cls = config.get('cls', 'Car')
        self.cls_path = os.path.join(root_dir, f'project2_{split}_{self.cls}.h5') if self.cls != 'Car' else None
        self.cls_hf, self.cls_pid = None, None
        if self.cls_path:
            assert os.path.exists(self.cls_path), f'{self.cls_path} missing: run extract_stage1.py --cls {self.cls}'
        # data.paint_file picks the painting variant: 'paint' (native scale), 'paint_s2.2' (focal-matched), ...
        self.paint_path = os.path.join(root_dir, f"project2_{split}_{config.get('paint_file', 'paint')}.h5")
        self.paint_hf, self.paint_pid = None, None
        if any(n.startswith('paint') for n in point_feature_names(config)):
            assert os.path.exists(self.paint_path), f'{self.paint_path} missing: run painting/paint_points.py'

    @property
    def target_hf(self):
        '''the file holding this class's per-frame 'detections', 'target' and 'seg' (opened once per process)'''
        if self.cls_path is None:
            return self.hf
        if self.cls_pid != os.getpid():
            self.cls_hf, self.cls_pid = h5py.File(self.cls_path, 'r'), os.getpid()
        return self.cls_hf

    def paint(self, idx):
        '''(N,19) painted class probabilities; the file is opened lazily, once per DataLoader worker process'''
        if self.paint_pid != os.getpid():
            self.paint_hf, self.paint_pid = h5py.File(self.paint_path, 'r'), os.getpid()
        return self.paint_hf[self.frames[idx]][()]

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, idx):
        frame = self.frames[idx]
        points = self.get_data(idx, 'xyz')
        valid_pred, pooled_xyz, pooled_feat = roi_pool(pred=self.get_data(idx, 'detections'),
                                                       xyz=points,
                                                       feat=self.point_features(idx),
                                                       config=self.config)
        if self.split == 'test':
            return {'frame': frame, 'input': np.concatenate((pooled_xyz, pooled_feat),-1)}

        target = self.get_data(idx, 'target')
        assigned_target, xyz, feat, iou = sample_proposals(pred=valid_pred,
                                                           target=target,
                                                           xyz=pooled_xyz,
                                                           feat=pooled_feat,
                                                           config=self.config,
                                                           train=self.split=='train')
        sampled_frame = {
            'input': np.concatenate((xyz, feat),-1),
            'assigned_target': assigned_target,
            'iou': iou
        }
        if self.split == 'train':
            return sampled_frame
        
        sampled_frame.update({
            'frame': frame,
            'target': target,
            'points': points,
        })
        return sampled_frame

    def point_features(self, idx):
        '''(N,C) per-point features listed in data.point_features (C = feature_channels; 0 = coordinates only).'''
        columns = []
        for name in point_feature_names(self.config):
            if name == 'stage1':
                columns.append(self.get_data(idx, 'features'))
            elif name == 'paint':
                columns.append(self.paint(idx))
            elif name == 'paint_car':
                columns.append(self.paint(idx)[:, PAINT_CAR:PAINT_CAR + 1])
            elif name == 'paint_people':
                columns.append(self.paint(idx)[:, PAINT_PEOPLE])
            elif name == 'range':
                columns.append(np.linalg.norm(self.get_data(idx, 'xyz'), axis=1, keepdims=True) / RANGE_SCALE)
            else:   # seg, intensity: (N,) -> (N,1) in get_data
                columns.append(self.get_data(idx, name))
        if not columns:
            return np.zeros((len(self.get_data(idx, 'xyz')), 0), dtype=np.float32)
        return np.concatenate(columns, axis=1).astype(np.float32)

    def get_data(self, idx, key):
        '''
        Get numpy data from hdf5 file for a given frame and key
        Available keys are:
            detections: (K,15) K coarse detection results
            intensity: (N,) point intensity values
            features: (N,128) first stage decoder features
            xyz: (N,3) point coordinates
            target: (K',15) K' gt detections
        To easily collate data for processing, point clouds were randomly
        sampled to contain N=16384 points. If a point cloud contained less
        than N points, it was padded by random point repetitions.
        K=300 coarse detection are generated from each scene. The detections
        pass through a low threshold NMS, hence contain 0's that are filtered
        out.
        output
            detections: (K,7) K coarse detection results (x,y,z,h,w,l,ry)
            intensity: (N,) point intensity values
            features: (N,128) first stage decoder features
            seg: (N,) first stage binary segmentation results
            xyz: (N,3) point coordinates
            target: (K',7) K' gt detections (x,y,z,h,w,l,ry)
        '''
        frame = self.frames[idx]
        src = self.target_hf if key in ('detections', 'target', 'seg') else self.hf
        data = src[frame][key][()]
        # Rearrange detection data to the format: (x,y,z,h,w,l,ry)
        if key in ['detections', 'target']:
            if len(data) == 0:
                return np.asarray([-1,-1,-1,-100,-100,-100,-1], dtype=np.float32).reshape(1,7)
            data = np.concatenate((data[...,10:13],               # (x,y,z)
                                   data[...,7:10],                # (h,w,l)
                                   data[...,13].reshape(-1,1)),   # (ry)
                                   axis=1)
        # Discard all zero detections
        if key == 'detections':
            data = data[(np.abs(data).sum(1)>0)]
        if len(data.shape) == 1:
            data = data.reshape(-1,1)
        return data

    def collate_batch(self, batch):
        '''
        Take each sampled proposal as an individual batch and collate
        all batches by concatenating over the primary axis
        Append batch index as 0th axis on target predictions
        '''
        batch_size = batch.__len__()
        ans_dict = batch[0]
        for key in ans_dict.keys():
            for b in range(1,batch_size):
                ans_dict[key] = np.concatenate((ans_dict[key], batch[b][key]),0,dtype=np.float32)
        for key in ans_dict.keys():
            if key not in ['target', 'points', 'frame']:
                ans_dict[key] = torch.from_numpy(ans_dict[key])
        return ans_dict