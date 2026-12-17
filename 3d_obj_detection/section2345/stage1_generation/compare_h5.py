"""
Regression check of the Euler OpenPCDet build: frames of a re-extracted project2_val.h5 must match the reference
(Leonardo) file. xyz / intensity / target must be identical (same seeded sampling, same labels); features,
seg (float score) and detections may differ by GPU float noise only (and near-tied rows may swap order).

usage: python -I compare_h5.py <reference.h5> <new.h5>
"""
import sys

import h5py
import numpy as np


def main(ref_path, new_path):
    ok = True
    with h5py.File(ref_path, 'r') as ref, h5py.File(new_path, 'r') as new:
        frames = list(new.keys())
        for f in frames:
            a, b = ref[f], new[f]
            exact = {k: np.array_equal(a[k][()], b[k][()]) for k in ['xyz', 'intensity', 'target']}
            seg = np.abs(a['seg'][()].astype(np.float32) - b['seg'][()]).max()   # float foreground score
            feat = np.abs(a['features'][()].astype(np.float32) - b['features'][()].astype(np.float32)).max()
            da, db = a['detections'][()], b['detections'][()]
            # rows with near-equal scores may swap order: match every top-20 reference box to the closest new box
            top = da[:, 14] >= np.sort(da[:, 14])[-min(20, len(da))]
            dist = np.linalg.norm(da[top, None, 10:13] - db[None, :, 10:13], axis=2)
            j = dist.argmin(1)
            center, score = dist.min(1).max(), np.abs(da[top, 14] - db[j, 14]).max()
            good = all(exact.values()) and seg < 0.01 and feat < 0.05 and center < 0.1 and score < 0.02 \
                and len(da) == len(db)
            ok &= good
            print(f'{f}: exact {exact} seg_maxdiff {seg:.4f} feat_maxdiff {feat:.4f} top20 center {center:.3f} m '
                  f'score {score:.3f} '
                  f'n_det {len(da)}/{len(db)} -> {"ok" if good else "MISMATCH"}')
    print('PASSED' if ok else 'FAILED', f'({len(frames)} frames)')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main(*sys.argv[1:3]))
