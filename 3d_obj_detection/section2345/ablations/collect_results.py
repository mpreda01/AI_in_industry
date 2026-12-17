'''
Validation AP of ablation runs from their offline wandb logs: best epoch (by moderate AP@0.7, as the checkpoint)
and last epoch. A resumed run has several offline-run folders: all are merged, by epoch.
Run from problem2_and_3/ (Euler):
    source ablations/env_euler.sh; python ablations/collect_results.py [run folders, default: all of $STAGE2_RUNS]
'''
import glob
import json
import os
import sys

from wandb.proto import wandb_internal_pb2 as pb
from wandb.sdk.internal import datastore

KEYS = ['e_map', 'm_map', 'h_map', 'e_map70', 'm_map70', 'h_map70']


def epochs(run):
    rows = {}
    for f in sorted(glob.glob(os.path.join(run, 'trainer', 'wandb', 'offline-run-*', 'run-*.wandb'))):
        ds = datastore.DataStore()
        ds.open_for_scan(f)
        while (data := ds.scan_data()) is not None:
            r = pb.Record()
            r.ParseFromString(data)
            if r.WhichOneof('record_type') != 'history':
                continue
            h = {i.key: json.loads(i.value_json) for i in r.history.item}
            if 'm_map70' in h and 'epoch' in h:
                rows[int(h['epoch'])] = h      # later folders (resumed run) overwrite repeated epochs
    return rows


def fmt(row):
    return ' / '.join(f'{row[k]:.1f}' for k in KEYS[:3]), ' / '.join(f'{row[k]:.1f}' for k in KEYS[3:])


if __name__ == '__main__':
    runs = sys.argv[1:] or sorted(d for d in glob.glob(os.path.join(os.environ['STAGE2_RUNS'], '*'))
                                  if '_smoke' not in d)
    print(f'{"run":40s} {"epoch":>9s}   {"AP@0.5 (e / m / h)":20s}   AP@0.7 (e / m / h)')
    for run in runs:
        name = os.path.basename(run.rstrip('/'))
        rows = epochs(run)
        if not rows:
            print(f'{name:40s} no validation logged yet')
            continue
        best = max(rows, key=lambda e: rows[e]['m_map70'])
        last = max(rows)
        for label, e in [('best', best), ('last', last)]:
            ap50, ap70 = fmt(rows[e])
            print(f'{name if label == "best" else "":40s} {label} {e + 1:3d}   {ap50:20s}   {ap70}')
