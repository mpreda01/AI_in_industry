"""Check the file layout of the raw Synscapes subset or of the processed dataset. Exit code 1 on any problem.

Run from part_1/:
    python -m source.scripts.check_dataset_files raw --root /abs/path/Synscapes --expected-count 25000
    python -m source.scripts.check_dataset_files processed --root /abs/path/processed
"""
import argparse
import sys

from source.datasets.dataset_files import check_processed, check_raw_synscapes
from source.utils.config import check_absolute_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='which', required=True)
    raw = sub.add_parser('raw', help='raw Synscapes: img/{rgb,class,depth}')
    raw.add_argument('--root', required=True, help='absolute path of the Synscapes folder (contains img/)')
    raw.add_argument('--expected-count', required=True, type=int, help='files per folder (25000 for Synscapes)')
    processed = sub.add_parser('processed', help='processed dataset: <split>/<modality>')
    processed.add_argument('--root', required=True, help='absolute path of the processed dataset')
    args = parser.parse_args(argv)

    root = check_absolute_path('--root', args.root)
    try:
        if args.which == 'raw':
            counts = check_raw_synscapes(root, args.expected_count)
        else:
            counts = check_processed(root)
    except ValueError as e:
        print(e, file=sys.stderr)
        return 1
    for name, count in counts.items():
        print(f'{name}: {count}')
    print('OK')
    return 0


if __name__ == '__main__':
    sys.exit(main())
