"""Writes assets/multiface/validation_ids.json, the held-out subjects that the `multiface` dataset's training split
drops and its validation split keeps: `heldout_subjects` of configs/data/multiface_subset.json, as a JSON list.

assets/ is not in git, so a fresh checkout needs this once. From the repo root:

    python scripts/data/write_multiface_validation_ids.py
"""
import argparse
import json
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--subset', default='configs/data/multiface_subset.json')
    parser.add_argument('--out', default='assets/multiface/validation_ids.json')
    args = parser.parse_args(argv)
    heldout = json.loads(Path(args.subset).read_text())['heldout_subjects']
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(heldout, indent='\t') + '\n')
    print(f'{out}: {heldout}')


if __name__ == '__main__':
    main()
