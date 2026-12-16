"""List test images where the model made a mistake (a false alarm or a missed defect at score >= 0.5).

Run from C:\\Users\\venup\\ml_project:
    python torch_fpn/wrong_cases.py          # print 5 random wrong images (paths on one line, for predict.py)
    python torch_fpn/wrong_cases.py 10       # 10 random ones
    python torch_fpn/wrong_cases.py all      # every wrong image
    python torch_fpn/wrong_cases.py --list   # table of every wrong image with its error counts

Uses the cached test-set predictions in output/torch_fpn/test_preds.pkl (written by analyze.py).
"""
import os
import pickle
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

from common import OUT_DIR, find_voc_root, split_ids
from predict import score_against_gt

SCORE = 0.5


def wrong_images():
    cache = os.path.join(OUT_DIR, 'test_preds.pkl')
    if not os.path.isfile(cache):
        sys.exit('no cached predictions: run  python torch_fpn/analyze.py  first')
    with open(cache, 'rb') as f:
        preds, gts, _ = pickle.load(f)
    voc = find_voc_root()
    _, test_ids = split_ids(voc)
    assert len(test_ids) == len(preds), 'cache does not match the test split; delete it and re-run analyze.py'
    out = []
    for i, (p, g) in enumerate(zip(preds, gts)):
        keep = p['scores'] >= SCORE
        order = np.argsort(-p['scores'][keep])
        matches, missed = score_against_gt(p['boxes'][keep][order], p['labels'][keep][order], g['boxes'], g['labels'])
        fp = sum(not m[0] for m in matches)
        if fp or len(missed):
            out.append((os.path.join(voc, 'JPEGImages', test_ids[i] + '.jpg'), fp, len(missed)))
    return out


def main():
    wrong = wrong_images()
    args = sys.argv[1:]
    if '--list' in args:
        print('%d of the test images have a mistake (score >= %.1f):' % (len(wrong), SCORE))
        for path, fp, fn in wrong:
            print('  %-55s false alarms %d, missed %d' % (os.path.basename(path), fp, fn))
        return
    n = args[0] if args else '5'
    pick = wrong if n == 'all' else random.sample(wrong, min(int(n), len(wrong)))
    print(' '.join(os.path.relpath(p).replace('\\', '/') for p, _, _ in pick))


if __name__ == '__main__':
    main()
