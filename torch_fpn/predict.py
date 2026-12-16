"""Detect PCB defects in one or more images, draw the boxes and report metrics.

Run from C:\\Users\\venup\\ml_project:
    python torch_fpn/predict.py path/to/image.jpg [more images ...]
    python torch_fpn/predict.py data/raw/VOC_PCB/JPEGImages/light_10_spur_05_2_600.jpg
    python torch_fpn/predict.py 01_missing_hole_01.jpg --score 0.3        # full board photo, tiled automatically

For each image it prints every detection (class, score, box size), shows the image with the boxes, and saves it to
output/predictions/<name>_pred.png. If a Pascal VOC annotation is found (same name in data/raw/VOC_PCB/Annotations,
next to the image, or given with --xml), it also scores the prediction: true/false positives, misses, precision,
recall and the IoU of each detection. The model's overall test-set metrics are printed at the end.

Images larger than 600 px are cut into overlapping 600x600 tiles (the size the model was trained on) and the tile
detections are merged with non-maximum suppression, so tiny defects on full-size boards are not lost to downscaling.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
from PIL import Image
from torchvision.ops import batched_nms
from torchvision.transforms.functional import to_tensor

from common import CLASSES, IMG_SIZE, OUT_DIR, ROOT, build_model, parse_xml
from evaluate import iou_one_to_many

COLORS = {'missing_hole': '#0072B2', 'mouse_bite': '#E69F00', 'open_circuit': '#CC79A7',
          'short': '#D55E00', 'spur': '#009E73', 'spurious_copper': '#56B4E9'}
MISS = '#E0115F'  # missed ground-truth defects
TILE, OVERLAP = IMG_SIZE, 100  # tile stride = 500 px, so a defect up to 100 px wide is always whole in some tile


def tiles(w, h):
    """Top-left corners of TILE x TILE windows covering a w x h image with OVERLAP px overlap."""
    def starts(n):
        if n <= TILE:
            return [0]
        s = list(range(0, n - TILE, TILE - OVERLAP))
        return s + [n - TILE]
    return [(x, y) for y in starts(h) for x in starts(w)]


@torch.inference_mode()
def predict(model, img, dev, score_thresh):
    """img: PIL RGB. Returns boxes (N,4) in image pixels, labels (N,), scores (N,), ms, number of tiles."""
    w, h = img.size
    t = to_tensor(img)
    if w < TILE or h < TILE:  # pad small images up to one tile
        pad = torch.zeros(3, max(h, TILE), max(w, TILE))
        pad[:, :h, :w] = t
        t = pad
    H, W = t.shape[1:]
    # images up to 20% over the tile size are run whole (the model rescales them to 600 px); larger ones are tiled
    windows = [(0, 0, W, H)] if max(W, H) <= TILE * 1.2 else [(x, y, TILE, TILE) for x, y in tiles(W, H)]
    boxes, labels, scores = [], [], []
    if dev.type == 'cuda':
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for x, y, tw, th in windows:
        crop = t[:, y:y + th, x:x + tw].to(dev)
        with torch.autocast(device_type=dev.type, enabled=dev.type == 'cuda'):
            out = model([crop])[0]
        keep = out['scores'] >= score_thresh
        boxes.append(out['boxes'][keep].float().cpu() + torch.tensor([x, y, x, y], dtype=torch.float32))
        labels.append(out['labels'][keep].cpu())
        scores.append(out['scores'][keep].float().cpu())
    if dev.type == 'cuda':
        torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000
    boxes, labels, scores = torch.cat(boxes), torch.cat(labels), torch.cat(scores)
    if len(boxes):
        keep = batched_nms(boxes, scores, labels, 0.5)  # merge duplicates from overlapping tiles
        boxes, labels, scores = boxes[keep], labels[keep], scores[keep]
        boxes[:, 0::2] = boxes[:, 0::2].clamp(0, w)
        boxes[:, 1::2] = boxes[:, 1::2].clamp(0, h)
    order = scores.argsort(descending=True)
    return boxes[order].numpy(), labels[order].numpy(), scores[order].numpy(), ms, len(windows)


def find_xml(img_path, explicit):
    if explicit:
        return explicit
    stem = os.path.splitext(os.path.basename(img_path))[0]
    for d in (os.path.dirname(os.path.abspath(img_path)),
              os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(img_path))), 'Annotations'),
              os.path.join(ROOT, 'data', 'raw', 'VOC_PCB', 'Annotations')):
        p = os.path.join(d, stem + '.xml')
        if os.path.isfile(p):
            return p
    return None


def score_against_gt(boxes, labels, gt_boxes, gt_labels, iou_thr=0.5):
    """VOC-style greedy matching (detections already sorted by score). Returns per-detection (matched, iou) and
    the indices of missed ground-truth boxes."""
    used = np.zeros(len(gt_boxes), bool)
    result = []
    for b, l in zip(boxes, labels):
        best, j = 0.0, -1
        same = np.where(gt_labels == l)[0]
        if len(same):
            ious = iou_one_to_many(b, gt_boxes[same])
            k = int(ious.argmax())
            best, j = float(ious[k]), int(same[k])
        ok = best >= iou_thr and j >= 0 and not used[j]
        if ok:
            used[j] = True
        result.append((ok, best))
    return result, np.where(~used)[0]


def show(img, boxes, labels, scores, gt, matches, title, out_png, display, missed=(), tags=None):
    import matplotlib
    if not display:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    w, h = img.size
    # close-ups (defects are tiny at full scale): every detection, then every missed defect, at most 8
    zooms = [(boxes[i], COLORS[CLASSES[labels[i]]], '%d %s\n%.2f%s' % (
        i + 1, CLASSES[labels[i]].replace('_', ' '), scores[i],
        '\n' + tags[i].split(' (')[0] if tags and tags[i] else '')) for i in range(len(boxes))]
    zooms += [(gt[0][j], MISS, '%s\nMISSED' % CLASSES[gt[1][j]].replace('_', ' ')) for j in missed]
    zooms = zooms[:8]
    n_zoom = len(zooms)
    fig_w = 9
    fig = plt.figure(figsize=(fig_w, fig_w * h / w + 0.6 + (fig_w / 8 + 0.4 if n_zoom else 0)))
    gs = fig.add_gridspec(2 if n_zoom else 1, 8, height_ratios=[fig_w * h / w, fig_w / 8 + 0.2] if n_zoom else None,
                          hspace=0.12, wspace=0.08)
    ax = fig.add_subplot(gs[0, :])
    ax.imshow(img)
    lw = max(1.5, w / 400)
    if gt is not None:
        for b in gt[0]:
            ax.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec='white', lw=lw, ls='--'))
    for i, (b, l, s) in enumerate(zip(boxes, labels, scores)):
        name = CLASSES[l]
        c = COLORS[name]
        ax.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec=c, lw=lw))
        tag = '%d %s %.2f' % (i + 1, name.replace('_', ' '), s)
        if matches is not None:
            tag += '  ' + (tags[i] if tags and tags[i] else 'IoU %.2f' % matches[i][1])
        ax.text(b[0], b[1] - 4, tag, color='white', fontsize=8, va='bottom',
                bbox={'facecolor': c, 'edgecolor': 'none', 'pad': 1.5, 'alpha': 0.9})
    for j in missed:
        b = gt[0][j]
        ax.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec=MISS, lw=lw))
        ax.text(b[0], b[3] + 4, 'MISSED %s' % CLASSES[gt[1][j]].replace('_', ' '), color='white', fontsize=8,
                va='top', bbox={'facecolor': MISS, 'edgecolor': 'none', 'pad': 1.5, 'alpha': 0.9})
    ax.set_title(title, fontsize=10)
    ax.axis('off')
    arr = np.asarray(img)
    for i, (b, color, ztitle) in enumerate(zooms):
        r = max(40, (b[2] - b[0]) * 1.2, (b[3] - b[1]) * 1.2)  # half-size of the close-up window
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        x0, y0 = int(max(0, cx - r)), int(max(0, cy - r))
        x1, y1 = int(min(w, cx + r)), int(min(h, cy + r))
        z = fig.add_subplot(gs[1, i])
        z.imshow(arr[y0:y1, x0:x1])
        z.add_patch(Rectangle((b[0] - x0, b[1] - y0), b[2] - b[0], b[3] - b[1], fill=False, ec=color, lw=2))
        if gt is not None:
            for g in gt[0]:
                z.add_patch(Rectangle((g[0] - x0, g[1] - y0), g[2] - g[0], g[3] - g[1], fill=False, ec='white',
                                      lw=1.2, ls='--'))
        z.set_xlim(0, x1 - x0)
        z.set_ylim(y1 - y0, 0)
        z.set_title(ztitle, fontsize=7, color=color)
        z.axis('off')
    fig.savefig(out_png, dpi=150, bbox_inches='tight')
    if display:
        plt.show()
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description='Detect PCB defects in images and show the boxes and metrics.')
    ap.add_argument('images', nargs='+', help='image file(s): JPG/PNG, any size')
    ap.add_argument('--weights', default=os.path.join(OUT_DIR, 'model_final.pth'))
    ap.add_argument('--score', type=float, default=0.5, help='minimum confidence to keep a detection (default 0.5)')
    ap.add_argument('--xml', help='Pascal VOC annotation for the image (only with a single image)')
    ap.add_argument('--out', default=os.path.join(ROOT, 'output', 'predictions'))
    ap.add_argument('--no-show', action='store_true', help='save the picture without opening a window')
    ap.add_argument('--cpu', action='store_true', help='run on the CPU even if a GPU is available')
    args = ap.parse_args()

    if not os.path.isfile(args.weights):
        sys.exit('weights not found: %s (train first: python torch_fpn/train.py)' % args.weights)
    dev = torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    model = build_model(pretrained=False)
    model.load_state_dict(torch.load(args.weights, map_location='cpu', weights_only=True))
    model.to(dev).eval()
    os.makedirs(args.out, exist_ok=True)
    print('\nPCB defect detector | %s on %s | score >= %.2f'
          % (os.path.basename(args.weights), dev.type.upper(), args.score))
    predict(model, Image.new('RGB', (TILE, TILE)), dev, args.score)  # warm-up so the first image's timing is honest

    tp_all = fp_all = fn_all = annotated = 0
    n = len(args.images)
    for k, path in enumerate(args.images, 1):
        name = os.path.basename(path)
        if not os.path.isfile(path):
            print('\n[%d/%d] %s: file not found, skipped' % (k, n, name))
            continue
        img = Image.open(path).convert('RGB')
        boxes, labels, scores, ms, n_tiles = predict(model, img, dev, args.score)
        extra = ', %d x %d px in %d tiles' % (img.width, img.height, n_tiles) if n_tiles > 1 else ''
        print('\n[%d/%d] %s  (%.0f ms%s)' % (k, n, name, ms, extra))

        xml = find_xml(path, args.xml if n == 1 else None)
        gt = matches = None
        if xml:
            gb, gl = parse_xml(xml)
            gt = (np.array(gb, dtype=np.float32).reshape(-1, 4), np.array(gl, dtype=np.int64))
            matches, missed = score_against_gt(boxes, labels, *gt)
            wrong = {}  # detection index -> missed ground-truth index it actually found, with the wrong class
            for i, (ok, _) in enumerate(matches):
                left = [j for j in missed if j not in wrong.values()]
                if not ok and left:
                    ious = iou_one_to_many(boxes[i], gt[0][left])
                    if ious.max() >= 0.5:
                        wrong[i] = left[int(ious.argmax())]
            missed_only = [j for j in missed if j not in wrong.values()]
            tags = ['' if ok else ('WRONG CLASS (is %s)' % CLASSES[gt[1][wrong[i]]].replace('_', ' ') if i in wrong
                                   else 'FALSE ALARM') for i, (ok, _) in enumerate(matches)]

        for i, (b, l, sc) in enumerate(zip(boxes, labels, scores)):
            size = '%.0fx%.0f px' % (b[2] - b[0], b[3] - b[1])
            line = '      %-16s %.3f   %-9s' % (CLASSES[l].replace('_', ' '), sc, size)
            if gt is not None:
                line += '  ' + (tags[i] or 'IoU %.2f' % matches[i][1])
            print(line)
        if not len(boxes):
            print('      no defect above score %.2f' % args.score)

        counts = {}
        for l in labels:
            counts[CLASSES[l]] = counts.get(CLASSES[l], 0) + 1
        found = ', '.join('%d %s' % (v, c.replace('_', ' ')) for c, v in counts.items()) or 'no defects'
        if gt is not None:
            for j in missed_only:
                b = gt[0][j]
                print('      %-16s MISSED at (%.0f, %.0f), %.0fx%.0f px'
                      % (CLASSES[gt[1][j]].replace('_', ' '), b[0], b[1], b[2] - b[0], b[3] - b[1]))
            tp = sum(m[0] for m in matches)
            fp, fn = len(matches) - tp, len(missed)
            tp_all, fp_all, fn_all, annotated = tp_all + tp, fp_all + fp, fn_all + fn, annotated + 1
            ious = [m[1] for m in matches if m[0]]
            errs = [(len(wrong), 'wrong class'), (fp - len(wrong), 'false alarm'), (len(missed_only), 'missed')]
            errs = ', '.join('%d %s%s' % (c, t, 's' if c > 1 and t == 'false alarm' else '') for c, t in errs if c)
            summary = '%d/%d correct%s' % (tp, len(gt[0]), ', ' + errs if errs else '')
            print('      -> %s%s' % (summary, ' | mean IoU %.2f' % np.mean(ious) if ious else ''))
            title = '%s: %s (dashed white = ground truth)' % (name, summary)
        else:
            print('      -> %s (no annotation, so no accuracy check)' % found)
            title = '%s: %s' % (name, found)

        out_png = os.path.join(args.out, os.path.splitext(name)[0] + '_pred.png')
        show(img, boxes, labels, scores, gt, matches, title, out_png, not args.no_show,
             missed_only if gt is not None else (), tags if gt is not None else None)

    print('\n' + '-' * 64)
    if annotated:
        print('Total     %d/%d defects found, %d false alarm%s | precision %.3f, recall %.3f'
              % (tp_all, tp_all + fn_all, fp_all, '' if fp_all == 1 else 's',
                 tp_all / max(tp_all + fp_all, 1), tp_all / max(tp_all + fn_all, 1)))
    mpath = os.path.join(OUT_DIR, 'metrics.json')
    if os.path.isfile(mpath):
        m = json.load(open(mpath))
        print('Test set  mAP@0.5 %.3f, mAP@[.5:.95] %.3f over %d images' % (m['mAP50'], m['mAP50_95'], m['num_test_images']))
    print('Pictures  %s' % os.path.relpath(args.out, ROOT))


if __name__ == '__main__':
    main()
