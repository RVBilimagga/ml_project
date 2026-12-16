"""Evaluate the trained PCB defect Faster R-CNN on the VOC test split.

Writes <out>/metrics.json, <out>/pr_curves.json and <out>/examples/ (GT vs predictions).
Usage (from C:\\Users\\venup\\ml_project):
    python torch_fpn/evaluate.py [--weights W] [--limit N] [--score-thresh 0.5] [--out DIR]
    python torch_fpn/evaluate.py --selftest
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2
import numpy as np
import torch

from common import CLASSES, NUM_CLASSES, OUT_DIR, VOCDataset, build_model, collate, find_voc_root, split_ids

IOU_THRESHOLDS = np.round(np.arange(0.5, 0.96, 0.05), 2)  # 0.50, 0.55, ..., 0.95
# BGR, same class slots as build_report.py's --s1..--s6 (light theme), so images match the charts.
PALETTE = [(0, 0, 0), (214, 120, 42), (52, 104, 235), (122, 175, 27), (0, 161, 237), (164, 123, 232), (0, 131, 0)]
GT_COLOR = (255, 255, 255)  # white: PCB background and the spurious_copper slot are both green


def voc_ap(recall, precision):
    """All-point interpolated AP (VOC2010+): area under the monotone precision envelope."""
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def iou_one_to_many(box, boxes):
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = (box[2] - box[0]) * (box[3] - box[1])
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / np.maximum(area + areas - inter, 1e-9)


def match_class(imgs, scores, boxes, gt_by_img, thr):
    """Greedy VOC matching for one class at IoU thr. Detections are visited by descending score;
    each detection's best-IoU GT is the only candidate, and each GT can be matched once.
    Returns (tp flags, scores), both in descending-score order."""
    order = np.argsort(-scores, kind='stable')
    tp = np.zeros(len(order))
    matched = {k: np.zeros(len(v), bool) for k, v in gt_by_img.items()}
    for rank, i in enumerate(order):
        g = gt_by_img.get(imgs[i])
        if g is None or len(g) == 0:
            continue
        ious = iou_one_to_many(boxes[i], g)
        j = int(ious.argmax())
        if ious[j] >= thr and not matched[imgs[i]][j]:
            tp[rank] = 1
            matched[imgs[i]][j] = True
    return tp, scores[order]


def ap_at(tp, num_gt):
    if num_gt == 0 or len(tp) == 0:
        return 0.0
    ctp = np.cumsum(tp)
    cfp = np.cumsum(1 - tp)
    return voc_ap(ctp / num_gt, ctp / (ctp + cfp))


def _check_ap():
    """Self-check for voc_ap/match_class. Run with --selftest."""
    gts = {0: np.array([[0, 0, 10, 10]], float), 1: np.array([[20, 20, 30, 30]], float)}
    imgs = np.array([0, 1])
    boxes = np.array([[0, 0, 10, 10], [20, 20, 30, 30]], float)
    for thr in IOU_THRESHOLDS:  # perfect detections
        tp, _ = match_class(imgs, np.array([0.9, 0.8]), boxes, gts, thr)
        assert abs(ap_at(tp, 2) - 1.0) < 1e-9, ('perfect AP', thr)
    # one GT; false positive scored above the true positive -> precision envelope gives 0.5
    gts = {0: np.array([[0, 0, 10, 10]], float)}
    boxes = np.array([[50, 50, 60, 60], [0, 0, 10, 10]], float)
    tp, _ = match_class(np.array([0, 0]), np.array([0.9, 0.8]), boxes, gts, 0.5)
    assert abs(ap_at(tp, 1) - 0.5) < 1e-9, ('FP-above-TP AP', tp)
    # duplicate detection of the same GT is a false positive, not a second TP
    tp, _ = match_class(np.array([0, 0]), np.array([0.9, 0.8]), np.array([[0, 0, 10, 10]] * 2, float), gts, 0.5)
    assert list(tp) == [1, 0], tp


def class_arrays(preds, c):
    """Flatten all detections of class c into (image index, score, box) arrays."""
    imgs, scores, boxes = [], [], []
    for i, p in enumerate(preds):
        m = p['labels'] == c
        imgs.append(np.full(int(m.sum()), i))
        scores.append(p['scores'][m])
        boxes.append(p['boxes'][m])
    return np.concatenate(imgs), np.concatenate(scores), np.concatenate(boxes).reshape(-1, 4)


def evaluate(preds, gts, score_thresh):
    per_class, pr = {}, {}
    for c in range(1, NUM_CLASSES):
        name = CLASSES[c]
        imgs, scores, boxes = class_arrays(preds, c)
        gt_by_img = {i: g['boxes'][g['labels'] == c] for i, g in enumerate(gts)}
        num_gt = int(sum(len(v) for v in gt_by_img.values()))
        aps = []
        for thr in IOU_THRESHOLDS:
            tp, s = match_class(imgs, scores, boxes, gt_by_img, thr)
            aps.append(ap_at(tp, num_gt))
            if thr == IOU_THRESHOLDS[0]:
                tp50, s50 = tp, s
        kept = int((s50 >= score_thresh).sum())  # scores are sorted, so this is a prefix
        tp_kept = float(tp50[:kept].sum())
        per_class[name] = {
            'AP50': aps[0],
            'AP50_95': float(np.mean(aps)),
            'precision': tp_kept / kept if kept else 0.0,
            'recall': tp_kept / num_gt if num_gt else 0.0,
            'num_gt': num_gt,
        }
        n = len(tp50)
        if n:
            ctp = np.cumsum(tp50)
            idx = np.linspace(0, n - 1, min(n, 100)).astype(int)
            pr[name] = {'precision': [round(float(x), 4) for x in (ctp / np.arange(1, n + 1))[idx]],
                        'recall': [round(float(x), 4) for x in (ctp / max(num_gt, 1))[idx]]}
        else:
            pr[name] = {'precision': [], 'recall': []}
    valid = [v for v in per_class.values() if v['num_gt'] > 0]  # mAP over classes present in the test set
    m50 = float(np.mean([v['AP50'] for v in valid])) if valid else 0.0
    m5095 = float(np.mean([v['AP50_95'] for v in valid])) if valid else 0.0
    return per_class, pr, m50, m5095


def run_inference(model, loader, dev):
    preds, gts, timings = [], [], []
    for imgs, tgts in loader:
        imgs = [im.to(dev, non_blocking=True) for im in imgs]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode(), torch.autocast(device_type='cuda', dtype=torch.float16):
            outs = model(imgs)
        torch.cuda.synchronize()
        timings.append((time.perf_counter() - t0, len(imgs)))
        for o in outs:
            preds.append({'boxes': o['boxes'].float().cpu().numpy(),
                          'scores': o['scores'].float().cpu().numpy(),
                          'labels': o['labels'].cpu().numpy()})
        for t in tgts:
            gts.append({'boxes': t['boxes'].numpy(), 'labels': t['labels'].numpy()})
    timed = timings[1:] or timings  # skip first batch (CUDA warmup)
    ms_per_image = 1000.0 * sum(t for t, _ in timed) / sum(n for _, n in timed)
    return preds, gts, ms_per_image


def pick_examples(gts, num):
    """Round-robin over classes, bucketed by the class of each image's first GT box."""
    buckets = {c: [] for c in range(1, NUM_CLASSES)}
    for i, g in enumerate(gts):
        if len(g['labels']):
            buckets[int(g['labels'][0])].append(i)
    chosen = []
    while len(chosen) < num and any(buckets.values()):
        for c in buckets:
            if buckets[c] and len(chosen) < num:
                chosen.append(buckets[c].pop(0))
    return chosen


def save_examples(out_dir, dataset, preds, gts, thresh, num):
    ex_dir = os.path.join(out_dir, 'examples')
    os.makedirs(ex_dir, exist_ok=True)
    index = []
    for i in pick_examples(gts, num):
        img = cv2.imread(dataset.img_paths[i])
        gt_list = []
        for b, l in zip(gts[i]['boxes'], gts[i]['labels']):
            x1, y1, x2, y2 = (int(round(v)) for v in b)
            cv2.rectangle(img, (x1, y1), (x2, y2), GT_COLOR, 1)
            gt_list.append({'label': CLASSES[int(l)], 'box': [round(float(v), 1) for v in b]})
        pred_list = []
        p = preds[i]
        for b, s, l in zip(p['boxes'], p['scores'], p['labels']):
            if s < thresh:
                continue
            x1, y1, x2, y2 = (int(round(v)) for v in b)
            color = PALETTE[int(l) % len(PALETTE)]
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            cv2.putText(img, '%s %.2f' % (CLASSES[int(l)], s), (x1, max(y1 - 3, 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)
            pred_list.append({'label': CLASSES[int(l)], 'score': round(float(s), 3),
                              'box': [round(float(v), 1) for v in b]})
        fname = '%s.jpg' % dataset.ids[i]
        cv2.imwrite(os.path.join(ex_dir, fname), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        index.append({'file': fname, 'gt': gt_list, 'pred': pred_list})
    with open(os.path.join(ex_dir, 'index.json'), 'w') as f:
        json.dump(index, f, indent=1)


def print_table(per_class, m50, m5095):
    print('%-16s %8s %9s %8s %8s %6s' % ('class', 'AP50', 'AP50-95', 'P', 'R', 'nGT'))
    for name, v in per_class.items():
        print('%-16s %8.4f %9.4f %8.4f %8.4f %6d' % (name, v['AP50'], v['AP50_95'], v['precision'],
                                                    v['recall'], v['num_gt']))
    print('mAP@0.5 = %.4f   mAP@[0.5:0.95] = %.4f' % (m50, m5095))


def main():
    ap = argparse.ArgumentParser(description='Evaluate PCB defect Faster R-CNN (VOC test split).')
    ap.add_argument('--weights', default=os.path.join(OUT_DIR, 'model_final.pth'))
    ap.add_argument('--limit', type=int, default=0, help='number of test images; 0 = all')
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--score-thresh', type=float, default=0.5)
    ap.add_argument('--num-examples', type=int, default=12)
    ap.add_argument('--out', default=OUT_DIR)
    ap.add_argument('--selftest', action='store_true', help='run AP self-check and exit')
    args = ap.parse_args()

    if args.selftest:
        _check_ap()
        print('selftest passed')
        return

    assert torch.cuda.is_available(), 'CUDA GPU required'
    dev = torch.device('cuda')
    voc_root = find_voc_root()
    _, test_ids = split_ids(voc_root)
    ids = test_ids[:args.limit] if args.limit > 0 else test_ids
    dataset = VOCDataset(voc_root, ids, train=False)
    loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                                         num_workers=2, collate_fn=collate)

    model = build_model(pretrained=False)
    model.load_state_dict(torch.load(args.weights, map_location='cpu', weights_only=True))
    model.to(dev).eval()

    preds, gts, ms_per_image = run_inference(model, loader, dev)
    per_class, pr, m50, m5095 = evaluate(preds, gts, args.score_thresh)

    os.makedirs(args.out, exist_ok=True)
    metrics = {'mAP50': m50, 'mAP50_95': m5095, 'per_class': per_class,
               'num_test_images': len(ids), 'ms_per_image': ms_per_image,
               'score_thresh': args.score_thresh}
    with open(os.path.join(args.out, 'metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2)
    with open(os.path.join(args.out, 'pr_curves.json'), 'w') as f:
        json.dump(pr, f)
    save_examples(args.out, dataset, preds, gts, args.score_thresh, args.num_examples)

    print_table(per_class, m50, m5095)
    print('images=%d  ms/image=%.2f  wrote %s' % (len(ids), ms_per_image, args.out))


if __name__ == '__main__':
    main()
