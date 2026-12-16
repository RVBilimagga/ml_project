"""Extra analysis for the written report: dataset statistics, confusion matrix, error analysis, figures.

Run from C:\\Users\\venup\\ml_project:  python torch_fpn/analyze.py
Writes report/figures/*.pdf and report/analysis.json. Test-set predictions are cached in
output/torch_fpn/test_preds.pkl (delete it to re-run inference on the GPU).
"""
import json
import os
import pickle
import re
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from common import CLASSES, NUM_CLASSES, OUT_DIR, ROOT, find_voc_root, parse_xml, split_ids
from evaluate import IOU_THRESHOLDS, ap_at, iou_one_to_many, match_class, class_arrays

REPORT = os.path.join(ROOT, 'report')
FIG = os.path.join(REPORT, 'figures')
NAMES = CLASSES[1:]
# Okabe-Ito colour-blind-safe palette, one fixed colour per class
PCOL = {'missing_hole': '#0072B2', 'mouse_bite': '#E69F00', 'open_circuit': '#CC79A7',
        'short': '#D55E00', 'spur': '#009E73', 'spurious_copper': '#56B4E9'}
INK, MUTED, ACCENT, NEUTRAL = '#222222', '#777777', '#E8792B', '#3B4A5A'
ID_RE = re.compile(r'^(.*?)_(\d{2})_(%s)_(\d{2})_(\d+)_600$' % '|'.join(NAMES))
SCORE_T = 0.5
SIZE_BINS = [0, 16, 24, 32, 48, 1e9]
SIZE_LABELS = ['$<16$', '$16{-}24$', '$24{-}32$', '$32{-}48$', r'$\geq 48$']
W1, W2 = 3.4, 6.6  # figure widths (in): one panel, two panels

# Computer Modern so figure text matches the LaTeX report
plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['cmr10'], 'mathtext.fontset': 'cm', 'axes.formatter.use_mathtext': True,
    'axes.unicode_minus': False, 'font.size': 9, 'axes.labelsize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
    'legend.fontsize': 7.5, 'legend.frameon': False, 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.edgecolor': '#555555', 'axes.linewidth': 0.7, 'xtick.color': '#444444', 'ytick.color': '#444444',
    'xtick.major.width': 0.7, 'ytick.major.width': 0.7, 'axes.grid': True, 'axes.grid.axis': 'y',
    'grid.color': '#dddddd', 'grid.linewidth': 0.6, 'lines.linewidth': 1.4, 'figure.dpi': 150,
    'savefig.bbox': 'tight', 'savefig.pad_inches': 0.03,
})


def pretty(n):
    return n.replace('_', ' ')


def wrap(n):
    return pretty(n).replace(' ', '\n', 1)


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + '.pdf'))
    plt.close(fig)


# ---------------------------------------------------------------- dataset

def dataset_stats(voc_root, train_ids, test_ids):
    ann = os.path.join(voc_root, 'Annotations')
    out = {'images': {}, 'boxes': {}, 'per_image': {}, 'variants': {}, 'sources': {}}
    sizes = defaultdict(list)  # class -> list of (w, h)
    for split, ids in (('train', train_ids), ('test', test_ids)):
        boxes_c, per_img, variants, sources = Counter(), Counter(), Counter(), set()
        for i in ids:
            b, l = parse_xml(os.path.join(ann, i + '.xml'))
            per_img[len(b)] += 1
            for bb, ll in zip(b, l):
                boxes_c[CLASSES[ll]] += 1
                sizes[CLASSES[ll]].append((bb[2] - bb[0], bb[3] - bb[1]))
            m = ID_RE.match(i)
            if m:
                variants[m.group(1)] += 1
                sources.add((m.group(2), m.group(3), m.group(4)))
        out['images'][split] = len(ids)
        out['boxes'][split] = dict(boxes_c)
        out['per_image'][split] = dict(sorted(per_img.items()))
        out['variants'][split] = dict(variants)
        out['sources'][split] = sources
    tr, te = out['sources']['train'], out['sources']['test']
    out['sources'] = {'train': len(tr), 'test': len(te), 'test_also_in_train': len(te & tr),
                      'boards': len({s[0] for s in tr | te})}
    sz = {}
    for c in NAMES:
        a = np.array(sizes[c])
        side = np.sqrt(a[:, 0] * a[:, 1])
        sz[c] = {'n': len(a), 'w_mean': float(a[:, 0].mean()), 'h_mean': float(a[:, 1].mean()),
                 'side_median': float(np.median(side)), 'side_p5': float(np.percentile(side, 5)),
                 'side_p95': float(np.percentile(side, 95)), 'side_min': float(side.min()), 'side_max': float(side.max()),
                 'aspect_median': float(np.median(a[:, 0] / a[:, 1]))}
    allside = np.concatenate([np.sqrt(np.array(sizes[c])[:, 0] * np.array(sizes[c])[:, 1]) for c in NAMES])
    out['size'] = sz
    out['size_all'] = {'p5': float(np.percentile(allside, 5)), 'p50': float(np.median(allside)),
                       'p95': float(np.percentile(allside, 95)), 'frac_area_below_32sq': float((allside < 32).mean())}
    return out, sizes


def fig_dataset(ds, sizes):
    # boxes per class, train vs test
    x = np.arange(len(NAMES))
    tr = [ds['boxes']['train'].get(n, 0) for n in NAMES]
    te = [ds['boxes']['test'].get(n, 0) for n in NAMES]
    fig, ax = plt.subplots(figsize=(W2, 2.3))
    ax.bar(x - 0.19, tr, 0.36, color=NEUTRAL, label='train + val')
    ax.bar(x + 0.19, te, 0.36, color=ACCENT, label='test')
    for xi, (a, b) in enumerate(zip(tr, te)):
        ax.text(xi - 0.19, a + 45, '{:,}'.format(a), ha='center', va='bottom', fontsize=6.5, color=INK)
        ax.text(xi + 0.19, b + 45, str(b), ha='center', va='bottom', fontsize=6.5, color=INK)
    ax.set_xticks(x, [wrap(n) for n in NAMES])
    ax.tick_params(axis='x', length=0)
    ax.set_ylabel('bounding boxes')
    ax.set_ylim(0, 3500)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, 1.16), ncol=2)
    save(fig, 'class_distribution')

    # size distribution: histogram + per-class box plot, with anchor sizes marked
    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.6), gridspec_kw={'width_ratios': [1.15, 1]})
    bins = np.arange(8, 100, 3)
    sides = {c: np.sqrt(np.array(sizes[c])[:, 0] * np.array(sizes[c])[:, 1]) for c in NAMES}
    for c in NAMES:
        axes[0].hist(sides[c], bins=bins, histtype='step', lw=1.2, color=PCOL[c], label=pretty(c))
    axes[0].set_xlabel(r'defect size $\sqrt{wh}$ (px)')
    axes[0].set_ylabel('boxes')
    axes[0].set_xlim(5, 100)
    axes[0].legend(loc='upper center', bbox_to_anchor=(1.05, 1.25), ncol=3)
    bp = axes[1].boxplot([sides[c] for c in NAMES][::-1], vert=False, whis=(5, 95), showfliers=False,
                         widths=0.55, patch_artist=True, medianprops={'color': INK, 'lw': 1.1})
    for patch, c in zip(bp['boxes'], NAMES[::-1]):
        patch.set(facecolor=PCOL[c], alpha=0.85, edgecolor='none')
    for k in ('whiskers', 'caps'):
        for line in bp[k]:
            line.set(color=MUTED, lw=0.8)
    axes[1].set_yticks(range(1, len(NAMES) + 1), [pretty(c) for c in NAMES][::-1])
    axes[1].tick_params(axis='y', length=0)
    axes[1].grid(axis='y', visible=False)
    axes[1].grid(axis='x', visible=True)
    axes[1].set_xlabel(r'defect size $\sqrt{wh}$ (px)')
    axes[1].set_xlim(5, 70)
    for ax in axes:
        for s in (8, 16, 32, 64):
            ax.axvline(s, color=MUTED, lw=0.7, ls=(0, (2, 2)), zorder=0)
    for s in (8, 16, 32, 64):
        axes[1].text(s, len(NAMES) + 0.75, str(s), ha='center', fontsize=6.5, color=MUTED)
    fig.subplots_adjust(wspace=0.55)
    save(fig, 'box_sizes')


# ---------------------------------------------------------------- training logs

LOG_RE = re.compile(r'epoch (\d+) iter (\d+)/(\d+) (.*) lr=([\d.e-]+) it/s=([\d.]+) maxmem=(\d+)MB')


def fig_training():
    rows = []
    for line in open(os.path.join(OUT_DIR, 'train_stdout.log'), encoding='utf-8', errors='replace'):
        m = LOG_RE.search(line)
        if m:
            e, it, n = int(m.group(1)), int(m.group(2)), int(m.group(3))
            d = dict(kv.split('=') for kv in m.group(4).split())
            rows.append({'step': e * n + it, 'epoch': e + it / n, **{k: float(v) for k, v in d.items()},
                         'lr': float(m.group(5)), 'its': float(m.group(6)), 'mem': int(m.group(7))})
    log = [json.loads(l) for l in open(os.path.join(OUT_DIR, 'train_log.jsonl')) if l.strip()]
    keys = ['loss_classifier', 'loss_box_reg', 'loss_objectness', 'loss_rpn_box_reg']
    names = {'loss_classifier': 'head class', 'loss_box_reg': 'head box', 'loss_objectness': 'RPN objectness',
             'loss_rpn_box_reg': 'RPN box', 'total': 'total'}
    cols = {'loss_classifier': '#0072B2', 'loss_box_reg': '#D55E00', 'loss_objectness': '#009E73',
            'loss_rpn_box_reg': '#CC79A7', 'total': INK}
    # the logged lr is the value after the epoch's last step, so a drop logged at epoch i starts at epoch i + 1
    drops = [log[i]['epoch'] + 1 for i in range(1, len(log)) if log[i]['lr'] < 0.5 * log[i - 1]['lr']]

    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.6), gridspec_kw={'width_ratios': [1.2, 1]})
    ep = [r['epoch'] + 1 for r in log]
    for k in keys + ['total']:
        y = [r[k] for r in log]
        axes[0].plot(ep, y, marker='o', ms=2.5, color=cols[k], lw=1.6 if k == 'total' else 1.2)
        axes[0].text(12.35, y[-1], names[k], va='center', fontsize=7, color=cols[k])
    axes[0].set_yscale('log')
    axes[0].set_xlim(0.6, 15.6)
    axes[0].set_xticks(range(1, 13))
    axes[0].set_xlabel('epoch')
    axes[0].set_ylabel('mean loss (log scale)')
    axes[0].spines['bottom'].set_bounds(1, 12)

    ep_f = np.array([r['epoch'] for r in rows])
    tot = np.array([r['total'] for r in rows])
    w = 21
    sm = np.convolve(tot, np.ones(w) / w, mode='valid')
    axes[1].plot(ep_f, tot, lw=0.5, color='#bbbbbb', label='every 50 iterations')
    axes[1].plot(ep_f[w // 2: w // 2 + len(sm)], sm, color=ACCENT, lw=1.6, label='moving average')
    top = np.percentile(tot, 99.5)
    for d in drops:
        axes[1].axvline(d, color=MUTED, lw=0.7, ls=(0, (2, 2)))
        axes[1].text(d, top * 1.01, r'lr$\div$10', ha='center', va='bottom', fontsize=6.5, color=MUTED)
    axes[1].set_ylim(0, top)
    axes[1].set_xlim(0, 12)
    axes[1].set_xticks(range(0, 13, 2))
    axes[1].set_xlabel('epoch')
    axes[1].set_ylabel('total loss')
    axes[1].legend(loc='upper center', bbox_to_anchor=(0.5, 1.2), ncol=2)
    fig.subplots_adjust(wspace=0.35)
    save(fig, 'loss_curves')
    its = np.array([r['its'] for r in rows])
    return {'epoch_sec': [r['epoch_sec'] for r in log], 'total_sec': sum(r['epoch_sec'] for r in log),
            'its_median': float(np.median(its)), 'max_mem_mb': max(r['mem'] for r in rows),
            'first_total': log[0]['total'], 'last_total': log[-1]['total'],
            'last': {k: log[-1][k] for k in keys}, 'first': {k: log[0][k] for k in keys}, 'iters_logged': len(rows)}


# ---------------------------------------------------------------- predictions

def get_preds(voc_root, test_ids):
    cache = os.path.join(OUT_DIR, 'test_preds.pkl')
    if os.path.isfile(cache):
        with open(cache, 'rb') as f:
            return pickle.load(f)
    import torch
    from common import VOCDataset, build_model, collate
    from evaluate import run_inference
    ds = VOCDataset(voc_root, test_ids, train=False)
    loader = torch.utils.data.DataLoader(ds, batch_size=8, shuffle=False, num_workers=2, collate_fn=collate)
    model = build_model(pretrained=False)
    model.load_state_dict(torch.load(os.path.join(OUT_DIR, 'model_final.pth'), map_location='cpu', weights_only=True))
    model.to('cuda').eval()
    preds, gts, ms = run_inference(model, loader, torch.device('cuda'))
    with open(cache, 'wb') as f:
        pickle.dump((preds, gts, ms), f)
    return preds, gts, ms


def confusion(preds, gts, thr=0.5, score_t=SCORE_T):
    """Class-agnostic greedy matching by score; rows = true class (0 = background), cols = predicted class."""
    K = NUM_CLASSES
    cm = np.zeros((K, K), int)
    tp_ious, offsets = [], []
    for p, g in zip(preds, gts):
        keep = p['scores'] >= score_t
        pb, pl, ps = p['boxes'][keep], p['labels'][keep], p['scores'][keep]
        gb, gl = g['boxes'], g['labels']
        used = np.zeros(len(gb), bool)
        for i in np.argsort(-ps):
            if len(gb):
                ious = iou_one_to_many(pb[i], gb)
                ious[used] = -1
                j = int(ious.argmax())
                if ious[j] >= thr:
                    used[j] = True
                    cm[gl[j], pl[i]] += 1
                    if gl[j] == pl[i]:
                        tp_ious.append(float(ious[j]))
                        offsets.append(float(np.linalg.norm((gb[j][:2] + gb[j][2:]) / 2 - (pb[i][:2] + pb[i][2:]) / 2)))
                    continue
            cm[0, pl[i]] += 1
        for j in np.where(~used)[0]:
            cm[gl[j], 0] += 1
    return cm, np.array(tp_ious), np.array(offsets)


def recall_by_size(preds, gts, score_t=SCORE_T, thr=0.5):
    hit, tot = Counter(), Counter()
    for p, g in zip(preds, gts):
        keep = p['scores'] >= score_t
        pb, pl = p['boxes'][keep], p['labels'][keep]
        for b, l in zip(g['boxes'], g['labels']):
            k = int(np.digitize(np.sqrt((b[2] - b[0]) * (b[3] - b[1])), SIZE_BINS)) - 1
            tot[k] += 1
            m = pl == l
            if m.any() and iou_one_to_many(b, pb[m]).max() >= thr:
                hit[k] += 1
    return [(SIZE_LABELS[k], tot[k], hit[k] / tot[k] if tot[k] else float('nan')) for k in range(len(SIZE_LABELS))]


def per_threshold(preds, gts):
    aps, sweep_tp, sweep_s, ngt_all = {}, [], [], 0
    for c in range(1, NUM_CLASSES):
        imgs, scores, boxes = class_arrays(preds, c)
        gt_by_img = {i: g['boxes'][g['labels'] == c] for i, g in enumerate(gts)}
        ngt = int(sum(len(v) for v in gt_by_img.values()))
        ngt_all += ngt
        row = []
        for thr in IOU_THRESHOLDS:
            tp, s = match_class(imgs, scores, boxes, gt_by_img, thr)
            row.append(ap_at(tp, ngt))
            if thr == IOU_THRESHOLDS[0]:
                sweep_tp.append(tp)
                sweep_s.append(s)
        aps[CLASSES[c]] = row
    tp, s = np.concatenate(sweep_tp), np.concatenate(sweep_s)
    sweep = []
    for t in np.round(np.arange(0.05, 1.0, 0.05), 2):
        k = s >= t
        ntp, nd = tp[k].sum(), k.sum()
        P, R = (ntp / nd if nd else 1.0), ntp / ngt_all
        sweep.append({'t': float(t), 'P': float(P), 'R': float(R), 'F1': float(2 * P * R / (P + R)) if P + R else 0.0,
                      'FP': int(nd - ntp), 'FN': int(ngt_all - ntp)})
    return aps, sweep


def fig_results(metrics, pr, sweep, cm, tp_ious, rbs):
    # precision-recall
    fig, ax = plt.subplots(figsize=(W1 + 0.6, 2.7))
    for n in NAMES:
        ax.plot(pr[n]['recall'], pr[n]['precision'], color=PCOL[n], lw=1.3,
                label='%s  %.3f' % (pretty(n), metrics['per_class'][n]['AP50']))
    ax.set_xlabel('recall')
    ax.set_ylabel('precision')
    ax.set_xlim(0, 1.01)
    ax.set_ylim(0.8, 1.005)
    ax.grid(axis='x', visible=True)
    ax.legend(loc='lower left', title=r'class  AP$_{0.5}$', title_fontsize=7.5, alignment='left')
    save(fig, 'pr_curves')

    # confusion matrix: background row/column split off by white rules
    labels = ['background'] + [pretty(n) for n in NAMES]
    fig, ax = plt.subplots(figsize=(4.3, 3.6))
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    norm[0] = cm[0] / max(cm[0].max(), 1) * 0.35  # false alarms: light tint scaled to their own maximum
    ax.imshow(norm, cmap='Oranges', vmin=0, vmax=1)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if i == 0 and j == 0:
                ax.text(j, i, '$-$', ha='center', va='center', fontsize=7, color=MUTED)
                continue
            v = cm[i, j]
            ax.text(j, i, str(v), ha='center', va='center', fontsize=7.5 if v else 6.5,
                    color='white' if norm[i, j] > 0.6 else (INK if v else '#bbbbbb'),
                    fontweight='bold' if i == j and v else 'normal')
    ax.axhline(0.5, color='white', lw=3)
    ax.axvline(0.5, color='white', lw=3)
    ax.set_xticks(range(len(labels)), labels, fontsize=7, rotation=35, ha='right', rotation_mode='anchor')
    ax.set_yticks(range(len(labels)), labels, fontsize=7.5)
    ax.tick_params(length=0)
    ax.set_xlabel('predicted class')
    ax.set_ylabel('true class')
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    save(fig, 'confusion_matrix')

    # score-threshold sweep
    ts = [r['t'] for r in sweep]
    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.4))
    for k, c, lab in (('P', '#0072B2', 'precision'), ('R', '#D55E00', 'recall'), ('F1', INK, r'$F_1$')):
        axes[0].plot(ts, [r[k] for r in sweep], color=c, label=lab)
    axes[0].set_ylim(0.93, 1.0)
    axes[0].set_ylabel('score')
    axes[0].legend(loc='lower right')
    axes[1].plot(ts, [r['FP'] for r in sweep], color='#0072B2', label='false alarms')
    axes[1].plot(ts, [r['FN'] for r in sweep], color='#D55E00', label='missed defects')
    axes[1].set_ylabel('count on test set')
    axes[1].set_ylim(0, 300)
    axes[1].legend(loc='upper right')
    for ax in axes:
        ax.axvline(SCORE_T, color=MUTED, lw=0.7, ls=(0, (2, 2)))
        ax.set_xlabel('score threshold')
        ax.set_xlim(0, 1)
    axes[0].text(SCORE_T + 0.02, 0.932, 'default 0.5', fontsize=6.5, color=MUTED, va='bottom')
    fig.subplots_adjust(wspace=0.32)
    save(fig, 'score_sweep')

    # localisation: IoU of correct detections + recall by size (dot plot, no truncated bars)
    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.4))
    axes[0].hist(tp_ious, bins=np.arange(0.5, 1.0001, 0.02), color=ACCENT, edgecolor='white', linewidth=0.4)
    ymax = axes[0].get_ylim()[1]
    for t in (0.75, 0.9):
        axes[0].axvline(t, color=INK, lw=0.7, ls=(0, (2, 2)))
        share = (tp_ious >= t).mean() * 100
        axes[0].text(t - 0.008, ymax, r'%.0f%% $\geq$ %s' % (share, t), fontsize=6.5, color=INK, ha='right', va='top')
    axes[0].set_xlabel('IoU of correct detections with ground truth')
    axes[0].set_ylabel('detections')
    axes[0].set_xlim(0.5, 1.0)
    xs = np.arange(len(rbs))
    rec = [r[2] * 100 for r in rbs]
    axes[1].plot(xs, rec, color=NEUTRAL, lw=1.0, marker='o', ms=4.5, zorder=3)
    for x, r in zip(xs, rbs):
        axes[1].text(x, r[2] * 100 + 0.1, '%.1f%%' % (r[2] * 100), ha='center', va='bottom', fontsize=7, color=INK,
                     bbox={'fc': 'white', 'ec': 'none', 'pad': 0.6})
        axes[1].text(x, 98.62, 'n=%s' % '{:,}'.format(r[1]), ha='center', fontsize=6.5, color=MUTED)
    axes[1].set_xticks(xs, [r[0] for r in rbs])
    axes[1].set_xlim(-0.5, len(rbs) - 0.5)
    axes[1].set_ylim(98.5, 100.4)
    axes[1].set_yticks([98.5, 99.0, 99.5, 100.0])
    axes[1].set_xlabel(r'defect size $\sqrt{wh}$ (px)')
    axes[1].set_ylabel('recall at IoU 0.5 (%)')
    fig.subplots_adjust(wspace=0.32)
    save(fig, 'localisation')


def fig_examples(index):
    """12 close-ups, one per test example: ground truth dashed white, prediction solid in its class colour."""
    voc = find_voc_root()
    fig, axes = plt.subplots(2, 6, figsize=(W2, 2.75))
    r = 48  # half-size of the close-up in px
    for ax, e in zip(axes.flat, index):
        stem = os.path.splitext(e['file'])[0]
        img = plt.imread(os.path.join(voc, 'JPEGImages', stem + '.jpg'))
        g = e['gt'][0]
        cx, cy = (g['box'][0] + g['box'][2]) / 2, (g['box'][1] + g['box'][3]) / 2
        x0 = int(np.clip(cx - r, 0, img.shape[1] - 2 * r))
        y0 = int(np.clip(cy - r, 0, img.shape[0] - 2 * r))
        ax.imshow(img[y0:y0 + 2 * r, x0:x0 + 2 * r])
        for p in e['pred']:
            b = p['box']
            ax.add_patch(plt.Rectangle((b[0] - x0, b[1] - y0), b[2] - b[0], b[3] - b[1], fill=False,
                                       ec=PCOL[p['label']], lw=1.6))
        for gg in e['gt']:
            b = gg['box']
            ax.add_patch(plt.Rectangle((b[0] - x0, b[1] - y0), b[2] - b[0], b[3] - b[1], fill=False,
                                       ec='white', lw=1.0, ls=(0, (2, 1.5))))
        ax.set_xlim(0, 2 * r)
        ax.set_ylim(2 * r, 0)
        same = [p for p in e['pred'] if p['label'] == g['label']]
        best = max(same, key=lambda p: iou_one_to_many(np.array(p['box']), np.array([g['box']]))[0], default=None)
        ax.set_title(wrap(g['label']), fontsize=7, pad=2, linespacing=0.95)
        if best:
            iou = iou_one_to_many(np.array(best['box']), np.array([g['box']]))[0]
            ax.text(0.5, -0.05, 'score %.2f  IoU %.2f' % (best['score'], iou), transform=ax.transAxes,
                    ha='center', va='top', fontsize=6, color=INK)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    fig.subplots_adjust(wspace=0.08, hspace=0.62)
    save(fig, 'examples_grid')

    # raw crops, one per class, for the dataset chapter
    fig, axes = plt.subplots(1, 6, figsize=(W2, 1.4))
    seen = {}
    for name in sorted(os.listdir(os.path.join(voc, 'JPEGImages'))):
        m = ID_RE.match(os.path.splitext(name)[0])
        if m and m.group(1) == 'light' and m.group(3) not in seen:
            seen[m.group(3)] = name
    for ax, c in zip(axes, NAMES):
        img = plt.imread(os.path.join(voc, 'JPEGImages', seen[c]))
        b, _ = parse_xml(os.path.join(voc, 'Annotations', os.path.splitext(seen[c])[0] + '.xml'))
        x1, y1, x2, y2 = b[0]
        rr = 60
        x0 = int(np.clip((x1 + x2) / 2 - rr, 0, 600 - 2 * rr))
        y0 = int(np.clip((y1 + y2) / 2 - rr, 0, 600 - 2 * rr))
        ax.imshow(img[y0:y0 + 2 * rr, x0:x0 + 2 * rr])
        ax.add_patch(plt.Rectangle((x1 - x0 - 2, y1 - y0 - 2), x2 - x1 + 4, y2 - y1 + 4, fill=False, ec='white',
                                   lw=1.1, ls=(0, (2, 1.5))))
        ax.set_title(pretty(c), fontsize=7.5, pad=3)
        ax.axis('off')
    fig.subplots_adjust(wspace=0.06)
    save(fig, 'class_samples')


def main():
    os.makedirs(FIG, exist_ok=True)
    for stale in ('ap_vs_iou', 'boxes_per_image', 'lr_throughput'):  # figures no longer used by the report
        f = os.path.join(FIG, stale + '.pdf')
        if os.path.isfile(f):
            os.remove(f)
    voc = find_voc_root()
    train_ids, test_ids = split_ids(voc)
    ds, sizes = dataset_stats(voc, train_ids, test_ids)
    fig_dataset(ds, sizes)
    tr = fig_training()
    metrics = json.load(open(os.path.join(OUT_DIR, 'metrics.json')))
    pr = json.load(open(os.path.join(OUT_DIR, 'pr_curves.json')))
    index = json.load(open(os.path.join(OUT_DIR, 'examples', 'index.json')))
    preds, gts, ms = get_preds(voc, test_ids)
    aps, sweep = per_threshold(preds, gts)
    cm, tp_ious, offsets = confusion(preds, gts)
    rbs = recall_by_size(preds, gts)
    fig_results(metrics, pr, sweep, cm, tp_ious, rbs)
    fig_examples(index)
    out = {'dataset': ds, 'training': tr, 'ap_by_iou': {k: [round(v, 4) for v in r] for k, r in aps.items()},
           'iou_thresholds': [float(t) for t in IOU_THRESHOLDS], 'score_sweep': sweep, 'confusion': cm.tolist(),
           'confusion_labels': ['background'] + NAMES, 'recall_by_size': rbs,
           'tp_iou': {'mean': float(tp_ious.mean()), 'median': float(np.median(tp_ious)),
                      'frac_ge_075': float((tp_ious >= 0.75).mean()), 'frac_ge_09': float((tp_ious >= 0.9).mean())},
           'centre_offset_px': {'mean': float(offsets.mean()), 'median': float(np.median(offsets)),
                                'p95': float(np.percentile(offsets, 95))},
           'ms_rerun': ms, 'dets_total': int(sum(len(p['scores']) for p in preds)),
           'dets_kept': int(sum((p['scores'] >= SCORE_T).sum() for p in preds))}
    with open(os.path.join(REPORT, 'analysis.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print('confusion', cm.tolist())
    print('tp_iou', out['tp_iou'], 'recall_by_size', rbs)


if __name__ == '__main__':
    main()
