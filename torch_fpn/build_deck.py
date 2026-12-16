"""Build the project slide deck (site/TDD-Net_PyTorch.pptx) from the same run files as build_report.py.

Run from C:\\Users\\venup\\ml_project:  python torch_fpn/build_deck.py
Needs python-pptx. Same palette and story as site/index.html; charts are native (editable) PowerPoint charts.
"""
import json
import math
import os
import sys

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_report import CANON, COLOR, DESCR, OUT_DIR, ROOT, hm, pretty

BG, SURFACE, LINE = '0d0c0a', '15130f', '2a2620'
TEXT, MUTED, FAINT = 'f5f1ea', 'a8a196', '8a8378'
ACCENT, ACCENT2 = 'ff9447', '3ddc97'
SANS, BOLD, MONO = 'Segoe UI', 'Segoe UI Semibold', 'Consolas'
W, H = Inches(13.333), Inches(7.5)
M = Inches(0.7)  # page margin


def rgb(h):
    return RGBColor.from_string(h.lstrip('#'))


def text(slide, x, y, w, h, runs, size=18, color=TEXT, font=SANS, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, spacing=None):
    """runs: str, or list of paragraphs; each paragraph a str or list of (text, overrides) tuples."""
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    paras = runs if isinstance(runs, list) else [runs]
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        if spacing:
            p.space_after = Pt(spacing)
        for t, o in ([(para, {})] if isinstance(para, str) else para):
            r = p.add_run()
            r.text = t
            f = r.font
            f.name = o.get('font', font)
            f.size = Pt(o.get('size', size))
            f.color.rgb = rgb(o.get('color', color))
    return tb


def box(slide, x, y, w, h, fill=SURFACE, line=LINE, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06):
    s = slide.shapes.add_shape(shape, x, y, w, h)
    s.shadow.inherit = False
    if fill:
        s.fill.solid()
        s.fill.fore_color.rgb = rgb(fill)
    else:
        s.fill.background()
    if line:
        s.line.color.rgb = rgb(line)
        s.line.width = Pt(1)
    else:
        s.line.fill.background()
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = radius
    return s


def new(prs, num, label):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = rgb(BG)
    if label:
        text(s, M, Inches(0.5), Inches(8), Inches(0.3), [[('%02d' % num, {'color': ACCENT}), ('  /  ' + label.upper(), {})]],
             size=11, color=MUTED, font=MONO)
    text(s, W - M - Inches(3), H - Inches(0.55), Inches(3), Inches(0.3), 'TDD-NET / PYTORCH', size=9, color=FAINT,
         font=MONO, align=PP_ALIGN.RIGHT)
    return s


def title(s, t, sub=None, y=Inches(0.95)):
    text(s, M, y, Inches(11.5), Inches(1.0), t, size=40, font=BOLD)
    if sub:
        text(s, M, y + Inches(0.85), Inches(11.5), Inches(0.6), sub, size=40, font=BOLD, color=FAINT)


def style_chart(chart):
    chart.font.name = MONO
    chart.font.size = Pt(11)
    chart.font.color.rgb = rgb(MUTED)
    for ax in (chart.category_axis, chart.value_axis):
        ax.format.line.color.rgb = rgb(LINE)
        ax.has_major_gridlines = False
        ax.tick_labels.font.color.rgb = rgb(FAINT)


def main():
    run = OUT_DIR
    metrics = json.load(open(os.path.join(run, 'metrics.json'), encoding='utf-8'))
    log = [json.loads(l) for l in open(os.path.join(run, 'train_log.jsonl'), encoding='utf-8') if l.strip()]
    index = json.load(open(os.path.join(run, 'examples', 'index.json'), encoding='utf-8'))
    per = metrics['per_class']
    names = [n for n in CANON if n in per]
    total_gt = sum(per[n]['num_gt'] for n in names)
    ex_img = lambda i: os.path.join(run, 'examples', index[i]['file'])  # annotated by evaluate.py
    train_time = hm(sum(r['epoch_sec'] for r in log))

    prs = Presentation()
    prs.slide_width, prs.slide_height = W, H

    # 1 title
    s = new(prs, 0, None)
    text(s, M, Inches(0.55), Inches(8), Inches(0.3), 'PCB DEFECT DETECTION  \u00b7  A PROJECT WALKTHROUGH', size=11, color=MUTED, font=MONO)
    text(s, M, Inches(1.7), Inches(7), Inches(2.6), [[('Tiny flaws,', {})], [('found.', {'color': ACCENT})]], size=80, font=BOLD)
    text(s, M, Inches(4.55), Inches(6.4), Inches(1.4),
         'TDD-Net, a detector for printed-circuit-board defects, rebuilt in PyTorch and trained on one laptop GPU. '
         'Six defect classes, most only 12 to 53 pixels wide.', size=18, color=MUTED)
    hi = max(range(len(index)), key=lambda i: len(index[i]['pred']))
    s.shapes.add_picture(ex_img(hi), Inches(7.9), Inches(1.0), height=Inches(4.9))
    stats = [('%.3f' % metrics['mAP50'], 'mAP @ IoU 0.5'), ('%.3f' % metrics['mAP50_95'], 'mAP @ 0.5\u20130.95'),
             ('%.1f ms' % metrics['ms_per_image'], 'per crop, RTX 4050'), ('{:,}'.format(metrics['num_test_images']), 'test crops')]
    for i, (v, k) in enumerate(stats):
        x = M + Inches(3.0) * i
        text(s, x, Inches(6.25), Inches(2.8), Inches(0.5), v, size=26, font=BOLD, color=ACCENT if i == 0 else TEXT)
        text(s, x, Inches(6.8), Inches(2.8), Inches(0.3), k, size=10, color=MUTED, font=MONO)

    # 2 problem
    s = new(prs, 1, 'What it finds')
    title(s, 'Six ways a board fails.', 'Each smaller than a word.')
    text(s, M, Inches(3.0), Inches(4.2), Inches(3),
         ['Bare boards are inspected before parts go on. A missing hole or a hairline short is a few pixels in a photo, '
          'which is why ordinary detectors miss them.',
          [('The test set holds ', {}), ('{:,}'.format(total_gt), {'color': TEXT}), (' such defects.', {})]],
         size=16, color=MUTED, spacing=12)
    for i, n in enumerate(names):
        cx, cy = Inches(5.4) + Inches(3.75) * (i % 2), Inches(3.0) + Inches(1.3) * (i // 2)
        box(s, cx, cy, Inches(3.55), Inches(1.15))
        box(s, cx + Inches(0.25), cy + Inches(0.3), Inches(0.14), Inches(0.14), fill=COLOR[n], line=None, radius=0.25)
        text(s, cx + Inches(0.5), cy + Inches(0.18), Inches(2.9), Inches(0.35), pretty(n).capitalize(), size=15, font=BOLD)
        text(s, cx + Inches(0.5), cy + Inches(0.52), Inches(2.9), Inches(0.3), DESCR[n], size=11, color=MUTED)
        text(s, cx + Inches(0.5), cy + Inches(0.8), Inches(2.9), Inches(0.3),
             'AP %.3f  \u00b7  %s test boxes' % (per[n]['AP50'], '{:,}'.format(per[n]['num_gt'])), size=9, color=FAINT, font=MONO)

    # 3 data
    s = new(prs, 2, 'Step 1  \u00b7  Data')
    title(s, 'Get the data.')
    text(s, M, Inches(2.0), Inches(11.5), Inches(1.2),
         'Public VOC_PCB dataset (Peking University): ten bare boards with hand-made defects, cut into 600\u00d7600 crops and '
         'augmented with rotations and lighting. Each crop has a Pascal VOC XML file of boxes. We kept the shipped split '
         'and added random horizontal and vertical flips during training.', size=17, color=MUTED)
    for i, (v, k) in enumerate([('10,668', 'crops'), ('600\u00d7600', 'pixels each'), ('8,534', 'train'),
                                ('{:,}'.format(metrics['num_test_images']), 'test')]):
        x = M + Inches(2.95) * i
        box(s, x, Inches(3.8), Inches(2.75), Inches(1.9))
        text(s, x + Inches(0.3), Inches(4.15), Inches(2.3), Inches(0.7), v, size=34, font=BOLD, color=ACCENT if i >= 2 else TEXT)
        text(s, x + Inches(0.3), Inches(5.0), Inches(2.3), Inches(0.4), k.upper(), size=11, color=MUTED, font=MONO)

    # 4 port
    s = new(prs, 3, 'Step 2  \u00b7  Port')
    title(s, 'Leave TensorFlow 1.')
    text(s, M, Inches(2.0), Inches(11.5), Inches(1.0),
         'The original code needs tf.contrib, which no longer exists, and old TensorFlow cannot drive an RTX 40-series GPU '
         'on Windows. We kept the idea and rebuilt it on torchvision.', size=17, color=MUTED)
    cols = [('ORIGINAL', MUTED, LINE, ['TensorFlow 1.12, Python 3.6', 'ResNet-101 from ImageNet',
                                      'Custom RPN layers via tf.py_func', 'Data converted to TFRecords']),
            ('OUR PORT', ACCENT, ACCENT, ['PyTorch + torchvision', 'ResNet-50 FPN v2 from COCO',
                                        'Built-in RPN and RoI heads', 'VOC XML read directly'])]
    for i, (h, hc, lc, items) in enumerate(cols):
        x = M + Inches(5.95) * i
        box(s, x, Inches(3.3), Inches(5.65), Inches(3.2), line=lc)
        text(s, x + Inches(0.4), Inches(3.65), Inches(5), Inches(0.4), h, size=12, color=hc, font=MONO)
        text(s, x + Inches(0.4), Inches(4.2), Inches(5), Inches(2.2), items, size=17, color=TEXT if i else MUTED, spacing=10)

    # 5 model
    s = new(prs, 4, 'Step 3  \u00b7  Model')
    title(s, 'A two-stage detector.')
    text(s, M, Inches(2.0), Inches(11.8), Inches(1.2),
         'The backbone makes feature maps; the pyramid mixes coarse and fine maps so small objects keep detail. The RPN '
         'slides anchors over every level to propose regions; the head names the class and tightens each box.',
         size=17, color=MUTED)
    nodes = [('Image', '600\u00d7600 RGB'), ('ResNet-50', 'C2\u2013C5'), ('FPN', 'P2\u2013P6'), ('RPN', 'anchors 8\u2013128 px'),
             ('RoIAlign', '7\u00d77 per box'), ('Box head', '7 classes'), ('NMS', 'final boxes')]
    nw, gap = Inches(1.45), Inches(0.24)
    for i, (n, d) in enumerate(nodes):
        hot = n in ('RPN', 'Box head')
        x = M + (nw + gap) * i
        box(s, x, Inches(3.6), nw, Inches(1.5), line=ACCENT if hot else LINE)
        text(s, x + Inches(0.15), Inches(3.75), nw, Inches(0.3), '%02d' % (i + 1), size=10, color=ACCENT if hot else FAINT, font=MONO)
        text(s, x + Inches(0.15), Inches(4.1), nw - Inches(0.2), Inches(0.4), n, size=16, font=BOLD)
        text(s, x + Inches(0.15), Inches(4.55), nw - Inches(0.2), Inches(0.5), d, size=10, color=MUTED, font=MONO)
        if i < len(nodes) - 1:
            text(s, x + nw, Inches(4.15), gap, Inches(0.4), '\u203a', size=18, color=FAINT, align=PP_ALIGN.CENTER)
    text(s, M, Inches(5.6), Inches(11.8), Inches(1.2),
         [[('We changed only the two orange parts. ', {'color': TEXT}),
           ('Smaller anchors for tiny defects, and a 7-way classifier: six defects plus background.', {})]],
         size=16, color=MUTED)

    # 6 anchors
    s = new(prs, 5, 'Step 3  \u00b7  Anchors')
    title(s, 'Why the anchors had to shrink.')
    text(s, M, Inches(2.0), Inches(11.5), Inches(1.0),
         'Torchvision\u2019s default anchors start at 32 px, larger than most defects. One smaller size per pyramid level, '
         'keeping the three aspect ratios so the pretrained RPN weights still fit.', size=17, color=MUTED)
    x0, x1 = Inches(2.6), Inches(12.3)
    X = lambda v: int(x0 + (math.log2(v) - 2) / 7 * (x1 - x0))
    band = box(s, X(12), Inches(3.4), X(53) - X(12), Inches(2.9), fill='12251b', line=ACCENT2, radius=0.03)
    text(s, X(12), Inches(3.5), X(53) - X(12), Inches(0.3), 'defects 12\u201353 px', size=11, color=ACCENT2, font=MONO, align=PP_ALIGN.CENTER)
    for y, lab, sizes, on in ((Inches(4.3), 'default', (32, 64, 128, 256, 512), False), (Inches(5.4), 'ours', (8, 16, 32, 64, 128), True)):
        text(s, M, y - Inches(0.15), Inches(1.6), Inches(0.3), lab, size=13, color=TEXT if on else MUTED, font=MONO, align=PP_ALIGN.RIGHT)
        ln = s.shapes.add_connector(1, X(sizes[0]), y, X(sizes[-1]), y)
        ln.line.color.rgb = rgb(FAINT if not on else ACCENT)
        for v in sizes:
            d = Inches(0.2)
            box(s, X(v) - d // 2, y - d // 2, d, d, fill=ACCENT if on else BG, line=None if on else FAINT, shape=MSO_SHAPE.OVAL)
            text(s, X(v) - Inches(0.4), y + Inches(0.2), Inches(0.8), Inches(0.3), str(v), size=11, color=FAINT, font=MONO, align=PP_ALIGN.CENTER)
    text(s, x0, Inches(6.5), x1 - x0, Inches(0.3), 'anchor size in pixels, log scale', size=10, color=FAINT, font=MONO, align=PP_ALIGN.CENTER)

    # 7 training
    s = new(prs, 6, 'Step 4  \u00b7  Training')
    title(s, 'Train it.')
    recipe = [('Start', 'COCO weights'), ('Epochs', '12'), ('Batch', '4'), ('Optimiser', 'SGD, lr 0.01, momentum 0.9'),
              ('Schedule', '500-step warm-up, \u00f710 after epochs 8 and 11'), ('Precision', 'mixed (AMP), 2.4 GB of 6 GB'),
              ('GPU', 'RTX 4050 laptop'), ('Time', train_time)]
    for i, (k, v) in enumerate(recipe):
        y = Inches(2.1) + Inches(0.6) * i
        text(s, M, y, Inches(1.6), Inches(0.4), k.upper(), size=10, color=MUTED, font=MONO)
        text(s, M + Inches(1.6), y - Inches(0.04), Inches(3.4), Inches(0.5), v, size=15)
    cd = CategoryChartData()
    cd.categories = [str(r['epoch'] + 1) for r in log]
    cd.add_series('Total loss', [round(r['total'], 4) for r in log])
    ch = s.shapes.add_chart(XL_CHART_TYPE.LINE, Inches(6.0), Inches(1.9), Inches(6.6), Inches(4.6), cd).chart
    style_chart(ch)
    ch.has_legend = False
    ch.has_title = True
    ch.chart_title.text_frame.text = 'Total training loss per epoch'
    ch.chart_title.text_frame.paragraphs[0].runs[0].font.size = Pt(12)
    ch.chart_title.text_frame.paragraphs[0].runs[0].font.color.rgb = rgb(MUTED)
    ser = ch.plots[0].series[0]
    ser.format.line.color.rgb = rgb(ACCENT)
    ser.format.line.width = Pt(2.5)
    ser.smooth = False
    ch.value_axis.tick_labels.number_format = '0.000'
    ch.value_axis.tick_labels.number_format_is_linked = False

    # 8 evaluation
    s = new(prs, 7, 'Step 5  \u00b7  Scoring')
    title(s, 'Score it like VOC.')
    text(s, M, Inches(2.1), Inches(6.0), Inches(4),
         [[('IoU', {'color': TEXT}), (' = shared area \u00f7 combined area of the predicted and true box.', {})],
          [('A prediction is correct with the right class and IoU \u2265 threshold.', {})],
          [('AP', {'color': TEXT}), (' = area under the precision\u2013recall curve, predictions sorted by confidence.', {})],
          [('mAP', {'color': TEXT}), (' = mean of the six class APs. VOC uses IoU 0.5; the strict score averages 0.5 to 0.95.', {})]],
         size=17, color=MUTED, spacing=16)
    # 20 px box shifted 3 px, drawn x10
    u = Inches(0.11)
    gx, gy = Inches(7.6), Inches(2.3)
    g = box(s, gx, gy, u * 20, u * 20, fill=None, line=TEXT, shape=MSO_SHAPE.RECTANGLE)
    g.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    box(s, gx + u * 3, gy, u * 17, u * 20, fill='3a2414', line=None, shape=MSO_SHAPE.RECTANGLE)
    box(s, gx + u * 3, gy, u * 20, u * 20, fill=None, line=ACCENT, shape=MSO_SHAPE.RECTANGLE).line.width = Pt(2)
    text(s, Inches(10.4), Inches(2.5), Inches(2.4), Inches(0.9), '0.739', size=44, font=BOLD)
    text(s, Inches(10.4), Inches(3.4), Inches(2.4), Inches(1.4),
         ['IoU, 20 px box', 'shifted 3 px', '', [('at 0.5:  match', {'color': ACCENT2})], [('at 0.75: miss', {'color': 'f87171'})]],
         size=12, color=MUTED, font=MONO)

    # 9 results
    s = new(prs, 8, 'Results')
    title(s, '%.3f at IoU 0.5.' % metrics['mAP50'], '%.3f when strict.' % metrics['mAP50_95'])
    cd = CategoryChartData()
    cd.categories = [pretty(n) for n in names]
    cd.add_series('AP @ 0.5', [round(per[n]['AP50'], 3) for n in names])
    cd.add_series('AP @ 0.5:0.95', [round(per[n]['AP50_95'], 3) for n in names])
    ch = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, M, Inches(2.9), Inches(8.2), Inches(3.9), cd).chart
    style_chart(ch)
    ch.has_legend = True
    ch.legend.position = XL_LEGEND_POSITION.TOP
    ch.legend.include_in_layout = False
    ch.legend.font.color.rgb = rgb(MUTED)
    ch.value_axis.maximum_scale = 1.0
    ch.value_axis.minimum_scale = 0.0
    ch.plots[0].gap_width = 60
    for ser, c in zip(ch.plots[0].series, (ACCENT, '5a5148')):
        ser.format.fill.solid()
        ser.format.fill.fore_color.rgb = rgb(c)
    pl = ch.plots[0]
    pl.has_data_labels = True
    pl.data_labels.font.size = Pt(9)
    pl.data_labels.font.color.rgb = rgb(MUTED)
    pl.data_labels.number_format = '0.00'
    pl.data_labels.number_format_is_linked = False
    text(s, Inches(9.3), Inches(3.0), Inches(3.4), Inches(3.6),
         ['Every class scores at least %.2f at IoU 0.5.' % (math.floor(min(per[n]['AP50'] for n in names) * 100) / 100),
          'At strict IoU the score falls to about 0.6: a box three pixels off on a 20-pixel defect loses a quarter of its overlap.',
          [('%.1f ms per crop' % metrics['ms_per_image'], {'color': TEXT}), (' on an RTX 4050.', {})]],
         size=15, color=MUTED, spacing=14)

    # 10 examples
    s = new(prs, 9, 'Examples')
    title(s, 'Real test crops, real output.')
    picks, seen = [], set()
    for i, e in enumerate(index):
        lab = e['gt'][0]['label'] if e['gt'] else None
        if lab not in seen:
            seen.add(lab)
            picks.append(i)
        if len(picks) == 4:
            break
    side = Inches(2.75)
    for j, i in enumerate(picks):
        x = M + (side + Inches(0.27)) * j
        s.shapes.add_picture(ex_img(i), x, Inches(2.2), width=side, height=side)
        gt = index[i]['gt']
        text(s, x, Inches(2.2) + side + Inches(0.15), side, Inches(0.6),
             ['%s' % pretty(gt[0]['label']).capitalize() if gt else 'no defect',
              '%d true \u00b7 %d predicted' % (len(gt), len(index[i]['pred']))], size=12, color=MUTED, font=MONO)
    text(s, M, Inches(6.35), Inches(11.5), Inches(0.4), 'None of these crops were used in training. Boxes are the model\u2019s predictions.',
         size=13, color=FAINT)

    # 11 limits
    s = new(prs, 10, 'Limits')
    title(s, 'Read before quoting.')
    qa = [('Is 0.995 real?', 'For this split, yet generous: all 655 source photos behind the test crops also appear in training as other '
                             'crops, rotations or lighting. Expect less on unseen boards.'),
          ('Why 0.6 when strict?', 'Boxes are tiny. A three-pixel shift on a 20-pixel defect is a miss at IoU 0.75.'),
          ('Better than TDD-Net?', 'Unknown. The TensorFlow 1 code was not run, so there is no head-to-head number.'),
          ('How sure?', 'One training run, one seed. No sweep and no error bars.')]
    for i, (q, a) in enumerate(qa):
        y = Inches(2.15) + Inches(1.15) * i
        ln = s.shapes.add_connector(1, M, y - Inches(0.15), W - M, y - Inches(0.15))
        ln.line.color.rgb = rgb(LINE)
        text(s, M, y, Inches(4), Inches(0.9), q, size=18, font=BOLD)
        text(s, M + Inches(4.4), y, Inches(7.5), Inches(0.9), a, size=15, color=MUTED)

    # 12 run it
    s = new(prs, 11, 'Run it')
    title(s, 'Rerun it yourself.')
    box(s, M, Inches(2.3), Inches(8.5), Inches(2.1))
    text(s, M + Inches(0.4), Inches(2.6), Inches(7.8), Inches(1.6),
         [[('$ ', {'color': FAINT}), ('python torch_fpn/train.py --epochs 12', {})],
          [('$ ', {'color': FAINT}), ('python torch_fpn/evaluate.py', {})],
          [('$ ', {'color': FAINT}), ('python torch_fpn/build_report.py', {})]], size=16, font=MONO, spacing=8)
    text(s, M, Inches(4.8), Inches(11.5), Inches(0.5), 'Train, evaluate, then rebuild the explainer page at site/index.html.',
         size=15, color=MUTED)
    text(s, M, Inches(5.9), Inches(11.8), Inches(0.8),
         'Data: VOC_PCB, Open Lab on Human-Robot Interaction, Peking University.  R. Ding, L. Dai, G. Li, H. Liu, '
         '\u201cTDD-net: a tiny defect detection network for printed circuit boards,\u201d CAAI Trans. Intell. Technol., 2019.',
         size=11, color=FAINT)

    out = os.path.join(ROOT, 'site', 'TDD-Net_PyTorch.pptx')
    prs.save(out)
    print('wrote %s (%d slides)' % (out, len(prs.slides)))


if __name__ == '__main__':
    main()
