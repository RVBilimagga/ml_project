"""Build the project explainer page (site/index.html) from a finished training + evaluation run.

Run from C:\\Users\\venup\\ml_project:  python torch_fpn/build_report.py
Stdlib only. Reads metrics.json, pr_curves.json, train_log.jsonl and examples/index.json from --run-dir.
Writes ONE self-contained HTML file: the example boards are embedded as base64 (raw, un-annotated images from
data/raw/VOC_PCB when present), boxes are drawn as SVG on top, and code snippets are pulled from the real sources (ast).
Design direction: DESIGN.md.
"""
import argparse
import ast
import base64
import datetime
import html
import json
import math
import os
import re
import textwrap

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, 'output', 'torch_fpn')  # same default as common.OUT_DIR (not imported: pulls in torch)
VOC_IMAGES = os.path.join(ROOT, 'data', 'raw', 'VOC_PCB', 'JPEGImages')

# Fixed class order -> fixed colour (never cycled). Bright enough for the dark page and for green solder mask;
# no orange, so the copper accent stays unique.
CANON = ['missing_hole', 'mouse_bite', 'open_circuit', 'short', 'spur', 'spurious_copper']
COLOR = {'missing_hole': '#60a5fa', 'mouse_bite': '#a78bfa', 'open_circuit': '#f472b6',
         'short': '#facc15', 'spur': '#2dd4bf', 'spurious_copper': '#f87171'}
DESCR = {
    'missing_hole': 'A drilled hole is absent.',
    'mouse_bite': 'A jagged bite out of a trace edge.',
    'open_circuit': 'A trace is broken.',
    'short': 'An unwanted bridge between two traces.',
    'spur': 'A thin copper protrusion from a trace.',
    'spurious_copper': 'A stray blob of copper.',
}
esc = html.escape


def pretty(name):
    return name.replace('_', ' ')


def f3(x):
    return '%.3f' % x


def hm(seconds):
    s = int(round(seconds))
    return '%dh %02dm' % (s // 3600, (s % 3600) // 60)


def jpeg_size(path):
    with open(path, 'rb') as f:
        data = f.read()
    i = 2
    while i + 9 < len(data):
        if data[i] != 0xFF:
            i += 1
            continue
        if data[i + 1] in (0xC0, 0xC1, 0xC2):
            return int.from_bytes(data[i + 7:i + 9], 'big'), int.from_bytes(data[i + 5:i + 7], 'big')
        i += 2 + int.from_bytes(data[i + 2:i + 4], 'big')
    return 600, 600


# ---------------------------------------------------------------- code snippets (real source, via ast)

def _read(rel):
    with open(os.path.join(ROOT, rel), encoding='utf-8') as f:
        text = f.read()
    return text, ast.parse(text)


def func_src(rel, name):
    text, tree = _read(rel)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.get_source_segment(text, node)
    raise KeyError('%s not found in %s' % (name, rel))


def train_step_src(rel='torch_fpn/train.py'):
    """The per-batch loop body, from the `for` line through the sched.step() line."""
    text, tree = _read(rel)
    lines = text.splitlines()
    for node in ast.walk(tree):
        if isinstance(node, ast.For) and ast.unparse(node.iter) == 'enumerate(loader)':
            start = node.lineno - 1
            end = next(i for i in range(start, node.end_lineno) if 'sched.step()' in lines[i]) + 1
            return textwrap.dedent('\n'.join(lines[start:end]))
    raise KeyError('batch loop not found in %s' % rel)


_TOK = re.compile(r'(#[^\n]*)|("(?:[^"\\\n]|\\.)*"|\'(?:[^\'\\\n]|\\.)*\')'
                  r'|\b(def|return|for|in|if|else|elif|with|import|from|as|not|and|or|None|True|False|lambda|while)\b'
                  r'|\b(\d+\.?\d*(?:e-?\d+)?)\b')


def hl(src):
    out, pos = [], 0
    for m in _TOK.finditer(src):
        out.append(esc(src[pos:m.start()]))
        cls = 'c' if m.group(1) else 's' if m.group(2) else 'k' if m.group(3) else 'n'
        out.append('<span class="t%s">%s</span>' % (cls, esc(m.group(0))))
        pos = m.end()
    out.append(esc(src[pos:]))
    return ''.join(out)


# ---------------------------------------------------------------- charts (inline SVG, no gridlines)

def chart_pr(pr, per, names):
    W, H = 560, 380
    pl, pr_, pt, pb = 64, 540, 16, 316
    lo = min([1.0] + [p for n in pr for p in pr[n]['precision']])
    lo = max(0.0, math.floor(lo * 10 - 1e-9) / 10)  # y floor: data minimum rounded down to 0.1
    X = lambda r: pl + r * (pr_ - pl)
    Y = lambda p: pb - (p - lo) / (1 - lo) * (pb - pt)
    out = ['<line class="axis" x1="%d" x2="%d" y1="%d" y2="%d"/>' % (pl, pr_, pb, pb)]
    for k in range(6):
        t, ty = k / 5, lo + (1 - lo) * k / 5
        out.append('<text class="tick" x="%d" y="%.1f" text-anchor="end">%.2f</text>' % (pl - 12, Y(ty) + 5, ty))
        out.append('<text class="tick" x="%.1f" y="%d" text-anchor="middle">%.1f</text>' % (X(t), pb + 26, t))
    out.append('<text class="tick" x="%d" y="%d" text-anchor="middle">recall</text>' % ((pl + pr_) // 2, H - 4))
    out.append('<text class="tick" transform="translate(14 %d) rotate(-90)" text-anchor="middle">precision</text>'
               % ((pt + pb) // 2))
    for n in names:
        if not pr.get(n, {}).get('recall'):
            continue
        rec, prec = pr[n]['recall'], pr[n]['precision']
        pts = ' '.join('%.1f,%.1f' % (X(r), Y(p)) for r, p in zip(rec, prec))
        out.append('<g><title>%s: AP@0.5 %.3f</title><polyline pathLength="1" class="line" style="stroke:%s" points="%s"/>'
                   '</g>' % (esc(pretty(n)), per[n]['AP50'], COLOR[n], pts))
    return ('<svg viewBox="0 0 %d %d" role="img" aria-labelledby="pr-t"><title id="pr-t">Precision against recall at IoU 0.5 '
            'for each class; the precision axis starts at %.1f.</title>%s</svg>' % (W, H, lo, ''.join(out)))


def chart_loss(log):
    W, H = 560, 380
    pl, pr_, pt, pb = 64, 540, 34, 316
    epochs = [r['epoch'] + 1 for r in log]
    top = max(r['total'] for r in log) * 1.08
    X = lambda e: pl + (e - 1) / max(1, len(log) - 1) * (pr_ - pl)
    Y = lambda v: pb - v / top * (pb - pt)
    out = ['<line class="axis" x1="%d" x2="%d" y1="%d" y2="%d"/>' % (pl, pr_, pb, pb)]
    for k in range(5):
        v = top * k / 4
        out.append('<text class="tick" x="%d" y="%.1f" text-anchor="end">%.3f</text>' % (pl - 12, Y(v) + 5, v))
    for e in epochs:
        out.append('<text class="tick" x="%.1f" y="%d" text-anchor="middle">%d</text>' % (X(e), pb + 26, e))
    out.append('<text class="tick" x="%d" y="%d" text-anchor="middle">epoch</text>' % ((pl + pr_) // 2, H - 4))
    for i in range(1, len(log)):
        if log[i]['lr'] < 0.5 * log[i - 1]['lr']:
            x = X(epochs[i])
            out.append('<rect class="lrband" x="%.1f" y="%d" width="2" height="%d"/>' % (x - 1, pt, pb - pt))
            out.append('<text class="tick" x="%.1f" y="%d" text-anchor="middle">lr \u00f710</text>' % (x, pt - 12))
    pts = ' '.join('%.1f,%.1f' % (X(e), Y(r['total'])) for e, r in zip(epochs, log))
    out.append('<polyline pathLength="1" class="line" style="stroke:var(--accent)" points="%s"/>' % pts)
    out.append('<circle cx="%.1f" cy="%.1f" r="5" style="fill:var(--accent)"/>' % (X(epochs[-1]), Y(log[-1]['total'])))
    out.append('<text class="val" x="%.1f" y="%.1f" text-anchor="end">%.3f</text>'
               % (X(epochs[-1]) - 10, Y(log[-1]['total']) - 14, log[-1]['total']))
    return ('<svg viewBox="0 0 %d %d" role="img" aria-labelledby="loss-t"><title id="loss-t">Total training loss per epoch, '
            'from %.3f to %.3f.</title>%s</svg>' % (W, H, log[0]['total'], log[-1]['total'], ''.join(out)))


def chart_anchors():
    """Default torchvision anchor sizes vs ours, on a log axis, against the band of real defect widths."""
    W, H = 560, 210
    pl, pr_ = 92, 536
    X = lambda v: pl + (math.log2(v) - 2) / 7 * (pr_ - pl)  # 4 .. 512 px
    out = ['<rect class="band" x="%.1f" y="12" width="%.1f" height="164" rx="4"/>' % (X(12), X(53) - X(12)),
           '<text class="tick hi" x="%.1f" y="32" text-anchor="middle">defects 12\u201353 px</text>' % ((X(12) + X(53)) / 2)]
    for y, label, sizes, cls in ((78, 'default', (32, 64, 128, 256, 512), 'off'), (136, 'ours', (8, 16, 32, 64, 128), 'on')):
        out.append('<text class="tick" x="%d" y="%d" text-anchor="end">%s</text>' % (pl - 18, y + 5, label))
        out.append('<line class="axis" x1="%.1f" x2="%.1f" y1="%d" y2="%d"/>' % (X(sizes[0]), X(sizes[-1]), y, y))
        for s in sizes:
            out.append('<circle class="%s" cx="%.1f" cy="%d" r="6"/>' % (cls, X(s), y))
            out.append('<text class="tick" x="%.1f" y="%d" text-anchor="middle">%d</text>' % (X(s), y + 26, s))
    out.append('<text class="tick" x="%d" y="%d" text-anchor="middle">anchor size in pixels, log scale</text>'
               % ((pl + pr_) // 2, H - 4))
    return ('<svg viewBox="0 0 %d %d" role="img" aria-labelledby="an-t"><title id="an-t">Default anchors start at 32 pixels, '
            'above most defects; ours run 8 to 128 and cover the 12 to 53 pixel band.</title>%s</svg>' % (W, H, ''.join(out)))


# ---------------------------------------------------------------- page

CSS = r"""
:root{color-scheme:dark;
--bg:#0d0c0a;--surface:#15130f;--surface-2:#1e1b16;
--line:rgb(255 236 214/.08);--line-2:rgb(255 236 214/.16);
--text:#f5f1ea;--muted:#a8a196;--faint:#8a8378;
--accent:#ff9447;--accent-ink:#1a0d02;--accent-soft:#ffd1a8;--accent-2:#3ddc97;
--glow:rgb(255 148 71/.30);
--r-sm:6px;--r-md:10px;--ease:cubic-bezier(.16,1,.3,1);
--max:1200px;--g:clamp(16px,4vw,40px);
--sans:'Geist',ui-sans-serif,system-ui,sans-serif;--mono:'Geist Mono',ui-monospace,SFMono-Regular,Menlo,monospace}
*,*::before,*::after{box-sizing:border-box;margin:0}
html{scroll-behavior:smooth;scroll-padding-top:72px;-webkit-text-size-adjust:100%}
body{background:var(--bg);color:var(--text);font:400 16px/1.6 var(--sans);-webkit-font-smoothing:antialiased;overflow-x:hidden}
body::after{content:"";position:fixed;inset:0;pointer-events:none;z-index:60;opacity:.045;
background:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='160' height='160'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='.9' numOctaves='2' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23n)'/%3E%3C/svg%3E")}
a{color:inherit}
img{display:block;max-width:100%;height:auto}
button{font:inherit;color:inherit}
::selection{background:var(--accent);color:var(--accent-ink)}
:focus-visible{outline:2px solid var(--accent);outline-offset:3px;border-radius:4px}
code,pre{font-family:var(--mono)}
.lbl{display:block;font:500 12px/1 var(--mono);letter-spacing:.08em;text-transform:uppercase;color:var(--muted)}
.lbl b{color:var(--accent);font-weight:500}
.wrap{max-width:var(--max);margin:0 auto;padding:0 var(--g)}
.g{display:grid;grid-template-columns:repeat(12,minmax(0,1fr));column-gap:24px}

/* bar */
.bar{position:sticky;top:0;z-index:40;background:rgb(13 12 10/.74);backdrop-filter:blur(16px) saturate(140%);-webkit-backdrop-filter:blur(16px) saturate(140%);border-bottom:1px solid var(--line)}
.bar .wrap{display:flex;align-items:center;justify-content:space-between;gap:16px;height:56px}
.brand{display:flex;align-items:center;gap:10px;font:500 13px var(--mono);letter-spacing:.04em;text-decoration:none;white-space:nowrap}
.brand i{width:8px;height:8px;border-radius:2px;background:var(--accent);box-shadow:0 0 14px var(--glow)}
.bar nav{display:flex;gap:2px;min-width:0;overflow-x:auto;scrollbar-width:none}
.bar nav::-webkit-scrollbar{display:none}
.bar nav a{font-size:13px;color:var(--muted);text-decoration:none;padding:6px 10px;border-radius:999px;white-space:nowrap;transition:color .2s,background-color .2s}
.bar nav a:hover,.bar nav a[aria-current=true]{color:var(--text);background:var(--surface-2)}

/* frame: visible column rules + crosshairs where sections meet */
main{max-width:calc(var(--max) + 2px);margin:0 auto;border-inline:1px solid var(--line)}
.sec{position:relative;padding:clamp(72px,10vw,136px) var(--g);border-top:1px solid var(--line)}
.sec::before,.sec::after{content:"";position:absolute;top:-5px;width:9px;height:9px;
background:linear-gradient(var(--line-2),var(--line-2)) center/1px 100% no-repeat,linear-gradient(var(--line-2),var(--line-2)) center/100% 1px no-repeat}
.sec::before{left:-5px}.sec::after{right:-5px}
h2{font-weight:600;font-size:clamp(34px,5vw,64px);line-height:1;letter-spacing:-.04em}
h2 .dim{display:block;color:var(--faint)}
.sh{margin-bottom:clamp(40px,6vw,72px);max-width:860px}
.sh .lbl{margin-bottom:20px}
.lead{font-size:18px;color:var(--muted);max-width:38em}
.lead strong,.step p strong{color:var(--text);font-weight:500}

/* hero */
.hero{padding-bottom:0;border-top:0;overflow:hidden}
.hero .g{align-items:center;row-gap:48px}
.hero-copy{grid-column:1/8}
.hero h1{font-weight:600;font-size:clamp(52px,8.6vw,128px);line-height:.94;letter-spacing:-.05em;margin:24px 0 28px}
.hero h1 .w{display:inline-block;overflow:hidden;vertical-align:top;padding:0 .02em .08em 0;margin-bottom:-.08em}
.hero h1 .w>span{display:inline-block}
.grad{background:linear-gradient(100deg,var(--accent) 10%,var(--accent-soft) 55%,var(--accent-2));-webkit-background-clip:text;background-clip:text;color:transparent}
.hero .lead{margin-bottom:32px}
.cta{display:flex;flex-wrap:wrap;align-items:center;gap:12px 24px}
.btn{display:inline-flex;align-items:center;gap:10px;height:44px;padding:0 20px;border:0;border-radius:999px;background:var(--accent);color:var(--accent-ink);font:500 15px var(--sans);text-decoration:none;cursor:pointer;position:relative;overflow:hidden;isolation:isolate;transition:transform .2s var(--ease)}
.btn::before{content:"";position:absolute;inset:0;background:var(--accent-soft);transform:translateX(-101%);transition:transform .35s var(--ease);z-index:-1}
.btn:hover::before{transform:none}
.btn:active{transform:scale(.97)}
.ar{display:inline-block;transition:transform .25s var(--ease)}
.btn:hover .ar,.lnk:hover .ar{transform:translateX(3px)}
.lnk{display:inline-flex;align-items:center;gap:8px;font-size:15px;color:var(--text);text-decoration:none}
.hero-fig{grid-column:8/13;position:relative;z-index:0}
.hero-fig::before{content:"";position:absolute;inset:-20%;background:radial-gradient(closest-side,var(--glow),transparent 72%);filter:blur(24px);z-index:-1;animation:drift 22s ease-in-out infinite alternate}
@keyframes drift{to{transform:translate(9%,-7%) scale(1.12)}}
.board{position:relative;border:1px solid var(--line-2);border-radius:var(--r-md);overflow:hidden;
box-shadow:0 40px 90px -40px rgb(255 148 71/.45),0 2px 6px rgb(0 0 0/.5)}
.board svg{position:absolute;inset:0;width:100%;height:100%}
.board rect{fill:none;stroke-width:2;vector-effect:non-scaling-stroke}
.tag{position:absolute;left:-12px;bottom:28px;display:flex;align-items:center;gap:8px;padding:8px 12px;border:1px solid var(--line-2);border-radius:8px;
background:rgb(21 19 15/.72);backdrop-filter:blur(16px) saturate(140%);-webkit-backdrop-filter:blur(16px) saturate(140%);font:12px var(--mono);text-transform:capitalize}
.tag i{width:8px;height:8px;border-radius:2px}
.tag b{color:var(--accent);font-weight:500}
.cap{margin-top:12px;font:12px var(--mono);color:var(--faint)}
.stats{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));margin:clamp(64px,8vw,104px) calc(var(--g)*-1) 0;border-top:1px solid var(--line)}
.stat{padding:24px var(--g) 28px;border-right:1px solid var(--line)}
.stat:last-child{border-right:0}
.stat b{display:block;font:600 clamp(32px,4.2vw,52px)/1 var(--sans);letter-spacing:-.035em;font-variant-numeric:tabular-nums}
.stat:first-child b{color:var(--accent)}
.stat span{display:block;margin-top:10px;font:12px/1.4 var(--mono);color:var(--muted)}

/* what */
.what .g{row-gap:40px}
.what .sh{grid-column:1/6;margin:0}
.what .sh .lead{margin-top:24px;font-size:17px}
.classes{grid-column:6/13;display:grid;grid-template-columns:repeat(2,minmax(0,1fr));border-top:1px solid var(--line);border-left:1px solid var(--line);align-self:start}
.cls{position:relative;padding:22px 22px 24px;border-right:1px solid var(--line);border-bottom:1px solid var(--line);transition:background-color .3s,transform .3s var(--ease)}
.cls::before{content:"";position:absolute;inset:0;opacity:0;transition:opacity .3s;pointer-events:none;
background:radial-gradient(220px circle at var(--mx,50%) var(--my,50%),color-mix(in srgb,var(--c) 16%,transparent),transparent 70%)}
.cls:hover{background:var(--surface);transform:translateY(-2px)}
.cls:hover::before{opacity:1}
.cls h3{display:flex;align-items:center;gap:10px;font-size:17px;font-weight:500;letter-spacing:-.01em;text-transform:capitalize}
.cls h3 i{width:10px;height:10px;border-radius:3px;background:var(--c);box-shadow:0 0 12px color-mix(in srgb,var(--c) 50%,transparent)}
.cls p{margin:6px 0 16px;font-size:15px;color:var(--muted)}
.cls dl{display:flex;gap:20px;font:12px var(--mono);color:var(--muted)}
.cls dd{display:inline;color:var(--text);margin-right:4px}
.cls dt{display:inline}

/* how */
.how .g{align-items:start}
.how-side{grid-column:1/5;position:sticky;top:104px}
.toc{list-style:none;padding:0;margin-top:36px;border-left:1px solid var(--line)}
.toc a{display:flex;gap:14px;align-items:baseline;margin-left:-1px;padding:8px 0 8px 16px;border-left:1px solid transparent;color:var(--muted);text-decoration:none;font-size:15px;transition:color .25s,border-color .25s}
.toc a span{font:12px var(--mono);color:var(--faint)}
.toc a:hover{color:var(--text)}
.toc a[aria-current=true]{color:var(--text);border-color:var(--accent)}
.toc a[aria-current=true] span{color:var(--accent)}
.steps{grid-column:5/13;list-style:none;padding:0}
.step+.step{margin-top:clamp(64px,9vw,112px)}
.step .n{font:500 12px var(--mono);color:var(--accent);letter-spacing:.06em}
.step h3{margin:12px 0 14px;font-size:clamp(26px,2.8vw,34px);font-weight:600;line-height:1.08;letter-spacing:-.03em}
.step p{color:var(--muted);max-width:62ch}
.step p+p{margin-top:12px}
.step code{font-size:.88em;color:var(--text);background:var(--surface-2);padding:1px 6px;border-radius:4px}
.facts{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:1px;margin-top:28px;background:var(--line);border:1px solid var(--line);border-radius:var(--r-md);overflow:hidden}
.facts div{background:var(--bg);padding:16px 18px}
.facts dt{font:11px var(--mono);letter-spacing:.06em;text-transform:uppercase;color:var(--muted)}
.facts dd{margin-top:6px;font-size:22px;font-weight:600;letter-spacing:-.02em;font-variant-numeric:tabular-nums}
.vs{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-top:28px}
.vs div{padding:18px 20px;border:1px solid var(--line);border-radius:var(--r-md)}
.vs div:last-child{border-color:color-mix(in srgb,var(--accent) 45%,transparent);background:linear-gradient(160deg,rgb(255 148 71/.07),transparent 60%)}
.vs h4{font:500 12px var(--mono);letter-spacing:.06em;text-transform:uppercase;color:var(--muted);margin-bottom:12px}
.vs div:last-child h4{color:var(--accent)}
.vs ul{list-style:none;padding:0;font-size:14px;line-height:1.5}
.vs li+li{margin-top:8px}
.vs div:first-child li{color:var(--muted)}
.flow{list-style:none;padding:0;margin-top:28px;display:grid;grid-template-columns:repeat(7,minmax(0,1fr));gap:1px;background:var(--line);border:1px solid var(--line);border-radius:var(--r-md);overflow:hidden;counter-reset:f}
.flow li{position:relative;background:var(--bg);padding:14px 12px 16px;overflow-wrap:anywhere;counter-increment:f}
.flow li::before{content:counter(f,decimal-leading-zero);display:block;font:11px var(--mono);color:var(--faint);margin-bottom:10px}
.flow b{display:block;font-size:14px;font-weight:500;line-height:1.25}
.flow small{display:block;margin-top:4px;font:11px/1.4 var(--mono);color:var(--muted)}
.flow li.hot{background:linear-gradient(180deg,rgb(255 148 71/.1),var(--bg))}
.flow li.hot::before{color:var(--accent)}
.flow.in li{animation:pass .9s var(--ease) both;animation-delay:calc(var(--i)*110ms)}
@keyframes pass{0%{background-color:var(--bg)}35%{background-color:rgb(255 148 71/.16)}100%{background-color:var(--bg)}}
.chart{margin-top:28px;padding:20px 20px 16px;border:1px solid var(--line);border-radius:var(--r-md);background:var(--surface)}
.chart h4{font:500 12px var(--mono);letter-spacing:.06em;text-transform:uppercase;color:var(--muted);margin-bottom:12px}
.chart svg{display:block;width:100%;height:auto;overflow:visible}
.chart figcaption{margin-top:10px;font-size:14px;color:var(--muted)}
.axis{stroke:var(--line-2);stroke-width:1}
.tick{fill:var(--faint);font:13px var(--mono)}
.tick.hi{fill:var(--accent-2)}
.val{fill:var(--text);font:600 15px var(--mono)}
.band{fill:rgb(61 220 151/.1);stroke:rgb(61 220 151/.35);stroke-dasharray:3 4}
circle.on{fill:var(--accent)}
circle.off{fill:var(--bg);stroke:var(--faint);stroke-width:1.5}
.lrband{fill:var(--accent-2);opacity:.5}
.line{fill:none;stroke-width:2.5;stroke-linejoin:round;stroke-linecap:round;stroke-dasharray:1;stroke-dashoffset:0;transition:stroke-dashoffset 1.6s var(--ease) .15s}
.chart.pre:not(.in) .line{stroke-dashoffset:1}
.legend{display:flex;flex-wrap:wrap;gap:6px 16px;list-style:none;padding:0;margin-top:12px;font:12px var(--mono);color:var(--muted);text-transform:capitalize}
.sw{display:inline-block;width:9px;height:9px;border-radius:2px;margin-right:8px;vertical-align:baseline}
.iou{display:grid;grid-template-columns:minmax(0,5fr) minmax(0,6fr);gap:28px;align-items:center;margin-top:28px;padding:24px;border:1px solid var(--line);border-radius:var(--r-md);background:var(--surface)}
.iou svg{width:100%;height:auto}
.iou .gt{fill:none;stroke:var(--text);stroke-width:1.5;stroke-dasharray:5 4}
.iou .pd{fill:none;stroke:var(--accent);stroke-width:2}
.iou .ov{fill:rgb(255 148 71/.18)}
.iou .pd,.iou .ov{transition:x .25s var(--ease),width .25s var(--ease)}
.iou label{display:flex;justify-content:space-between;font:12px var(--mono);color:var(--muted);letter-spacing:.04em}
.iou input{width:100%;margin:12px 0 20px;accent-color:var(--accent)}
.iou .big{font-size:44px;font-weight:600;letter-spacing:-.04em;line-height:1;font-variant-numeric:tabular-nums}
.iou .big small{font:12px var(--mono);color:var(--muted);letter-spacing:.04em;margin-left:8px}
.iou ul{list-style:none;padding:0;margin-top:18px;display:flex;flex-wrap:wrap;gap:8px}
.iou li{font:12px var(--mono);padding:6px 10px;border-radius:999px;border:1px solid var(--line-2);color:var(--muted);transition:border-color .2s,color .2s}
.iou li b{font-weight:500;color:#f87171}
.iou li.ok{border-color:rgb(61 220 151/.5);color:var(--text)}
.iou li.ok b{color:var(--accent-2)}

/* code */
.code .g{align-items:start}
.code-side{grid-column:1/5}
.tabs{display:flex;flex-direction:column;margin-top:32px;border-top:1px solid var(--line)}
.tab{all:unset;display:block;cursor:pointer;padding:14px 0;border-bottom:1px solid var(--line);font:500 14px var(--mono);color:var(--muted);transition:color .2s,padding .3s var(--ease),box-shadow .3s}
.tab span{display:block;margin-top:2px;font:14px var(--sans);color:var(--faint)}
.tab:hover{color:var(--text)}
.tab[aria-selected=true]{color:var(--text);padding-left:14px;box-shadow:inset 2px 0 var(--accent)}
.tab:focus-visible{outline:2px solid var(--accent);outline-offset:-2px}
.panes{grid-column:5/13;border:1px solid var(--line);border-radius:var(--r-md);background:var(--surface);overflow:hidden}
.pane{display:none}
.pane.on{display:block;animation:fade .35s var(--ease)}
.pane header{display:flex;justify-content:space-between;align-items:center;padding:10px 12px 10px 18px;border-bottom:1px solid var(--line);font:12px var(--mono);color:var(--muted)}
.ghost{padding:5px 12px;border:1px solid var(--line-2);border-radius:999px;background:transparent;font:12px var(--mono);cursor:pointer;transition:background-color .2s,border-color .2s}
.ghost:hover{background:var(--surface-2);border-color:var(--faint)}
.pane pre{margin:0;padding:20px 20px 24px;overflow:auto;max-height:540px;font-size:13px;line-height:1.7;color:#ddd6ca;tab-size:4}
.tc{color:#8a8378}.ts{color:#9fe0b8}.tk{color:var(--accent)}.tn{color:#93c5fd}

/* results */
.results .g{row-gap:32px}
.results .sh{grid-column:1/-1;margin-bottom:8px}
.results .sh .lead{margin-top:24px}
.table{grid-column:1/7;overflow-x:auto;align-self:start}
.results .chart{grid-column:7/13;margin-top:0}
table{width:100%;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}
caption{caption-side:bottom;text-align:left;padding-top:12px;font-size:13px;color:var(--muted)}
th{padding:10px 8px;border-bottom:1px solid var(--line-2);font:400 11px var(--mono);letter-spacing:.06em;text-transform:uppercase;color:var(--muted);text-align:right;white-space:nowrap}
td{padding:13px 8px;border-bottom:1px solid var(--line);text-align:right}
th:first-child,td:first-child{text-align:left;padding-left:0}
td:first-child{text-transform:capitalize;white-space:nowrap}
.mean td{border-bottom:0;font-weight:600;color:var(--accent)}

/* inspect */
.inspect .g{row-gap:24px;align-items:start}
.inspect .sh{grid-column:1/-1;margin-bottom:16px}
.stage{grid-column:1/8;position:relative;border:1px solid var(--line-2);border-radius:var(--r-md);overflow:hidden;background:var(--surface)}
.stage .im{width:100%}
.stage svg{position:absolute;inset:0;width:100%;height:100%}
.box{fill:none;stroke-width:2;vector-effect:non-scaling-stroke}
.box.gt{stroke:#fff;stroke-dasharray:5 4;opacity:.9}
.hide-gt .gt,.hide-pred .pred{display:none}
.scan{position:absolute;left:0;right:0;top:0;height:30%;pointer-events:none;opacity:0;background:linear-gradient(180deg,transparent,rgb(255 148 71/.22) 50%,transparent)}
.scan.go{animation:scan .9s var(--ease)}
@keyframes scan{0%{opacity:1;transform:translateY(-100%)}100%{opacity:0;transform:translateY(340%)}}
.read{grid-column:8/13}
.read h3{font-size:20px;font-weight:500;letter-spacing:-.015em;line-height:1.3}
.toggles{display:flex;gap:8px;margin:18px 0 8px}
.tg{padding:7px 14px;border:1px solid var(--line-2);border-radius:999px;background:transparent;font:12px var(--mono);color:var(--muted);cursor:pointer;transition:border-color .2s,color .2s,background-color .2s}
.tg[aria-pressed=true]{color:var(--text);border-color:var(--accent);background:rgb(255 148 71/.08)}
.dets{list-style:none;padding:0}
.dets li{display:grid;grid-template-columns:minmax(0,1fr) auto auto;gap:20px;align-items:center;padding:12px 0;border-bottom:1px solid var(--line);font-variant-numeric:tabular-nums}
.dets li>span{display:flex;flex-direction:column;text-transform:capitalize}
.dets li>span:not(:first-child){text-align:right;font-family:var(--mono);font-size:14px}
.dets small{font:11px var(--mono);color:var(--muted);text-transform:none}
.dets .sw{display:none}
.dets li>span:first-child{flex-direction:row;flex-wrap:wrap;align-items:baseline;column-gap:10px}
.dets li>span:first-child small{flex-basis:100%}
.legend-k{margin-top:16px;font:12px var(--mono);color:var(--muted)}
.thumbs{grid-column:1/-1;display:grid;grid-template-columns:repeat(12,minmax(0,1fr));gap:8px;margin-top:8px}
.th{all:unset;position:relative;display:block;cursor:pointer;border:1px solid var(--line);border-radius:8px;overflow:hidden;opacity:.55;transition:opacity .25s,border-color .25s,transform .25s var(--ease)}
.th:hover{opacity:.9;transform:translateY(-2px)}
.th[aria-current=true]{opacity:1;border-color:var(--accent);box-shadow:0 0 0 1px var(--accent)}
.th:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.th span{display:none}

/* caveats */
.qa{grid-column:1/-1;border-top:1px solid var(--line)}
.qa .row{display:grid;grid-template-columns:repeat(12,minmax(0,1fr));column-gap:24px;padding:24px 0;border-bottom:1px solid var(--line)}
.qa h3{grid-column:1/6;font-size:18px;font-weight:500;letter-spacing:-.015em;line-height:1.35}
.qa p{grid-column:6/13;color:var(--muted)}

/* footer */
footer{max-width:calc(var(--max) + 2px);margin:0 auto;border-inline:1px solid var(--line);border-top:1px solid var(--line);overflow:hidden}
.run{padding:clamp(72px,10vw,120px) var(--g) 48px}
.run .g{row-gap:32px;align-items:end}
.run .sh{grid-column:1/7;margin:0}
.term{grid-column:7/13;border:1px solid var(--line);border-radius:var(--r-md);background:var(--surface);overflow:hidden}
.term header{display:flex;justify-content:space-between;align-items:center;padding:10px 12px 10px 18px;border-bottom:1px solid var(--line);font:12px var(--mono);color:var(--muted)}
.term pre{padding:18px;font-size:13px;line-height:1.9;overflow-x:auto}
.term pre span{color:var(--faint)}
.legal{display:flex;flex-wrap:wrap;justify-content:space-between;gap:12px 32px;padding:24px var(--g);border-top:1px solid var(--line);font-size:13px;color:var(--muted)}
.legal p:first-child{max-width:72ch}
.mark{font-weight:600;font-size:clamp(80px,21vw,272px);line-height:.78;letter-spacing:-.06em;color:var(--surface-2);white-space:nowrap;padding-left:var(--g);margin-bottom:-.06em;user-select:none}

/* motion: content is visible by default; .pre is only added just before an element scrolls in */
@keyframes rise{from{transform:translateY(105%)}}
@keyframes fade{from{opacity:0;transform:translateY(14px);filter:blur(6px)}}
.js .hero h1 .w>span{animation:rise .8s var(--ease) both;animation-delay:calc(var(--i)*75ms + 100ms)}
.js .hero .in{animation:fade .7s var(--ease) both;animation-delay:calc(var(--i)*80ms + 300ms)}
[data-r]{transition:opacity .7s var(--ease),transform .7s var(--ease),filter .7s var(--ease);transition-delay:calc(var(--k,0)*80ms)}
.js [data-r].pre:not(.in){opacity:0;transform:translateY(24px);filter:blur(4px)}

@media (max-width:960px){
  .g>*,.qa .row>*{grid-column:1/-1 !important}
  .how-side{position:static}
  .toc{display:none}
  .stats{grid-template-columns:repeat(2,minmax(0,1fr))}
  .stat:nth-child(2){border-right:0}
  .stat:nth-child(-n+2){border-bottom:1px solid var(--line)}
  .hero-fig{max-width:520px}
  .thumbs{grid-template-columns:repeat(6,minmax(0,1fr))}
  .qa p{margin-top:8px}
}
@media (max-width:640px){
  .classes{grid-template-columns:minmax(0,1fr)}
  .facts{grid-template-columns:repeat(2,minmax(0,1fr))}
  .vs,.iou{grid-template-columns:minmax(0,1fr)}
  .flow{grid-template-columns:repeat(2,minmax(0,1fr))}
  .flow li:last-child{grid-column:1/-1}
  .thumbs{grid-template-columns:repeat(4,minmax(0,1fr))}
  .tag{left:8px}
  .hide-s{display:none}
}
@media (prefers-reduced-motion:reduce){
  *,*::before,*::after{animation:none !important;transition-duration:.01ms !important;scroll-behavior:auto !important}
}
"""

JS = r"""
(function(){
  var reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
  var $$ = function(s, r){ return [].slice.call((r || document).querySelectorAll(s)); };
  var IO = 'IntersectionObserver' in window;

  // section entrances. The hidden start state ("pre") is applied only once an element is within 60% of a screen
  // below the fold, so a jump (nav link, fast scroll, print) never shows a blank page.
  var els = $$('[data-r],.chart,.flow');
  if (IO && !reduce) {
    var near = new IntersectionObserver(function(es){ es.forEach(function(e){
      if (e.isIntersecting && e.boundingClientRect.top > innerHeight * 0.95) e.target.classList.add('pre');
      near.unobserve(e.target); }); }, {rootMargin:'0px 0px 60% 0px'});
    var io = new IntersectionObserver(function(es){ es.forEach(function(e){
      if (e.isIntersecting){ e.target.classList.add('in'); io.unobserve(e.target); } }); }, {rootMargin:'0px 0px -8% 0px', threshold:0.1});
    els.forEach(function(el){ near.observe(el); io.observe(el); });
  } else { els.forEach(function(el){ el.classList.add('in'); }); }

  // headline numbers count up once; the final text is in the HTML
  if (!reduce) $$('[data-count]').forEach(function(el){
    var end = el.textContent, v = parseFloat(end.replace(/,/g, '')), dec = (end.split('.')[1] || '').length;
    var fmt = function(x){ return x.toLocaleString('en-US', {minimumFractionDigits:dec, maximumFractionDigits:dec}); };
    var t0 = performance.now() + 450, dur = 1400;
    el.textContent = fmt(0);
    requestAnimationFrame(function tick(now){
      var p = Math.min(1, Math.max(0, (now - t0) / dur));
      el.textContent = p < 1 ? fmt(v * (1 - Math.pow(1 - p, 4))) : end;
      if (p < 1) requestAnimationFrame(tick);
    });
  });

  // where am I: top nav + step index
  // per nav: the last target whose top is above the middle of the screen is current
  var navs = $$('[data-spy]').map(function(nav){ return $$('a', nav).map(function(a){ return [a, document.getElementById(a.hash.slice(1))]; }); });
  var queued = false;
  function spy(){ queued = false; var mid = innerHeight * 0.5;
    navs.forEach(function(pairs){ var cur = null;
      pairs.forEach(function(p){ if (p[1] && p[1].getBoundingClientRect().top < mid) cur = p; });
      if (cur && cur[1].getBoundingClientRect().bottom < 0) cur = null;
      pairs.forEach(function(p){ if (p === cur) p[0].setAttribute('aria-current', 'true'); else p[0].removeAttribute('aria-current'); });
    }); }
  addEventListener('scroll', function(){ if (!queued){ queued = true; requestAnimationFrame(spy); } }, {passive:true});
  spy();

  // class cells: glow follows the pointer
  $$('.cls').forEach(function(c){ c.addEventListener('pointermove', function(e){
    var r = c.getBoundingClientRect(); c.style.setProperty('--mx', (e.clientX - r.left) + 'px'); c.style.setProperty('--my', (e.clientY - r.top) + 'px'); }); });

  // IoU explainer: a 20 px box, prediction shifted sideways by d px
  var s = document.getElementById('iou-s');
  if (s) {
    var upd = function(){
      var d = +s.value, inter = (20 - d) * 20, v = inter / (800 - inter);
      document.getElementById('iou-p').setAttribute('x', 40 + d * 6);
      document.getElementById('iou-i').setAttribute('x', 40 + d * 6);
      document.getElementById('iou-i').setAttribute('width', 120 - d * 6);
      document.getElementById('iou-o').textContent = d + ' px';
      document.getElementById('iou-n').textContent = v.toFixed(3);
      $$('[data-t]').forEach(function(li){ var ok = v >= +li.dataset.t; li.classList.toggle('ok', ok); li.querySelector('b').textContent = ok ? 'match' : 'miss'; });
    };
    s.addEventListener('input', upd); upd();
  }

  // code tabs
  var tabs = $$('.tab');
  tabs.forEach(function(t, i){
    t.addEventListener('click', function(){ select(i); });
    t.addEventListener('keydown', function(e){
      var n = e.key === 'ArrowDown' || e.key === 'ArrowRight' ? 1 : e.key === 'ArrowUp' || e.key === 'ArrowLeft' ? -1 : 0;
      if (n){ e.preventDefault(); var j = (i + n + tabs.length) % tabs.length; select(j); tabs[j].focus(); }
    });
  });
  function select(i){ tabs.forEach(function(t, j){ t.setAttribute('aria-selected', i === j); t.tabIndex = i === j ? 0 : -1;
    document.getElementById(t.getAttribute('aria-controls')).classList.toggle('on', i === j); }); }
  $$('[data-copy]').forEach(function(b){
    b.addEventListener('click', function(){
      var src = document.getElementById(b.dataset.copy).textContent.replace(/^\$ /gm, ''), label = b.textContent;
      var done = function(){ b.textContent = 'Copied \u2713'; setTimeout(function(){ b.textContent = label; }, 1400); };
      if (navigator.clipboard) navigator.clipboard.writeText(src).then(done, done); else done();
    });
  });

  // board inspector: real boxes from the run, IoU computed here
  var ex = DATA.examples, colors = DATA.colors, stage = document.querySelector('.stage');
  if (!stage) return;
  var im = stage.querySelector('.im'), svg = stage.querySelector('svg'), scan = stage.querySelector('.scan');
  var title = document.getElementById('insp-title'), list = document.getElementById('insp-list');
  var thumbs = $$('.th');
  var srcOf = function(k){ return thumbs[k].querySelector('img').src; };
  function iou(a, b){ var x1 = Math.max(a[0], b[0]), y1 = Math.max(a[1], b[1]), x2 = Math.min(a[2], b[2]), y2 = Math.min(a[3], b[3]);
    var i = Math.max(0, x2 - x1) * Math.max(0, y2 - y1), u = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i; return u > 0 ? i / u : 0; }
  function pretty(s){ return s.replace(/_/g, ' '); }
  function rect(b, cls, color){ return '<rect class="box ' + cls + '" x="' + b[0] + '" y="' + b[1] + '" width="' + (b[2]-b[0]) + '" height="' + (b[3]-b[1]) + '"' + (color ? ' style="stroke:' + color + '"' : '') + '/>'; }
  function show(k){
    var e = ex[k];
    im.src = srcOf(k);
    svg.setAttribute('viewBox', '0 0 ' + e.w + ' ' + e.h);
    svg.innerHTML = e.gt.map(function(g){ return rect(g.box, 'gt'); }).join('') + e.pred.map(function(p){ return rect(p.box, 'pred', colors[p.label]); }).join('');
    var found = e.gt.filter(function(g){ return e.pred.some(function(p){ return p.label === g.label && iou(p.box, g.box) >= 0.5; }); }).length;
    title.textContent = e.gt.length + (e.gt.length === 1 ? ' defect' : ' defects') + ' on this board, ' + found + ' found at IoU 0.5';
    list.innerHTML = e.pred.map(function(p){
      var best = Math.max.apply(null, [0].concat(e.gt.filter(function(g){ return g.label === p.label; }).map(function(g){ return iou(p.box, g.box); })));
      return '<li><span><i class="sw" style="display:inline-block;background:' + colors[p.label] + '"></i>' + pretty(p.label) + '<small>' + Math.round(p.box[2]-p.box[0]) + ' \u00d7 ' + Math.round(p.box[3]-p.box[1]) + ' px box</small></span>' +
        '<span>' + p.score.toFixed(2) + '<small>score</small></span><span>' + best.toFixed(2) + '<small>IoU</small></span></li>';
    }).join('') || '<li><span>No detection above the score threshold.</span></li>';
    thumbs.forEach(function(t, j){ t.setAttribute('aria-current', j === k); });
    if (!reduce){ scan.classList.remove('go'); void scan.offsetWidth; scan.classList.add('go'); }
  }
  thumbs.forEach(function(t, j){ t.addEventListener('click', function(){ show(j); }); });
  $$('.tg').forEach(function(b){
    b.addEventListener('click', function(){ var on = b.getAttribute('aria-pressed') !== 'true'; b.setAttribute('aria-pressed', on);
      stage.classList.toggle(b.dataset.hide, !on); });
  });
  show(0);
})();
"""

PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PCB Defect Detection</title>
<meta name="description" content="How we rebuilt TDD-Net in PyTorch to find six kinds of tiny printed-circuit-board defect: the data, the model, training, evaluation and results.">
<meta name="theme-color" content="#0d0c0a">
<script>document.documentElement.classList.add('js')</script>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Geist:wght@400;500;600&family=Geist+Mono:wght@400;500&display=swap" rel="stylesheet">
<style>{{css}}</style>
</head>
<body>
<header class="bar"><div class="wrap">
<a class="brand" href="#top"><i></i>TDD-NET / PYTORCH</a>
<nav aria-label="Sections" data-spy><a href="#what">What</a><a href="#how">How</a><a href="#code">Code</a><a href="#results">Results</a><a href="#inspect">Inspect</a><a href="#limits">Limits</a></nav>
</div></header>

<main>
<section class="sec hero" id="top" aria-labelledby="hero-h">
<div class="g">
<div class="hero-copy">
<span class="lbl in" style="--i:0">PCB defect detection &middot; a project walkthrough</span>
<h1 id="hero-h"><span class="w"><span style="--i:0">Tiny</span></span> <span class="w"><span style="--i:1">flaws,</span></span> <span class="w"><span class="grad" style="--i:2">found.</span></span></h1>
<p class="lead in" style="--i:1">We rebuilt <strong>TDD-Net</strong>, a detector for printed-circuit-board defects, in PyTorch and trained it on a laptop GPU. It finds six kinds of flaw, most only 12 to 53 pixels wide. This page explains what it does, how we built it, and how well it works.</p>
<div class="cta in" style="--i:2"><a class="btn" href="#how">Learn how it works <span class="ar">&rarr;</span></a><a class="lnk" href="#inspect">Inspect a board <span class="ar">&rarr;</span></a></div>
</div>
<figure class="hero-fig in" style="--i:3">
<div style="position:relative"><div class="board"><img src="{{hero_src}}" width="{{hero_w}}" height="{{hero_h}}" alt="A 600 by 600 pixel test crop of a circuit board with the model's predicted boxes drawn on it"><svg viewBox="0 0 {{hero_w}} {{hero_h}}" aria-hidden="true">{{hero_boxes}}</svg></div>
<div class="tag"><i style="background:{{hero_color}}"></i>{{hero_label}} <b>{{hero_score}}</b></div></div>
<figcaption class="cap">Real test crop, real model output. Never seen in training.</figcaption>
</figure>
</div>
<div class="stats">
<div class="stat"><b data-count>{{map50}}</b><span>mAP at IoU 0.5</span></div>
<div class="stat"><b data-count>{{map5095}}</b><span>mAP at IoU 0.5&ndash;0.95</span></div>
<div class="stat"><b data-count>{{ms}}</b><span>ms per crop, RTX 4050</span></div>
<div class="stat"><b data-count>{{num_test}}</b><span>test crops scored</span></div>
</div>
</section>

<section class="sec what" id="what" aria-labelledby="what-h"><div class="g">
<div class="sh" data-r><span class="lbl"><b>01</b> / What it finds</span><h2 id="what-h">Six ways a board fails.<span class="dim">Each smaller than a word.</span></h2>
<p class="lead">Bare circuit boards are inspected before parts go on. A missing hole or a hairline short is a few pixels in a photo, which is why ordinary detectors miss them. The test set holds <strong>{{total_gt}}</strong> such defects across {{num_test}} crops.</p></div>
<div class="classes" data-r style="--k:1">{{rows}}</div>
</div></section>

<section class="sec how" id="how" aria-labelledby="how-h"><div class="g">
<div class="how-side" data-r><span class="lbl"><b>02</b> / How we did it</span><h2 id="how-h" style="margin-top:20px">Five steps from photo to score.</h2>
<ol class="toc" data-spy><li><a href="#s-data"><span>01</span>Get the data</a></li><li><a href="#s-port"><span>02</span>Leave TensorFlow 1</a></li><li><a href="#s-model"><span>03</span>Build the model</a></li><li><a href="#s-train"><span>04</span>Train it</a></li><li><a href="#s-eval"><span>05</span>Score it</a></li></ol></div>
<ol class="steps">

<li class="step" id="s-data" data-r><span class="n">STEP 01</span><h3>Get the data.</h3>
<p>We used the public <strong>VOC_PCB</strong> dataset from Peking University: photos of ten bare boards with defects added by hand, cut into 600&times;600 crops and augmented with rotations and lighting changes. Every crop has a Pascal VOC XML file listing its boxes and their class.</p>
<p>The dataset ships its own split, which we kept. During training each crop is also flipped at random, horizontally and vertically, so the model sees more variety for free.</p>
<dl class="facts"><div><dt>Crops</dt><dd>10,668</dd></div><div><dt>Size</dt><dd>600&times;600</dd></div><div><dt>Train</dt><dd>{{num_train}}</dd></div><div><dt>Test</dt><dd>{{num_test}}</dd></div></dl>
</li>

<li class="step" id="s-port" data-r><span class="n">STEP 02</span><h3>Leave TensorFlow 1.</h3>
<p>The original TDD-Net code is TensorFlow 1.12 graph code: <code>tf.contrib.slim</code>, queue-based TFRecord readers and Cython NMS. <code>tf.contrib</code> no longer exists, and old TensorFlow cannot drive an RTX 40-series GPU on Windows. So we kept the <strong>idea</strong> and rebuilt it on torchvision, which already ships a well-tested Faster R-CNN with a feature pyramid.</p>
<div class="vs"><div><h4>Original</h4><ul><li>TensorFlow 1.12, Python 3.6</li><li>ResNet-101 from ImageNet</li><li>Custom RPN layers via <code>tf.py_func</code></li><li>Data converted to TFRecords</li></ul></div>
<div><h4>Our port</h4><ul><li>PyTorch + torchvision</li><li>ResNet-50 FPN v2 from COCO</li><li>Built-in RPN and RoI heads</li><li>VOC XML read directly</li></ul></div></div>
</li>

<li class="step" id="s-model" data-r><span class="n">STEP 03</span><h3>Build the model.</h3>
<p>A <strong>two-stage detector</strong>. The backbone turns the image into feature maps; the feature pyramid mixes coarse and fine maps so small objects keep detail. The region proposal network slides <em>anchors</em> over every level and guesses where objects might be. The best guesses are cropped from the features and a small head names the class and tightens the box.</p>
<ol class="flow" data-r><li style="--i:0"><b>Image</b><small>600&times;600 RGB</small></li><li style="--i:1"><b>ResNet-50</b><small>backbone C2&ndash;C5</small></li><li style="--i:2"><b>FPN</b><small>levels P2&ndash;P6</small></li><li class="hot" style="--i:3"><b>RPN</b><small>anchors 8&ndash;128 px</small></li><li style="--i:4"><b>RoIAlign</b><small>7&times;7 per box</small></li><li class="hot" style="--i:5"><b>Box head</b><small>7 classes</small></li><li style="--i:6"><b>NMS</b><small>final boxes</small></li></ol>
<p style="margin-top:24px">We changed only the two highlighted parts. Torchvision's default anchors start at 32 pixels, larger than most defects, so we gave each pyramid level a smaller one, <strong>8 to 128</strong>, keeping the three aspect ratios so the pretrained RPN weights still fit. The classifier was replaced with a 7-way head: six defects plus background.</p>
<figure class="chart"><h4>Why the anchors had to shrink</h4>{{chart_anchors}}</figure>
</li>

<li class="step" id="s-train" data-r><span class="n">STEP 04</span><h3>Train it.</h3>
<p>Starting from COCO weights means the model already knows edges and shapes; it only has to learn what a defect looks like. We trained for twelve passes over the data on one <strong>RTX 4050 laptop GPU</strong> (6 GB). Mixed precision (float16 where safe) kept memory at 2.4 GB.</p>
<dl class="facts"><div><dt>Epochs</dt><dd>12</dd></div><div><dt>Batch</dt><dd>4</dd></div><div><dt>Optimiser</dt><dd>SGD 0.01</dd></div><div><dt>Time</dt><dd>{{train_time}}</dd></div></dl>
<p style="margin-top:20px">Learning rate warms up over the first 500 steps, then drops tenfold after epochs 8 and 11. Gradients are clipped at 10. The loss is the sum of four parts: RPN objectness and box, and head class and box.</p>
<figure class="chart"><h4>Training loss</h4>{{chart_loss}}<figcaption>Total loss per epoch. Green bars mark where the learning rate was divided by ten.</figcaption></figure>
</li>

<li class="step" id="s-eval" data-r><span class="n">STEP 05</span><h3>Score it.</h3>
<p>A predicted box counts as correct when it has the right class and overlaps a ground-truth box by enough. Overlap is measured as <strong>IoU</strong>: the shared area divided by the combined area. Sort every prediction by confidence, walk down the list tracing precision against recall, and the area under that curve is the class's <strong>AP</strong>. Average the six and you get mAP.</p>
<p>The Pascal VOC score uses one threshold, IoU 0.5. The stricter COCO-style score averages ten thresholds from 0.5 to 0.95. Try it: on a 20-pixel defect, how far can the box slip?</p>
<div class="iou"><svg viewBox="0 0 230 140" aria-hidden="true"><rect id="iou-i" class="ov" x="58" y="10" width="102" height="120"/><rect class="gt" x="40" y="10" width="120" height="120"/><rect id="iou-p" class="pd" x="58" y="10" width="120" height="120"/></svg>
<div><label for="iou-s"><span>Shift the prediction</span><output id="iou-o" for="iou-s">3 px</output></label>
<input type="range" id="iou-s" min="0" max="10" step="1" value="3">
<p class="big"><span id="iou-n">0.739</span><small>IoU</small></p>
<ul><li data-t="0.5" class="ok">at 0.5: <b>match</b></li><li data-t="0.75">at 0.75: <b>miss</b></li><li data-t="0.9">at 0.9: <b>miss</b></li></ul></div></div>
</li>
</ol>
</div></section>

<section class="sec code" id="code" aria-labelledby="code-h"><div class="g">
<div class="code-side" data-r><span class="lbl"><b>03</b> / The code</span><h2 id="code-h" style="margin-top:20px">The code that ran.</h2>
<p class="lead" style="margin-top:20px;font-size:16px">Pulled from the repository when this page was built, so it is exactly what produced the numbers.</p>
<div class="tabs" role="tablist" aria-label="Source files">{{tabs}}</div></div>
<div class="panes" data-r style="--k:1">{{panes}}</div>
</div></section>

<section class="sec results" id="results" aria-labelledby="results-h"><div class="g">
<div class="sh" data-r><span class="lbl"><b>04</b> / Results</span><h2 id="results-h" style="margin-top:20px">{{map50}} at IoU 0.5.<span class="dim">{{map5095}} when strict.</span></h2>
<p class="lead">Every class scores at least {{min_ap}}. On the strict average the score falls: a box three pixels off on a 20-pixel defect already loses a quarter of its overlap.</p></div>
<div class="table" data-r tabindex="0" role="region" aria-label="Per-class results">{{table}}</div>
<figure class="chart" data-r style="--k:1"><h4>Precision and recall, per class</h4>{{chart_pr}}{{legend}}</figure>
</div></section>

<section class="sec inspect" id="inspect" aria-labelledby="inspect-h"><div class="g">
<div class="sh" data-r><span class="lbl"><b>05</b> / Inspect</span><h2 id="inspect-h" style="margin-top:20px">Inspect a board.</h2>
<p class="lead" style="margin-top:20px">Twelve test crops the model never trained on. Dashed white is the ground truth; colour is what the model drew. Pick one.</p></div>
<div class="stage" data-r><img class="im" src="{{im0}}" width="{{w0}}" height="{{h0}}" alt="Selected test board"><svg aria-hidden="true"></svg><div class="scan"></div></div>
<div class="read" data-r style="--k:1">
<h3 id="insp-title" aria-live="polite">Pick a board</h3>
<div class="toggles"><button class="tg" type="button" aria-pressed="true" data-hide="hide-gt">Ground truth</button><button class="tg" type="button" aria-pressed="true" data-hide="hide-pred">Predictions</button></div>
<ul class="dets" id="insp-list"></ul>
</div>
<div class="thumbs" role="group" aria-label="Test boards">{{thumbs}}</div>
</div></section>

<section class="sec limits" id="limits" aria-labelledby="limits-h"><div class="g">
<div class="sh" data-r><span class="lbl"><b>06</b> / Limits</span><h2 id="limits-h" style="margin-top:20px">Read before quoting.</h2></div>
<div class="qa">
<div class="row" data-r><h3>Is 0.995 a real number?</h3><p>Real for this split, but the split is generous. All 655 source photos behind the test crops also appear in training, as other crops, rotations or lighting variants. Expect a lower score on boards the model has never seen.</p></div>
<div class="row" data-r><h3>Why does it fall to 0.6 at strict IoU?</h3><p>The boxes are tiny. On a 20-pixel defect a three-pixel shift leaves about 74% overlap: a match at 0.5, a miss at 0.75 and above. Hand-drawn labels are rarely that precise either.</p></div>
<div class="row" data-r><h3>Is it better than the original TDD-Net?</h3><p>Unknown. The TensorFlow 1 code was not run, so there is no head-to-head number here.</p></div>
<div class="row" data-r><h3>How sure are these numbers?</h3><p>One training run, one seed. No sweep and no error bars.</p></div>
</div>
</div></section>
</main>

<footer>
<div class="run"><div class="g">
<div class="sh" data-r><span class="lbl"><b>07</b> / Run it</span><h2 style="margin-top:20px">Rerun it yourself.</h2><p class="lead" style="margin-top:20px;font-size:16px">From the repository root. Training takes about {{train_time}} on an RTX 4050; evaluation writes the metrics this page is built from.</p></div>
<div class="term" data-r style="--k:1"><header><span>terminal</span><button class="ghost" type="button" data-copy="cmds">Copy</button></header>
<pre id="cmds"><span>$ </span>python torch_fpn/train.py --epochs 12
<span>$ </span>python torch_fpn/evaluate.py
<span>$ </span>python torch_fpn/build_report.py</pre></div>
</div></div>
<div class="legal"><p>Data: VOC_PCB, Open Lab on Human-Robot Interaction, Peking University. R. Ding, L. Dai, G. Li, H. Liu, &ldquo;TDD-net: a tiny defect detection network for printed circuit boards,&rdquo; CAAI Trans. Intell. Technol., 2019.</p><p>Built {{today}}</p></div>
<div class="mark" aria-hidden="true">TDD-Net</div>
</footer>
<script>const DATA = {{data}};</script>
<script>{{js}}</script>
</body>
</html>
"""


def fill(tpl, **kw):
    for k, v in kw.items():
        tpl = tpl.replace('{{%s}}' % k, str(v))
    assert '{{' not in tpl, tpl[tpl.index('{{'):tpl.index('{{') + 40]
    return tpl


def build_html(metrics, pr, log, index, ex_dir, today):
    per = metrics['per_class']
    names = [n for n in CANON if n in per]
    total_gt = sum(per[n]['num_gt'] for n in names)
    min_ap = math.floor(min(per[n]['AP50'] for n in names) * 100) / 100

    # images: raw board when available (boxes are drawn as SVG), else the annotated example
    img_vars, ex_data = [], []
    for i, ex in enumerate(index):
        stem = ex['file'].rsplit('.', 1)[0]
        raw = os.path.join(VOC_IMAGES, stem + '.jpg')
        path = raw if os.path.isfile(raw) else os.path.join(ex_dir, ex['file'])
        with open(path, 'rb') as f:
            img_vars.append('data:image/jpeg;base64,' + base64.b64encode(f.read()).decode('ascii'))
        w, h = jpeg_size(path)
        ex_data.append({'id': stem, 'w': w, 'h': h, 'gt': ex['gt'], 'pred': ex['pred']})

    rows = ''.join(
        '<div class="cls" style="--c:%s"><h3><i></i>%s</h3><p>%s</p>'
        '<dl><div><dd>%s</dd><dt>AP@0.5</dt></div><div><dd>%s</dd><dt>test boxes</dt></div></dl></div>'
        % (COLOR[n], esc(pretty(n)), esc(DESCR[n]), f3(per[n]['AP50']), '{:,}'.format(per[n]['num_gt']))
        for n in names)

    snippets = [
        ('build_model', 'torch_fpn/common.py', func_src('torch_fpn/common.py', 'build_model'), 'the model and its small anchors'),
        ('training step', 'torch_fpn/train.py', train_step_src(), 'one batch, mixed precision'),
        ('voc_ap', 'torch_fpn/evaluate.py', func_src('torch_fpn/evaluate.py', 'voc_ap'), 'how a score is computed'),
        ('parse_xml', 'torch_fpn/common.py', func_src('torch_fpn/common.py', 'parse_xml'), 'reading the labels'),
    ]
    tabs = ''.join('<button class="tab" role="tab" id="tab%d" aria-controls="pane%d" aria-selected="%s" tabindex="%d">%s<span>%s</span></button>'
                   % (i, i, 'true' if i == 0 else 'false', 0 if i == 0 else -1, esc(t), esc(d))
                   for i, (t, _, _, d) in enumerate(snippets))
    panes = ''.join('<div class="pane%s" id="pane%d" role="tabpanel" aria-labelledby="tab%d"><header><span>%s</span>'
                    '<button class="ghost" type="button" data-copy="src%d">Copy</button></header><pre tabindex="0"><code id="src%d">%s</code></pre></div>'
                    % (' on' if i == 0 else '', i, i, esc(rel), i, i, hl(src)) for i, (_, rel, src, _) in enumerate(snippets))

    trs = ''.join('<tr><td><i class="sw" style="background:%s"></i>%s</td><td>%s</td><td>%s</td><td class="hide-s">%s</td><td class="hide-s">%s</td><td>%s</td></tr>'
                  % (COLOR[n], esc(pretty(n)), f3(per[n]['AP50']), f3(per[n]['AP50_95']), f3(per[n]['precision']),
                     f3(per[n]['recall']), '{:,}'.format(per[n]['num_gt'])) for n in names)
    table = ('<table><caption>Precision and recall count detections scored %s or higher.</caption><thead><tr><th>Class</th>'
             '<th>AP@.5</th><th>AP@.5:.95</th><th class="hide-s">Prec.</th><th class="hide-s">Recall</th><th>Boxes</th></tr></thead><tbody>%s'
             '<tr class="mean"><td>Mean</td><td>%s</td><td>%s</td><td class="hide-s"></td><td class="hide-s"></td><td>%s</td></tr></tbody></table>'
             % (metrics.get('score_thresh', 0.5), trs, f3(metrics['mAP50']), f3(metrics['mAP50_95']), '{:,}'.format(total_gt)))
    legend = '<ul class="legend">%s</ul>' % ''.join('<li><i class="sw" style="background:%s"></i>%s</li>'
                                                    % (COLOR[n], esc(pretty(n))) for n in names)

    # each board is embedded once, in its thumbnail; the stage reuses that src via JS
    thumbs = ''.join('<button class="th" type="button" aria-label="Board %d: %s"><img src="%s" alt="" width="%d" height="%d"></button>'
                     % (i + 1, esc(', '.join(pretty(g['label']) for g in e['gt']) or 'no defects'), img_vars[i], e['w'], e['h'])
                     for i, e in enumerate(ex_data))

    # hero: the example with the most predictions, boxes drawn server-side so it shows without JS
    hi = max(range(len(ex_data)), key=lambda i: len(ex_data[i]['pred']))
    he = ex_data[hi]
    top = max(he['pred'], key=lambda p: p['score'])
    hero_boxes = ''.join('<rect x="%.1f" y="%.1f" width="%.1f" height="%.1f" style="stroke:%s"/>'
                         % (p['box'][0], p['box'][1], p['box'][2] - p['box'][0], p['box'][3] - p['box'][1], COLOR[p['label']])
                         for p in he['pred'])

    return fill(PAGE, css=CSS, js=JS, im0=img_vars[0], w0=ex_data[0]['w'], h0=ex_data[0]['h'], rows=rows, tabs=tabs, panes=panes,
                table=table, legend=legend, thumbs=thumbs,
                hero_src=img_vars[hi], hero_w=he['w'], hero_h=he['h'], hero_boxes=hero_boxes,
                hero_color=COLOR[top['label']], hero_label=esc(pretty(top['label'])), hero_score='%.2f' % top['score'],
                chart_pr=chart_pr(pr, per, names), chart_loss=chart_loss(log), chart_anchors=chart_anchors(),
                map50=f3(metrics['mAP50']), map5095=f3(metrics['mAP50_95']), min_ap='%.2f' % min_ap,
                total_gt='{:,}'.format(total_gt), num_test='{:,}'.format(metrics['num_test_images']), num_train='8,534',
                train_time=hm(sum(r['epoch_sec'] for r in log)), ms='%.1f' % metrics['ms_per_image'], today=today,
                data=json.dumps({'examples': ex_data, 'colors': COLOR}, separators=(',', ':')).replace('</', '<\\/'))


def main():
    ap = argparse.ArgumentParser(description='Build the self-contained PCB defect explainer page.')
    ap.add_argument('--run-dir', default=OUT_DIR)
    ap.add_argument('--site-dir', default=os.path.join(ROOT, 'site'))
    args = ap.parse_args()
    run = args.run_dir
    with open(os.path.join(run, 'metrics.json'), encoding='utf-8') as f:
        metrics = json.load(f)
    with open(os.path.join(run, 'pr_curves.json'), encoding='utf-8') as f:
        pr = json.load(f)
    with open(os.path.join(run, 'train_log.jsonl'), encoding='utf-8') as f:
        log = [json.loads(line) for line in f if line.strip()]
    ex_dir = os.path.join(run, 'examples')
    with open(os.path.join(ex_dir, 'index.json'), encoding='utf-8') as f:
        index = json.load(f)

    page = build_html(metrics, pr, log, index, ex_dir, datetime.date.today().isoformat())
    os.makedirs(args.site_dir, exist_ok=True)
    out = os.path.join(args.site_dir, 'index.html')
    with open(out, 'w', encoding='utf-8', newline='\n') as f:
        f.write(page)
    print('wrote %s (%d examples, %d KB)' % (out, len(index), os.path.getsize(out) // 1024))


if __name__ == '__main__':
    main()
