# PCB Defect Detection (TDD-Net, rebuilt in PyTorch)

A deep-learning detector that finds six kinds of tiny defect on bare printed circuit boards:
**missing hole, mouse bite, open circuit, short, spur, spurious copper**. Most defects are only 12–53 pixels wide
in a 600×600 image.

The design comes from **TDD-Net** (Ding et al., 2019): a Feature Pyramid Network + Faster R-CNN with anchors
shrunk for tiny objects. The original code in this repository is TensorFlow 1.12 and cannot run on a modern GPU
on Windows, so the same idea was re-implemented in PyTorch in [`torch_fpn/`](torch_fpn/). That is the pipeline
that actually runs here.

| Result (test split, 2,134 crops, 4,349 defects) | Value |
|---|---|
| mAP @ IoU 0.5 | **0.995** |
| mAP @ IoU 0.5–0.95 | 0.598 |
| Precision / recall at score 0.5 | 0.984 / 0.996 |
| Inference | 42.4 ms per crop (RTX 4050 Laptop GPU) |
| Training | 12 epochs, 2 h 32 min, 2.4 GB GPU memory |

For a guided tour of the code with line numbers, read [rishith.md](rishith.md). For what happens to an image
inside the model, step by step with diagrams, read [flowchart.md](flowchart.md).

## Quick start

```bat
run_project.bat
```

This opens the project in VS Code with README.md, rishith.md, flowchart.md, `train.py`, `evaluate.py` and `predict.py`.

## Try it on random test images

```bat
rishith.bat        :: 5 random test images
rishith.bat 10     :: or any number
```

Picks images from the test split (never seen in training) and runs `predict.py` on them: boxes, close-ups and
per-image precision/recall. Close each picture window to move to the next image.

```bat
rishith_wrong.bat        :: 5 random test images where the model made a mistake
rishith_wrong.bat all    :: all 84 of them
python torch_fpn/wrong_cases.py --list   :: table of every mistake
```

Each mistake is labelled: **FALSE ALARM** (a box where there is no defect), **MISSED** (a defect with no box) or
**WRONG CLASS** (right place, wrong defect type).

## Detect defects in your own image

```bash
python torch_fpn/predict.py path/to/board.jpg
```

Prints every detection (class, confidence, box size), opens the image with the boxes drawn plus zoomed close-ups,
and saves it to `output/predictions/<name>_pred.png`. If the image has a Pascal VOC annotation (any image from
`data/raw/VOC_PCB/JPEGImages/`, or pass `--xml file.xml`), it also prints correct / false alarms / missed,
precision, recall and the IoU of each box. Images bigger than 600 px are tiled automatically. Options:
`--score 0.3` (keep lower-confidence detections), `--no-show` (save only), `--cpu`, several images at once.

## How it works

1. **Data.** The augmented [VOC_PCB](#dataset) set: 10,668 crops of 600×600 px from 10 boards, Pascal VOC XML
   boxes. The official split gives 8,534 training and 2,134 test crops. Training adds random horizontal and
   vertical flips.
2. **Model.** torchvision `fasterrcnn_resnet50_fpn_v2`, COCO-pretrained (43.3 M parameters). Two changes: anchors
   of 8–128 px instead of 32–512, and a 7-way box head (6 defects + background).
3. **Training.** SGD, lr 0.01, momentum 0.9, batch 4, 500-step warm-up, lr ÷10 after epochs 8 and 11, mixed
   precision, gradient clipping at 10.
4. **Evaluation.** Pascal VOC AP implemented from scratch (`voc_ap`, with a `--selftest`), at IoU 0.5 and averaged
   over 0.5–0.95, plus precision, recall, timing, a confusion matrix and error analysis.
5. **Presentation.** All outputs below are generated from the saved results, so they never disagree with the run.

## Outputs

| Path | What it is | Built by |
|---|---|---|
| `output/torch_fpn/model_final.pth` | trained weights | `train.py` |
| `output/torch_fpn/metrics.json`, `pr_curves.json`, `examples/` | test results | `evaluate.py` |
| `report/figures/`, `report/analysis.json` | figures and extra analysis | `analyze.py` |
| `site/index.html` | interactive explainer page (works from `file://`) | `build_report.py` |
| `site/TDD-Net_PyTorch.pptx` | 12-slide deck | `build_deck.py` |
| `report/main.pdf` | full project report (LaTeX) | `latexmk` in `report/` |

## Commands

Run from the repository root.

```bash
python torch_fpn/train.py --epochs 12      # train; --resume to continue, --limit N for a smoke test
python torch_fpn/evaluate.py               # metrics on the test split
python torch_fpn/evaluate.py --selftest    # check the AP implementation
python torch_fpn/analyze.py                # confusion matrix, error analysis, report figures
python torch_fpn/build_report.py           # site/index.html
python torch_fpn/build_deck.py             # site/TDD-Net_PyTorch.pptx
cd report && latexmk -pdf main.tex         # report/main.pdf
```

## Requirements

Python 3.11, PyTorch 2.x with CUDA, torchvision, NumPy, Pillow, OpenCV, Matplotlib, python-pptx, and a LaTeX
distribution (MiKTeX) for the report. An NVIDIA GPU is needed for training and evaluation; `analyze.py` reuses
cached predictions and the page, deck and report builders need no GPU.

## Things to know before quoting the numbers

- **The test split is generous.** It was made per crop, not per photo: all 655 source photos behind the test crops
  also appear in training as other crops, rotations or lighting variants. Expect lower scores on unseen boards.
- **Boxes are loose.** AP is 0.98 at IoU 0.6 but 0.67 at 0.75 and near zero at 0.9: the model finds defects
  reliably but its boxes are not tight.
- **The smaller anchors were not proven to help.** Measured against the real boxes, torchvision's default anchors
  actually fit better (39% vs 10% of boxes reach IoU 0.7). An ablation is future work.
- One training run, one seed, no hyperparameter search.

## Repository layout

```
torch_fpn/      PyTorch pipeline (the code that runs)
report/         LaTeX report, figures, analysis.json
site/           generated explainer page and slide deck
output/         weights, logs, metrics (generated)
data/raw/       VOC_PCB dataset (download separately)
libs/ tools/    original TensorFlow 1 TDD-Net code (reference only, does not run on TF 2)
help_utils/     original TF helpers
```

## Dataset

Released by the Open Lab on Human-Robot Interaction, Peking University. Defects were added to real board photos
with an image editor. Download the augmented set (`VOC_PCB.zip`) and extract it to `data/raw/VOC_PCB/`:

- Dropbox: https://www.dropbox.com/s/h0f39nyotddibsb/VOC_PCB.zip?dl=0
- Baidu: https://pan.baidu.com/s/1eAxDF4txpgMInxbmNDX0Zw (code `a6rh`)

If you use the dataset, cite:

> R. Ding, L. Dai, G. Li and H. Liu, "TDD-net: a tiny defect detection network for printed circuit boards,"
> CAAI Transactions on Intelligence Technology, vol. 4, no. 2, pp. 110–116, 2019, doi: 10.1049/trit.2019.0019.

## Original TensorFlow 1 code

`libs/` and `tools/` hold the original TDD-Net implementation, forked from
[DetectionTeamUCAS/FPN_Tensorflow](https://github.com/DetectionTeamUCAS/FPN_Tensorflow) by its authors
(blog: https://blog.csdn.net/dlh_sycamore/article/details/87886198). It needs Python 3.6, TensorFlow 1.12, CUDA 8
and compiled Cython extensions (`cd libs/box_utils/cython_utils && python setup.py build_ext --inplace`), and every
script must be run from inside its own directory. Pretrained weights and setup notes are in the upstream
repository. It was studied for this project but not run.
