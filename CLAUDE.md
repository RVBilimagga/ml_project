# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

PCB defect detection (TDD-Net) — a Feature Pyramid Network (FPN) + Faster R-CNN detector, forked from
[DetectionTeamUCAS/FPN_Tensorflow](https://github.com/DetectionTeamUCAS/FPN_Tensorflow) with minor changes.
Detects 6 defect classes: `missing_hole`, `mouse_bite`, `open_circuit`, `short`, `spur`, `spurious_copper`
(label map in `libs/label_name_dict/label_dict.py`, `DATASET_NAME == 'pcb'`). Training data is the augmented
PCB dataset in Pascal VOC format (600×600 crops); download links are in `README.md`.

## Environment caveats (read before running anything)

- The code is **TensorFlow 1.x** graph-mode (`tf.contrib.slim`, `tf.placeholder`, `tf.Session`,
  `tf.app.flags`, queue-based `TFRecordReader`). README targets Python 3.6 + TF 1.12. `requirements.txt`
  pins `tensorflow==2.5.1`, and the local interpreter has TF 2.21; neither has `tf.contrib`, so scripts
  will not run unmodified under TF 2.x.
- Several data files are **path stubs, not real data**: `data/pretrained_weights/resnet_v1_101.ckpt` and
  `data/tfrecord/pcb_train.tfrecord` each contain only a path string from the original author's machine.
  Real ImageNet weights (resnet_v1_50/101) and generated tfrecords must replace them.
- Many paths are hard-coded to the author's machine (`/home/gq123/...`): `cfgs.test_annotate_path`,
  `FLAGS.VOC_dir` in `data/io/convert_data_to_tfrecord.py`, paths in `data/io/divide_data.py`.
- `tools/train.py` hard-codes `os.environ["CUDA_VISIBLE_DEVICES"] = "2"`; `cfgs.GPU_GROUP = "2"`.
- Not a git repo.

## PyTorch port (`torch_fpn/`) — the pipeline that actually runs here

The TF1 code cannot use the local RTX 4050 on Windows, so `torch_fpn/` re-implements it in PyTorch
(torchvision Faster R-CNN ResNet-50 FPN v2, COCO-pretrained, anchors 8–128 px, 7-class head). Run from repo root:

```bash
python torch_fpn/train.py --epochs 12          # -> output/torch_fpn/{last.pth,model_final.pth,train_log.jsonl}; --resume, --limit N for smoke tests
python torch_fpn/evaluate.py                   # VOC AP@0.5 and @[.5:.95] on test split -> metrics.json, pr_curves.json, examples/
python torch_fpn/evaluate.py --selftest        # AP-function self-check
python torch_fpn/build_report.py               # -> site/index.html (static explainer page, works from file://)
python torch_fpn/predict.py IMG [IMG ...]      # detect defects in any image: boxes, close-ups, metrics if a VOC xml exists -> output/predictions/
python torch_fpn/build_deck.py                 # -> site/TDD-Net_PyTorch.pptx (12 slides, native charts; needs python-pptx)
python torch_fpn/analyze.py                    # -> report/figures/*.pdf, report/analysis.json (caches test preds in output/torch_fpn/test_preds.pkl)
cd report && latexmk -pdf main.tex             # -> report/main.pdf (project report; numbers in main.tex are copied from analysis.json)
```

- `run_project.bat` (root) only opens README.md, rishith.md, flowchart.md, train.py, evaluate.py and predict.py in VS Code.
  `rishith.md` is a code map with `file#Lnn` links: update its line numbers when editing the linked functions.
- `common.py` holds classes, `VOCDataset`, `split_ids` (uses `ImageSets/Main/trainval.txt` + `test.txt`), `build_model`.
- Dataset lives at `data/raw/VOC_PCB/` (downloaded VOC_PCB.zip; the zip's two `.py` helper scripts were not extracted).
- The dataset's train/test split is not grouped by source photo: every test crop's source photo also appears in
  train, so test mAP is optimistic.
- `build_report.py` pulls code snippets from the real source via `ast`, so renaming `build_model`, `parse_xml`,
  `voc_ap`, or the train loop breaks the report. Page class colours live in `build_report.COLOR` (the deck imports
  them); `evaluate.PALETTE` (boxes baked into `examples/*.jpg`, used by the deck) is separate. Design notes: `DESIGN.md`.
- `.claude/launch.json` config `site` serves `site/` on port 8770 for preview.

## Commands (original TF1 code)

All scripts use `sys.path.append("../")` and `cfgs.ROOT_PATH = os.path.abspath('../')`, so **run them from
inside their own directory** (`tools/` or `data/io/`), never from the repo root.

```bash
# Build the Cython bbox/nms extensions (required: imported by detection_oprations/*)
cd libs/box_utils/cython_utils && python setup.py build_ext --inplace

# Data prep (edit paths inside each script first)
cd data/io && python divide_data.py               # split VOC data into train/test
cd data/io && python convert_data_to_tfrecord.py --VOC_dir=... --save_name=train --dataset=pcb

# Train (reads ../data/tfrecord/pcb_train*)
cd tools && python train.py

# Inference on a folder of images -> annotated images
cd tools && python inference.py --data_dir=demos --save_dir=inference_results --GPU=0

# Eval: per-class precision/recall/AP (VOC metric)
cd tools && python eval.py --eval_imgs=/path/to/images --annotation_dir=/path/to/Annotations --GPU=0
```

There is no project test suite. `libs/networks/slim_nets/*_test.py` and `mobilenet_v2_test.py` are upstream
TF-Slim tests (`tf.test`), runnable individually with `python <file>`.

## Architecture

- **Config is a single module**: everything imports `libs/configs/cfgs.py`. The other `cfgs_*.py` files are
  presets; to switch, copy one's contents into `cfgs.py` (per README). Key knobs: `VERSION` (checkpoint
  subdir name), `NET_NAME` (`resnet_v1_101` / `resnet_v1_50` / `MobilenetV2`), `DATASET_NAME`, `CLASS_NUM`,
  `PIXEL_MEAN` (tuned for PCB), anchor sizes/ratios (`BASE_ANCHOR_SIZE_LIST` shrunk for tiny defects),
  `FAST_RCNN_MINIBATCH_SIZE = -1` enables OHEM.
- **`label_dict.py` branches on `cfgs.DATASET_NAME`** at import time; a new dataset needs both a branch there
  and its name added to the allowed list in `data/io/read_tfrecord.py:next_batch`.
- **Network**: `libs/networks/build_whole_network.py:DetectionNetwork` builds backbone (`resnet.py` /
  `mobilenet_v2.py`) → FPN levels P2–P6 → RPN (`libs/detection_oprations/` anchor target, proposal,
  proposal target layers, mostly `tf.py_func` over numpy/Cython) → ROI pooling per level → Fast R-CNN head →
  `postprocess_fastrcnn` (per-class NMS). `build_whole_detection_network(img, gtboxes)` returns losses when
  training and boxes/scores/categories when `gtboxes_batch=None`. `build_whole_network2.py` is an unused
  alternative.
- **Checkpoint restore** (`DetectionNetwork.get_restorer`): uses latest checkpoint in
  `output/trained_weights/<VERSION>/` if present, else falls back to `cfgs.PRETRAINED_CKPT` (ImageNet
  backbone). README warns that the `checkpoint` index file inside the trained-weights dir may contain the
  author's absolute paths and must be edited.
- **Box utilities** (`libs/box_utils/`): anchor generation, encode/decode, TF and Cython NMS/overlaps,
  drawing for TensorBoard (`show_box_in_tensor.py`) and images (`draw_box_in_img.py`).
- **Eval** uses `libs/val_libs/voc_eval.py` (Pascal VOC AP, `cfgs.USE_07_METRIC`).
- **Images**: OpenCV loads BGR; scripts flip to RGB (`[:, :, ::-1]`) before feeding the graph and back
  before `cv2.imwrite`.
- Outputs: `output/summary` (TensorBoard), `output/trained_weights`, `tools/inference_results`,
  `tools/test_result`. `output/` is gitignored except its `.gitignore`.
- `data/lib_coco/` (pycocotools) and `tools/inference_for_coco.py` are upstream COCO support, not used for PCB.
