# Code map

Links to the parts of the codebase that matter, with line numbers. Click a link in VS Code (or Ctrl+click in the
Markdown preview) to jump there. Read top to bottom to follow the project in the order it runs:
data → model → training → evaluation → analysis → outputs.

Line numbers are correct as of 2026-11-09. If you edit a file, search for the function name instead.

## 0. Start here

| What | Where |
|---|---|
| Open the main files in VS Code | [run_project.bat](run_project.bat#L1) |
| Predict on 5 random test images | [rishith.bat](rishith.bat#L1) |
| Show 5 random test images the model got wrong | [rishith_wrong.bat](rishith_wrong.bat#L1) |
| How an image flows through the model, step by step | [flowchart.md](flowchart.md#L1) |
| Project overview | [README.md](README.md#L1) |
| Final test numbers | [output/torch_fpn/metrics.json](output/torch_fpn/metrics.json#L1) |

## 1. Data: [torch_fpn/common.py](torch_fpn/common.py)

| What | Where |
|---|---|
| Class list (index 0 = background) | [common.py:22](torch_fpn/common.py#L22) |
| Input size 600 | [common.py:24](torch_fpn/common.py#L24) |
| Find the dataset folder | [`find_voc_root` common.py:27](torch_fpn/common.py#L27) |
| Train/test split from `ImageSets/Main` | [`split_ids` common.py:35](torch_fpn/common.py#L35) |
| Read one XML annotation, drop bad boxes | [`parse_xml` common.py:49](torch_fpn/common.py#L49) |
| PyTorch dataset | [`VOCDataset` common.py:64](torch_fpn/common.py#L64) |
| Load one image + boxes | [`__getitem__` common.py:76](torch_fpn/common.py#L76) |
| Random horizontal flip | [common.py:82](torch_fpn/common.py#L82) |
| Random vertical flip | [common.py:85](torch_fpn/common.py#L85) |
| Batch collation | [`collate` common.py:90](torch_fpn/common.py#L90) |

## 2. Model: [torch_fpn/common.py](torch_fpn/common.py)

| What | Where |
|---|---|
| Model builder | [`build_model` common.py:94](torch_fpn/common.py#L94) |
| torchvision Faster R-CNN ResNet-50 FPN v2, COCO weights | [common.py:97](torch_fpn/common.py#L97) |
| Smaller anchors 8–128 px (change #1) | [common.py:101](torch_fpn/common.py#L101) |
| 7-class box predictor (change #2) | [common.py:104](torch_fpn/common.py#L104) |

## 3. Training: [torch_fpn/train.py](torch_fpn/train.py)

| What | Where |
|---|---|
| Command-line options (epochs, batch, lr, resume, limit) | [`parse_args` train.py:21](torch_fpn/train.py#L21) |
| Warm-up length | [train.py:18](torch_fpn/train.py#L18) |
| Main | [`main` train.py:33](torch_fpn/train.py#L33) |
| LR decay milestones (epochs 8 and 11) | [train.py:52](torch_fpn/train.py#L52) |
| Warm-up + step schedule | [`lr_factor` train.py:54](torch_fpn/train.py#L54) |
| Build model with pretrained weights | [train.py:60](torch_fpn/train.py#L60) |
| SGD optimiser | [train.py:62](torch_fpn/train.py#L62) |
| Mixed-precision gradient scaler | [train.py:64](torch_fpn/train.py#L64) |
| Resume from checkpoint | [train.py:69](torch_fpn/train.py#L69) |
| Batch loop | [train.py:87](torch_fpn/train.py#L87) |
| Forward pass in float16 (returns 4 losses) | [train.py:90](torch_fpn/train.py#L90) |
| Gradient clipping | [train.py:96](torch_fpn/train.py#L96) |
| Per-epoch log line | [train.py:117](torch_fpn/train.py#L117) |
| Checkpoint save | [train.py:121](torch_fpn/train.py#L121) |
| Final weights save | [train.py:127](torch_fpn/train.py#L127) |

## 4. Evaluation: [torch_fpn/evaluate.py](torch_fpn/evaluate.py)

| What | Where |
|---|---|
| IoU thresholds 0.50…0.95 | [evaluate.py:22](torch_fpn/evaluate.py#L22) |
| Average precision (area under PR envelope) | [`voc_ap` evaluate.py:28](torch_fpn/evaluate.py#L28) |
| IoU of one box against many | [`iou_one_to_many` evaluate.py:38](torch_fpn/evaluate.py#L38) |
| Match detections to ground truth (VOC rules) | [`match_class` evaluate.py:49](torch_fpn/evaluate.py#L49) |
| AP from true-positive flags | [`ap_at` evaluate.py:68](torch_fpn/evaluate.py#L68) |
| Self-test of the AP code | [`_check_ap` evaluate.py:76](torch_fpn/evaluate.py#L76) |
| Per-class AP, precision, recall, PR curves | [`evaluate` evaluate.py:105](torch_fpn/evaluate.py#L105) |
| Batched float16 inference + timing | [`run_inference` evaluate.py:141](torch_fpn/evaluate.py#L141) |
| Pick and draw example images | [`save_examples` evaluate.py:176](torch_fpn/evaluate.py#L176) |
| Main | [`main` evaluate.py:214](torch_fpn/evaluate.py#L214) |
| Load trained weights | [evaluate.py:240](torch_fpn/evaluate.py#L240) |
| Run → score → save | [evaluate.py:243](torch_fpn/evaluate.py#L243) |

## 4b. Predict on any image: [torch_fpn/predict.py](torch_fpn/predict.py)

| What | Where |
|---|---|
| Usage | [predict.py:1](torch_fpn/predict.py#L1) |
| Split big images into 600 px tiles | [`tiles` predict.py:39](torch_fpn/predict.py#L39) |
| Run the model, merge tiles with NMS | [`predict` predict.py:50](torch_fpn/predict.py#L50) |
| Find the image's VOC annotation | [`find_xml` predict.py:86](torch_fpn/predict.py#L86) |
| Score detections against ground truth | [`score_against_gt` predict.py:99](torch_fpn/predict.py#L99) |
| Draw boxes and close-ups | [`show` predict.py:118](torch_fpn/predict.py#L118) |
| Main (printing metrics) | [`main` predict.py:182](torch_fpn/predict.py#L182) |
| Find test images with a mistake (from cached predictions) | [`wrong_images` wrong_cases.py:26](torch_fpn/wrong_cases.py#L26) |

## 5. Analysis for the report: [torch_fpn/analyze.py](torch_fpn/analyze.py)

| What | Where |
|---|---|
| Plot style (Computer Modern font, colour-blind-safe palette) | [analyze.py:28](torch_fpn/analyze.py#L28) |
| Parse file names into variant / board / photo | [analyze.py:31](torch_fpn/analyze.py#L31) |
| Dataset statistics + source-photo leak check | [`dataset_stats` analyze.py:64](torch_fpn/analyze.py#L64) |
| Dataset figures | [`fig_dataset` analyze.py:103](torch_fpn/analyze.py#L103) |
| Loss curves from the logs | [`fig_training` analyze.py:158](torch_fpn/analyze.py#L158) |
| Cached test predictions | [`get_preds` analyze.py:216](torch_fpn/analyze.py#L216) |
| Confusion matrix | [`confusion` analyze.py:235](torch_fpn/analyze.py#L235) |
| Recall by defect size | [`recall_by_size` analyze.py:263](torch_fpn/analyze.py#L263) |
| AP at every IoU + score-threshold sweep | [`per_threshold` analyze.py:277](torch_fpn/analyze.py#L277) |
| Results figures | [`fig_results` analyze.py:303](torch_fpn/analyze.py#L303) |
| Example close-ups and class samples | [`fig_examples` analyze.py:393](torch_fpn/analyze.py#L393) |
| Main | [`main` analyze.py:453](torch_fpn/analyze.py#L453) |

## 6. Outputs

### Results page: [torch_fpn/build_report.py](torch_fpn/build_report.py) → `site/index.html`

| What | Where |
|---|---|
| Class colours and descriptions | [build_report.py:26](torch_fpn/build_report.py#L26) |
| Pull real code into the page (ast) | [`func_src` build_report.py:75](torch_fpn/build_report.py#L75) |
| PR curve chart (SVG) | [`chart_pr` build_report.py:113](torch_fpn/build_report.py#L113) |
| Loss chart | [`chart_loss` build_report.py:139](torch_fpn/build_report.py#L139) |
| Anchor chart | [`chart_anchors` build_report.py:167](torch_fpn/build_report.py#L167) |
| Styles | [`CSS` build_report.py:188](torch_fpn/build_report.py#L188) |
| Scripts (reveals, IoU slider, tabs, inspector) | [`JS` build_report.py:477](torch_fpn/build_report.py#L477) |
| IoU slider logic | [build_report.py:526](torch_fpn/build_report.py#L526) |
| Board inspector | [build_report.py:570](torch_fpn/build_report.py#L570) |
| Page template (all sections) | [`PAGE` build_report.py:594](torch_fpn/build_report.py#L594) |
| Fill the template from the results | [`build_html` build_report.py:748](torch_fpn/build_report.py#L748) |
| Main | [`main` build_report.py:818](torch_fpn/build_report.py#L818) |

### Slide deck: [torch_fpn/build_deck.py](torch_fpn/build_deck.py) → `site/TDD-Net_PyTorch.pptx`

| What | Where |
|---|---|
| Text box helper | [`text` build_deck.py:35](torch_fpn/build_deck.py#L35) |
| Shape helper | [`box` build_deck.py:58](torch_fpn/build_deck.py#L58) |
| New slide with label and footer | [`new` build_deck.py:76](torch_fpn/build_deck.py#L76) |
| All 12 slides | [`main` build_deck.py:104](torch_fpn/build_deck.py#L104) |

### Report: [report/main.tex](report/main.tex) → `report/main.pdf`

| What | Where |
|---|---|
| Names, guide, department (edit these) | [main.tex:11](report/main.tex#L11) |
| Ch. 1 Introduction | [main.tex:186](report/main.tex#L186) |
| Ch. 2 Literature review | [main.tex:249](report/main.tex#L249) |
| Ch. 3 Dataset and methodology | [main.tex:335](report/main.tex#L335) |
| Ch. 4 Model development | [main.tex:515](report/main.tex#L515) |
| Ch. 5 Results and discussion | [main.tex:704](report/main.tex#L704) |
| Ch. 6 Conclusion and future work | [main.tex:923](report/main.tex#L923) |
| References | [main.tex:970](report/main.tex#L970) |
| Appendices | [main.tex:1043](report/main.tex#L1043) |

## 7. Original TensorFlow 1 TDD-Net (reference only, does not run)

| What | Where |
|---|---|
| Config: backbone | [cfgs.py:7](libs/configs/cfgs.py#L7) |
| Config: dataset name | [cfgs.py:64](libs/configs/cfgs.py#L64) |
| Config: original anchor sizes 15–80 | [cfgs.py:82](libs/configs/cfgs.py#L82) |
| PCB label map | [label_dict.py:78](libs/label_name_dict/label_dict.py#L78) |
| Network class | [`DetectionNetwork` build_whole_network.py:23](libs/networks/build_whole_network.py#L23) |
| Detection head | [`build_fastrcnn` build_whole_network.py:145](libs/networks/build_whole_network.py#L145) |
| Whole graph (losses or detections) | [`build_whole_detection_network` build_whole_network.py:366](libs/networks/build_whole_network.py#L366) |
| Checkpoint restore | [`get_restorer` build_whole_network.py:537](libs/networks/build_whole_network.py#L537) |
| Training loop | [`train` tools/train.py:24](tools/train.py#L24) |
| Evaluation | [`eval_with_plac` tools/eval.py:24](tools/eval.py#L24) |
| Inference on a folder | [`inference` tools/inference.py:81](tools/inference.py#L81) |
