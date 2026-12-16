# How an image flows through the pipeline

This file follows one PCB image from the JPEG file to the boxes on screen, showing what happens to it at every step
and how big the data is at that point. The diagrams are written in Mermaid: GitHub renders them directly; in VS Code,
if they show up as code, install the *Markdown Preview Mermaid Support* extension.

Numbers are for one 600×600 test crop. Code links point to the real lines (see [rishith.md](rishith.md) for more).

## 1. The big picture

```mermaid
flowchart TD
    A["JPEG on disk<br/>600×600×3, uint8"] --> B["Load + convert<br/>tensor 3×600×600, values 0–1"]
    B --> C{"What are we doing?"}
    C -->|training| T["random flips<br/>+ ground-truth boxes"]
    C -->|testing / predicting| D
    T --> D["Normalise + pad<br/>3×608×608"]
    D --> E["ResNet-50 backbone<br/>4 feature maps C2–C5"]
    E --> F["Feature Pyramid Network<br/>5 maps P2–P6, 256 channels"]
    F --> G["Region Proposal Network<br/>92,355 anchors → 1,000 proposals"]
    G --> H["RoIAlign<br/>each proposal → 256×7×7"]
    H --> I["Box head<br/>class scores + refined box"]
    I -->|training| L["4 losses → backprop → update weights"]
    I -->|testing| J["Post-processing<br/>score ≥ 0.05, NMS, top 100"]
    J --> K["predict.py: keep score ≥ 0.5,<br/>compare with ground truth, draw"]
```

## 2. Step by step

### Step 1: Load the image
[`VOCDataset.__getitem__` common.py:76](torch_fpn/common.py#L76) (training/evaluation) or
[`predict` predict.py:50](torch_fpn/predict.py#L50) (your own image)

| | |
|---|---|
| In | JPEG file, 600×600 pixels, 3 colour channels, values 0–255 |
| What happens | PIL opens it as RGB; `to_tensor` turns it into a float tensor and divides by 255 |
| Out | tensor of shape **3×600×600**, values 0.0–1.0 |

The matching XML file is read by [`parse_xml` common.py:49](torch_fpn/common.py#L49): every `<object>` becomes a
box `[x1, y1, x2, y2]` and a class number 1–6 (0 is reserved for "background").

### Step 2 (training only): Augment
[common.py:82](torch_fpn/common.py#L82)

Each image is flipped left–right with 50% chance and top–bottom with 50% chance, and its boxes are flipped with it.
The dataset already contains 90° and 270° rotations, so the model sees every orientation of a board.

### Step 3: Normalise and pad
Done inside the model by torchvision's `GeneralizedRCNNTransform` (configured in
[`build_model` common.py:97](torch_fpn/common.py#L97)).

| | |
|---|---|
| Normalise | subtract the ImageNet mean `(0.485, 0.456, 0.406)` and divide by the std `(0.229, 0.224, 0.225)`, per channel, because the backbone was pretrained on images normalised this way |
| Resize | shortest and longest side set to 600 px, so a 600×600 crop is left unchanged |
| Pad | zeros added to **608×608**, because the backbone halves the size 5 times and needs a multiple of 32 |

### Step 4: Backbone (ResNet-50)
Turns pixels into feature maps. Each stage halves the resolution and learns more abstract features: edges → copper
shapes → "this looks like a defect".

| Stage | Stride | Size | Channels | Sees |
|---|---|---|---|---|
| C2 | 4 | 152×152 | 256 | edges, small texture |
| C3 | 8 | 76×76 | 512 | pad / trace parts |
| C4 | 16 | 38×38 | 1024 | larger shapes |
| C5 | 32 | 19×19 | 2048 | whole regions, strong meaning, little detail |

Problem: a 28-pixel defect is less than one cell wide in C5, so the meaningful maps are too coarse, and the fine maps
don't know enough.

### Step 5: Feature Pyramid Network (FPN)
Fixes that problem. Starting from C5, it upsamples each map and adds it to the finer one below, so every level gets
both detail and meaning. All outputs have 256 channels.

```mermaid
flowchart LR
    C5 --> P5["P5 19×19"]
    P5 -->|"upsample ×2 + C4"| P4["P4 38×38"]
    P4 -->|"upsample ×2 + C3"| P3["P3 76×76"]
    P3 -->|"upsample ×2 + C2"| P2["P2 152×152<br/>(where defects are found)"]
    P5 -->|"max-pool"| P6["P6 10×10"]
```

P2 (one cell = 4×4 pixels) is the level that matters for this dataset: almost every defect is processed there.

### Step 6: Region Proposal Network (RPN)
Answers "where might there be a defect?" without caring which type.

1. **Anchors.** At every cell of every level the model places 3 reference boxes (aspect ratios 0.5, 1, 2), with
   one size per level: **8, 16, 32, 64, 128 px** for P2–P6 ([common.py:101](torch_fpn/common.py#L101)).
   That is (152² + 76² + 38² + 19² + 10²) × 3 = **92,355 anchors** per image.
2. **Scoring.** Two 3×3 convolutions, then for each anchor: one *objectness* score (defect or not) and 4 numbers
   that nudge the anchor into a better box.
3. **Filtering.** Keep the top 1,000 boxes per level, remove overlapping ones (NMS at IoU 0.7), keep the best
   **1,000 proposals** (2,000 during training).

### Step 7: RoIAlign
Each proposal is cut out of a feature map and resampled to a fixed **256×7×7** grid using bilinear interpolation
(no rounding, which matters when a box is only 7 cells wide). The pyramid level is chosen by box size:
`level = floor(4 + log2(sqrt(w·h) / 224))`, which gives P2 for every defect in this dataset.

### Step 8: Box head
For every proposal: four 3×3 conv layers, a fully connected layer to 1,024 numbers, then
([common.py:104](torch_fpn/common.py#L104)):

- **7 class scores**: background + the 6 defect types (this layer was replaced; COCO had 91 classes)
- **6 refined boxes**: one per defect type (24 numbers + 4 for background = 28)

### Step 9a (training): Losses and learning
[train.py:87](torch_fpn/train.py#L87)

```mermaid
flowchart LR
    GT["ground-truth boxes"] --> M1["match anchors<br/>IoU ≥ 0.7 positive, < 0.3 negative<br/>sample 256"]
    GT --> M2["match proposals<br/>IoU ≥ 0.5 positive<br/>sample 512, ≤ 25% positive"]
    M1 --> L1["RPN objectness loss"]
    M1 --> L2["RPN box loss"]
    M2 --> L3["classifier loss"]
    M2 --> L4["head box loss"]
    L1 & L2 & L3 & L4 --> S["sum → backprop (float16, AMP)<br/>clip gradients at 10 → SGD step"]
```

Batch of 4 images, 2,134 batches per epoch, 12 epochs, learning rate 0.01 with warm-up and two drops
([`lr_factor` train.py:54](torch_fpn/train.py#L54)). After each epoch the weights are saved
([train.py:121](torch_fpn/train.py#L121)).

### Step 9b (testing): Post-processing
Inside torchvision, for each of the 1,000 proposals:

1. Softmax over the 7 class scores; drop the background class.
2. Apply each class's box refinement; clip boxes to the image.
3. Drop scores below 0.05 and tiny boxes.
4. Per-class NMS at IoU 0.5 (removes duplicate boxes on the same defect).
5. Keep the top **100** detections; map the boxes back to the original image size.

Out: a list of `(box, class, score)`. A typical test crop gives 1–5 detections above 0.5.

### Step 10: What happens next depends on the script

```mermaid
flowchart TD
    D["detections (box, class, score)"] --> E{"which script?"}
    E -->|evaluate.py| V["all 2,134 test images<br/>match to ground truth at IoU 0.5…0.95<br/>→ precision-recall curve → AP per class → mAP"]
    E -->|predict.py| P["keep score ≥ 0.5"]
    P --> Q{"annotation XML found?"}
    Q -->|yes| R["match each box to ground truth (IoU ≥ 0.5, same class)<br/>→ correct / FALSE ALARM / WRONG CLASS / MISSED"]
    Q -->|no| S["just list the detections"]
    R --> O["print table + save picture with boxes and close-ups<br/>output/predictions/"]
    S --> O
```

- **evaluate.py** ([`match_class` evaluate.py:49](torch_fpn/evaluate.py#L49),
  [`voc_ap` evaluate.py:28](torch_fpn/evaluate.py#L28)): detections of a class are sorted by score; each one is a
  true positive if it overlaps an unused ground-truth box by IoU ≥ 0.5. Walking down the list traces precision
  against recall; the area under that curve is the AP. Result: **mAP 0.995** at IoU 0.5, **0.598** averaged over
  IoU 0.5–0.95.
- **predict.py** ([`score_against_gt` predict.py:99](torch_fpn/predict.py#L99)): same matching for one image, then
  labels every box and draws it ([`show` predict.py:118](torch_fpn/predict.py#L118)).

### Extra: images bigger than 600 px
[`tiles` predict.py:39](torch_fpn/predict.py#L39)

The model only ever saw 600×600 crops, and shrinking a big photo would make defects disappear. So `predict.py` cuts
large images into overlapping 600×600 tiles (100 px overlap), runs steps 3–9b on each tile, shifts the boxes back
to full-image coordinates and merges duplicates with NMS. Images up to 720 px are run whole.

## 3. Shapes at a glance

| Point in the pipeline | Shape for one image |
|---|---|
| JPEG | 600 × 600 × 3 (uint8) |
| Input tensor | 3 × 600 × 600 (float, 0–1) |
| After normalise + pad | 3 × 608 × 608 |
| C2 / C3 / C4 / C5 | 256×152² / 512×76² / 1024×38² / 2048×19² |
| P2 / P3 / P4 / P5 / P6 | 256 × 152² / 76² / 38² / 19² / 10² |
| Anchors | 92,355 × 4 |
| Proposals | 1,000 × 4 (2,000 in training) |
| RoI features | 1,000 × 256 × 7 × 7 |
| Box head output | 1,000 × 7 scores, 1,000 × 28 box numbers |
| Final detections | up to 100 × (4 box + 1 class + 1 score) |
| Kept by predict.py | those with score ≥ 0.5, usually 1–5 |
