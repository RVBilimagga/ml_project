"""Shared pieces for the PyTorch FPN port: classes, VOC dataset, model builder.

PyTorch replacement for the TF1 pipeline (libs/networks/build_whole_network.py), which cannot use
an RTX 40xx GPU on Windows. Same idea: ResNet-50 + FPN + Faster R-CNN with small anchors for tiny defects.
"""
import os
import random
import xml.etree.ElementTree as ET

import torch
from PIL import Image
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2, FasterRCNN_ResNet50_FPN_V2_Weights
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms.functional import to_tensor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_ROOT = os.path.join(ROOT, 'data', 'raw')
OUT_DIR = os.path.join(ROOT, 'output', 'torch_fpn')

# Same order as libs/label_name_dict/label_dict.py ('pcb'); index 0 is background.
CLASSES = ['back_ground', 'missing_hole', 'mouse_bite', 'open_circuit', 'short', 'spur', 'spurious_copper']
NUM_CLASSES = len(CLASSES)
IMG_SIZE = 600  # augmented dataset is 600x600 crops (cfgs.IMG_SHORT_SIDE_LEN)


def find_voc_root(base=DATA_ROOT):
    """Return the directory that holds Annotations/ and JPEGImages/ somewhere under base."""
    for dirpath, dirnames, _ in os.walk(base):
        if 'Annotations' in dirnames and 'JPEGImages' in dirnames:
            return dirpath
    raise FileNotFoundError('No VOC root (Annotations + JPEGImages) under %s' % base)


def split_ids(voc_root, seed=0, train_rate=0.8):
    """(train_ids, test_ids). Uses ImageSets/Main/{trainval|train,test}.txt if present, else a seeded 80/20 split."""
    sets = os.path.join(voc_root, 'ImageSets', 'Main')
    read = lambda n: [l.strip() for l in open(os.path.join(sets, n)) if l.strip()]
    if os.path.isfile(os.path.join(sets, 'test.txt')):
        for name in ('trainval.txt', 'train.txt'):
            if os.path.isfile(os.path.join(sets, name)):
                return read(name), read('test.txt')
    ids = sorted(os.path.splitext(f)[0] for f in os.listdir(os.path.join(voc_root, 'Annotations')) if f.endswith('.xml'))
    random.Random(seed).shuffle(ids)
    k = int(len(ids) * train_rate)
    return sorted(ids[:k]), sorted(ids[k:])


def parse_xml(path):
    """-> (boxes [[x1,y1,x2,y2],...], labels [int,...]) with labels indexed into CLASSES."""
    boxes, labels = [], []
    for obj in ET.parse(path).getroot().iter('object'):
        name = obj.find('name').text.strip().lower()
        if name not in CLASSES:
            continue
        bb = obj.find('bndbox')
        x1, y1, x2, y2 = (float(bb.find(k).text) for k in ('xmin', 'ymin', 'xmax', 'ymax'))
        if x2 > x1 and y2 > y1:
            boxes.append([x1, y1, x2, y2])
            labels.append(CLASSES.index(name))
    return boxes, labels


class VOCDataset(torch.utils.data.Dataset):
    """Returns (image_tensor[3,H,W] float 0..1, target dict{boxes, labels, image_id}) per torchvision detection API."""

    def __init__(self, voc_root, ids, train=False):
        self.root, self.ids, self.train = voc_root, ids, train
        img_dir = os.path.join(voc_root, 'JPEGImages')
        exts = {os.path.splitext(f)[0]: f for f in os.listdir(img_dir)}
        self.img_paths = [os.path.join(img_dir, exts[i]) for i in ids]

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        img = to_tensor(Image.open(self.img_paths[idx]).convert('RGB'))
        boxes, labels = parse_xml(os.path.join(self.root, 'Annotations', self.ids[idx] + '.xml'))
        boxes = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        labels = torch.tensor(labels, dtype=torch.int64)
        if self.train and random.random() < 0.5:  # horizontal flip
            img = img.flip(-1)
            boxes[:, [0, 2]] = img.shape[-1] - boxes[:, [2, 0]]
        if self.train and random.random() < 0.5:  # vertical flip
            img = img.flip(-2)
            boxes[:, [1, 3]] = img.shape[-2] - boxes[:, [3, 1]]
        return img, {'boxes': boxes, 'labels': labels, 'image_id': idx}


def collate(batch):
    return tuple(zip(*batch))


def build_model(pretrained=True):
    """Faster R-CNN ResNet-50 FPN v2 (COCO-pretrained) with smaller anchors and a 7-class head."""
    weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT if pretrained else None
    model = fasterrcnn_resnet50_fpn_v2(weights=weights, min_size=IMG_SIZE, max_size=IMG_SIZE,
                                       box_detections_per_img=100)
    # Defects are tiny: shrink anchors from default 32..512 (repo used BASE_ANCHOR_SIZE_LIST 15..80).
    # Keep 3 ratios so the pretrained RPN head shape still matches.
    model.rpn.anchor_generator = AnchorGenerator(sizes=((8,), (16,), (32,), (64,), (128,)),
                                                 aspect_ratios=((0.5, 1.0, 2.0),) * 5)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, NUM_CLASSES)
    return model
