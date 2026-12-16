"""Train Faster R-CNN ResNet-50 FPN v2 on the VOC_PCB dataset.

Run from C:\\Users\\venup\\ml_project:  python torch_fpn/train.py --epochs 12
"""
import argparse
import json
import os
import random
import sys
import time
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from common import OUT_DIR, VOCDataset, build_model, collate, find_voc_root, split_ids

WARMUP_ITERS = 500


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--epochs', type=int, default=12)
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--lr', type=float, default=0.01)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--resume', action='store_true', help='continue from <out>/last.pth')
    p.add_argument('--limit', type=int, default=0, help='use only the first N train ids (0 = all)')
    p.add_argument('--out', default=OUT_DIR)
    return p.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(0)
    random.seed(0)
    torch.backends.cudnn.benchmark = True
    os.makedirs(args.out, exist_ok=True)
    dev = torch.device('cuda')

    voc_root = find_voc_root()
    train_ids, _ = split_ids(voc_root)
    if args.limit > 0:
        train_ids = train_ids[:args.limit]
    ds = VOCDataset(voc_root, train_ids, train=True)
    loader = torch.utils.data.DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                                         num_workers=args.workers, collate_fn=collate,
                                         pin_memory=True, persistent_workers=args.workers > 0)
    iters_per_epoch = len(loader)
    total_iters = args.epochs * iters_per_epoch
    # MultiStepLR-style milestones at 67% and 89% of epochs (at least epoch 1, so tiny runs still work).
    milestones = [max(1, round(f * args.epochs)) for f in (0.67, 0.89)]

    def lr_factor(step):  # step = global iteration count
        f = 0.1 ** sum(step // iters_per_epoch >= m for m in milestones)
        if step < WARMUP_ITERS:
            f *= 0.001 + (1 - 0.001) * step / WARMUP_ITERS
        return f

    model = build_model(pretrained=True).to(dev)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    scaler = torch.amp.GradScaler('cuda')

    ckpt_path = os.path.join(args.out, 'last.pth')
    log_path = os.path.join(args.out, 'train_log.jsonl')
    start = 0
    if args.resume and os.path.isfile(ckpt_path):
        ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['optimizer'])
        scaler.load_state_dict(ck['scaler'])
        sched.load_state_dict(ck['scheduler'])
        start = ck['epoch'] + 1
        print('resumed after epoch %d' % ck['epoch'], flush=True)

    print('train images: %d, iters/epoch: %d, total iters: %d, milestones (epochs): %s'
          % (len(ds), iters_per_epoch, total_iters, milestones), flush=True)

    step = start * iters_per_epoch
    for epoch in range(start, args.epochs):
        model.train()
        sums = defaultdict(float)
        t_ep = t_log = time.time()
        n_log = 0
        for i, (imgs, tgts) in enumerate(loader):
            imgs = [im.to(dev, non_blocking=True) for im in imgs]
            tgts = [{'boxes': t['boxes'].to(dev), 'labels': t['labels'].to(dev)} for t in tgts]
            with torch.amp.autocast('cuda'):
                losses = model(imgs, tgts)
                loss = sum(losses.values())
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 10.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            n_log += 1

            vals = {k: v.item() for k, v in losses.items()}
            vals['total'] = loss.item()
            for k, v in vals.items():
                sums[k] += v

            if step % 50 == 0 or i == iters_per_epoch - 1:
                its = n_log / (time.time() - t_log)
                mem = torch.cuda.max_memory_allocated() / 2 ** 20
                parts = ' '.join('%s=%.4f' % (k, v) for k, v in vals.items())
                print('epoch %d iter %d/%d %s lr=%.6f it/s=%.2f maxmem=%.0fMB'
                      % (epoch, i + 1, iters_per_epoch, parts, opt.param_groups[0]['lr'], its, mem),
                      flush=True)
                t_log, n_log = time.time(), 0

        summary = {'epoch': epoch, **{k: v / iters_per_epoch for k, v in sums.items()},
                   'lr': opt.param_groups[0]['lr'], 'epoch_sec': round(time.time() - t_ep, 1)}
        with open(log_path, 'a') as f:
            f.write(json.dumps(summary) + '\n')
        torch.save({'model': model.state_dict(), 'optimizer': opt.state_dict(),
                    'scaler': scaler.state_dict(), 'scheduler': sched.state_dict(),
                    'epoch': epoch}, ckpt_path)
        print('epoch %d done: %s' % (epoch, json.dumps(summary)), flush=True)

    final_path = os.path.join(args.out, 'model_final.pth')
    torch.save(model.state_dict(), final_path)
    print('saved %s' % final_path, flush=True)


if __name__ == '__main__':
    main()
