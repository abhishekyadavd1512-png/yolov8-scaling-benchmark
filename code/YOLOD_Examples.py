import os
import numpy as np
import torch
from torchvision.ops import box_iou
import matplotlib.pyplot as plt
plt.style.use('fivethirtyeight')

from YOLOCommon import (SetSeed, SIZES, RESDIR, COCO, device, PrintHardware, LoadYOLO, PrepareCOCOval, SaveJSON)


SetSeed()
N_RECALL = 500
data, images = PrepareCOCOval()


def GroundTruth(path, h, w):
    lbl = os.path.join(COCO, 'labels', 'val2017', os.path.basename(path).replace('.jpg', '.txt'))
    if not os.path.exists(lbl):
        return torch.zeros(0), torch.zeros(0, 4)
    a = np.loadtxt(lbl, ndmin=2)
    if a.size == 0:
        return torch.zeros(0), torch.zeros(0, 4)
    cls = torch.tensor(a[:, 0])
    xc, yc, bw, bh = a[:, 1]*w, a[:, 2]*h, a[:, 3]*w, a[:, 4]*h
    box = torch.tensor(np.stack([xc-bw/2, yc-bh/2, xc+bw/2, yc+bh/2], 1))
    return cls, box


def SizeBucket(box):
    area = (box[:, 2]-box[:, 0])*(box[:, 3]-box[:, 1])
    return torch.where(area < 32**2, 0, torch.where(area < 96**2, 1, 2))


def Match(pcls, pbox, gcls, gbox, thr=0.5):
    hit = torch.zeros(len(gcls), dtype=torch.bool)
    if len(pcls) == 0 or len(gcls) == 0:
        return hit
    iou = box_iou(gbox, pbox)
    iou[gcls[:, None] != pcls[None, :]] = 0
    used = torch.zeros(len(pcls), dtype=torch.bool)
    for g in torch.argsort(iou.max(1).values, descending=True):
        cand = iou[g].clone()
        cand[used] = 0
        j = int(cand.argmax())
        if cand[j] >= thr:
            hit[g] = True
            used[j] = True
    return hit


BUCKETS = ['small (<32² px)', 'medium', 'large (>96² px)']
Recall = {}
GTcount = None
for s in SIZES:
    model = LoadYOLO(s)
    found = torch.zeros(3)
    total = torch.zeros(3)
    for p in images[:N_RECALL]:
        r = model.predict(p, imgsz=640, device=device, conf=0.25, iou=0.7, verbose=False)[0]
        h, w = r.orig_shape
        gcls, gbox = GroundTruth(p, h, w)
        if len(gcls) == 0:
            continue
        hit = Match(r.boxes.cls.cpu().double(), r.boxes.xyxy.cpu().double(), gcls, gbox)
        b = SizeBucket(gbox)
        for k in range(3):
            total[k] += (b == k).sum()
            found[k] += hit[b == k].sum()
    Recall[s] = {'small': float(found[0]/total[0]*100), 'medium': float(found[1]/total[1]*100),
                 'large': float(found[2]/total[2]*100), 'all': float(found.sum()/total.sum()*100)}
    GTcount = {'small': int(total[0]), 'medium': int(total[1]), 'large': int(total[2])}
    print(f"YOLOv8{s}:  recall@IoU0.5,conf0.25   small={Recall[s]['small']:5.1f}%   medium={Recall[s]['medium']:5.1f}%"
          f"   large={Recall[s]['large']:5.1f}%   all={Recall[s]['all']:5.1f}%")
print(f"   ground-truth objects in the first {N_RECALL} val images: {GTcount}")
print(80*'=')

fig, ax = plt.subplots(figsize=(10, 6))
x = np.arange(3)
for i, s in enumerate(SIZES):
    ax.bar(x + i*0.16 - 0.32, [Recall[s][k] for k in ('small', 'medium', 'large')], width=0.16, label=f'v8{s}')
ax.set_xticks(x)
ax.set_xticklabels(BUCKETS)
ax.set_ylabel('Recall (%)')
ax.set_title(f'Recall by object size (first {N_RECALL} COCO val images)', fontsize=14)
ax.legend(loc='upper left', ncol=5)
plt.tight_layout()
fig.savefig(os.path.join(RESDIR, 'D_recall_by_size.png'), dpi=200)
plt.close(fig)

score = []
for p in images[:N_RECALL]:
    gcls, gbox = GroundTruth(p, 640, 640)
    if len(gcls):
        score.append((int((SizeBucket(gbox*1.0) == 0).sum()), len(gcls), p))
score.sort(key=lambda t: (-t[0], t[2]))
Picks = [t[2] for t in score[:4]]

Models = {s: LoadYOLO(s) for s in ('n', 'x')}
Examples = []
fig, axs = plt.subplots(len(Picks), 2, figsize=(14, 4.6*len(Picks)))
for row, p in enumerate(Picks):
    for col, s in enumerate(('n', 'x')):
        r = Models[s].predict(p, imgsz=640, device=device, conf=0.25, iou=0.7, verbose=False)[0]
        h, w = r.orig_shape
        gcls, gbox = GroundTruth(p, h, w)
        hit = Match(r.boxes.cls.cpu().double(), r.boxes.xyxy.cpu().double(), gcls, gbox)
        axs[row, col].imshow(r.plot(line_width=2, font_size=10)[:, :, ::-1])
        axs[row, col].set_title(f"YOLOv8{s}: {len(r.boxes)} boxes, {int(hit.sum())}/{len(gcls)} objects found",
                                fontsize=12)
        axs[row, col].axis('off')
        Examples.append({'image': os.path.basename(p), 'model': s, 'boxes': int(len(r.boxes)),
                         'found': int(hit.sum()), 'gt': int(len(gcls))})
        print(f"{os.path.basename(p)}  YOLOv8{s}:  {len(r.boxes):>3} boxes,  {int(hit.sum()):>3}/{len(gcls)} ground-truth objects found")
plt.tight_layout()
fig.savefig(os.path.join(RESDIR, 'D_examples.png'), dpi=130)
plt.close(fig)
PrintHardware()
print(80*'=')

SaveJSON({'recall': Recall, 'gt_count': GTcount, 'examples': Examples, 'n_images': N_RECALL}, 'D_examples.json')
