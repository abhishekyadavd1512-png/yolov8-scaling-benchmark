import os
import torch
from ultralytics.utils.torch_utils import get_flops
import matplotlib.pyplot as plt
plt.style.use('fivethirtyeight')

from ultralytics import YOLO
from YOLOCommon import (SetSeed, SIZES, RESDIR, device, PrintHardware, LoadYOLO, PrepareCOCOval, SaveJSON)


SetSeed()
data, images = PrepareCOCOval()

print("YOLOv8 FAMILY: SAME ARCHITECTURE, DIFFERENT SCALES")
print(f"{'MODEL':<9} {'DEPTH':>6} {'WIDTH':>6} {'MAXCH':>6} {'LAYERS':>7} {'PARAMS':>12} {'GFLOPs':>8}"
      f" {'BACKBONE':>12} {'NECK':>12} {'HEAD':>12}")
Family = {}
for s in SIZES:
    model = LoadYOLO(s)
    net = model.model
    layers = len(list(net.modules()))
    params = sum(p.numel() for p in net.parameters())
    gflops = get_flops(net, imgsz=640)
    cfg = YOLO(f'yolov8{s}.yaml').model.yaml
    d, w, mc = cfg['scales'][s]
    nb = len(cfg['backbone'])
    blocks = list(net.model)
    pb = sum(p.numel() for m in blocks[:nb] for p in m.parameters())
    pn = sum(p.numel() for m in blocks[nb:-1] for p in m.parameters())
    ph = sum(p.numel() for p in blocks[-1].parameters())
    Family[s] = {'depth': d, 'width': w, 'max_channels': mc, 'layers': int(layers), 'params': int(params),
                 'gflops': float(gflops), 'backbone': int(pb), 'neck': int(pn), 'head': int(ph)}
    print(f"YOLOv8{s:<3} {d:>6.2f} {w:>6.2f} {mc:>6} {layers:>7} {params:>12,} {gflops:>8.1f}"
          f" {pb:>12,} {pn:>12,} {ph:>12,}")
print(80*'=')

model = LoadYOLO('n')
net = model.model.eval()
det = net.model[-1]
print(f"DETECT HEAD: strides={det.stride.tolist()}  classes={det.nc}  reg_max={det.reg_max}  outputs per box={det.no}")
Grid = {}
cap = {}
h = det.register_forward_hook(lambda m, i, o: cap.update(inp=[tuple(t.shape) for t in i[0]],
                                                          out=tuple((o[0] if isinstance(o, (list, tuple)) else o).shape)))
for sz in (320, 640, 1280):
    with torch.no_grad():
        net(torch.zeros(1, 3, sz, sz, device=next(net.parameters()).device))
    n_cand = sum(t[2]*t[3] for t in cap['inp'])
    Grid[sz] = {'P3': cap['inp'][0], 'P4': cap['inp'][1], 'P5': cap['inp'][2], 'out': cap['out'], 'candidates': n_cand}
    print(f"   imgsz={sz:>4}:  P3={cap['inp'][0]}  P4={cap['inp'][1]}  P5={cap['inp'][2]}  "
          f"->  raw output {cap['out']}  ({n_cand} candidate boxes)")
h.remove()
print(80*'=')

raw = {}
h = det.register_forward_hook(lambda m, i, o: raw.update(y=(o[0] if isinstance(o, (list, tuple)) else o).detach().cpu()))
NMS = []
for p in images[:20]:
    r = model.predict(p, imgsz=640, device=device, conf=0.25, iou=0.7, verbose=False)[0]
    y = raw['y'][0]
    scores = y[4:].max(0).values
    NMS.append({'image': os.path.basename(p), 'candidates': int(y.shape[1]),
                'above_0.25': int((scores > 0.25).sum()), 'after_nms': int(len(r.boxes))})
h.remove()
print("CANDIDATES BEFORE AND AFTER NMS (YOLOv8n, imgsz=640, conf=0.25, IoU=0.7), first 20 val images")
for q in NMS:
    print(f"   {q['image']}:  {q['candidates']} candidates  ->  {q['above_0.25']:>4} above conf  ->  {q['after_nms']:>3} after NMS")
print(f"   MEAN: {sum(q['above_0.25'] for q in NMS)/len(NMS):.1f} above conf, {sum(q['after_nms'] for q in NMS)/len(NMS):.1f} after NMS")
PrintHardware()
print(80*'=')

fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))
x = range(len(SIZES))
lbl = [f'v8{s}' for s in SIZES]
bb = [Family[s]['backbone']/1e6 for s in SIZES]
nk = [Family[s]['neck']/1e6 for s in SIZES]
hd = [Family[s]['head']/1e6 for s in SIZES]
ax[0].bar(x, bb, color='#1f77b4', label='Backbone')
ax[0].bar(x, nk, bottom=bb, color='#ff7f0e', label='Neck')
ax[0].bar(x, hd, bottom=[a+b for a, b in zip(bb, nk)], color='#2ca02c', label='Detect head')
ax[0].set_xticks(list(x))
ax[0].set_xticklabels(lbl)
ax[0].set_ylabel('Parameters (millions)')
ax[0].set_title('Parameters by part', fontsize=14)
ax[0].legend(loc='upper left')
ax[1].bar(x, [Family[s]['gflops'] for s in SIZES], color='#d62728')
for i, s in enumerate(SIZES):
    ax[1].text(i, Family[s]['gflops'], f"{Family[s]['gflops']:.1f}", ha='center', va='bottom', fontsize=11)
ax[1].set_xticks(list(x))
ax[1].set_xticklabels(lbl)
ax[1].set_ylabel('GFLOPs at 640x640')
ax[1].set_title('Compute per image', fontsize=14)
plt.tight_layout()
fig.savefig(os.path.join(RESDIR, 'A_family.png'), dpi=200)
plt.close(fig)

SaveJSON({'family': Family, 'grid': {str(k): v for k, v in Grid.items()}, 'nms': NMS}, 'A_anatomy.json')
