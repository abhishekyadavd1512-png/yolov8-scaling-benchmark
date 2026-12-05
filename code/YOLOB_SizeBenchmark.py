import os
import sys
import matplotlib.pyplot as plt
plt.style.use('fivethirtyeight')

from YOLOCommon import (SetSeed, SIZES, RESDIR, device, PrintHardware, NicelyFormatTime, LoadYOLO,
                        PrepareCOCOval, Validate, Latency, SaveJSON, LoadJSON)


SetSeed()
data, images = PrepareCOCOval()
LAT_GPU = images[:300]
LAT_CPU = images[:100]
Family = LoadJSON('A_anatomy.json')['family'] if os.path.exists(os.path.join(RESDIR, 'A_anatomy.json')) else {}
RUN = list(sys.argv[1]) if len(sys.argv) > 1 else SIZES
BATCH = int(sys.argv[2]) if len(sys.argv) > 2 else 16
Bench = LoadJSON('B_benchmark.json') if len(sys.argv) > 1 and os.path.exists(os.path.join(RESDIR, 'B_benchmark.json')) else {}

for s in RUN:
    model = LoadYOLO(s)
    print(f"MODEL NAME: YOLOv8{s}  ({sum(p.numel() for p in model.model.parameters()):,} parameters)")
    v = Validate(model, data, imgsz=640, batch=BATCH)
    print(f"   COCO val2017 ({len(images)} images, imgsz=640, batch={BATCH}):  mAP50-95={v['map50_95']:5.2f}%   mAP50={v['map50']:5.2f}%"
          f"   P={v['precision']:5.2f}%   R={v['recall']:5.2f}%   ({NicelyFormatTime(v['val_time'])})   NMS timeouts: {v['nms_timeouts']}")
    lg = Latency(model, LAT_GPU, dev=device)
    print(f"   LATENCY {device.upper():<4} (batch 1, median of {lg['n']}):  pre={lg['preprocess']:5.1f} ms  "
          f"inf={lg['inference']:6.1f} ms  post={lg['postprocess']:5.1f} ms  total={lg['total']:6.1f} ms  ({lg['fps']:5.1f} FPS)")
    model = LoadYOLO(s)
    lc = Latency(model, LAT_CPU, dev='cpu', warmup=3)
    print(f"   LATENCY CPU  (batch 1, median of {lc['n']}):  pre={lc['preprocess']:5.1f} ms  "
          f"inf={lc['inference']:6.1f} ms  post={lc['postprocess']:5.1f} ms  total={lc['total']:6.1f} ms  ({lc['fps']:5.1f} FPS)")
    Bench[s] = {'val': v, 'gpu': lg, 'cpu': lc}
    Bench = {k: Bench[k] for k in SIZES if k in Bench}
    SaveJSON(Bench, 'B_benchmark.json')
    print(80*'=')

print("SUMMARY: YOLOv8 SIZE vs SPEED vs ACCURACY (COCO val2017, imgsz=640)")
print(f"{'MODEL':<8} {'PARAMS':>8} {'GFLOPs':>7} {'mAP50-95':>9} {'mAP50':>7} {device.upper()+' ms':>8} {'FPS':>6} {'CPU ms':>8} {'FPS':>6} {'SLOWDOWN':>9}")
SIZES = [s for s in SIZES if s in Bench]
for s in SIZES:
    b = Bench[s]
    fam = Family.get(s, {})
    pm = f"{fam['params']/1e6:.1f}M" if fam else '-'
    gf = f"{fam['gflops']:.1f}" if fam else '-'
    print(f"YOLOv8{s:<2} {pm:>8} {gf:>7} {b['val']['map50_95']:>8.2f}% {b['val']['map50']:>6.2f}% "
          f"{b['gpu']['total']:>8.1f} {b['gpu']['fps']:>6.1f} {b['cpu']['total']:>8.1f} {b['cpu']['fps']:>6.1f} "
          f"{b['cpu']['total']/b['gpu']['total']:>8.1f}x")
PrintHardware()
print(80*'=')

lbl = [f'v8{s}' for s in SIZES]
mAP = [Bench[s]['val']['map50_95'] for s in SIZES]
fig, ax = plt.subplots(figsize=(10, 6))
for key, c, name in (('gpu', 'r', f"GPU ({device.upper()})"), ('cpu', 'b', 'CPU')):
    t = [Bench[s][key]['total'] for s in SIZES]
    ax.plot(t, mAP, color=c, marker='o', markersize=8, linewidth=2, label=name)
    for ti, mi, l in zip(t, mAP, lbl):
        ax.annotate(l, (ti, mi), textcoords='offset points', xytext=(6, -14), fontsize=11, color=c)
ax.set_xscale('log')
ax.set_xlabel('Latency per image, batch 1 (ms, log scale)')
ax.set_ylabel('COCO mAP50-95 (%)')
ax.set_title('YOLOv8: accuracy vs latency', fontsize=14)
ax.legend(loc='lower right')
plt.tight_layout()
fig.savefig(os.path.join(RESDIR, 'B_map_vs_latency.png'), dpi=200)
plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))
x = list(range(len(SIZES)))
for a, key, name in ((ax[0], 'gpu', f"GPU ({device.upper()})"), (ax[1], 'cpu', 'CPU')):
    pre = [Bench[s][key]['preprocess'] for s in SIZES]
    inf = [Bench[s][key]['inference'] for s in SIZES]
    post = [Bench[s][key]['postprocess'] for s in SIZES]
    a.bar(x, pre, color='#1f77b4', label='Preprocess')
    a.bar(x, inf, bottom=pre, color='#d62728', label='Inference')
    a.bar(x, post, bottom=[p+i for p, i in zip(pre, inf)], color='#2ca02c', label='Postprocess (NMS)')
    a.set_xticks(x)
    a.set_xticklabels(lbl)
    a.set_ylabel('ms per image (median)')
    a.set_title(f'Latency breakdown: {name}', fontsize=14)
    a.legend(loc='upper left')
plt.tight_layout()
fig.savefig(os.path.join(RESDIR, 'B_latency_breakdown.png'), dpi=200)
plt.close(fig)

fig, ax = plt.subplots(figsize=(10, 6))
ax.bar(x, [Bench[s]['val']['map50_95'] for s in SIZES], color='#d62728', width=0.4, label='mAP50-95')
ax.bar([i+0.4 for i in x], [Bench[s]['val']['map50'] for s in SIZES], color='#1f77b4', width=0.4, label='mAP50')
for i, s in enumerate(SIZES):
    ax.text(i, Bench[s]['val']['map50_95'], f"{Bench[s]['val']['map50_95']:.1f}", ha='center', va='bottom', fontsize=10)
    ax.text(i+0.4, Bench[s]['val']['map50'], f"{Bench[s]['val']['map50']:.1f}", ha='center', va='bottom', fontsize=10)
ax.set_xticks([i+0.2 for i in x])
ax.set_xticklabels(lbl)
ax.set_ylabel('COCO val2017 accuracy (%)')
ax.set_title('YOLOv8 accuracy by model size', fontsize=14)
ax.legend(loc='upper left')
plt.tight_layout()
fig.savefig(os.path.join(RESDIR, 'B_accuracy.png'), dpi=200)
plt.close(fig)
