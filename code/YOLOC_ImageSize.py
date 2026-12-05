import os
import matplotlib.pyplot as plt
plt.style.use('fivethirtyeight')

from YOLOCommon import (SetSeed, RESDIR, device, PrintHardware, NicelyFormatTime, LoadYOLO,
                        PrepareCOCOval, Validate, Latency, SaveJSON, LoadJSON)


SetSeed()
MODELS = ['n', 's', 'm']
IMGSZ = [320, 480, 640, 800]
data, images = PrepareCOCOval()
LAT = images[:300]
Prev = LoadJSON('B_benchmark.json') if os.path.exists(os.path.join(RESDIR, 'B_benchmark.json')) else {}

Sweep = {}
for s in MODELS:
    model = LoadYOLO(s)
    Sweep[s] = {}
    for sz in IMGSZ:
        if sz == 640 and s in Prev:
            v, lg = Prev[s]['val'], Prev[s]['gpu']
        else:
            v = Validate(model, data, imgsz=sz)
            lg = Latency(model, LAT, imgsz=sz, dev=device)
        Sweep[s][str(sz)] = {'val': v, 'gpu': lg}
        print(f"YOLOv8{s}  imgsz={sz:>4}:  mAP50-95={v['map50_95']:5.2f}%  mAP50={v['map50']:5.2f}%  "
              f"R={v['recall']:5.2f}%   latency={lg['total']:6.1f} ms ({lg['fps']:5.1f} FPS)")
        SaveJSON(Sweep, 'C_imgsz.json')
    print(80*'=')

print("SUMMARY: INPUT SIZE vs ACCURACY vs LATENCY (COCO val2017)")
print(f"{'MODEL':<8}" + ''.join(f"{sz:>16}" for sz in IMGSZ))
for s in MODELS:
    print(f"YOLOv8{s:<2}" + ''.join(f"{Sweep[s][str(sz)]['val']['map50_95']:>8.2f}% {Sweep[s][str(sz)]['gpu']['total']:>5.1f}ms" for sz in IMGSZ))
PrintHardware()
print(80*'=')

colors = {'n': 'b', 's': 'g', 'm': 'r'}
fig, ax = plt.subplots(1, 2, figsize=(15, 6))
for s in MODELS:
    m = [Sweep[s][str(sz)]['val']['map50_95'] for sz in IMGSZ]
    t = [Sweep[s][str(sz)]['gpu']['total'] for sz in IMGSZ]
    ax[0].plot(IMGSZ, m, color=colors[s], marker='o', markersize=8, linewidth=2, label=f'YOLOv8{s}')
    ax[1].plot(t, m, color=colors[s], marker='o', markersize=8, linewidth=2, label=f'YOLOv8{s}')
    for ti, mi, sz in zip(t, m, IMGSZ):
        ax[1].annotate(str(sz), (ti, mi), textcoords='offset points', xytext=(5, -14), fontsize=10, color=colors[s])
ax[0].set_xticks(IMGSZ)
ax[0].set_xlabel('Input size (pixels)')
ax[0].set_ylabel('COCO mAP50-95 (%)')
ax[0].set_title('Accuracy vs input size', fontsize=14)
ax[0].legend(loc='lower right')
ax[1].set_xlabel(f'Latency per image on {device.upper()} (ms)')
ax[1].set_ylabel('COCO mAP50-95 (%)')
ax[1].set_title('Accuracy vs latency (labels = input size)', fontsize=14)
ax[1].legend(loc='lower right')
plt.tight_layout()
fig.savefig(os.path.join(RESDIR, 'C_imgsz.png'), dpi=200)
plt.close(fig)
