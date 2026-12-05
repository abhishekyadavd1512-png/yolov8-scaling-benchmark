import os
import json
import logging
import time
import random
import platform
import numpy as np

import matplotlib.pyplot as plt
plt.style.use('fivethirtyeight')

import torch
from ultralytics import YOLO
from ultralytics.utils import ASSETS_URL
from ultralytics.utils.downloads import download


SEED = 17
SIZES = ['n', 's', 'm', 'l', 'x']
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, 'cache')
WDIR = os.path.join(CACHE, 'weights')
COCO = os.path.join(CACHE, 'coco')
RESDIR = os.path.join(ROOT, 'results')
for d in (WDIR, COCO, RESDIR):
    os.makedirs(d, exist_ok=True)

if torch.cuda.is_available():
    device = 'cuda'
elif torch.backends.mps.is_available():
    device = 'mps'
else:
    device = 'cpu'

try:
    import cpuinfo
    MyCPU = cpuinfo.get_cpu_info()['brand_raw']
except Exception:
    MyCPU = platform.processor() or platform.machine()
if device == 'cuda':
    MyGPU = torch.cuda.get_device_name(0)
elif device == 'mps':
    MyGPU = f"{MyCPU} integrated GPU (Apple MPS)"
else:
    MyGPU = "No GPU Available"


def SetSeed(seed=SEED):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


def Sync(dev=None):
    dev = dev or device
    if dev == 'cuda':
        torch.cuda.synchronize()
    elif dev == 'mps':
        torch.mps.synchronize()


def NicelyFormatTime(tm):
    if tm < 0.001:
        t = tm*1000000.00
        return f"{t:5.1f} µs"
    elif tm < 1.0:
        t = tm*1000.00
        return f"{t:5.1f} ms"
    elif tm < 2.0:
        t = tm*1000.00
        return f"{t:5.0f} ms "
    elif tm < 1000.00:
        return f"{tm:5.1f} s "
    elif tm < 3600.00:
        return f"{tm:>4.0f} s "
    else:
        t = tm/3600.0
        return f"{t:6.2f} h"


def PrintHardware():
    import ultralytics
    print(f"    CPU:                   {MyCPU}")
    print(f"    GPU:                   {MyGPU}     ", end='')
    if device == 'cpu':
        print("   !!! NOT USED BY PyTorch !!!")
    else:
        print(f"   USED BY PyTorch (device='{device}')")
    print(f"    PyTorch:               {torch.__version__}    Ultralytics: {ultralytics.__version__}    SEED: {SEED}")


def LoadYOLO(s):
    return YOLO(os.path.join(WDIR, f'yolov8{s}.pt'))


def PrepareCOCOval(n_images=5000):
    imgdir = os.path.join(COCO, 'images', 'val2017')
    lbldir = os.path.join(COCO, 'labels', 'val2017')
    if not os.path.isdir(lbldir):
        print("Downloading COCO 2017 labels ...")
        download([ASSETS_URL + '/coco2017labels.zip'], dir=CACHE)
    if not (os.path.isdir(imgdir) and len(os.listdir(imgdir)) >= 5000):
        print("Downloading COCO val2017 images (about 780 MB) ...")
        download(['http://images.cocodataset.org/zips/val2017.zip'], dir=os.path.join(COCO, 'images'))
    imgs = sorted(f for f in os.listdir(imgdir) if f.endswith('.jpg'))[:n_images]
    listfile = os.path.join(COCO, f'val2017_{len(imgs)}.txt')
    with open(listfile, 'w') as f:
        f.write('\n'.join(f'./images/val2017/{i}' for i in imgs) + '\n')
    names = YOLO(os.path.join(WDIR, 'yolov8n.pt')).names
    yamlfile = os.path.join(COCO, f'coco_val_{len(imgs)}.yaml')
    with open(yamlfile, 'w') as f:
        f.write(f"path: {COCO}\ntrain: {os.path.basename(listfile)}\nval: {os.path.basename(listfile)}\nnames:\n")
        for k in sorted(names):
            f.write(f"  {k}: {names[k]}\n")
    return yamlfile, [os.path.join(imgdir, i) for i in imgs]


class NMSCounter(logging.Handler):
    def __init__(self):
        super().__init__()
        self.count = 0

    def emit(self, record):
        if 'NMS time limit' in record.getMessage():
            self.count += 1


def Validate(model, data, imgsz=640, batch=16, dev=None):
    counter = NMSCounter()
    logging.getLogger('ultralytics').addHandler(counter)
    Sync(dev)
    t1 = time.time()
    m = model.val(data=data, imgsz=imgsz, batch=batch, device=dev or device, conf=0.001, iou=0.7,
                  plots=False, verbose=False, workers=0)
    Sync(dev)
    t2 = time.time()
    logging.getLogger('ultralytics').removeHandler(counter)
    return {'map50_95': float(m.box.map)*100.0, 'map50': float(m.box.map50)*100.0,
            'precision': float(m.box.mp)*100.0, 'recall': float(m.box.mr)*100.0,
            'speed': dict(m.speed), 'val_time': t2-t1, 'batch': batch, 'nms_timeouts': counter.count}


def Latency(model, images, imgsz=640, dev=None, warmup=10):
    dev = dev or device
    for p in images[:warmup]:
        model.predict(p, imgsz=imgsz, device=dev, conf=0.25, iou=0.7, verbose=False)
    pre, inf, post, wall = [], [], [], []
    for p in images:
        Sync(dev)
        t1 = time.time()
        r = model.predict(p, imgsz=imgsz, device=dev, conf=0.25, iou=0.7, verbose=False)[0]
        Sync(dev)
        t2 = time.time()
        pre.append(r.speed['preprocess'])
        inf.append(r.speed['inference'])
        post.append(r.speed['postprocess'])
        wall.append((t2-t1)*1000.0)
    return {'preprocess': float(np.median(pre)), 'inference': float(np.median(inf)),
            'postprocess': float(np.median(post)), 'total': float(np.median(wall)),
            'total_mean': float(np.mean(wall)), 'fps': 1000.0/float(np.median(wall)), 'n': len(images)}


def SaveJSON(obj, name):
    with open(os.path.join(RESDIR, name), 'w') as f:
        json.dump(obj, f, indent=2)


def LoadJSON(name):
    with open(os.path.join(RESDIR, name)) as f:
        return json.load(f)
