# -*- coding: utf-8 -*-
import zipfile, re, sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
p = r"D:\项目\数据结构-车牌识别\yolov11-lprnet-ccpd\inference\weights\yolov11-pose.pt"
with zipfile.ZipFile(p) as z:
    data = z.read("best/data.pkl")
runs = [r.decode('ascii', 'replace') for r in re.findall(rb"[ -~]{4,}", data)]
print("runs:", len(runs))
kw = ['kpt', 'flip', 'license', 'yolo11', 'ultralytics', 'imgsz', 'names', 'task', 'pose', 'date', 'version', 'train', 'epoch', 'data', 'model', 'nc', 'args', 'batch', 'epochs', 'optimizer', 'best', 'val']
seen = set()
for r in runs:
    low = r.lower()
    if any(k in low for k in ['kpt_shape','flip_idx','license','yolo11','ultralytics','imgsz','task','pose','date','version','train_args','epochs','batch','nc','names','license_plate']):
        if r not in seen:
            seen.add(r)
            print(repr(r[:220]))
