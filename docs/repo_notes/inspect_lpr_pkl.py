# -*- coding: utf-8 -*-
import zipfile, re, sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
p = r"D:\项目\数据结构-车牌识别\yolov11-lprnet-ccpd\inference\weights\LPRnet.pt"
with zipfile.ZipFile(p) as z:
    data = z.read("best/data.pkl")
runs = re.findall(rb"[A-Za-z0-9_.\-]{2,}", data)
print("runs count:", len(runs))
for r in runs:
    print(repr(r.decode()))
