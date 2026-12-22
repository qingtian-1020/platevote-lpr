# -*- coding: utf-8 -*-
import zipfile, re, sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
p = r"D:\项目\数据结构-车牌识别\yolov11-lprnet-ccpd\inference\weights\LPRnet.pt"
with zipfile.ZipFile(p) as z:
    data = z.read("best/data.pkl")
keys = re.findall(rb"_orig_mod\.[A-Za-z0-9_.]+", data)
clean = []
for k in keys:
    k = k.decode()
    if k.endswith('q'): k = k[:-1]
    clean.append(k)
print("captured:", len(clean), "unique:", len(set(clean)))
print("has container:", [k for k in clean if 'container' in k])
print("backbone.22:", [k for k in clean if 'backbone.22' in k or 'backbone.21' in k or 'backbone.20' in k])
print("--- last 12 ---")
for k in clean[-12:]: print(k)
# other interesting strings around container
for m in re.finditer(rb"container", data):
    print("container context:", data[m.start()-10:m.start()+40])
