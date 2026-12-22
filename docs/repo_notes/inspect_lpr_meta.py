# -*- coding: utf-8 -*-
import zipfile, sys, io, pickletools
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
p = r"D:\项目\数据结构-车牌识别\yolov11-lprnet-ccpd\inference\weights\LPRnet.pt"
with zipfile.ZipFile(p) as z:
    data = z.read("best/data.pkl")
ops = list(pickletools.genops(data))
print("ops:", len(ops))
# top-level op codes (indent 0) with string/int args
for i,(op,arg,pos) in enumerate(ops):
    if op.name in ('SHORT_BINUNICODE','BINUNICODE','BININT','BININT1','BININT2','BINFLOAT','NEWTRUE','NEWFALSE') and i < 40:
        print(i, op.name, repr(arg)[:100])
# find val_acc / epoch / optimizer
for key in ['val_acc','epoch','optimizer','model','state_dict','metrics']:
    hits = [i for i,(op,arg,pos) in enumerate(ops) if arg == key]
    print(key, hits[:10])
# dump around val_acc if present
hits = [i for i,(op,arg,pos) in enumerate(ops) if arg == 'val_acc']
if hits:
    h = hits[0]
    for i in range(max(0,h-4), min(len(ops), h+14)):
        op,arg,pos = ops[i]
        print(i, op.name, repr(arg)[:100])
