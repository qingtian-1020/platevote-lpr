# -*- coding: utf-8 -*-
import zipfile, sys, io, pickletools
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
p = r"D:\项目\数据结构-车牌识别\yolov11-lprnet-ccpd\inference\weights\yolov11-pose.pt"
with zipfile.ZipFile(p) as z:
    data = z.read("best/data.pkl")
ops = list(pickletools.genops(data))
print("ops:", len(ops))
# find index of 'train_args'
idx = [i for i,(op,arg,pos) in enumerate(ops) if arg == 'train_args']
print("train_args at op idx:", idx)
# print ops from a bit before first train_args up to +~200 ops, filtering unicode/int/float/bool
start = idx[0]-10
for i in range(start, min(len(ops), start+220)):
    op, arg, pos = ops[i]
    if op.name in ('SHORT_BINUNICODE','BINUNICODE','BININT','BININT1','BININT2','BINFLOAT','NEWTRUE','NEWFALSE','NONE','EMPTY_TUPLE','TUPLE','TUPLE1','TUPLE2','TUPLE3','EMPTY_LIST','LIST','APPEND','APPENDS','SETITEM','SETITEMS','EMPTY_DICT','DICT','BUILD'):
        print(i, op.name, repr(arg)[:160])
