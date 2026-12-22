# -*- coding: utf-8 -*-
import zipfile, sys, io, pickletools
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
p = r"D:\项目\数据结构-车牌识别\yolov11-lprnet-ccpd\inference\weights\yolov11-pose.pt"
with zipfile.ZipFile(p) as z:
    data = z.read("best/data.pkl")
ops = list(pickletools.genops(data))
def dump(a,b,label):
    print(f"\n### {label} [{a}:{b}]")
    for i in range(a, min(len(ops), b)):
        op, arg, pos = ops[i]
        if op.name in ('SHORT_BINUNICODE','BINUNICODE','BININT','BININT1','BININT2','BINFLOAT','NEWTRUE','NEWFALSE','NONE','EMPTY_TUPLE','TUPLE','TUPLE1','TUPLE2','TUPLE3','EMPTY_LIST','LIST','APPEND','APPENDS','EMPTY_DICT','DICT','SETITEM','SETITEMS'):
            print(i, op.name, repr(arg)[:150])
dump(55928, 56245, 'model training summary')
dump(56653, 56820, 'train_metrics')
