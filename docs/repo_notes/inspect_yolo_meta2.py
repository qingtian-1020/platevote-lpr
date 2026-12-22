# -*- coding: utf-8 -*-
import zipfile, sys, io, pickletools
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
p = r"D:\项目\数据结构-车牌识别\yolov11-lprnet-ccpd\inference\weights\yolov11-pose.pt"
with zipfile.ZipFile(p) as z:
    data = z.read("best/data.pkl")
ops = list(pickletools.genops(data))
def show(key, before=2, after=14):
    hits = [i for i,(op,arg,pos) in enumerate(ops) if arg == key]
    print(f"\n### {key} hits: {hits}")
    for h in hits[:3]:
        for i in range(max(0,h-before), min(len(ops), h+after)):
            op, arg, pos = ops[i]
            if op.name in ('SHORT_BINUNICODE','BINUNICODE','BININT','BININT1','BININT2','BINFLOAT','NEWTRUE','NEWFALSE','NONE','EMPTY_TUPLE','TUPLE','TUPLE1','TUPLE2','TUPLE3','EMPTY_LIST','LIST','APPEND','APPENDS','EMPTY_DICT','DICT','SETITEM','SETITEMS'):
                print(i, op.name, repr(arg)[:120])
for k in ['kpt_shape','flip_idx','date','version','license','names','yaml','kpt_names','save_dir','best_fitness']:
    show(k)
