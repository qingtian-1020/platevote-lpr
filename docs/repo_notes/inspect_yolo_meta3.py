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
            print(i, op.name, repr(arg)[:140])
dump(56286, 56322, 'kpt_names / before train_args')
dump(56530, 56660, 'train_args tail')
# locate interesting train arg keys
for key in ['optimizer','lr0','lrf','warmup_epochs','weight_decay','pose','box','cls','dfl','data','model','project','name','exist_ok','device','epochs','fraction','mosaic','close_mosaic']:
    hits = [i for i,(op,arg,pos) in enumerate(ops) if arg == key]
    print(key, hits[:8])
