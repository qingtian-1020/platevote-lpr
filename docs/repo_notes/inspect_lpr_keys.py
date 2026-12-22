# -*- coding: utf-8 -*-
import zipfile, re, sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
p = r"D:\项目\数据结构-车牌识别\yolov11-lprnet-ccpd\inference\weights\LPRnet.pt"
with zipfile.ZipFile(p) as z:
    data = z.read("best/data.pkl")
    names = z.namelist()
# keys appear as SHORT_BINUNICODE: \x8c<len><bytes>
keys = []
i = 0
while i < len(data):
    if data[i] == 0x8c:  # SHORT_BINUNICODE
        n = data[i+1]
        s = data[i+2:i+2+n]
        try:
            k = s.decode('ascii')
            if k.startswith('_orig_mod.') or k.startswith('container') or k in ('epoch','model','val_acc','optimizer'):
                keys.append(k)
        except Exception:
            pass
        i += 2 + n
    elif data[i] == 0x8d:  # BINUNICODE (4-byte len)
        n = int.from_bytes(data[i+1:i+5], 'little')
        s = data[i+5:i+5+n]
        try:
            k = s.decode('ascii')
            if k.startswith('_orig_mod.') or k.startswith('container') or k in ('epoch','model','val_acc','optimizer'):
                keys.append(k)
        except Exception:
            pass
        i += 5 + n
    elif data[i] == 0x58:  # BINUNICODE (4-byte len)
        n = int.from_bytes(data[i+1:i+5], 'little')
        s = data[i+5:i+5+n]
        try:
            k = s.decode('ascii')
            if k.startswith('_orig_mod.') or k.startswith('container') or k in ('epoch','model','val_acc','optimizer'):
                keys.append(k)
        except Exception:
            pass
        i += 5 + n
    else:
        i += 1
print("total keys captured:", len(keys))
for k in keys:
    print(k)
