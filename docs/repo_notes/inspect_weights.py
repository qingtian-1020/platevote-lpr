# -*- coding: utf-8 -*-
import zipfile, io, sys, re, pickletools, hashlib, os
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
base = r"D:\项目\数据结构-车牌识别\yolov11-lprnet-ccpd\inference\weights"
for name in ["LPRnet.pt", "yolov11-pose.pt"]:
    p = os.path.join(base, name)
    print("="*70)
    print(name, os.path.getsize(p), "bytes")
    with zipfile.ZipFile(p) as z:
        print("zip entries:", len(z.namelist()))
        for info in z.infolist():
            print(f"  {info.file_size:>10}  {info.filename}")
        # check archive comment / metadata
        if "data.pkl" in z.namelist():
            data = z.read("data.pkl")
            print("data.pkl size:", len(data))
            # print printable ascii runs
            runs = re.findall(rb"[ -~]{4,}", data)
            print("ascii strings (first 80):", [r.decode() for r in runs[:80]])
