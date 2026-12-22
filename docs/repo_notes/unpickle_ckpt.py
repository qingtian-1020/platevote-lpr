# -*- coding: utf-8 -*-
"""Torch-free checkpoint introspection: unpickle data.pkl with stubbed torch classes."""
import zipfile, pickle, io, sys, collections
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

class DummyTensor:
    def __init__(self, shape, dtype):
        self.shape = tuple(shape); self.dtype = dtype
    def __repr__(self):
        return f"Tensor(shape={self.shape}, dtype={self.dtype})"

def rebuild_tensor_v2(storage, storage_offset, size, stride, requires_grad=False, backward_hooks=None, metadata=None):
    return DummyTensor(size, getattr(storage, 'dtype', '?'))

def rebuild_tensor(storage, storage_offset, size, stride, requires_grad=False, backward_hooks=None):
    return DummyTensor(size, getattr(storage, 'dtype', '?'))

def rebuild_parameter(data, requires_grad=False, backward_hooks=None, state=None):
    return data

class StorageStub:
    def __init__(self, dtype): self.dtype = dtype
    def __repr__(self): return f"Storage({self.dtype})"

class Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == 'collections' and name == 'OrderedDict':
            return collections.OrderedDict
        if module == 'torch._utils' and name in ('_rebuild_tensor_v2',):
            return rebuild_tensor_v2
        if module == 'torch._utils' and name in ('_rebuild_tensor',):
            return rebuild_tensor
        if module == 'torch._utils' and name in ('_rebuild_parameter',):
            return rebuild_parameter
        if module == 'torch' and name.endswith('Storage'):
            return lambda *a, **k: StorageStub(name)
        if module == 'torch' and name in ('float32','float','int64','long','float16','bfloat16','bool','uint8'):
            return name
        if module == 'torch' and name == 'Size':
            return tuple
        if module == 'torch' and name == 'device':
            return lambda *a, **k: 'device'
        # for YOLO: ultralytics classes; return generic marker
        if module.startswith('ultralytics'):
            return type(name, (object,), {'__init__': lambda self, *a, **k: None})
        if module == 'torch.nn.modules' or module.startswith('torch.nn'):
            return type(name, (object,), {'__init__': lambda self, *a, **k: None})
        if module == 'builtins':
            return super().find_class(module, name)
        return type(name, (object,), {'__init__': lambda self, *a, **k: None})

    def persistent_load(self, pid):
        # ('storage', storage_type, key, location, numel)
        try:
            return StorageStub(str(pid[1]).split('.')[-1])
        except Exception:
            return StorageStub('?')

def load_pkl(path, entry='best/data.pkl'):
    with zipfile.ZipFile(path) as z:
        data = z.read(entry)
    return Unpickler(io.BytesIO(data)).load()

if __name__ == '__main__':
    base = r"D:\项目\数据结构-车牌识别\yolov11-lprnet-ccpd\inference\weights"
    lpr = load_pkl(base + r"\LPRnet.pt")
    print("LPRnet top-level:", type(lpr), list(lpr.keys()))
    print("epoch:", lpr.get('epoch'), "val_acc:", lpr.get('val_acc'))
    sd = lpr['model']
    print("state_dict entries:", len(sd))
    keys = list(sd.keys())
    print("first 6:", keys[:6], "last 8:", keys[-8:])
    for k in keys:
        if 'container' in k or k.endswith('backbone.22.weight') or k.endswith('backbone.22.bias') or k.endswith('backbone.0.weight') or k.endswith('backbone.17.weight') or k.endswith('backbone.20.weight'):
            print("  ", k, sd[k])
