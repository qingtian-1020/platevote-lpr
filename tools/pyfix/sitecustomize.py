"""Windows 沙箱下临时目录 0700 权限兼容补丁。

本机 DSH 文件沙箱中，Python 3.13 在 Windows 上用 mode=0o700 创建目录后，
该目录内无法再写入文件（PermissionError），导致 tempfile.mkdtemp / pip / ensurepip 失败。
此模块在解释器启动时自动加载（通过 PYTHONPATH 指向本目录），把 0o700 的目录创建请求
改为 0o777（沿用默认继承 ACL），仅影响 Windows，不改变其他行为。
"""
import os
import sys

if sys.platform == "win32":
    _orig_mkdir = os.mkdir
    _orig_makedirs = os.makedirs

    def _safe_mkdir(path, mode=0o777, *args, **kwargs):
        # 仅把过严的 0o700 放宽为 0o777；其它模式保持不变
        try:
            if mode is not None and (mode & 0o777) == 0o700:
                mode = 0o777
        except TypeError:
            pass
        return _orig_mkdir(path, mode, *args, **kwargs)

    def _safe_makedirs(name, mode=0o777, exist_ok=False):
        if mode is not None and (mode & 0o777) == 0o700:
            mode = 0o777
        return _orig_makedirs(name, mode=mode, exist_ok=exist_ok)

    os.mkdir = _safe_mkdir
    os.makedirs = _safe_makedirs
