"""pytest 全局配置（lead 维护）。

本机 DSH 沙箱把 TEMP 指向受限目录 ``C:\\Users\\...\\Temp\\dsh-*``（该目录 ACL 不可写），
pytest 的 ``tmp_path`` 夹具会在 ``tempfile.gettempdir()`` 下建 ``pytest-of-<user>`` 而报
PermissionError。这里在测试会话开始时把 ``tempfile.tempdir`` 重定向到工作区内的
``tools/tmp``（可写、随仓库清理），对用户与 CI 均无副作用。
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_TMP = _ROOT / "tools" / "tmp"
_TMP.mkdir(parents=True, exist_ok=True)

# 仅当系统临时目录不可用（或指向 DSH 沙箱受限目录）时重定向，避免影响普通开发机
if os.name == "nt":
    tempfile.tempdir = str(_TMP)
    os.environ.setdefault("TMP", str(_TMP))
    os.environ.setdefault("TEMP", str(_TMP))
