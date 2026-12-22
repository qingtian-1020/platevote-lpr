#!/usr/bin/env python
"""智能车牌识别系统 —— 统一启动入口。

用法（在任意工作目录下均可执行）::

    python run.py                              # 启动桌面端
    python run.py --image a.jpg --image b.jpg  # 启动并预载图片队列
    python run.py --offscreen-smoke            # 运行 GUI 冒烟测试（offscreen，无需显示器）
    python run.py --offscreen-smoke --dev-batch # 冒烟 + 210 张 dev 批量耗时基准
                                               # （产物：results/gui_smoke/dev210_*、docs/figures/gui_batch_dev.png）

说明
----
* 项目根目录会被加入 ``sys.path``，因此不依赖当前工作目录，也不要求先 ``pip install -e .``。
* 本文件只做参数解析与转发，不直接接触推理逻辑；推理统一走 ``src.pipeline``。
* 真实推理依赖 ``.venv`` 中的 torch / opencv / PySide6 等；请使用项目虚拟环境运行::

      .venv/Scripts/python.exe run.py
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _resolve_image_args(images: list[str]) -> list[str]:
    """把 ``--image`` 参数解析为绝对路径（相对路径依次尝试 cwd 与项目根）。"""
    resolved: list[str] = []
    for raw in images or []:
        try:
            path = Path(str(raw)).expanduser()
        except Exception:
            continue
        candidates = [path] if path.is_absolute() else [Path.cwd() / path, ROOT / path]
        found = next((c for c in candidates if c.is_file()), None)
        if found is None:
            print(f"[warn] 未找到预载图片（已忽略）：{raw}", file=sys.stderr)
            continue
        full = str(found.resolve())
        if full not in resolved:
            resolved.append(full)
    return resolved


def _run_smoke(args: argparse.Namespace) -> int:
    """以 offscreen 平台运行 scripts/gui_smoke.py，透传超时 / 保留产物选项。"""
    script = ROOT / "scripts" / "gui_smoke.py"
    if not script.is_file():
        print(f"[error] 未找到冒烟脚本：{script}", file=sys.stderr)
        return 2
    cmd = [sys.executable, str(script)]
    if args.smoke_keep_artifacts:
        cmd.append("--keep-artifacts")
    if args.smoke_timeout is not None:
        cmd += ["--timeout", str(int(args.smoke_timeout))]
    if args.dev_batch:
        cmd.append("--dev-batch")
        if args.dev_batch_limit:
            cmd += ["--dev-batch-limit", str(int(args.dev_batch_limit))]
        if args.dev_batch_id and args.dev_batch_id != "batch_dev210":
            cmd += ["--dev-batch-id", str(args.dev_batch_id)]
        if args.dev_batch_timeout is not None:
            cmd += ["--dev-batch-timeout", str(int(args.dev_batch_timeout))]
    env = dict(os.environ)
    env.setdefault("QT_QPA_PLATFORM", "offscreen")
    env.setdefault("PYTHONIOENCODING", "utf-8")
    print(f"[run] 启动 GUI 冒烟测试：{' '.join(cmd)}", flush=True)
    return int(subprocess.call(cmd, cwd=str(ROOT), env=env))


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # 重定向到日志时避免中文乱码
        except Exception:  # pragma: no cover
            pass
    parser = argparse.ArgumentParser(
        prog="run.py",
        description="智能车牌识别系统：PySide6 桌面端 + YOLOv11-Pose 检测 + 透视矫正 + 质量感知增强 + LPRNet 识别",
    )
    parser.add_argument(
        "--image",
        action="append",
        default=[],
        metavar="PATH",
        help="启动时预载的车辆图片路径，可重复指定（如 --image a.jpg --image b.jpg）",
    )
    parser.add_argument(
        "--offscreen-smoke",
        action="store_true",
        help="在 QT_QPA_PLATFORM=offscreen 下运行 GUI 冒烟测试脚本并返回其退出码（等价于 scripts/gui_smoke.py）",
    )
    parser.add_argument(
        "--smoke-timeout",
        type=int,
        default=None,
        metavar="SECONDS",
        help="冒烟测试总超时秒数（默认 120，透传给 scripts/gui_smoke.py）",
    )
    parser.add_argument(
        "--smoke-keep-artifacts",
        action="store_true",
        help="冒烟测试跳过运行前清理：保留 results/gui_smoke/ 与既有截图（同名截图/CSV 仍会被覆盖；predictions 始终保留）",
    )
    parser.add_argument(
        "--dev-batch",
        action="store_true",
        help="210 张 dev 批量耗时基准（与 --offscreen-smoke 同用；该模式只跑批量基准、不跑主冒烟；产物 results/gui_smoke/dev210_*、docs/figures/gui_batch_dev.png）",
    )
    parser.add_argument(
        "--dev-batch-limit",
        type=int,
        default=0,
        metavar="N",
        help="--dev-batch 仅取前 N 张（0=全部 210 张）",
    )
    parser.add_argument(
        "--dev-batch-id",
        default="batch_dev210",
        metavar="PREFIX",
        help="--dev-batch 落盘批次 ID 前缀（默认 batch_dev210；落盘目录 results/predictions/<前缀>_<时间戳>）",
    )
    parser.add_argument(
        "--dev-batch-timeout",
        type=int,
        default=900,
        metavar="SECONDS",
        help="--dev-batch 等待批量完成的总超时秒数（默认 900）",
    )
    args, unknown = parser.parse_known_args(argv)

    # ---- 冒烟模式：子进程运行 scripts/gui_smoke.py --------------------------
    if args.offscreen_smoke:
        return _run_smoke(args)

    # ---- 正常桌面模式：交给 gui.main.main() --------------------------------
    preload = _resolve_image_args(list(args.image or []))
    try:
        from gui.main import main as gui_main
    except Exception as exc:  # noqa: BLE001 - 启动失败给出可读提示
        print(
            "[error] 无法导入桌面端模块（请确认已安装 PySide6 且使用项目 .venv 运行）："
            f"{type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return 1
    gui_argv = [sys.argv[0] if sys.argv else str(ROOT / "run.py")] + [a for a in unknown]
    try:
        return int(gui_main(gui_argv, images=preload) or 0)
    except Exception as exc:  # noqa: BLE001
        print(f"[error] 桌面端启动失败：{type(exc).__name__}: {exc}", file=sys.stderr)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
