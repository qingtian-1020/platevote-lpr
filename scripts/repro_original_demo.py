"""复现原仓库 Demo（`inference/plate_recognition_pipeline_demo.py`）并记录结果。

用途：
    - 在修改/重写前先跑通原模型，得到「原仓库基线」文本与耗时；
    - 记录原 demo 的已知问题（默认权重路径错误、output_dir=None 时崩溃、cv2.imread 不支持
      中文路径、每次调用重复加载模型、增强不可关闭等）作为 `docs/repository_analysis.md`
      与 `docs/pipeline_test.md` 的实测证据。

做法：不修改原仓库任何文件，通过 importlib 加载原 demo 模块，显式传入仓库内真实权重路径；
输入图先复制为 ASCII 文件名（规避原 demo 的 cv2.imread 中文路径问题）。

运行：
    .venv\\Scripts\\python.exe scripts/repro_original_demo.py
    .venv\\Scripts\\python.exe scripts/repro_original_demo.py --n 5
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import json
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEMO_PATH = ROOT / "yolov11-lprnet-ccpd" / "inference" / "plate_recognition_pipeline_demo.py"
REPO_WEIGHTS = ROOT / "yolov11-lprnet-ccpd" / "inference" / "weights"
YOLO_W = REPO_WEIGHTS / "yolov11-pose.pt"
LPR_W = REPO_WEIGHTS / "LPRnet.pt"


def load_demo_module():
    spec = importlib.util.spec_from_file_location("orig_plate_demo", str(DEMO_PATH))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def pick_samples(n: int) -> list[Path]:
    """从 dataset/vehicles/dev 选前 n 张（排序稳定），优先正常光照 C1。"""
    dev = ROOT / "dataset" / "vehicles" / "dev"
    cands = sorted(dev.glob("*.jpg"))
    if not cands:
        # 兼容未整理前的位置
        cands = sorted((ROOT / "dataset" / "vehicles").rglob("*.jpg"))
    normal = [p for p in cands if "_c1_" in p.name]
    ordered = normal + [p for p in cands if p not in normal]
    return ordered[:n]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="复现原仓库 Demo")
    parser.add_argument("--n", type=int, default=5, help="测试样本数量")
    parser.add_argument("--out-dir", default=str(ROOT / "results" / "repo_repro"))
    args = parser.parse_args(argv)
    out_dir = Path(args.out_dir)
    in_dir = out_dir / "inputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    in_dir.mkdir(parents=True, exist_ok=True)

    demo = load_demo_module()
    report: dict = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "demo_path": str(DEMO_PATH),
        "default_yolo_path": demo.YOLO_MODEL_PATH,
        "default_lpr_path": demo.LPR_MODEL_PATH,
        "default_paths_exist": {
            "yolo": Path(demo.YOLO_MODEL_PATH).is_file(),
            "lpr": Path(demo.LPR_MODEL_PATH).is_file(),
        },
        "real_weights_exist": {"yolo": YOLO_W.is_file(), "lpr": LPR_W.is_file()},
        "bug_checks": {},
        "samples": [],
    }

    # ── Bug 检查 1：默认权重路径不存在 ──
    try:
        demo.run_pipeline(str(next(iter(in_dir.glob('*.jpg')), "no.jpg")))
        report["bug_checks"]["default_weights"] = {"crashed": False}
    except Exception as exc:
        report["bug_checks"]["default_weights"] = {"crashed": True, "error": f"{type(exc).__name__}: {exc}"}

    samples = pick_samples(args.n)
    if not samples:
        print("未找到样本图片（dataset/vehicles/dev 为空）", file=sys.stderr)
        return 2

    for idx, src in enumerate(samples, 1):
        ascii_path = in_dir / f"sample_{idx:02d}.jpg"
        shutil.copyfile(src, ascii_path)
        sample_out = out_dir / f"sample_{idx:02d}"
        sample_out.mkdir(parents=True, exist_ok=True)
        buf = io.StringIO()
        t0 = time.perf_counter()
        rec = {"source": str(src), "input_copy": str(ascii_path), "output_dir": str(sample_out)}
        try:
            with contextlib.redirect_stdout(buf):
                records = demo.run_pipeline(
                    str(ascii_path),
                    yolo_path=str(YOLO_W),
                    lpr_path=str(LPR_W),
                    output_dir=str(sample_out),
                )
            rec["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            rec["ok"] = True
            rec["num_plates"] = len(records)
            rec["plate_texts"] = [r["plate_text"] for r in records]
            rec["saved_files"] = sorted(p.name for p in sample_out.glob("*"))
        except Exception as exc:
            rec["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            rec["ok"] = False
            rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["stdout_tail"] = buf.getvalue().strip().splitlines()[-6:]
        report["samples"].append(rec)
        print(f"[{idx}/{len(samples)}] {src.name}: {rec.get('plate_texts', rec.get('error'))} ({rec['elapsed_ms']} ms)")

    # ── Bug 检查 2：output_dir=None 时 save_pipeline_images 崩溃 ──
    try:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            demo.run_pipeline(str(in_dir / "sample_01.jpg"), yolo_path=str(YOLO_W),
                              lpr_path=str(LPR_W), output_dir=None)
        report["bug_checks"]["output_dir_none"] = {"crashed": False}
    except Exception as exc:
        report["bug_checks"]["output_dir_none"] = {"crashed": True, "error": f"{type(exc).__name__}: {exc}"}

    # ── Bug 检查 3：cv2.imread 读取中文路径失败 ──
    cn_dir = out_dir / "中文目录"
    cn_dir.mkdir(exist_ok=True)
    cn_file = cn_dir / "测试车牌.jpg"
    shutil.copyfile(in_dir / "sample_01.jpg", cn_file)
    try:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            demo.run_pipeline(str(cn_file), yolo_path=str(YOLO_W),
                              lpr_path=str(LPR_W), output_dir=str(cn_dir / "out"))
        report["bug_checks"]["chinese_path"] = {"crashed": False}
    except Exception as exc:
        report["bug_checks"]["chinese_path"] = {"crashed": True, "error": f"{type(exc).__name__}: {exc}"}

    report_path = out_dir / "repro_results.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果已写入: {report_path}")
    print("bug_checks:", json.dumps(report["bug_checks"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
