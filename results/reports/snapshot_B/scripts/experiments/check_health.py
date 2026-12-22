"""原始产物健康检查：扫描各 per_sample 文件，找出被内存不足（OOM）/页面文件不足污染的记录。

背景：本机物理内存 16GB，跑批量任务时若瞬时内存不足，OpenCV/numpy/PyTorch 会在个别样本上
抛 "Insufficient memory" / "Failed to allocate" / "Unable to allocate" / "not enough memory"，
结果被记录成 failed/error。这类行不是模型真实行为，**必须重跑该批**，不能计入指标。

用法：
    python scripts/experiments/check_health.py            # 扫描全部原始产物；有污染则 exit 1
    python scripts/experiments/check_health.py --file results/experiments/master/per_sample.json
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = ROOT / "results" / "experiments"

# 内存不足错误模式（大小写不敏感）；同时覆盖 error / warnings / issues 文本
MEM_PATTERNS = re.compile(
    r"Insufficient memory|Failed to allocate|Unable to allocate|not enough memory|"
    r"DefaultCPUAllocator|WinError 1455|页面文件|OutOfMemoryError|bad_alloc|cannot allocate memory",
    re.IGNORECASE,
)

# 需要检查的原始产物（相对 results/experiments）
RAW_FILES = [
    "detection/raw_detections.json",
    "master/per_sample.json",
    "ablation/per_sample.json",
    "exp10/mode_none_per_sample.json",
    "exp10/mode_legacy_fixed_per_sample.json",
    "exp11/gpu_per_sample.json",
    "exp11/cpu_per_sample.json",
    "exp12/pass1_per_sample.json",
    "exp12/pass2_per_sample.json",
]


def _load(path: Path) -> list[dict]:
    if path.suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data = data.get("rows") or data.get("records") or []
        return data
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def scan(path: Path) -> dict:
    rows = _load(path)
    hits: list[dict] = []
    for r in rows:
        if not isinstance(r, dict):
            continue
        text = " ".join(str(r.get(k) or "") for k in ("error", "warnings", "issues", "status"))
        if MEM_PATTERNS.search(text):
            hits.append({
                "id": r.get("id"),
                "cat_code": r.get("cat_code") or r.get("cat"),
                "status": r.get("status"),
                "error": (str(r.get("error") or "") or str(r.get("warnings") or ""))[:160],
            })
    return {"file": str(path.relative_to(ROOT)).replace("\\", "/"), "n": len(rows), "oom": len(hits), "hits": hits}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", action="append", default=None, help="只检查指定文件（可多次）")
    ap.add_argument("--json", action="store_true", help="输出 JSON")
    args = ap.parse_args()

    files = [Path(f) if Path(f).is_absolute() else ROOT / f for f in args.file] if args.file else [EXP_DIR / f for f in RAW_FILES]
    results = []
    for p in files:
        if not p.exists():
            results.append({"file": str(p.relative_to(ROOT)).replace("\\", "/"), "n": 0, "oom": 0, "missing": True, "hits": []})
            continue
        results.append(scan(p))

    bad = [r for r in results if r.get("oom")]
    if args.json:
        print(json.dumps({"ok": not bad, "files": results}, ensure_ascii=False, indent=1))
    else:
        for r in results:
            if r.get("missing"):
                print(f"[missing] {r['file']}")
            else:
                flag = "  <-- OOM 污染，需重跑" if r["oom"] else ""
                print(f"[{'FAIL' if r['oom'] else ' ok '}] {r['file']}: n={r['n']} oom={r['oom']}{flag}")
                for h in r["hits"][:8]:
                    print(f"        - {h['id']} ({h['cat_code']}, {h['status']}): {h['error']}")
                if r["oom"] > 8:
                    print(f"        ... 其余 {r['oom'] - 8} 条见 --json")
        print("结论：" + ("存在 OOM 污染，请重跑对应批次（不能计入指标）" if bad else "全部原始产物无 OOM 污染"))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
