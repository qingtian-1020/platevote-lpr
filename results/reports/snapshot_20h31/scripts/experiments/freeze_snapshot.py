#!/usr/bin/env python
"""冻结快照：在 src 冻结后、重跑开始前，记录源码/脚本的 sha256 并复制到 results/reports/snapshot_<tag>/。

用法：
    .venv/Scripts/python.exe scripts/experiments/freeze_snapshot.py --tag 20h40

产物：
    results/reports/snapshot_<tag>/manifest.json      # frozen_at、git head、src_sha256、脚本 sha256、mtime
    results/reports/snapshot_<tag>/src/*.py           # 冻结时的 src 副本
    results/reports/snapshot_<tag>/scripts/...        # 冻结时的实验/基准脚本副本
    results/reports/snapshot_<tag>/diagnostics/exp_det_recall_v2.py  # C2/C3/C4 诊断脚本副本
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "results" / "reports"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_head() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=10)
        return out.stdout.strip() if out.returncode == 0 else ""
    except Exception:
        return ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default=datetime.now().strftime("%Hh%M"), help="快照标签（默认当前 HHhMM）")
    ap.add_argument("--dir", default=None, help="快照目录（默认 results/reports/snapshot_<tag>）")
    args = ap.parse_args()

    snap = Path(args.dir) if args.dir else REPORTS / f"snapshot_{args.tag}"
    if snap.exists():
        print(f"[error] 快照目录已存在：{snap.relative_to(ROOT)}（不覆盖；换 --tag）")
        return 2
    (snap / "src").mkdir(parents=True)
    (snap / "scripts" / "experiments").mkdir(parents=True)
    (snap / "diagnostics").mkdir(parents=True)

    src_files = sorted((ROOT / "src").glob("*.py"))
    script_files = [ROOT / "scripts" / "run_experiments.py", ROOT / "scripts" / "benchmark.py"] + \
                   sorted((ROOT / "scripts" / "experiments").glob("*.py"))
    diag_files = [ROOT / "tools" / "tmp" / "exp_det_recall_v2.py"]

    manifest: dict = {
        "tag": args.tag,
        "frozen_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "snapshot_dir": str(snap.relative_to(ROOT)).replace("\\", "/"),
        "git_head": git_head(),
        "src_sha256": {},
        "src_mtime": {},
        "scripts_sha256": {},
        "diagnostics_sha256": {},
        "copied": [],
        "note": "冻结时 src/脚本的 sha256 与副本；重跑后由 rerun_health.py 对比 src 是否在冻结后被改动。",
    }
    for p in src_files:
        rel = p.relative_to(ROOT).as_posix()
        manifest["src_sha256"][rel] = sha256(p)
        manifest["src_mtime"][rel] = datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
        shutil.copy2(p, snap / "src" / p.name)
        manifest["copied"].append(rel)
    for p in script_files:
        if not p.exists():
            continue
        rel = p.relative_to(ROOT).as_posix()
        manifest["scripts_sha256"][rel] = sha256(p)
        dst = snap / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dst)
        manifest["copied"].append(rel)
    for p in diag_files:
        if not p.exists():
            continue
        rel = p.relative_to(ROOT).as_posix()
        manifest["diagnostics_sha256"][rel] = sha256(p)
        shutil.copy2(p, snap / "diagnostics" / p.name)
        manifest["copied"].append(rel)

    (snap / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[ok] 快照写入 {snap.relative_to(ROOT)}  frozen_at={manifest['frozen_at']}  git={manifest['git_head'][:10] or '—'}")
    print("     src_sha256:")
    for k, v in manifest["src_sha256"].items():
        print(f"       {Path(k).name:26s} {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
