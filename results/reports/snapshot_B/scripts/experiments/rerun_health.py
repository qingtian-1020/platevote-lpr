#!/usr/bin/env python
"""优化后最终重跑（final）的健康检查与完整性报告 → results/reports/rerun_health.json。

检查项：
  1) 原始产物 OOM 污染（check_health.scan，全部原始批次）；
  2) 重跑日志（tools/exp_final_rerun.log）中的 OOM 关键词行数；
  3) src 是否在冻结后被改动（对比 snapshot manifest 的 src_sha256）；
  4) 行数/状态/失败数：master 370 非盲行、exp12 pass1/pass2 各 400 行；
  5) exp12 pass1/pass2 wall 均值、结果 JSON 时间戳。

用法：
    .venv/Scripts/python.exe scripts/experiments/rerun_health.py --snapshot-dir results/reports/snapshot_20h40 \
        --started-at "2026-12-22 20:40:10" --log tools/exp_final_rerun.log
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = ROOT / "results" / "experiments"
REPORTS = ROOT / "results" / "reports"
OUT = REPORTS / "rerun_health.json"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot-dir", default="")
    ap.add_argument("--started-at", default="")
    ap.add_argument("--finished-at", default="")
    ap.add_argument("--log", default="tools/exp_final_rerun.log")
    args = ap.parse_args()

    from check_health import MEM_PATTERNS, RAW_FILES, scan  # 同目录

    issues: list[str] = []
    # 1) 原始产物 OOM 扫描
    oom_records = []
    for rel in RAW_FILES:
        p = EXP_DIR / rel
        if not p.exists():
            issues.append(f"缺少原始产物 {rel}")
            continue
        r = scan(p)
        if r["oom"]:
            oom_records.append({"file": r["file"], "oom": r["oom"], "ids": [h["id"] for h in r["hits"][:10]]})

    # 2) 重跑日志 OOM 关键词
    logp = ROOT / args.log
    log_hits = []
    log_txt = ""
    if logp.exists():
        log_txt = logp.read_text(encoding="utf-8", errors="replace")
        for ln in log_txt.replace("\r", "").splitlines():
            if MEM_PATTERNS.search(ln):
                log_hits.append(ln.strip()[:200])

    # 3) src 冻结后是否被改动
    snap_dirs = sorted(REPORTS.glob("snapshot_*/manifest.json"))
    snap_dir = args.snapshot_dir
    if snap_dir:
        man_path = ROOT / snap_dir / "manifest.json" if not Path(snap_dir).is_absolute() else Path(snap_dir) / "manifest.json"
    elif snap_dirs:
        man_path = snap_dirs[-1]
        snap_dir = str(man_path.parent.relative_to(ROOT)).replace("\\", "/")
    else:
        man_path = None
    src_status = {}
    src_unchanged = None
    if man_path and man_path.exists():
        man = json.loads(man_path.read_text(encoding="utf-8"))
        src_unchanged = True
        for rel, h in (man.get("src_sha256") or {}).items():
            p = ROOT / rel
            cur = sha256(p) if p.exists() else ""
            same = cur == h
            src_status[rel] = {"frozen": h, "current": cur, "same": same}
            if not same:
                src_unchanged = False
                issues.append(f"src 在冻结后被改动：{rel}")
    else:
        issues.append("未找到 snapshot manifest")

    # 4) 行数/状态/失败数
    def load_rows(rel: str) -> list[dict]:
        p = EXP_DIR / rel
        if not p.exists():
            return []
        d = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(d, dict):
            d = d.get("rows") or d.get("records") or []
        return d

    master = load_rows("master/per_sample.json")
    p1 = load_rows("exp12/pass1_per_sample.json")
    p2 = load_rows("exp12/pass2_per_sample.json")
    m_st = Counter(r.get("status") for r in master)
    p1_st = Counter(r.get("status") for r in p1)
    master_mis = [r["id"] for r in master if r.get("label_scope") == "mainland_truth" and str(r.get("whole_match")) == "0"]
    if len(master) != 370:
        issues.append(f"master 行数 {len(master)} != 370")
    if len(p1) != 400:
        issues.append(f"exp12 pass1 行数 {len(p1)} != 400")
    if len(p2) != 400:
        issues.append(f"exp12 pass2 行数 {len(p2)} != 400")

    def wall_mean(rows: list[dict]):
        xs = [float(r["wall_ms"]) for r in rows if r.get("wall_ms") not in (None, "")]
        return round(sum(xs) / len(xs), 2) if xs else None

    # 5) 结果 JSON 时间戳
    gen = {}
    for name in ("experiment_results.json", "channel_order_ablation.json", "before_after_optimization.json", "detection_diag_c2_c3_c4.json"):
        p = REPORTS / name
        if p.exists():
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                gen[name] = {"mtime": datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
                             "generated_at": d.get("generated_at") or (d.get("meta") or {}).get("generated_at")}
            except Exception as e:  # noqa: BLE001
                gen[name] = {"mtime": datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S"), "error": str(e)}
        else:
            issues.append(f"缺少 {name}")

    oom_count = len(oom_records) + len(log_hits)
    if oom_count:
        issues.append(f"OOM 关键词命中：原始产物 {len(oom_records)} 条 / 日志 {len(log_hits)} 条")
    if src_unchanged is False:
        issues.append("src 冻结后发生变化（重跑结果可能不是同一冻结版）")

    # 完成时间：优先 --finished-at，否则取最终重跑日志最后一条 DONE 行，再否则当前时间
    finished = args.finished_at
    if not finished and log_txt:
        m = re.findall(r"=== DONE ([0-9:]+)", log_txt)
        if m:
            finished = m[-1]
    if not finished:
        finished = datetime.now().strftime("%H:%M:%S")

    out = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "rerun_started_at": args.started_at or "—",
        "rerun_finished_at": finished,
        "snapshot_dir": (Path(snap_dir).name if snap_dir else ""),
        "snapshot_path": snap_dir,
        "oom_hits": oom_count,
        "oom_records": oom_records,
        "oom_log_hits": log_hits[:20],
        "src_unchanged_after_freeze": src_unchanged,
        "src": {Path(k).name: v["current"][:16] for k, v in src_status.items()},
        "src_sha256": {Path(k).name: v["current"] for k, v in src_status.items()},
        "master": {
            "n": len(master),
            "failed": m_st.get("failed", 0),
            "warning": m_st.get("warning", 0),
            "success": m_st.get("success", 0),
            "mainland_misrecognized": len(master_mis),
            "mainland_misrecognized_ids": master_mis,
        },
        "exp12": {
            "n": len(p1),
            "failed": p1_st.get("failed", 0),
            "warning": p1_st.get("warning", 0),
            "success": p1_st.get("success", 0),
            "pass2_n": len(p2),
            "pass1_wall_mean": wall_mean(p1),
            "pass2_wall_mean": wall_mean(p2),
        },
        "results": gen,
        "issues": issues,
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"[rerun_health] 写入 {OUT.relative_to(ROOT)}")
    print(f"  rerun: {out['rerun_started_at']} → {out['rerun_finished_at']}  snapshot={out['snapshot_path']}")
    print(f"  OOM: 产物 {len(oom_records)} 条 / 日志 {len(log_hits)} 条  (oom_hits={oom_count})")
    print(f"  src 冻结后未改: {src_unchanged}")
    print(f"  master: n={len(master)} status={dict(m_st)} 大陆整牌错={len(master_mis)}")
    print(f"  exp12: pass1 n={len(p1)} status={dict(p1_st)} wall={out['exp12']['pass1_wall_mean']}ms; pass2 n={len(p2)} wall={out['exp12']['pass2_wall_mean']}ms")
    if issues:
        print("  [issues]")
        for s in issues:
            print("   -", s)
    else:
        print("  [ok] 无异常")
    return 0 if not issues else 1


if __name__ == "__main__":
    raise SystemExit(main())
