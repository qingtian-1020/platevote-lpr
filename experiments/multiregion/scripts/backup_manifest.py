"""阶段 A：生成原始权重/数据集/代码/配置备份清单（只读，不修改任何原始文件）。

输出：
  experiments/multiregion/audit/backup_manifest.json
  experiments/multiregion/audit/backup_manifest.sha256.txt
"""
from __future__ import annotations
import hashlib, json, subprocess, sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "experiments" / "multiregion" / "audit"
OUT.mkdir(parents=True, exist_ok=True)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git(*args: str) -> str:
    try:
        return subprocess.check_output(["git", *args], cwd=str(ROOT), text=True, stderr=subprocess.STDOUT).strip()
    except Exception as exc:  # pragma: no cover
        return f"<ERR {exc}>"


def main() -> int:
    manifest = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "repo_root": str(ROOT),
        "git": {
            "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
            "commit": git("rev-parse", "HEAD"),
            "status_porcelain": git("status", "--porcelain=v1"),
            "branches": git("branch", "-a"),
        },
        "protected": {},
        "notes": [
            "原始权重 models/*.pt、原始数据集 dataset/**、原始代码 src/** gui/** scripts/**、配置 src/config.py 只读，不覆盖。",
            "所有新实验写入 experiments/multiregion/**、datasets/multiregion_v1/**、models/multiregion/**。",
            "test90 封存，只在模型冻结后最终评估一次。",
        ],
    }

    groups = {
        "weights": [ROOT / "models" / n for n in ("yolov11-pose.pt", "LPRnet.pt", "LPRnet_intl.pt")],
        "config_code": [ROOT / p for p in (
            "src/config.py", "src/detector.py", "src/pipeline.py", "src/phase6_profiles.py",
            "src/plate_validator.py", "src/scan_candidates.py", "gui/main.py", "gui/worker.py",
        )],
        "dataset_meta": [ROOT / "dataset" / p for p in (
            "annotations/ground_truth.csv", "annotations/dataset_stats.json",
            "manifest.csv", "manifest.json", "splits.json", "README.md",
        )],
    }
    lines = []
    for gname, paths in groups.items():
        items = []
        for p in paths:
            if not p.is_file():
                items.append({"path": str(p.relative_to(ROOT)), "missing": True})
                continue
            h = sha256_file(p)
            items.append({"path": str(p.relative_to(ROOT)), "size": p.stat().st_size, "sha256": h})
            lines.append(f"{h}  {p.relative_to(ROOT)}")
        manifest["protected"][gname] = items

    # 数据集全部 400 张图片（只记录哈希，不复制）
    ds = []
    for p in sorted((ROOT / "dataset").rglob("*")):
        if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png"):
            h = sha256_file(p)
            ds.append({"path": str(p.relative_to(ROOT)), "size": p.stat().st_size, "sha256": h})
            lines.append(f"{h}  {p.relative_to(ROOT)}")
    manifest["protected"]["dataset_images"] = ds

    (OUT / "backup_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    (OUT / "backup_manifest.sha256.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({
        "branch": manifest["git"]["branch"], "commit": manifest["git"]["commit"],
        "weights": len(manifest["protected"]["weights"]), "code": len(manifest["protected"]["config_code"]),
        "dataset_images": len(ds), "out": str(OUT),
    }, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())