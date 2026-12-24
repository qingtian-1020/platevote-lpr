#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""只读车牌识别基线评估脚本。

口径约定（与 gui/records.py 的 AccuracyStats / compute_accuracy 一致）：
- 真值只取 dataset/annotations/ground_truth.csv 中 label_level=reliable 的样本；
  none（无效）与 weak（外国车牌参考文本）不参与整牌/字符准确率分母。
- 整牌准确率 = 自动识别号码（归一化后）与可靠真值完全一致的唯一图片数 / 可靠真值图片数。
- 字符准确率 = 按位对齐命中字符数 / 可靠真值字符总数。
- 自动覆盖率 = raw_status=success 的唯一图片数 / 当前范围全部唯一图片数。
- 自动成功准确率 = 自动成功且整牌正确 / 有可靠真值的自动成功图片数。
- 错误自动成功率 = 自动成功但整牌错误 / 有可靠真值的自动成功图片数。
- 待复核率 = effective_status=pending 的唯一图片数 / 当前范围全部唯一图片数。
- 耗时：total_inference_time_ms（推理耗时），另外记录 wall_time_ms。

数据来源：
1. 默认扫描 results/predictions/batch_*，每张图片取时间戳最新的缓存 result_meta.json；
2. 对没有缓存的 GT 图片（当前为开发测试集的 70 张车牌照片），用当前 pipeline
   现场推理（不保存图片、不改阈值/权重/训练数据），用于补全 400 张全量视图。
3. 本脚本不写入 GT、不改模型、不删除任何历史文件。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gui.records import (  # noqa: E402
    compute_accuracy,
    load_ground_truth,
    normalize_plate_for_compare,
    record_from_result,
)

GT_CSV = ROOT / "dataset" / "annotations" / "ground_truth.csv"
PRED_DIR = ROOT / "results" / "predictions"
DEFAULT_JSON = ROOT / "results" / "reports" / "accuracy_metrics_audit.json"
DEFAULT_MD = ROOT / "docs" / "accuracy_metrics_audit.md"


def pct(numer: int, denom: int) -> float | None:
    return round(numer / denom, 6) if denom else None


def percentile(sorted_values: list[float], p: float) -> float | None:
    if not sorted_values:
        return None
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    rank = (len(sorted_values) - 1) * (p / 100.0)
    lo = int(math.floor(rank))
    hi = min(lo + 1, len(sorted_values) - 1)
    return float(sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (rank - lo))


def load_gt_rows() -> list[dict[str, str]]:
    with GT_CSV.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def batch_timestamp(name: str) -> str:
    m = re.search(r"(\d{8}_\d{6})", name)
    return m.group(1) if m else "00000000_000000"


def collect_cached_predictions() -> dict[str, dict[str, Any]]:
    """返回 stem -> {meta, batch_id, meta_path}，同图取最新批次（按批次时间戳）。"""
    chosen: dict[str, dict[str, Any]] = {}
    if not PRED_DIR.is_dir():
        return chosen
    batches = sorted(
        [p for p in PRED_DIR.iterdir() if p.is_dir() and p.name.startswith("batch_")],
        key=lambda p: (batch_timestamp(p.name), p.name),
    )
    for batch_dir in batches:
        for sub in sorted(batch_dir.iterdir()):
            if not sub.is_dir():
                continue
            meta_path = sub / "result_meta.json"
            if not meta_path.is_file():
                continue
            stem = sub.name.split("_", 1)[1] if "_" in sub.name else sub.name
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                continue
            chosen[stem] = {
                "meta": meta,
                "batch_id": batch_dir.name,
                "meta_path": str(meta_path),
                "batch_ts": batch_timestamp(batch_dir.name),
            }
    return chosen


def predict_live(image_path: Path, pipeline) -> dict[str, Any]:
    return pipeline.recognize_vehicle(
        str(image_path),
        enable_enhancement=True,
        enhancement_mode="adaptive",
        region_hint=None,
        save_prediction=False,
        return_images=False,
    )


def build_records(
    gt_rows: list[dict[str, str]],
    cached: dict[str, dict[str, Any]],
    *,
    allow_live: bool,
) -> tuple[list[Any], dict[str, dict[str, Any]], dict[str, Any]]:
    """构造与 GUI 同源的 HistoryRecord 列表，返回 (records, source_info, meta)。"""
    records = []
    source_info: dict[str, dict[str, Any]] = {}
    live_stems: list[str] = []
    pipeline = None
    missing_images: list[str] = []

    for idx, row in enumerate(gt_rows, start=1):
        filename = row["filename"].strip()
        stem = Path(filename).stem
        rel_path = row.get("rel_path", "").strip()
        image_path = ROOT / "dataset" / rel_path
        if stem in cached:
            item = cached[stem]
            meta = dict(item["meta"])
            # 缓存中 image_path 可能是 null，补上本地路径用于图片身份/文件名
            if not meta.get("image_path"):
                meta["image_path"] = str(image_path)
            rec = record_from_result(meta, idx, batch_id=item["batch_id"])
            rec.filename = filename
            source_info[filename] = {
                "source": "cache",
                "batch_id": item["batch_id"],
                "meta_path": item["meta_path"],
            }
            records.append(rec)
            continue

        if not allow_live:
            missing_images.append(filename)
            continue
        if not image_path.is_file():
            missing_images.append(filename)
            continue
        if pipeline is None:
            from src.pipeline import PlateRecognitionPipeline

            pipeline = PlateRecognitionPipeline()
            if not pipeline._loaded:
                pipeline.load()
        result = predict_live(image_path, pipeline)
        result["image_path"] = str(image_path)
        rec = record_from_result(result, idx, batch_id="live_audit_20261224")
        rec.filename = filename
        live_stems.append(filename)
        source_info[filename] = {
            "source": "live_pipeline",
            "batch_id": "live_audit_20261224",
            "meta_path": None,
        }
        records.append(rec)

    info = {
        "cached_records": sum(1 for v in source_info.values() if v["source"] == "cache"),
        "live_records": len(live_stems),
        "live_filenames": live_stems,
        "missing_filenames": missing_images,
        "batches_used": sorted({v["batch_id"] for v in source_info.values() if v["batch_id"]}),
    }
    return records, source_info, info


def metric_block(records: list[Any], gt_map: dict[str, str]) -> dict[str, Any]:
    stats = compute_accuracy(records, gt_map)
    return stats.to_dict()


def character_analysis(
    records: list[Any],
    gt_map: dict[str, str],
    source_info: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    confusion: dict[str, Counter] = defaultdict(Counter)
    pairs: Counter = Counter()
    aligned_total = 0
    aligned_correct = 0
    gt_len_total = 0
    length_mismatch = []
    for rec in records:
        gt = gt_map.get(Path(rec.filename).name)
        if not gt:
            continue
        auto = normalize_plate_for_compare(rec.auto_plate)
        gt_len_total += len(gt)
        if len(auto) != len(gt):
            length_mismatch.append(
                {
                    "filename": rec.filename,
                    "gt": gt,
                    "auto": auto,
                    "gt_len": len(gt),
                    "auto_len": len(auto),
                    "split": source_info.get(rec.filename, {}).get("split", ""),
                }
            )
        for gc, ac in zip(gt, auto):
            aligned_total += 1
            if gc == ac:
                aligned_correct += 1
            else:
                confusion[gc][ac] += 1
                pairs[f"{gc}->{ac}"] += 1

    focus = ["0->O", "O->0", "0->U", "U->0", "8->B", "B->8", "1->I", "I->1", "5->S", "S->5", "2->Z", "Z->2"]
    return {
        "gt_char_total": gt_len_total,
        "aligned_positions": aligned_total,
        "aligned_correct": aligned_correct,
        "char_accuracy_aligned": pct(aligned_correct, aligned_total),
        "focus_confusions": {k: int(pairs.get(k, 0)) for k in focus},
        "top_confusion_pairs": [
            {"pair": k, "count": v} for k, v in pairs.most_common(30)
        ],
        "confusion_matrix": {
            gc: {ac: n for ac, n in counter.most_common()} for gc, counter in sorted(confusion.items())
        },
        "length_mismatch_count": len(length_mismatch),
        "length_mismatch": length_mismatch,
    }


def error_position_text(gt: str, auto: str) -> list[dict[str, Any]]:
    out = []
    for i, (g, a) in enumerate(zip(gt, auto)):
        if g != a:
            out.append({"index": i, "gt": g, "auto": a})
    return out


def scope_metrics(
    records: list[Any],
    gt_map: dict[str, str],
    source_info: dict[str, dict[str, Any]],
    split_by_filename: dict[str, str],
) -> dict[str, Any]:
    block = metric_block(records, gt_map)
    # 统计状态与错误样本
    pending_samples = []
    failed_samples = []
    error_samples = []
    auto_success_error_samples = []
    for rec in records:
        fn = Path(rec.filename).name
        gt = gt_map.get(fn)
        src = source_info.get(fn, {})
        base = {
            "filename": fn,
            "id": src.get("id", ""),
            "split": split_by_filename.get(fn, ""),
            "cat_code": src.get("cat_code", ""),
            "cat_name": src.get("cat_name", ""),
            "auto": rec.auto_plate,
            "raw_plate": str((rec.result or {}).get("raw_plate_text") or ""),
            "status": rec.raw_status,
            "effective_status": rec.effective_status,
            "review_state": rec.review_state,
            "total_ms": rec.total_ms,
            "wall_ms": rec.wall_ms,
            "source": src.get("source", ""),
            "batch_id": src.get("batch_id", ""),
        }
        if rec.effective_status == "pending":
            pending_samples.append(dict(base, gt=gt or ""))
        if rec.raw_status == "failed":
            failed_samples.append(dict(base, gt=gt or ""))
        if gt is not None:
            auto_norm = normalize_plate_for_compare(rec.auto_plate)
            if auto_norm != gt:
                detail = {
                    **base,
                    "gt": gt,
                    "auto_norm": auto_norm,
                    "char_errors": error_position_text(gt, auto_norm),
                    "length_mismatch": len(auto_norm) != len(gt),
                }
                error_samples.append(detail)
                if rec.raw_status == "success":
                    auto_success_error_samples.append(detail)
    block["error_samples"] = error_samples
    block["auto_success_error_samples"] = auto_success_error_samples
    block["pending_samples"] = pending_samples
    block["failed_samples"] = failed_samples
    return block


def group_metrics(
    records: list[Any],
    gt_map: dict[str, str],
    key_fn,
) -> dict[str, Any]:
    groups: dict[str, list[Any]] = defaultdict(list)
    for rec in records:
        groups[str(key_fn(rec))].append(rec)
    out = {}
    for key in sorted(groups):
        st = compute_accuracy(groups[key], gt_map).to_dict()
        st["sample_count"] = len(groups[key])
        out[key] = st
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="只读车牌识别基线评估")
    parser.add_argument("--output", default=str(DEFAULT_JSON))
    parser.add_argument("--markdown", default=str(DEFAULT_MD))
    parser.add_argument("--no-live", action="store_true", help="不现场推理缺失缓存，仅评估已有缓存")
    parser.add_argument("--limit", type=int, default=0, help="调试用：仅评估前 N 张 GT")
    args = parser.parse_args()

    gt_rows = load_gt_rows()
    if args.limit:
        gt_rows = gt_rows[: args.limit]
    gt_map = load_ground_truth()
    if args.limit:
        allowed = {Path(r["filename"]).stem for r in gt_rows}
        gt_map = {k: v for k, v in gt_map.items() if Path(k).stem in allowed}

    cached = collect_cached_predictions()
    records, source_info, source_meta = build_records(gt_rows, cached, allow_live=not args.no_live)
    if args.limit:
        # 过滤 gt_map 时 source_meta 可能仍包含其它，保持记录集一致即可
        pass

    row_by_filename = {r["filename"].strip(): r for r in gt_rows}
    for row in gt_rows:
        fn = row["filename"].strip()
        source_info.setdefault(fn, {}).update(
            {
                "id": row.get("id", ""),
                "split": row.get("split", ""),
                "eval_split": row.get("eval_split", ""),
                "cat_code": row.get("cat_code", ""),
                "cat_name": row.get("cat_name", ""),
                "label_level": row.get("label_level", ""),
                "gt": row.get("plate_text", ""),
            }
        )
    split_by_filename = {r["filename"].strip(): r.get("split", "") for r in gt_rows}

    # metadata snapshot
    gt_sha = hashlib.sha256(GT_CSV.read_bytes()).hexdigest()
    label_counts = Counter(r.get("label_level", "") for r in gt_rows)
    split_counts = Counter(r.get("split", "") for r in gt_rows)
    split_label_counts = Counter((r.get("split", ""), r.get("label_level", "")) for r in gt_rows)

    # ---------- 全量（400 张 GT 中已评估的图片） ----------
    all_eval = scope_metrics(records, gt_map, source_info, split_by_filename)
    by_split = {}
    for split in sorted(split_counts):
        split_recs = [r for r in records if split_by_filename.get(Path(r.filename).name) == split]
        by_split[split] = metric_block(split_recs, gt_map)
    by_category = group_metrics(
        records,
        gt_map,
        lambda r: f"{source_info.get(Path(r.filename).name, {}).get('cat_code', '?')} {source_info.get(Path(r.filename).name, {}).get('cat_name', '')}".strip(),
    )
    by_type = group_metrics(records, gt_map, lambda r: Path(r.filename).name[:1])
    char_info = character_analysis(records, gt_map, source_info)

    # 按 quality.level（图像条件辅助）分类
    def quality_level(rec):
        q = (rec.result or {}).get("quality") or {}
        return q.get("level") or "unknown"

    by_quality = group_metrics(records, gt_map, quality_level)
    by_enhancement = group_metrics(records, gt_map, lambda r: r.enhancement_mode or "unknown")

    # 耗时明细
    per_image_timings = []
    for rec in records:
        fn = Path(rec.filename).name
        src = source_info.get(fn, {})
        per_image_timings.append(
            {
                "filename": fn,
                "id": src.get("id", ""),
                "split": src.get("split", ""),
                "cat_code": src.get("cat_code", ""),
                "label_level": src.get("label_level", ""),
                "status": rec.raw_status,
                "auto": rec.auto_plate,
                "total_inference_time_ms": rec.total_ms,
                "wall_time_ms": rec.wall_ms,
                "detection_time_ms": rec.detect_ms,
                "perspective_time_ms": rec.perspective_ms,
                "enhancement_time_ms": rec.enhancement_ms,
                "recognition_time_ms": rec.recognition_ms,
                "quality_time_ms": rec.quality_ms,
                "enhancement_mode": rec.enhancement_mode,
                "source": src.get("source", ""),
                "batch_id": src.get("batch_id", ""),
            }
        )

    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "scope_note": (
            "只读基线评估：真值来自 dataset/annotations/ground_truth.csv，"
            "仅 label_level=reliable 的样本计入整牌/字符/自动成功准确率；"
            "缓存预测取 results/predictions/batch_* 每图最新批次，缺失图片由当前 pipeline 现场推理补齐（不保存图片）。"
        ),
        "ground_truth": {
            "path": str(GT_CSV.relative_to(ROOT)),
            "sha256": gt_sha,
            "total_rows": len(gt_rows),
            "label_counts": dict(label_counts),
            "split_counts": dict(split_counts),
            "split_label_counts": {f"{k[0]}|{k[1]}": v for k, v in sorted(split_label_counts.items())},
        },
        "sources": source_meta,
        "metrics": all_eval,
        "by_split": by_split,
        "by_category": by_category,
        "by_image_type_prefix": by_type,
        "by_quality_level": by_quality,
        "by_enhancement_mode": by_enhancement,
        "character_analysis": char_info,
        "per_image_timings": per_image_timings,
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    write_markdown(Path(args.markdown), report)
    print(f"wrote {out_path} ({len(records)} records) and {args.markdown}")
    m = report["metrics"]
    print(
        "plate_acc={:.4f} char_acc={:.4f} auto_cov={:.4f} auto_success_acc={:.4f} "
        "false_auto_success={:.4f} pending_rate={:.4f}".format(
            m.get("plate_accuracy") or 0.0,
            m.get("char_accuracy") or 0.0,
            m.get("auto_coverage") or 0.0,
            m.get("auto_success_accuracy") or 0.0,
            m.get("false_auto_success_rate") or 0.0,
            m.get("pending_rate") or 0.0,
        )
    )
    return 0


def fmt_pct(v: float | None) -> str:
    return "—" if v is None else f"{v * 100:.1f}%"


def write_markdown(path: Path, report: dict[str, Any]) -> None:
    m = report["metrics"]
    gt = report["ground_truth"]
    char = report["character_analysis"]
    lines: list[str] = []
    lines.append("# 车牌识别统计体系与准确率基线审计（只读）")
    lines.append("")
    lines.append(f"生成时间：{report['generated_at']}")
    lines.append("")
    lines.append("## 1. 审计范围与只读约束")
    lines.append("")
    lines.append(f"- 真值文件：`{gt['path']}`，SHA-256 `{gt['sha256']}`。")
    lines.append(
        f"- GT 共 {gt['total_rows']} 条：reliable {gt['label_counts'].get('reliable', 0)} 条、"
        f"weak {gt['label_counts'].get('weak', 0)} 条、none {gt['label_counts'].get('none', 0)} 条。"
    )
    lines.append(
        "- 仅 `label_level=reliable` 进入整牌/字符/自动成功准确率分母；none/weak 仅计入覆盖率、待复核率的总图片数，不会算对也不算错。"
    )
    lines.append(
        "- 缓存预测覆盖 330 张（开发测试车辆 210 + 独立测试 90 + 最终盲测 30）；"
        f"另外现场推理补齐 {report['sources'].get('live_records', 0)} 张开发测试车牌照片，"
        "不保存图片、不改阈值/权重/E1/CTC/训练数据。"
    )
    lines.append(f"- 使用缓存批次：{', '.join(report['sources'].get('batches_used', []))}。")
    lines.append("")
    lines.append("## 2. 修改前问题定位（只读核对）")
    lines.append("")
    lines.append("1. `gui/main.py` 的 `_append_record()` 只追加记录，旧批量结果与新批量结果混在同一列表；同一张图重复识别会被重复计数。")
    lines.append("2. `_update_counters()` / `compute_accuracy()` 之前直接对全量记录计算，正确率分母包含历史重复版本，导致 185 条记录中 90 张本批图片被重复污染。")
    lines.append("3. 复核队列按文件名遇到同图多条记录缺少版本关联，存在同一识别结果重复生成任务的风险。")
    lines.append("4. 旧批次切换只有「全部」，无法单独查看 batch_id；顶部徽章、底部汇总、复核队列的统计范围没有显式区分。")
    lines.append("")
    lines.append("迁移风险：当前 GUI 记录仅保存在内存中，没有写入磁盘历史库，因此本次不需要破坏性数据迁移；已有 `results/review_audit/review_history.jsonl` 原样保留。")
    lines.append("")
    lines.append("## 3. 修复后口径")
    lines.append("")
    lines.append("- 图片身份：规范化绝对路径 + 文件 SHA-256（`image_identity_of`）；同内容不同路径视为同一张图片，不重复计入图片数量。")
    lines.append("- 批次身份：每条记录保留 `batch_id`；下拉框包含「全部 · 最新 N 张」「全部记录（含历史版本）· M 条」以及各独立批次。")
    lines.append("- 识别版本：同一张图重复识别保留新版本，旧版本标记为「历史」仍可追溯，但默认所有统计/复核队列只取每张图最新版本。")
    lines.append("- 统计范围：顶部徽章、底部汇总、正确率 tooltip、复核队列统一使用同一个去重后的范围；全部/批次/含历史追溯视图口径明确。")
    lines.append("- 自动结果与人工修正分离：`auto_plate` 保持模型/规则自动结果，人工复核只改 `final_plate` 并记录审计，不冒充自动结果。")
    lines.append("")
    lines.append("## 4. 本次基线指标（全量已评估图片）")
    lines.append("")
    lines.append(f"评估唯一图片：{m.get('total_images', 0)} 张；可靠真值：{m.get('known_gt', 0)} 张；自动成功：{m.get('auto_success_total', 0)} 张。")
    lines.append("")
    lines.append("| 指标 | 数值 | 分子/分母 |")
    lines.append("|---|---|---|")
    lines.append(f"| 整牌准确率 | {fmt_pct(m.get('plate_accuracy'))} | {m.get('auto_correct', 0)}/{m.get('known_gt', 0)} |")
    lines.append(f"| 字符准确率 | {fmt_pct(m.get('char_accuracy'))} | {m.get('char_correct', 0)}/{m.get('char_total', 0)} |")
    lines.append(f"| 自动覆盖率 | {fmt_pct(m.get('auto_coverage'))} | {m.get('auto_success_total', 0)}/{m.get('total_images', 0)} |")
    lines.append(f"| 自动成功准确率 | {fmt_pct(m.get('auto_success_accuracy'))} | {m.get('auto_success_correct', 0)}/{m.get('auto_success_known', 0)} |")
    lines.append(f"| 错误自动成功率 | {fmt_pct(m.get('false_auto_success_rate'))} | {m.get('auto_success_known', 0) - m.get('auto_success_correct', 0)}/{m.get('auto_success_known', 0)} |")
    lines.append(f"| 待复核率 | {fmt_pct(m.get('pending_rate'))} | {m.get('pending', 0)}/{m.get('total_images', 0)} |")
    lines.append(f"| 平均推理耗时 | {m.get('timing_mean_ms') or 0:.2f} ms | — |")
    lines.append(f"| P95 推理耗时 | {m.get('timing_p95_ms') or 0:.2f} ms | — |")
    lines.append(f"| P99 推理耗时 | {m.get('timing_p99_ms') or 0:.2f} ms | — |")
    lines.append("")
    lines.append("### 分数据集")
    lines.append("")
    lines.append("| 数据集 | 图片数 | 可靠GT | 整牌准确率 | 字符准确率 | 自动覆盖率 | 自动成功准确率 | 待复核率 | 均值/ P95/ P99 (ms) |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for split, b in report["by_split"].items():
        lines.append(
            f"| {split} | {b.get('total_images', 0)} | {b.get('known_gt', 0)} | {fmt_pct(b.get('plate_accuracy'))} | "
            f"{fmt_pct(b.get('char_accuracy'))} | {fmt_pct(b.get('auto_coverage'))} | {fmt_pct(b.get('auto_success_accuracy'))} | "
            f"{fmt_pct(b.get('pending_rate'))} | {b.get('timing_mean_ms') or 0:.1f} / {b.get('timing_p95_ms') or 0:.1f} / {b.get('timing_p99_ms') or 0:.1f} |"
        )
    lines.append("")
    lines.append("### 按图像条件分类")
    lines.append("")
    lines.append("| 类别 | 图片数 | 可靠GT | 整牌准确率 | 字符准确率 | 自动覆盖率 | 待复核率 |")
    lines.append("|---|---|---|---|---|---|---|")
    for cat, b in report["by_category"].items():
        lines.append(
            f"| {cat} | {b.get('total_images', 0)} | {b.get('known_gt', 0)} | {fmt_pct(b.get('plate_accuracy'))} | "
            f"{fmt_pct(b.get('char_accuracy'))} | {fmt_pct(b.get('auto_coverage'))} | {fmt_pct(b.get('pending_rate'))} |"
        )
    lines.append("")
    lines.append("### 按质量等级 / 增强模式")
    lines.append("")
    lines.append("| 分组 | 图片数 | 可靠GT | 整牌准确率 | 自动覆盖率 |")
    lines.append("|---|---|---|---|---|")
    for level, b in report["by_quality_level"].items():
        lines.append(f"| quality={level} | {b.get('sample_count', b.get('total_images', 0))} | {b.get('known_gt', 0)} | {fmt_pct(b.get('plate_accuracy'))} | {fmt_pct(b.get('auto_coverage'))} |")
    for mode, b in report["by_enhancement_mode"].items():
        lines.append(f"| enhancement={mode} | {b.get('sample_count', b.get('total_images', 0))} | {b.get('known_gt', 0)} | {fmt_pct(b.get('plate_accuracy'))} | {fmt_pct(b.get('auto_coverage'))} |")
    lines.append("")
    lines.append("## 5. 字符混淆分析")
    lines.append("")
    lines.append("重点混淆对（按位对齐，前者为 GT 字符，后者为自动识别字符）：")
    lines.append("")
    lines.append("| 混淆对 | 次数 |")
    lines.append("|---|---|")
    for pair, count in char["focus_confusions"].items():
        lines.append(f"| {pair} | {count} |")
    lines.append("")
    lines.append("出现最多的混淆对（Top 20）：")
    lines.append("")
    lines.append("| 混淆对 | 次数 |")
    lines.append("|---|---|")
    for item in char["top_confusion_pairs"][:20]:
        lines.append(f"| {item['pair']} | {item['count']} |")
    lines.append("")
    lines.append(f"长度不一致样本：{char['length_mismatch_count']} 张（详见 JSON `character_analysis.length_mismatch`）。")
    lines.append("")
    lines.append("## 6. 错误样本清单摘要")
    lines.append("")
    errs = m.get("error_samples", [])
    auto_errs = m.get("auto_success_error_samples", [])
    lines.append(f"- 可靠 GT 中整牌错误共 {len(errs)} 张；其中自动成功但错误 {len(auto_errs)} 张（危险错误，不应被算作自动成功正确）。")
    lines.append(f"- 待复核样本 {len(m.get('pending_samples', []))} 张；失败样本 {len(m.get('failed_samples', []))} 张。")
    lines.append("")
    lines.append("自动成功但整牌错误的样本（按数据集）：")
    lines.append("")
    lines.append("| 文件名 | 数据集 | GT | 自动识别 | 错误位置 |")
    lines.append("|---|---|---|---|---|")
    for item in auto_errs[:60]:
        err_pos = ", ".join(f"#{e['index'] + 1}:{e['gt']}→{e['auto']}" for e in item["char_errors"])
        lines.append(f"| {item['filename']} | {item['split']} | {item['gt']} | {item['auto']} | {err_pos or '长度不同'} |")
    if len(auto_errs) > 60:
        lines.append(f"| … 其余 {len(auto_errs) - 60} 条见 JSON | | | | |")
    lines.append("")
    lines.append("## 7. 修改前后对照")
    lines.append("")
    lines.append("| 场景 | 修改前 | 修改后 |")
    lines.append("|---|---|---|")
    lines.append("| 同一 90 张跑两遍记录数 | 列表 180 条，顶部/底部按 180 条计数 | 历史保留 180 条可追溯；「全部 · 最新」只按 90 张唯一图片统计，另提供「全部记录（含历史版本）」视图 |")
    lines.append("| 正确率分母 | 180 条都进入分母，重复图翻倍污染 | 每张图只取最新版本，分母 90 张（其中仅 reliable 计准确率） |")
    lines.append("| 复核队列 | 同图重复历史可能重复生成任务 | 队列按最新版本关联，历史版本映射到同图最新版 |")
    lines.append("| 批次筛选 | 只有「全部」或清空历史 | 保留历史，下拉选择批次 / 全部最新 / 全部含历史，批次间统计独立 |")
    lines.append("| 旧界面截图（180 条重复污染） | 记录 185 条，显示 成功29/待复核149/失败4，正确率 79.4%（104/131） | 新口径按唯一图片与可靠 GT 分母统计，重复历史不再进入分母 |")
    lines.append("")
    lines.append("## 8. 结论与下一步建议")
    lines.append("")
    lines.append("- 统计口径已统一为图片身份 + batch_id + 识别版本；同一图片多版本不会污染当前批次准确率，旧记录保留可追溯。")
    lines.append("- 当前基线首要提升方向仍是整牌准确率和自动覆盖率，而不是单纯压低待复核数量；错误自动成功率高的字符混淆应优先针对处理，但不能用全局硬替换（例如把 U 强改 0）。")
    lines.append("- 后续优化模型/滑窗时，应固定本报告的 GT SHA-256 与评估脚本，比较同口径指标变化。")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())