"""汇总分析：读取各阶段产物，计算 exp01–exp12 指标，写出：
- results/experiments/expNN/metrics.json 与 per_sample.csv（逐图）
- results/reports/experiment_results.json（全部关键数字，机器可读）
- results/reports/channel_order_ablation.json（BGR vs RGB 消融结论，供 lead 决策）
- results/reports/analysis_summary.txt（运行摘要）

口径（docs/dataset_analysis.md §6.2）：
- 整牌/字符指标只在 label_scope == 'mainland_truth' 上计算；pred/gt 统一 normalize（大写、去空格/连字符）；
  failed 记为错误、不剔除；字符 micro = 1 - Σedit/Σlen(gt)，另报 macro、7/8 位分开、逐位。
- 检测：GT = bbox（has_bbox==1 且 bbox_space=='image'，221 行），IoU≥0.5 贪心匹配，单 GT/图；
  主口径 DET_CONF=0.25（top-1 与 all 候选两口径），附 0.10/0.50 与 IoU 0.3/0.7；failed 计 FN。
- 港澳/外国：不报识别准确率，只报地区判定/格式校验/待扩展标记率/参考一致率（探索性）。
- blind 30 行只取自 exp12 pass1（最终配置一次运行），不参与任何调参。
"""
from __future__ import annotations

import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.experiments import eval_lib as E  # noqa: E402

EXP_DIR = E.EXP_DIR
REPORT_DIR = E.REPORTS_DIR
TIMING_KEYS = ("total_ms", "detection_ms", "perspective_ms", "enhancement_ms",
               "recognition_ms", "quality_ms", "wall_ms")

GT: list[dict] = []
GT_BY_ID: dict[str, dict] = {}
FINAL: dict[str, dict] = {}
MASTER: dict[str, dict] = {}
PASS1: dict[str, dict] = {}
PASS2: dict[str, dict] = {}
ABL: dict[tuple[str, str], dict] = {}
EXP10: dict[str, dict[str, dict]] = {}
TIMING: dict[str, list[dict]] = {}
DET: dict[str, dict] = {}
SOURCES: dict = {}


# ══════════════════════════════════════════════════════════════
# 基础工具
# ══════════════════════════════════════════════════════════════
def _jload(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _exists(rel: str) -> bool:
    return (EXP_DIR / rel).exists()


def _stats(vals: list[float]) -> dict | None:
    vals = [float(v) for v in vals if v is not None]
    if not vals:
        return None
    n = len(vals)
    mean = sum(vals) / n
    std = math.sqrt(sum((v - mean) ** 2 for v in vals) / n)
    return {"n": n, "mean": round(mean, 2), "median": E._pct(vals, 0.5), "p95": E._pct(vals, 0.95),
            "max": round(max(vals), 2), "min": round(min(vals), 2), "std": round(std, 2)}


def split_recs(recs: list[dict], split: str) -> list[dict]:
    if split == "main":
        return [r for r in recs if r["eval_split"] in ("dev", "test")]
    return [r for r in recs if r["eval_split"] == split]


def rec_metrics(recs: list[dict], scope: str = "mainland_truth") -> dict:
    """整牌/字符指标（仅给定 label_scope 的行；其它行不计入也不剔除，只是不在该口径里）。"""
    sel = [r for r in recs if r.get("label_scope") == scope]
    return E.recognition_metrics(sel)


def compact_status(recs: list[dict]) -> dict:
    st = Counter(r.get("status", "?") for r in recs)
    return {"n": len(recs), "status": {k: st.get(k, 0) for k in ("success", "warning", "failed", "error")},
            "status_all": dict(st)}


def ref_metrics(recs: list[dict], scope: str) -> dict:
    """港澳/外国参考一致率（探索性，不是准确率）。"""
    sel = [r for r in recs if r.get("label_scope") == scope and r.get("ref_gt_len")]
    n = len(sel)
    if not n:
        return {"n": 0}
    match = sum(int(r.get("ref_match") or 0) for r in sel)
    ed = sum(int(r.get("ref_edit") or 0) for r in sel)
    chars = sum(int(r.get("ref_gt_len") or 0) for r in sel)
    return {"n": n, "ref_match": match, "ref_match_rate": round(match / n, 4),
            "ref_edit_sum": ed, "ref_gt_chars": chars,
            "ref_char_correct": chars - ed,
            "ref_char_match_rate": round(1 - ed / chars, 4) if chars else None}


def split_rec_block(recs: list[dict], scope: str = "mainland_truth") -> dict:
    return {sp: rec_metrics(split_recs(recs, sp), scope) for sp in ("dev", "test", "main", "blind")}


def split_status_block(recs: list[dict]) -> dict:
    return {sp: compact_status(split_recs(recs, sp)) for sp in ("dev", "test", "main", "blind")}


def crop_summary(recs: list[dict]) -> dict:
    return {
        "input_mode": dict(Counter(r.get("input_mode") or "?" for r in recs)),
        "plate_crop": dict(Counter(bool(r.get("plate_crop")) for r in recs)),
        "source_mode": dict(Counter(r.get("source_mode") or "?" for r in recs)),
        "rect_method": dict(Counter(r.get("rect_method") or "none" for r in recs)),
    }


def quality_summary(recs: list[dict]) -> dict:
    """原图/车牌质量分布与均值（增强前）。"""
    def mean_of(key):
        vals = [float(r[key]) for r in recs if r.get(key) is not None]
        return round(sum(vals) / len(vals), 3) if vals else None

    return {
        "n": len(recs),
        "quality_levels": dict(Counter(r.get("quality_level") or "unknown" for r in recs)),
        "plate_quality_levels": dict(Counter(r.get("plate_quality_level") or "unknown" for r in recs)),
        "quality_score_mean": mean_of("quality_score"),
        "brightness_mean": mean_of("brightness"),
        "contrast_mean": mean_of("contrast"),
        "sharpness_mean": mean_of("sharpness"),
        "noise_mean": mean_of("noise"),
        "plate_quality_score_mean": mean_of("plate_quality_score"),
        "plate_brightness_mean": mean_of("plate_brightness"),
    }


def enh_summary(recs: list[dict]) -> dict:
    """增强触发率、方法、增强前后质量（增强前=矫正图质量，增强后=增强图质量）。"""
    n = len(recs)
    applied = [r for r in recs if r.get("enhancement_applied")]
    methods = Counter(m for r in recs for m in (r.get("enhancement_methods") or []))
    pairs = [r for r in applied if r.get("enh_before_quality_score") is not None
             and r.get("enh_after_quality_score") is not None]
    all_pairs_for_delta = []
    for r in applied:
        b, a = r.get("enh_before_quality_score"), r.get("enh_after_quality_score")
        if b is None:
            b = r.get("plate_quality_score")
        if b is not None and a is not None:
            all_pairs_for_delta.append(r)

    def agg(key_b, key_a):
        bs = [float(r[key_b]) for r in all_pairs_for_delta if r.get(key_b) is not None and r.get(key_a) is not None]
        as_ = [float(r[key_a]) for r in all_pairs_for_delta if r.get(key_b) is not None and r.get(key_a) is not None]
        if not bs:
            return None
        return {"n": len(bs), "before_mean": round(sum(bs) / len(bs), 3),
                "after_mean": round(sum(as_) / len(as_), 3),
                "delta_mean": round(sum(a - b for a, b in zip(bs, as_)) / len(bs), 3)}

    return {
        "n": n, "applied": len(applied), "applied_rate": round(len(applied) / n, 4) if n else None,
        "methods": dict(methods), "fallback": sum(1 for r in recs if r.get("enh_fallback")),
        "quality_score": agg("plate_quality_score", "enh_after_quality_score"),
        "brightness": agg("enh_before_brightness", "enh_after_brightness"),
        "contrast": agg("enh_before_contrast", "enh_after_contrast"),
        "sharpness": agg("enh_before_sharpness", "enh_after_sharpness"),
        "noise": agg("enh_before_noise", "enh_after_noise"),
        "after_quality_levels": dict(Counter(r.get("enh_after_level") or "unchanged/none" for r in recs)),
        "note": "增强前=透视矫正图质量(plate_quality)；增强后=enhanced_image 的 analyze_quality；未触发增强的行 after 视为未改变",
    }


def det_rows_for(rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        d = DET.get(r["id"])
        if d and d.get("gt_bbox"):
            out.append({"id": r["id"], "bbox": d["gt_bbox"], "dets": d["dets"], "group": d.get("group")})
    return out


def det_block(rows: list[dict]) -> dict | None:
    """检测：主口径 top1/all @ conf 0.25, IoU 0.5；附完整矩阵（0.10/0.25/0.50 × 0.3/0.5/0.7）。"""
    dr = det_rows_for(rows)
    if not dr:
        return None
    matrix = E.detection_matrix(dr)
    return {
        "n": len(dr),
        "primary": {"conf": 0.25, "iou": 0.5,
                    "top1": matrix["top1"]["0.25"]["0.5"],
                    "all": matrix["all"]["0.25"]["0.5"]},
        "matrix": matrix,
        "note": "GT=bbox(has_bbox=1&bbox_space=image)；IoU≥0.5 贪心匹配，单 GT/图；failed 计 FN；"
                "候选来自 PlateDetector(conf=0.10) 一次推理，阈值/IoU 离线枚举。",
    }


def det_by_split(rows: list[dict]) -> dict:
    out = {}
    for sp in ("dev", "test", "main", "blind"):
        sub = [r for r in rows if (r["eval_split"] in ("dev", "test") if sp == "main" else r["eval_split"] == sp)]
        if det_rows_for(sub):
            out[sp] = det_block(sub)
    return out


def sample_row(r: dict, extra: tuple[str, ...] = ()) -> dict:
    keys = ("id", "cat_code", "sub_name", "eval_split", "label_scope", "input_mode", "plate_crop",
            "source_mode", "pred_raw", "pred_norm", "gt_norm", "expected_region", "region_pred",
            "region_supported", "region_match", "pending_extension", "needs_review", "format_valid",
            "plate_type", "status", "confidence", "trust_score", "det_count", "detection_confidence",
            "rect_method", "enhancement_applied", "enhancement_methods", "quality_level",
            "plate_quality_level", "whole_match", "edit", "ref_match", "error", "issues", "warnings") + extra
    return {k: r.get(k) for k in keys if k in r}


def fallback_block(recs: list[dict]) -> dict:
    """检测兜底（主阈值 0.25 无检出 → 同张量 0.10 重新解码）触发统计。"""
    def _one(rs: list[dict]) -> dict:
        t = [r for r in rs if r.get("detection_fallback")]
        return {"n": len(rs), "triggered": len(t), "rate": round(len(t) / len(rs), 4) if rs else None}

    n = len(recs)
    trig = [r for r in recs if r.get("detection_fallback")]
    cats = sorted({r.get("cat_code") for r in recs if r.get("cat_code")})
    out = {"n": n, "triggered": len(trig), "rate": round(len(trig) / n, 4) if n else None,
           "by_cat": {c: _one([r for r in recs if r.get("cat_code") == c]) for c in cats}}
    if any(r.get("mode") for r in recs):
        modes = sorted({r.get("mode") for r in recs if r.get("mode")})
        out["by_mode"] = {m: _one([r for r in recs if r.get("mode") == m]) for m in modes}
    return out


def group_bundle(rows: list[dict], *, scope: str = "mainland_truth", det: bool = False,
                 splits: bool = True, ref_scope: str | None = None,
                 samples: bool = False, samples_extra: tuple[str, ...] = ()) -> dict:
    recs = [FINAL[r["id"]] for r in rows]
    b: dict = {"n": len(rows),
               "n_scope": sum(1 for r in rows if r["label_scope"] == scope),
               "recognition": rec_metrics(recs, scope),
               "status": compact_status(recs),
               "timing": E.timing_summary(recs, TIMING_KEYS),
               "crop_summary": crop_summary(recs),
               "enhancement": enh_summary(recs),
               "quality": quality_summary(recs),
               "detection_fallback": fallback_block(recs)}
    if splits:
        b["recognition_splits"] = split_rec_block(recs, scope)
        b["status_splits"] = split_status_block(recs)
    if ref_scope:
        b["reference_consistency"] = ref_metrics(recs, ref_scope)
    if det:
        b["detection"] = det_block(rows)
    if samples:
        b["samples"] = [sample_row(FINAL[r["id"]], samples_extra) for r in rows]
    return b


# ══════════════════════════════════════════════════════════════
# 数据加载
# ══════════════════════════════════════════════════════════════
def load_sources() -> None:
    global GT, GT_BY_ID, FINAL, MASTER, PASS1, PASS2, ABL, EXP10, TIMING, DET
    GT = E.load_gt()
    GT_BY_ID = {r["id"]: r for r in GT}
    S: dict = {}

    det_path = EXP_DIR / "detection" / "raw_detections.json"
    if det_path.exists():
        DET = _jload(det_path)["rows"]
        S["detection"] = {"file": "results/experiments/detection/raw_detections.json", "n": len(DET),
                          "generated_at": _jload(det_path).get("generated_at")}

    m = EXP_DIR / "master" / "per_sample.json"
    if m.exists():
        MASTER = {r["id"]: r for r in _jload(m)}
        S["master"] = {"file": "results/experiments/master/per_sample.json", "n": len(MASTER),
                       "meta": _jload(EXP_DIR / "master" / "meta.json") if (EXP_DIR / "master" / "meta.json").exists() else None}

    p1 = EXP_DIR / "exp12" / "pass1_per_sample.json"
    p2 = EXP_DIR / "exp12" / "pass2_per_sample.json"
    if p1.exists():
        PASS1 = {r["id"]: r for r in _jload(p1)}
        S["exp12_pass1"] = {"file": "results/experiments/exp12/pass1_per_sample.json", "n": len(PASS1)}
    if p2.exists():
        PASS2 = {r["id"]: r for r in _jload(p2)}
        S["exp12_pass2"] = {"file": "results/experiments/exp12/pass2_per_sample.json", "n": len(PASS2)}

    a = EXP_DIR / "ablation" / "per_sample.json"
    if a.exists():
        for r in _jload(a):
            ABL[(r["channel_order"], r["id"])] = r
        S["ablation"] = {"file": "results/experiments/ablation/per_sample.json", "n": len(ABL)}

    for mode in ("none", "legacy_fixed"):
        f = EXP_DIR / "exp10" / f"mode_{mode}_per_sample.json"
        if f.exists():
            EXP10[mode] = {r["id"]: r for r in _jload(f)}
            S["exp10_" + mode] = {"file": f"results/experiments/exp10/mode_{mode}_per_sample.json", "n": len(EXP10[mode])}

    for tag in ("gpu", "cpu"):
        f = EXP_DIR / "exp11" / f"{tag}_per_sample.json"
        if f.exists():
            TIMING[tag] = _jload(f)
            S["exp11_" + tag] = {"file": f"results/experiments/exp11/{tag}_per_sample.json", "n": len(TIMING[tag]),
                                 "meta": _jload(EXP_DIR / "exp11" / f"{tag}_meta.json") if (EXP_DIR / "exp11" / f"{tag}_meta.json").exists() else None}

    # 最终记录集：非 blind 取 master，blind 取 exp12 pass1
    missing = []
    for r in GT:
        rid = r["id"]
        if r["eval_split"] == "blind":
            if rid in PASS1:
                FINAL[rid] = PASS1[rid]
            else:
                missing.append(rid)
        else:
            if rid in MASTER:
                FINAL[rid] = MASTER[rid]
            elif rid in PASS1:
                FINAL[rid] = PASS1[rid]
            else:
                missing.append(rid)
    S["final_n"] = len(FINAL)
    S["missing_ids"] = missing
    S["final_note"] = "非 blind 370 行取自 master（最终配置）；blind 30 行取自 exp12 pass1（最终配置一次运行，不参与调参）"
    SOURCES.update(S)


# ══════════════════════════════════════════════════════════════
# exp01–exp09
# ══════════════════════════════════════════════════════════════
def build_exp01() -> tuple[dict, list[dict]]:
    rows = [r for r in GT if r["cat_code"] in ("C1", "P1")]
    c1 = [r for r in rows if r["cat_code"] == "C1"]
    p1 = [r for r in rows if r["cat_code"] == "P1"]
    exp = {
        "experiment": "exp01", "title": "正常光照：C1 车辆 + P1 蓝牌裁剪",
        "n_gt": len(rows),
        "groups": {
            "C1": group_bundle(c1, det=True, samples=True),
            "P1": group_bundle(p1, samples=False),
            "combined": group_bundle(rows),
        },
        "detection": {"C1": det_block(c1), "C1_splits": det_by_split(c1)},
        "notes": [
            "C1 为车辆图（CCPD-Base 正常光照正面），P1 为同源车牌裁剪图（整图即车牌，无 image 坐标 GT 框，不报检测指标）。",
            "P1 的检测不可评估：bbox_space=source_frame_crop_1.20x，不是 image 坐标；检测指标只在 C1（50 行）上报告。",
            "整牌/字符指标只在 label_scope=mainland_truth 上计算（C1 50 + P1 30 全部为 mainland_truth）。",
        ],
    }
    return exp, [FINAL[r["id"]] for r in rows]


def build_exp02() -> tuple[dict, list[dict]]:
    rows = [r for r in GT if r["cat_code"] == "C3"]
    db = [r for r in rows if "CCPD-DB" in r["sub_name"]]
    night = [r for r in rows if "adverse_lpr" in r["sub_name"]]
    macau = [r for r in rows if "澳门夜间" in r["sub_name"]]
    exp = {
        "experiment": "exp02", "title": "夜间/极暗光：C3（CCPD-DB 20 可评；adverse Night 17 无真值；澳门夜间 3 行）",
        "n_gt": len(rows),
        "groups": {
            "CCPD_DB": group_bundle(db, det=True, samples=True),
            "adverse_Night": group_bundle(night, splits=True),
            "Macau_night": group_bundle(macau, splits=True, ref_scope="hk_macau_truth", samples=True,
                                        samples_extra=("ref_match",)),
            "combined": group_bundle(rows),
        },
        "detection": {"CCPD_DB": det_block(db), "CCPD_DB_splits": det_by_split(db)},
        "evaluable_note": "可评识别准确率仅 CCPD-DB 20 行（dev 14 / test 6，mainland_truth）；"
                          "adverse_lpr Night 17 行 label_scope=none（无可靠真值），只报完成率/状态/质量/增强/耗时/置信度与定性输出；"
                          "澳门夜间 3 行中 2 行 hk_macau_truth 仅作参考一致（探索性）、1 行 none，不报准确率。",
        "adverse_Night_quality": quality_summary([FINAL[r["id"]] for r in night]),
        "adverse_Night_enhancement": enh_summary([FINAL[r["id"]] for r in night]),
        "adverse_Night_samples": [sample_row(FINAL[r["id"]]) for r in night],
    }
    return exp, [FINAL[r["id"]] for r in rows]


def build_exp03() -> tuple[dict, list[dict]]:
    rows = [r for r in GT if r["cat_code"] == "C4"]
    groups: dict = {}
    by_sub: dict[str, list[dict]] = {}
    for r in rows:
        key = "DAWN_rain" if "DAWN 雨天" in r["sub_name"] else ("DAWN_fog" if "DAWN 雾天" in r["sub_name"] else "adverse_Foggy")
        by_sub.setdefault(key, []).append(r)
    recs = [FINAL[r["id"]] for r in rows]
    for k, rr in by_sub.items():
        groups[k] = group_bundle(rr)
    groups["combined"] = group_bundle(rows)

    def completion(bundle: dict) -> dict:
        st = bundle["status"]["status"]
        n = bundle["n"]
        return {"n": n, "completed": n - st.get("failed", 0) - st.get("error", 0),
                "completion_rate": round((n - st.get("failed", 0) - st.get("error", 0)) / n, 4) if n else None,
                "success": st.get("success", 0), "warning": st.get("warning", 0),
                "failed": st.get("failed", 0) + st.get("error", 0)}

    # 预测文本长度分布（无真值，仅流程/输出形态）
    pred_len = Counter(len(r.get("pred_norm") or "") for r in recs)
    exp = {
        "experiment": "exp03", "title": "雨雾：C4（DAWN 雨天/雾天 + adverse_lpr Foggy；无 GT，仅流程/状态/质量/增强/耗时/定性）",
        "n_gt": len(rows),
        "evaluable_note": "C4 全部 40 行 label_scope=none（无可靠真值），不报整牌/字符准确率，也不报检测指标（无 image 坐标 GT 框）。",
        "groups": groups,
        "completion": {k: completion(v) for k, v in groups.items()},
        "pred_len_distribution": {str(k): v for k, v in sorted(pred_len.items())},
        "confidence_stats": {"mean": _stats([r["confidence"] for r in recs]) if False else None},
        "confidence": _stats([r.get("confidence") for r in recs]),
        "trust": _stats([r.get("trust_score") for r in recs]),
        "samples": [sample_row(r) for r in recs],
        "notes": [
            "雨雾无真值：只报完成率（status != failed/error）、状态分布、原图/车牌质量分布、增强触发率与方法、增强前后质量变化、各阶段耗时、置信度/可信度分布与定性输出。",
            "增强前后：增强前=矫正图 quality，增强后=enhanced_image 的 analyze_quality（pipeline enhancement.before_quality/after_quality）。",
        ],
    }
    return exp, recs


def build_exp04() -> tuple[dict, list[dict]]:
    rows = [r for r in GT if r["cat_code"] == "C2"]
    rot = [r for r in rows if "Rotate" in r["sub_name"]]
    tilt = [r for r in rows if "Tilt" in r["sub_name"]]
    exp = {
        "experiment": "exp04", "title": "倾斜：C2（Rotate 旋转 25 / Tilt 倾斜 25 分开报告）",
        "n_gt": len(rows),
        "groups": {
            "Rotate": group_bundle(rot, det=True, samples=True),
            "Tilt": group_bundle(tilt, det=True, samples=True),
            "combined": group_bundle(rows),
        },
        "detection": {"Rotate": det_block(rot), "Tilt": det_block(tilt),
                      "Rotate_splits": det_by_split(rot), "Tilt_splits": det_by_split(tilt)},
        "notes": ["Rotate=CCPD-Rotate 旋转（dev 21/test 4）；Tilt=CCPD-Tilt 倾斜（dev 14/test 11）；均 mainland_truth。"],
    }
    return exp, [FINAL[r["id"]] for r in rows]


def build_exp05() -> tuple[dict, list[dict]]:
    rows = [r for r in GT if r["cat_code"] == "C5"]
    blur = [r for r in rows if "Blur" in r["sub_name"]]
    fn = [r for r in rows if "FN" in r["sub_name"]]
    exp = {
        "experiment": "exp05", "title": "模糊/远距小牌：C5（Blur 20 / FN 20 分开报告）",
        "n_gt": len(rows),
        "groups": {
            "Blur": group_bundle(blur, det=True, samples=True),
            "FN": group_bundle(fn, det=True, samples=True),
            "combined": group_bundle(rows),
        },
        "detection": {"Blur": det_block(blur), "FN": det_block(fn),
                      "Blur_splits": det_by_split(blur), "FN_splits": det_by_split(fn)},
        "notes": ["Blur=CCPD-Blur 模糊（dev 14/test 6）；FN=CCPD-FN 远距离小牌（dev 14/test 6）；均 mainland_truth。"],
    }
    return exp, [FINAL[r["id"]] for r in rows]


def build_exp06() -> tuple[dict, list[dict]]:
    rows = [r for r in GT if r["cat_code"] == "C6"]
    exp = {
        "experiment": "exp06", "title": "反光/遮挡/复杂场景：C6（CCPD-Challenge 30）",
        "n_gt": len(rows),
        "groups": {"Challenge": group_bundle(rows, det=True, samples=True)},
        "detection": {"Challenge": det_block(rows), "splits": det_by_split(rows)},
        "notes": ["CCPD-Challenge（遮挡/反光/复杂场景）30 行：dev 21 / test 9，均 mainland_truth。"],
    }
    return exp, [FINAL[r["id"]] for r in rows]


def build_exp07() -> tuple[dict, list[dict]]:
    rows = [r for r in GT if r["cat_code"] == "P2"]
    recs = [FINAL[r["id"]] for r in rows]
    exp = {
        "experiment": "exp07", "title": "新能源绿牌：P2（8 位车牌，仅裁剪识别；检测不可评估）",
        "n_gt": len(rows),
        "groups": {"P2_green": group_bundle(rows, samples=True)},
        "spec": {"gt_len": dict(Counter(len(r["plate_text_norm"]) for r in rows)),
                 "plate_type_pred": dict(Counter(r.get("plate_type") for r in recs)),
                 "region_pred": dict(Counter(r.get("region_pred") for r in recs)),
                 "format_valid": sum(1 for r in recs if r.get("format_valid")),
                 "needs_review": sum(1 for r in recs if r.get("needs_review"))},
        "detection_note": "P2 为车牌裁剪图（bbox_space=source_frame_crop_1.20x），没有 image 坐标 GT 框；且裁剪图按直通模式处理（不走/不依赖 YOLO 检测），故不报检测指标。",
        "notes": ["P2 20 行 = dev 14 + blind 6，全部 8 位新能源（D/F 标识），label_scope 全部 mainland_truth。",
                  "整牌正确需 8 位全对；by_len 的 '8' 指标与整牌一致；per_position 给出 1–8 位逐位准确率。"],
    }
    return exp, recs


def build_region_bundle(rows: list[dict], *, samples: bool = True) -> dict:
    """港澳/外国：不报准确率；报地区判定、格式校验、待扩展标记率、复核率、参考一致率（探索性）与样例。"""
    recs = [FINAL[r["id"]] for r in rows]
    n = len(rows)
    exp_pairs = [(r, FINAL[r["id"]]) for r in rows if E.expected_region(r) is not None]
    match = sum(1 for r, rec in exp_pairs if rec.get("region_pred") == E.expected_region(r))
    pending = sum(1 for rec in recs if rec.get("pending_extension"))
    region_supported = sum(1 for rec in recs if rec.get("region_supported"))
    needs_review = sum(1 for rec in recs if rec.get("needs_review"))
    format_valid = sum(1 for rec in recs if rec.get("format_valid"))
    by_expected: dict[str, dict] = {}
    for er in sorted({E.expected_region(r) for r, _ in exp_pairs}):
        sub_pairs = [(r, rec) for r, rec in exp_pairs if E.expected_region(r) == er]
        sub_recs = [rec for _, rec in sub_pairs]
        by_expected[er] = {
            "n": len(sub_pairs),
            "region_match": sum(1 for r, rec in sub_pairs if rec.get("region_pred") == er),
            "region_match_rate": round(sum(1 for r, rec in sub_pairs if rec.get("region_pred") == er) / len(sub_pairs), 4),
            "region_pred": dict(Counter(rec.get("region_pred") for rec in sub_recs)),
            "pending_extension": sum(1 for rec in sub_recs if rec.get("pending_extension")),
            "pending_extension_rate": round(sum(1 for rec in sub_recs if rec.get("pending_extension")) / len(sub_pairs), 4),
            "needs_review": sum(1 for rec in sub_recs if rec.get("needs_review")),
            "status": dict(Counter(rec.get("status") for rec in sub_recs)),
        }
    return {
        "n": n,
        "expected_region_counts": dict(Counter(E.expected_region(r) for r in rows if E.expected_region(r) is not None)),
        "region_pred_counts": dict(Counter(rec.get("region_pred") for rec in recs)),
        "region_supported": region_supported,
        "region_supported_rate": round(region_supported / n, 4),
        "pending_extension": pending,
        "pending_extension_rate": round(pending / n, 4),
        "pending_extension_definition": "region_supported=False 且 issues 中含『待扩展』（即地区已判定为港澳/外国/特殊车牌，当前 LPRNet 字符集与训练域不支持）",
        "region_match": {"n": len(exp_pairs), "match": match,
                         "rate": round(match / len(exp_pairs), 4) if exp_pairs else None,
                         "definition": "region_pred == expected_region（按 label_scope/子类来源期望：澳门→macau，香港→hongkong，外国→foreign）"},
        "by_expected_region": by_expected,
        "format_valid": format_valid,
        "format_valid_rate": round(format_valid / n, 4),
        "needs_review": needs_review,
        "needs_review_rate": round(needs_review / n, 4),
        "status": compact_status(recs),
        "status_splits": split_status_block(recs),
        "timing": E.timing_summary(recs, TIMING_KEYS),
        "enhancement": enh_summary(recs),
        "detection_fallback": fallback_block(recs),
        "samples": [sample_row(rec, ("ref_match",)) for rec in recs] if samples else None,
    }


def build_exp08() -> tuple[dict, list[dict]]:
    rows = [r for r in GT if r["cat_code"] == "P3" or E.is_c7_hk_macau(r)]
    p3 = [r for r in rows if r["cat_code"] == "P3"]
    c7 = [r for r in rows if r["cat_code"] == "C7"]
    p3_macau = [r for r in p3 if "澳门" in r["sub_name"]]
    p3_hk = [r for r in p3 if "香港" in r["sub_name"]]
    c7_macau = [r for r in c7 if "澳门" in r["sub_name"]]
    c7_hk = [r for r in c7 if "香港" in r["sub_name"]]
    exp = {
        "experiment": "exp08", "title": "港澳车牌：P3 港澳裁剪 20 + C7 港澳车辆 19（不报识别准确率）",
        "n_gt": len(rows),
        "evaluable_note": "港澳车牌超出 LPRNet 字符集/训练域（大陆 65 字符集），不报整牌/字符准确率；"
                          "只报地区判定一致率、待扩展标记率、格式校验、复核率、参考一致率（探索性）与样例。"
                          "P3 与 C7 港澳均无 image 坐标 GT 框（P3 为 crop_rect，C7 无 bbox），不报检测指标。",
        "region_supported": build_region_bundle(rows),
        "reference_consistency_exploratory": {
            "P3": ref_metrics([FINAL[r["id"]] for r in p3], "hk_macau_truth"),
            "C7_macau_truth": ref_metrics([FINAL[r["id"]] for r in c7_macau], "hk_macau_truth"),
            "combined_hk_macau_truth": ref_metrics([FINAL[r["id"]] for r in rows], "hk_macau_truth"),
            "note": "参考一致率=pred_norm 与参考文本 plate_text_norm 完全一致的比例（探索性，不是准确率；香港 8 行为 none 无参考，不纳入）。",
        },
        "groups": {
            "P3": group_bundle(p3, splits=True, ref_scope="hk_macau_truth"),
            "P3_macau": group_bundle(p3_macau, splits=True, ref_scope="hk_macau_truth"),
            "P3_hongkong": group_bundle(p3_hk, splits=True, ref_scope="hk_macau_truth"),
            "C7_hk_macau": group_bundle(c7, splits=True, ref_scope="hk_macau_truth"),
            "C7_macau": group_bundle(c7_macau, splits=True, ref_scope="hk_macau_truth"),
            "C7_hongkong": group_bundle(c7_hk, splits=True, ref_scope="hk_macau_truth"),
            "combined": group_bundle(rows, splits=True, ref_scope="hk_macau_truth"),
        },
        "notes": [
            "P3 20 行：澳门 12（dev 6 + blind 6）、香港 8（dev 8），全部 hk_macau_truth；C7 港澳 19 行：澳门 11（5 dev+5 test hk_macau_truth + 1 dev none）、香港 8 dev none。",
            "待扩展标记率 = region_supported=False 且 issues 含『待扩展』的行占比；这是系统对『当前不支持地区』的显式标记，不是识别准确率。",
            "地区判定一致率：澳门→macau、香港→hongkong（按 label_scope/子类来源期望）。",
        ],
    }
    return exp, [FINAL[r["id"]] for r in rows]


def build_exp09() -> tuple[dict, list[dict]]:
    rows = [r for r in GT if r["cat_code"] == "P4" or E.is_amvd(r)]
    p4 = [r for r in rows if r["cat_code"] == "P4"]
    c7 = [r for r in rows if r["cat_code"] == "C7"]
    exp = {
        "experiment": "exp09", "title": "外国车牌：P4 裁剪 20 + C7 外国车辆 31（不报识别准确率；AMVD 检测单独报告）",
        "n_gt": len(rows),
        "evaluable_note": "外国车牌无统一格式规则且超出 LPRNet 训练域，不报整牌/字符准确率；"
                          "只报地区判定（foreign）、待扩展标记率、格式校验、复核率、参考一致率（探索性，foreign_reference 弱标签）与样例。",
        "region_supported": build_region_bundle(rows),
        "reference_consistency_exploratory": {
            "P4": ref_metrics([FINAL[r["id"]] for r in p4], "foreign_reference"),
            "C7_AMVD": ref_metrics([FINAL[r["id"]] for r in c7], "foreign_reference"),
            "combined": ref_metrics([FINAL[r["id"]] for r in rows], "foreign_reference"),
            "note": "参考一致率=pred_norm 与 foreign_reference 参考文本完全一致的比例（探索性，不是准确率；GT 标签可靠性弱，见 dataset_analysis §4/§6）。",
        },
        "groups": {
            "P4": group_bundle(p4, splits=True, ref_scope="foreign_reference"),
            "C7_AMVD": group_bundle(c7, splits=True, ref_scope="foreign_reference", det=True),
            "combined": group_bundle(rows, splits=True, ref_scope="foreign_reference"),
        },
        "detection": {"AMVD": det_block(c7), "AMVD_splits": det_by_split(c7)},
        "notes": [
            "P4 20 行 = dev 14 + blind 6（外国车牌 VOC 框裁剪，crop 直通）；C7 外国车辆 31 行 = dev 21 + test 10（VOC 框，image 坐标；AMVD 检测组）。",
            "AMVD 检测主口径为 top1/all @ DET_CONF=0.25, IoU=0.5；附 0.10/0.50 与 0.3/0.7 矩阵；AMVD 的 GT 文本为弱标签，检测 GT 框来自 VOC（dataset_analysis §6）。",
        ],
    }
    return exp, [FINAL[r["id"]] for r in rows]


# ══════════════════════════════════════════════════════════════
# exp10 增强 A/B
# ══════════════════════════════════════════════════════════════
def _mode_map(mode: str, dev_ids: list[str]) -> dict[str, dict]:
    if mode == "adaptive":
        return {i: MASTER[i] for i in dev_ids if i in MASTER}
    return EXP10.get(mode, {})


def _paired(a: dict[str, dict], b: dict[str, dict], ids: list[str]) -> dict:
    """逐图配对比较（整牌正确 / 字符编辑距离）。"""
    both = a_only = b_only = neither = 0
    changed: list[dict] = []
    ed_a = ed_b = 0
    for i in ids:
        ra, rb = a[i], b[i]
        ca, cb = int(ra.get("whole_match") or 0), int(rb.get("whole_match") or 0)
        if ca and cb:
            both += 1
        elif ca and not cb:
            a_only += 1
        elif cb and not ca:
            b_only += 1
        else:
            neither += 1
        ed_a += int(ra.get("edit") or 0)
        ed_b += int(rb.get("edit") or 0)
        if ca != cb or ra.get("pred_norm") != rb.get("pred_norm"):
            changed.append({"id": i, "cat_code": ra["cat_code"], "sub_name": ra["sub_name"],
                            "gt_norm": ra.get("gt_norm"),
                            "pred_a": ra.get("pred_norm"), "pred_b": rb.get("pred_norm"),
                            "whole_a": ca, "whole_b": cb,
                            "edit_a": ra.get("edit"), "edit_b": rb.get("edit")})
    n = len(ids)
    # McNemar 精确检验（双侧二项）：discordant = a_only + b_only
    disc = a_only + b_only
    p = None
    if disc > 0:
        k = min(a_only, b_only)
        tail = sum(math.comb(disc, j) for j in range(0, k + 1)) / (2 ** disc)
        p = round(min(1.0, 2 * tail), 4)
    return {"n": n, "both_correct": both, "a_only_correct": a_only, "b_only_correct": b_only,
            "neither_correct": neither, "discordant": disc, "mcnemar_exact_p": p,
            "edit_sum_a": ed_a, "edit_sum_b": ed_b,
            "changed_n": len(changed), "changed": changed}


def _mode_summary(mode: str, recs: list[dict], ids_mainland: list[str], det_rows: list[dict] | None = None) -> dict:
    # 必须用「该模式自己的记录」筛大陆真值行；不能用 FINAL（那是 master=adaptive），
    # 否则 none/legacy_fixed 会被误报成 adaptive 的数字。
    recs_m = [r for r in recs if r.get("label_scope") == "mainland_truth"]
    return {
        "n_all": len(recs), "n_mainland": len(recs_m),
        "recognition_mainland": rec_metrics(recs_m),
        "recognition_splits": split_rec_block(recs_m),
        "recognition_7_8": rec_metrics(recs_m)["by_len"],
        "status": compact_status(recs),
        "status_splits": split_status_block(recs),
        "confidence": {"mean": _stats([r.get("confidence") for r in recs])["mean"] if recs else None,
                       "median": _stats([r.get("confidence") for r in recs])["median"] if recs else None},
        "trust": {"mean": _stats([r.get("trust_score") for r in recs])["mean"] if recs else None,
                  "median": _stats([r.get("trust_score") for r in recs])["median"] if recs else None},
        "timing": E.timing_summary(recs, TIMING_KEYS),
        "enhancement": enh_summary(recs),
        "quality_before": quality_summary(recs),
        "detection": det_block(det_rows) if det_rows else None,
    }


def build_exp10() -> tuple[dict, list[dict]]:
    dev_rows = [r for r in GT if r["eval_split"] == "dev"]
    ids_all = [r["id"] for r in dev_rows]
    mainland_rows = [r for r in dev_rows if r["label_scope"] == "mainland_truth"]
    ids_m = [r["id"] for r in mainland_rows]
    veh_rows = [r for r in mainland_rows if not E.is_crop(r)]
    ids_veh = [r["id"] for r in veh_rows]
    crop_rows_m = [r for r in mainland_rows if E.is_crop(r)]
    ids_crop = [r["id"] for r in crop_rows_m]
    modes = ["none", "adaptive", "legacy_fixed"]
    maps = {m: _mode_map(m, ids_all) for m in modes}
    have = {m: len(maps[m]) == len(ids_all) for m in modes}

    per_mode: dict = {}
    for m in modes:
        if not have[m]:
            per_mode[m] = {"available": False, "n_available": len(maps[m])}
            continue
        recs = [maps[m][i] for i in ids_all]
        per_mode[m] = _mode_summary(m, recs, ids_m, det_rows=veh_rows if m == "none" else None)
        per_mode[m]["available"] = True
        per_mode[m]["quality_after"] = {
            "plate_quality_score_mean": _stats([r.get("enh_after_quality_score") for r in recs
                                                if r.get("enh_after_quality_score") is not None])["mean"]
            if any(r.get("enh_after_quality_score") is not None for r in recs) else None,
            "after_quality_levels": dict(Counter(r.get("enh_after_level") or "none/unchanged" for r in recs)),
            "brightness_after_mean": _stats([r.get("enh_after_brightness") for r in recs
                                             if r.get("enh_after_brightness") is not None])["mean"]
            if any(r.get("enh_after_brightness") is not None for r in recs) else None,
            "sharpness_after_mean": _stats([r.get("enh_after_sharpness") for r in recs
                                            if r.get("enh_after_sharpness") is not None])["mean"]
            if any(r.get("enh_after_sharpness") is not None for r in recs) else None,
        }
        per_mode[m]["enhancement_quality"] = enh_summary(recs)

    paired: dict = {}
    if all(have[m] for m in modes):
        for a, b in (("none", "adaptive"), ("none", "legacy_fixed"), ("adaptive", "legacy_fixed"),
                     ("legacy_fixed", "adaptive")):
            pm = _paired(maps[a], maps[b], ids_m)
            # 按类别拆
            by_cat: dict = {}
            for c in sorted({FINAL[i]["cat_code"] for i in ids_m}):
                sub = [i for i in ids_m if FINAL[i]["cat_code"] == c]
                pc = _paired(maps[a], maps[b], sub)
                by_cat[c] = {"n": pc["n"], "both": pc["both_correct"], "a_only": pc["a_only_correct"],
                             "b_only": pc["b_only_correct"], "neither": pc["neither_correct"],
                             "edit_a": pc["edit_sum_a"], "edit_b": pc["edit_sum_b"]}
            pm["by_cat"] = by_cat
            pm["by_group"] = {
                "cars_133": _paired(maps[a], maps[b], ids_veh),
                "crops_42": _paired(maps[a], maps[b], ids_crop),
            }
            paired[f"{a}_vs_{b}"] = pm
        # 同图文本变化明细（去重：只保留 none→adaptive / none→legacy / adaptive→legacy 三组）
        for k in ("none_vs_adaptive", "none_vs_legacy_fixed", "adaptive_vs_legacy_fixed"):
            paired[k].pop("changed", None)

    # 全 280 的文本变化（不涉及准确率）：none→adaptive 等
    text_change_280: dict = {}
    if all(have[m] for m in modes):
        for a, b in (("none", "adaptive"), ("none", "legacy_fixed"), ("adaptive", "legacy_fixed")):
            changed = [{"id": i, "cat_code": FINAL[i]["cat_code"], "sub_name": FINAL[i]["sub_name"],
                        "label_scope": FINAL[i]["label_scope"], "gt_norm": FINAL[i].get("gt_norm") or None,
                        "pred_a": maps[a][i].get("pred_norm"), "pred_b": maps[b][i].get("pred_norm")}
                       for i in ids_all if maps[a][i].get("pred_norm") != maps[b][i].get("pred_norm")]
            text_change_280[f"{a}_vs_{b}"] = {"n": len(ids_all), "changed_n": len(changed), "changed": changed}

    exp = {
        "experiment": "exp10", "title": "增强 A/B：none vs adaptive vs legacy_fixed（dev 大陆可靠 175 配对；det 133 参考；全 dev 280 状态/置信度/耗时/质量）",
        "n_gt": len(dev_rows),
        "n_mainland_truth": len(ids_m), "n_cars_mainland": len(ids_veh), "n_crops_mainland": len(ids_crop),
        "n_weak_foreign": sum(1 for r in dev_rows if r["label_scope"] == "foreign_reference"),
        "n_hk_macau": sum(1 for r in dev_rows if r["label_scope"] == "hk_macau_truth"),
        "n_none_scope": sum(1 for r in dev_rows if r["label_scope"] == "none"),
        "evaluable_note": "整牌/字符只在 dev 大陆可靠 175（车辆 133 + 裁剪 42）上配对比较；检测仅在 133 车辆行（有 image 坐标 GT 框）报告，且检测阶段在增强之前、与增强模式无关；"
                          "全 dev 280 行报告状态/置信度/可信度/耗时/质量/增强（含 35 外国参考、20 港澳、50 none）。",
        "modes": per_mode,
        "paired_mainland_175": paired,
        "text_changes_all280": text_change_280,
        "detection_133": det_block(veh_rows),
        "detection_note": "检测 133 行 = C1 35 + C2 35 + C3 DB 14 + C5 28 + C6 21（dev 大陆可靠中的车辆图）；检测在增强前执行，三种增强模式共用同一检测结果；不做检测 A/B。",
        "notes": [
            "模式定义：none=不增强（直接使用矫正图）；adaptive=质量感知自适应增强；legacy_fixed=原仓库固定增强。",
            "配对差异用整牌正确/字符编辑距离逐图比较；McNemar 精确检验为双侧二项近似（小样本仅作参考）。",
            "增强前后质量：before=矫正图 analyze_quality，after=增强图 analyze_quality；none 模式无 after（视为未改变）。",
            "文本变化明细只用于分析增强是否改变输出（非准确率）；全 280 的文本变化见 text_changes_all280。",
        ],
    }
    recs_out: list[dict] = []
    for m in modes:
        for i in ids_all:
            if i in maps[m]:
                r = dict(maps[m][i])
                r["mode"] = m
                recs_out.append(r)
    return exp, recs_out


# ══════════════════════════════════════════════════════════════
# exp11 CPU vs GPU 耗时
# ══════════════════════════════════════════════════════════════
def _per_image_means(records: list[dict]) -> list[dict]:
    """同一张图多次重复 → 逐图均值（各耗时字段）与重复一致性。"""
    by_id: dict[str, list[dict]] = {}
    for r in records:
        by_id.setdefault(r["id"], []).append(r)
    out = []
    for rid, rs in by_id.items():
        rs_sorted = sorted(rs, key=lambda x: x.get("repeat", 0))
        base = dict(rs_sorted[0])
        row = {"id": rid, "cat_code": base["cat_code"], "is_crop": base["is_crop"],
               "eval_split": base["eval_split"], "label_scope": base["label_scope"]}
        for k in TIMING_KEYS:
            vals = [float(x[k]) for x in rs_sorted if x.get(k) is not None]
            row[k] = round(sum(vals) / len(vals), 3) if vals else None
        row["n_repeats"] = len(rs_sorted)
        row["repeat_preds"] = [x.get("pred_norm") for x in rs_sorted]
        row["repeat_status"] = [x.get("status") for x in rs_sorted]
        row["pred_norm"] = base.get("pred_norm")
        row["status"] = base.get("status")
        row["whole_match"] = base.get("whole_match")
        row["gt_norm"] = base.get("gt_norm")
        row["edit"] = base.get("edit")
        row["repeat_consistent"] = len(set(map(str, row["repeat_preds"]))) == 1 and len(set(map(str, row["repeat_status"]))) == 1
        out.append(row)
    return out


def build_exp11() -> tuple[dict, list[dict]]:
    tag_meta = {t: SOURCES.get(f"exp11_{t}", {}).get("meta") for t in ("gpu", "cpu")}
    exp: dict = {
        "experiment": "exp11", "title": "CPU vs GPU 耗时：dev 280（车辆 210 / 车牌 70），warmup + 3 次重复",
        "n_gt": 280, "n_cars": 210, "n_crops": 70,
        "environment": {
            "cpu_model": (tag_meta.get("cpu") or {}).get("cpu_model"),
            "torch_num_threads": (tag_meta.get("cpu") or {}).get("torch_num_threads"),
            "gpu_name": (tag_meta.get("gpu") or {}).get("gpu_name"),
            "torch_version": (tag_meta.get("gpu") or {}).get("torch_version") or (tag_meta.get("cpu") or {}).get("torch_version"),
            "gpu_peak_memory": (tag_meta.get("gpu") or {}).get("gpu_peak_memory"),
            "note": "CPU 线程数=PyTorch 默认（未显式设置）；GPU=cuda:0；每张图先解码到内存再调用 pipeline，wall 不含磁盘读图。",
        },
        "timing_definition": {
            "wall_ms": "调用 recognize_vehicle 的端到端墙钟（含原图质量分析、各阶段与 Python 开销；不含读图）",
            "total_ms": "pipeline 的 total_inference_time_ms = 检测 + 透视 + 增强 + 识别（核心推理链路，不含质量分析与读图）",
            "quality_ms": "原图质量分析 + 矫正后车牌质量分析（单独计时，不在 total_ms 内）",
            "aggregation": "每张图先对 3 次重复取均值，再在 280 张上求 mean/median/P95/max；加速比 = CPU 均值 / GPU 均值",
        },
        "devices": {},
        "speedup": {},
        "consistency": {},
    }
    records_out: list[dict] = []
    per_device: dict[str, list[dict]] = {}
    for tag in ("gpu", "cpu"):
        recs = TIMING.get(tag) or []
        if not recs:
            exp["devices"][tag] = {"available": False}
            continue
        records_out.extend(recs)
        pim = _per_image_means(recs)
        per_device[tag] = pim
        meta = tag_meta.get(tag) or {}
        dev_meta = {
            "available": True, "device_arg": meta.get("device_arg"),
            "detector_device": meta.get("detector_device"), "recognizer_device": meta.get("recognizer_device"),
            "n_records": len(recs), "n_unique": len(pim), "repeats": meta.get("repeats"),
            "warmup": meta.get("warmup"), "elapsed_s": meta.get("elapsed_s"),
            "gpu_peak_memory": meta.get("gpu_peak_memory"),
        }

        def agg(subset: list[dict]) -> dict:
            out = {}
            for k in ("wall_ms", "total_ms", "detection_ms", "perspective_ms", "enhancement_ms",
                      "recognition_ms", "quality_ms"):
                out[k] = _stats([r.get(k) for r in subset])
            return out

        dev_meta["all_280"] = agg(pim)
        dev_meta["cars_210"] = agg([r for r in pim if not r["is_crop"]])
        dev_meta["crops_70"] = agg([r for r in pim if r["is_crop"]])
        # 按重复轮次看整体均值（warm 后是否稳定）
        per_rep = {}
        for rep in sorted({r.get("repeat") for r in recs if r.get("repeat") is not None}):
            sub = [r for r in recs if r.get("repeat") == rep]
            per_rep[str(rep)] = {k: (_stats([r.get(k) for r in sub]) or {}).get("mean") for k in ("wall_ms", "total_ms")}
            per_rep[str(rep)]["n"] = len(sub)
        dev_meta["per_repeat_overall_mean"] = per_rep
        acc = rec_metrics([r for r in pim if r.get("label_scope") == "mainland_truth"])
        dev_meta["recognition_mainland_175"] = {"whole": acc["whole"], "char": acc["char"]}
        dev_meta["repeat_consistency"] = {
            "images": len(pim),
            "all_repeats_pred_identical": sum(1 for r in pim if r["repeat_consistent"]),
            "pred_inconsistent": sum(1 for r in pim if not r["repeat_consistent"]),
            "inconsistent_ids": [r["id"] for r in pim if not r["repeat_consistent"]],
        }
        dev_meta["slowest5_wall"] = [{"id": r["id"], "cat_code": r["cat_code"], "is_crop": r["is_crop"],
                                      "wall_ms": r["wall_ms"], "total_ms": r["total_ms"]}
                                     for r in sorted(pim, key=lambda x: x["wall_ms"] or 0, reverse=True)[:5]]
        exp["devices"][tag] = dev_meta

    # 加速比
    if per_device.get("gpu") and per_device.get("cpu"):
        def speed(cat: str, key: str) -> dict | None:
            def sel(tag):
                pim = per_device[tag]
                if cat == "all":
                    return [r.get(key) for r in pim]
                if cat == "cars":
                    return [r.get(key) for r in pim if not r["is_crop"]]
                return [r.get(key) for r in pim if r["is_crop"]]

            g, c = _stats(sel("gpu")), _stats(sel("cpu"))
            if not g or not c or not g["mean"] or not c["mean"]:
                return None
            return {"gpu_mean": g["mean"], "cpu_mean": c["mean"], "gpu_median": g["median"], "cpu_median": c["median"],
                    "gpu_p95": g["p95"], "cpu_p95": c["p95"],
                    "speedup_mean": round(c["mean"] / g["mean"], 2),
                    "speedup_median": round(c["median"] / g["median"], 2) if g["median"] else None,
                    "speedup_p95": round(c["p95"] / g["p95"], 2) if g["p95"] else None}

        for cat in ("all", "cars", "crops"):
            exp["speedup"][cat] = {k: speed(cat, k) for k in ("wall_ms", "total_ms", "detection_ms",
                                                              "perspective_ms", "enhancement_ms",
                                                              "recognition_ms", "quality_ms")}
        # 交叉一致性
        gmap = {r["id"]: r for r in per_device["gpu"]}
        cmap = {r["id"]: r for r in per_device["cpu"]}
        common = [i for i in gmap if i in cmap]
        diff = [i for i in common if gmap[i].get("pred_norm") != cmap[i].get("pred_norm")]
        exp["consistency"]["cpu_vs_gpu"] = {
            "n": len(common), "pred_identical": len(common) - len(diff), "pred_diff": len(diff),
            "diff_ids": diff,
            "gpu_whole_correct": sum(int(gmap[i].get("whole_match") or 0) for i in common if gmap[i].get("gt_norm")),
            "cpu_whole_correct": sum(int(cmap[i].get("whole_match") or 0) for i in common if cmap[i].get("gt_norm")),
            "n_mainland": sum(1 for i in common if gmap[i].get("label_scope") == "mainland_truth"),
        }
        # 与 master（同配置 GPU 主运行）对照：耗时运行与主运行预测是否一致
        ids_dev = [r["id"] for r in GT if r["eval_split"] == "dev"]
        if all(i in MASTER for i in ids_dev):
            mdiff = [i for i in ids_dev if MASTER[i].get("pred_norm") != gmap.get(i, {}).get("pred_norm")]
            exp["consistency"]["gpu_timing_vs_master"] = {
                "n": len(ids_dev), "pred_identical": len(ids_dev) - len(mdiff), "pred_diff": len(mdiff),
                "diff_ids": mdiff,
            }
    exp["notes"] = [
        "耗时运行使用与主实验相同的配置：channel_order=rgb、enhancement=adaptive、crop 直通（自动判定）；仅 device 不同。",
        "warmup：构造时合成 warmup（每模型 3 次）+ 首 4 行（2 车辆 + 2 车牌）各 2 遍（不计入统计）；随后 3 次重复记录。",
        "GPU 计时可能受 CUDA 异步影响：pipeline 内部在识别后会取 CPU 张量/标量，且 wall 在调用返回后计时，故 wall 含同步；total_ms 按 pipeline 自身计时口径。",
        "CPU 为 PyTorch 默认线程数；未对线程数/批处理/ONNX 做调优，结论仅限本机默认配置。",
    ]
    return exp, records_out


# ══════════════════════════════════════════════════════════════
# exp12 批量稳定性
# ══════════════════════════════════════════════════════════════
def _regress_slope(xs: list[float], ys: list[float]) -> float | None:
    n = len(xs)
    if n < 2:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return None
    return round(sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den, 5)


def _drift_block(recs: list[dict], key: str = "wall_ms") -> dict:
    """按执行顺序分段的耗时漂移：每 100 张一段 + 首尾 50 + 线性斜率。

    顺序口径：优先记录自带的 seq_index（exp12 pass1/pass2 原始记录有）；
    非 blind 的 FINAL 记录来自 master（无 seq_index），按 ground_truth.csv 行序回填
    （run_batch 即按该顺序执行）。
    """
    order = {r["id"]: idx for idx, r in enumerate(GT, 1)}
    seq = sorted(recs, key=lambda r: r.get("seq_index", order.get(r["id"], 0)))
    vals = [(r.get("seq_index", order.get(r["id"], 0)), float(r[key])) for r in seq if r.get(key) is not None]

    def seg(a: int, b: int) -> dict:
        s = _stats([v for i, v in vals if a <= i <= b])
        return {"range": f"{a}-{b}", "n": len([1 for i, _ in vals if a <= i <= b]),
                "mean": s["mean"] if s else None, "median": s["median"] if s else None,
                "p95": s["p95"] if s else None, "max": s["max"] if s else None}

    segments = [seg(1, 100), seg(101, 200), seg(201, 300), seg(301, 400)]
    first50 = _stats([v for i, v in vals if i <= 50])
    last50 = _stats([v for i, v in vals if i > 350])
    slope = _regress_slope([float(i) for i, _ in vals], [v for _, v in vals])
    return {
        "metric": key, "n": len(vals),
        "segments_100": segments,
        "first50": first50, "last50": last50,
        "ratio_last50_first50": round(last50["mean"] / first50["mean"], 3) if first50 and last50 and first50["mean"] else None,
        "ratio_last100_first100": round(segments[3]["mean"] / segments[0]["mean"], 3) if segments[0]["mean"] and segments[3]["mean"] else None,
        "linear_slope_ms_per_100_images": round(slope * 100, 2) if slope is not None else None,
        "first20": _stats([v for i, v in vals if i <= 20]),
        "note": "按 ground_truth.csv 顺序（v001..v300, p001..p100）；blind 30 行位于 p 段（第 306–395 张），在最后 100 张内；warmup 调用不计入。",
    }


def build_exp12() -> tuple[dict, list[dict]]:
    # 关键：pass1 的指标/计时/漂移/失败/盲测全部取自 exp12 pass1 的 400 行原始记录（PASS1）；
    # FINAL 是「master 370 + blind 30」的评测拼装集，仅用于 master_vs_pass1 一致性对照，
    # 不能用于 pass1 的计时/漂移（master 行无 seq_index，且与 pass1 是两次独立运行）。
    p1 = [PASS1[r["id"]] for r in GT] if len(PASS1) == 400 else []
    p2 = [PASS2[r["id"]] for r in GT] if len(PASS2) == 400 else []
    meta_file = EXP_DIR / "exp12" / "meta.json"
    meta = _jload(meta_file) if meta_file.exists() else {}
    exp: dict = {
        "experiment": "exp12", "title": "批量稳定性：全量 400 连续两遍（pass1 计指标，blind 30 只在 pass1；pass2 做重复一致性）",
        "n_gt": len(GT), "n_mainland": sum(1 for r in GT if r["label_scope"] == "mainland_truth"),
        "n_blind": sum(1 for r in GT if r["eval_split"] == "blind"),
        "config": meta.get("config"),
        "order": meta.get("order"),
        "memory_metric": meta.get("memory_metric"),
    }
    if not p1:
        exp["available"] = False
        return exp, []
    exp["available"] = True
    exp["pass1"] = {
        "recognition_mainland_250": rec_metrics(p1),
        "recognition_splits": split_rec_block(p1),
        "status": compact_status(p1),
        "status_splits": split_status_block(p1),
        "timing": E.timing_summary(p1, TIMING_KEYS),
        "timing_by_category": {
            "cars_300": E.timing_summary([r for r in p1 if not E.is_crop(r)], ("wall_ms", "total_ms", "detection_ms", "recognition_ms")),
            "crops_100": E.timing_summary([r for r in p1 if E.is_crop(r)], ("wall_ms", "total_ms", "detection_ms", "recognition_ms")),
        },
        "drift": {"wall_ms": _drift_block(p1, "wall_ms"), "total_ms": _drift_block(p1, "total_ms")},
        "slowest5_wall": [{"id": r["id"], "cat_code": r["cat_code"], "sub_name": r["sub_name"],
                           "wall_ms": r["wall_ms"], "total_ms": r["total_ms"]}
                          for r in sorted(p1, key=lambda x: x.get("wall_ms") or 0, reverse=True)[:5]],
        "failed_rows": [sample_row(r) for r in p1 if r.get("status") in ("failed", "error")],
        "warnings_n": sum(1 for r in p1 if r.get("warnings")),
        "needs_review": sum(1 for r in p1 if r.get("needs_review")),
        "region_counts": dict(Counter(r.get("region_pred") for r in p1)),
    }
    exp["memory"] = meta.get("memory")
    exp["gpu_peak_memory"] = meta.get("gpu_peak_memory")
    if p2:
        exp["pass2"] = {
            "recognition_mainland_250": rec_metrics(p2),
            "status": compact_status(p2),
            "timing": E.timing_summary(p2, ("wall_ms", "total_ms")),
            "drift_wall": _drift_block(p2, "wall_ms"),
            "failed_rows": [sample_row(r) for r in p2 if r.get("status") in ("failed", "error")],
        }
        # pass1 vs pass2 重复一致性
        consistency = {"n": len(p1), "pred_identical": 0, "status_identical": 0, "whole_identical": 0,
                       "bbox_max_abs_diff": 0.0, "conf_mean_abs_diff": 0.0,
                       "wall_mean_p1": None, "wall_mean_p2": None}
        diff_ids = []
        bbox_diffs = []
        conf_diffs = []
        for r in p1:
            q = PASS2.get(r["id"])
            if q is None:
                continue
            same_pred = r.get("pred_norm") == q.get("pred_norm")
            if same_pred:
                consistency["pred_identical"] += 1
            else:
                diff_ids.append(r["id"])
            if r.get("status") == q.get("status"):
                consistency["status_identical"] += 1
            if r.get("whole_match") == q.get("whole_match"):
                consistency["whole_identical"] += 1
            if r.get("bbox") and q.get("bbox"):
                bbox_diffs.append(max(abs(float(a) - float(b)) for a, b in zip(r["bbox"], q["bbox"])))
            if r.get("confidence") is not None and q.get("confidence") is not None:
                conf_diffs.append(abs(float(r["confidence"]) - float(q["confidence"])))
        consistency["pred_diff_ids"] = diff_ids
        consistency["bbox_max_abs_diff"] = round(max(bbox_diffs), 4) if bbox_diffs else 0.0
        consistency["conf_mean_abs_diff"] = round(sum(conf_diffs) / len(conf_diffs), 6) if conf_diffs else 0.0
        consistency["wall_mean_p1"] = _stats([r.get("wall_ms") for r in p1])["mean"]
        consistency["wall_mean_p2"] = _stats([r.get("wall_ms") for r in p2])["mean"]
        consistency["note"] = "同一 pipeline 实例连续两遍；逐图比较 pred_norm/status/whole_match/bbox/confidence/wall。"
        exp["consistency_pass1_pass2"] = consistency
    # master（非 blind）vs pass1：验证最终配置在独立运行中可复现
    if MASTER:
        ids = [r["id"] for r in GT if r["eval_split"] != "blind" and r["id"] in MASTER and r["id"] in PASS1]
        diff = [i for i in ids if MASTER[i].get("pred_norm") != PASS1[i].get("pred_norm")]
        exp["consistency_master_vs_pass1"] = {
            "n": len(ids), "pred_identical": len(ids) - len(diff), "pred_diff": len(diff), "diff_ids": diff,
            "note": "master（非 blind 主运行）与 exp12 pass1 同配置（rgb+adaptive+auto crop）独立运行；应一致（确定性）。",
        }
    # blind 30 行（仅 pass1）
    blind_rows = [r for r in GT if r["eval_split"] == "blind"]
    blind_recs = [PASS1[r["id"]] for r in blind_rows]
    blind: dict = {
        "n": len(blind_rows), "source": "exp12 pass1（最终配置一次运行；不参与调参/模型选择）",
        "by_cat": {},
        "recognition_mainland_18": rec_metrics(blind_recs),
        "status": compact_status(blind_recs),
        "samples": [sample_row(r) for r in blind_recs],
    }
    for c in ("P1", "P2", "P3", "P4", "P5"):
        sub = [r for r in blind_rows if r["cat_code"] == c]
        recs_c = [PASS1[r["id"]] for r in sub]
        blind["by_cat"][c] = {
            "n": len(sub), "n_mainland_truth": sum(1 for r in sub if r["label_scope"] == "mainland_truth"),
            "recognition": rec_metrics(recs_c),
            "status": compact_status(recs_c),
            "samples": [sample_row(r) for r in recs_c],
        }
    exp["blind_30"] = blind
    exp["notes"] = [
        "全量 400 按 ground_truth.csv 顺序连续执行两遍；pass1 计指标（含 blind 30），pass2 仅用于重复一致性/漂移对照。",
        "内存口径：Windows psapi GetProcessMemoryInfo（WorkingSetSize/PeakWorkingSetSize/PagefileUsage(commit)/PeakPagefileUsage），每张图推理前采样；基线在 warmup 后、pass1 前；未使用 tracemalloc（只跟踪 Python 分配，不覆盖 torch/OpenCV 原生内存）。",
        "blind 30 行（P1 9/P2 6/P3 6/P4 6/P5 3）全部位于 p 段（第 306–395 张），在最后 100 张内；耗时漂移结论需结合该顺序。",
        "重复一致性：同一 pipeline 实例 pass1 vs pass2；master vs pass1 为两次独立进程运行的对照。",
    ]
    return exp, p1


# ══════════════════════════════════════════════════════════════
# BGR vs RGB 消融
# ══════════════════════════════════════════════════════════════
def build_ablation() -> tuple[dict, list[dict]]:
    rows = [r for r in GT if r["eval_split"] == "dev" and r["label_scope"] == "mainland_truth"]
    ids = [r["id"] for r in rows]
    cars = [r for r in rows if not E.is_crop(r)]
    crops = [r for r in rows if E.is_crop(r)]
    cars_ids = [r["id"] for r in cars]
    crops_ids = [r["id"] for r in crops]
    have = all((ch, i) in ABL for ch in ("rgb", "bgr") for i in ids)
    exp: dict = {
        "experiment": "ablation_channel_order",
        "title": "BGR vs RGB 消融：dev 大陆可靠 175（车辆 133 + 车牌裁剪 42），同图同配置仅 channel_order 不同",
        "n_gt": len(rows), "n_cars": len(cars), "n_crops": len(crops),
        "available": have,
        "protocol": "同图同配置（enhancement=adaptive、crop 直通、device=auto、同权重同 seed）仅 recognizer.channel_order 不同；"
                    "RGB 先跑、BGR 后跑（各自独立 pipeline，跑完 close）。整牌/字符只在 mainland_truth 计算；"
                    "裁剪 42 张：若检测不可用则直通（与最终配置一致），两臂均在相同输入模式下比较。",
    }
    if not have:
        return exp, []
    recs_out = []
    per_ch: dict = {}
    for ch in ("rgb", "bgr"):
        recs = [ABL[(ch, i)] for i in ids]
        recs_out.extend(recs)
        recs_cars = [ABL[(ch, i)] for i in cars_ids]
        recs_crops = [ABL[(ch, i)] for i in crops_ids]
        by_cat = {}
        for c in sorted({r["cat_code"] for r in rows}):
            sub = [r for r in rows if r["cat_code"] == c]
            by_cat[c] = rec_metrics([ABL[(ch, r["id"])] for r in sub])
        per_ch[ch] = {
            "whole": rec_metrics(recs)["whole"], "char": rec_metrics(recs)["char"],
            "per_position": rec_metrics(recs)["per_position"],
            "by_len": rec_metrics(recs)["by_len"],
            "recognition": rec_metrics(recs),
            "recognition_cars_133": rec_metrics(recs_cars),
            "recognition_crops_42": rec_metrics(recs_crops),
            "by_cat": by_cat,
            "status": compact_status(recs),
            "crop_summary": crop_summary(recs_crops),
            "timing": E.timing_summary(recs, ("total_ms", "detection_ms", "perspective_ms", "recognition_ms")),
        }
    exp["per_channel"] = per_ch
    # 逐图差异
    a = {i: ABL[("bgr", i)] for i in ids}
    b = {i: ABL[("rgb", i)] for i in ids}
    pm = _paired(a, b, ids)  # a=bgr, b=rgb
    exp["paired_bgr_vs_rgb"] = {
        "n": len(ids), "bgr_correct": pm["both_correct"] + pm["a_only_correct"],
        "rgb_correct": pm["both_correct"] + pm["b_only_correct"],
        "both_correct": pm["both_correct"], "bgr_only_correct": pm["a_only_correct"],
        "rgb_only_correct": pm["b_only_correct"], "neither_correct": pm["neither_correct"],
        "discordant": pm["discordant"], "mcnemar_exact_p": pm["mcnemar_exact_p"],
        "edit_sum_bgr": pm["edit_sum_a"], "edit_sum_rgb": pm["edit_sum_b"],
        "changed": pm["changed"],
        "by_group": {
            "cars_133": _paired(a, b, cars_ids),
            "crops_42": _paired(a, b, crops_ids),
        },
        "by_cat": {c: _paired(a, b, [i for i in ids if FINAL[i]["cat_code"] == c])
                   for c in sorted({FINAL[i]["cat_code"] for i in ids})},
    }
    exp["paired_bgr_vs_rgb"]["by_group"]["cars_133"].pop("changed", None)
    exp["paired_bgr_vs_rgb"]["by_group"]["crops_42"].pop("changed", None)
    for c in exp["paired_bgr_vs_rgb"]["by_cat"]:
        exp["paired_bgr_vs_rgb"]["by_cat"][c].pop("changed", None)
    exp["conclusion"] = {
        "bgr_whole_correct": exp["paired_bgr_vs_rgb"]["bgr_correct"],
        "rgb_whole_correct": exp["paired_bgr_vs_rgb"]["rgb_correct"],
        "bgr_whole_acc": per_ch["bgr"]["whole"]["acc"],
        "rgb_whole_acc": per_ch["rgb"]["whole"]["acc"],
        "bgr_char_acc_micro": per_ch["bgr"]["char"]["acc_micro"],
        "rgb_char_acc_micro": per_ch["rgb"]["char"]["acc_micro"],
        "bgr_char_correct": per_ch["bgr"]["char"]["correct"], "bgr_char_total": per_ch["bgr"]["char"]["total"],
        "rgb_char_correct": per_ch["rgb"]["char"]["correct"], "rgb_char_total": per_ch["rgb"]["char"]["total"],
        "rgb_only_correct_ids": [c["id"] for c in pm["changed"] if c["whole_b"] == 1 and c["whole_a"] == 0],
        "bgr_only_correct_ids": [c["id"] for c in pm["changed"] if c["whole_a"] == 1 and c["whole_b"] == 0],
        "changed_ids": [c["id"] for c in pm["changed"]],
        "note": "结论：LPRNet 训练时 BGR→RGB，推理端应使用 channel_order=rgb；bgr 在整牌上几乎全错（详见上表）。",
    }
    exp["notes"] = [
        "RGB 臂 = 最终配置（channel_order=rgb）；BGR 臂 = 仅将 recognizer.channel_order 设为 bgr（保留训练端 BGR→RGB 的缺失，用于量化原仓库通道不一致的影响）。",
        "裁剪 42 张（P1 21/P2 14/P5 7）在最终配置下走裁剪直通（不走 YOLO），两臂输入模式一致；若某行检测/直通行为不同见 per_channel.crop_summary。",
        "早期探针（2×2 直通 raw/enh，42 张）见 results/reports/channel_probe_diag.json，仅作诊断参考，不作为最终消融指标；最终结论以上表（整牌/字符/逐图差异）为准。",
    ]
    return exp, recs_out


# ══════════════════════════════════════════════════════════════
# 失败/异常清单
# ══════════════════════════════════════════════════════════════
def build_failures() -> dict:
    recs = [FINAL[r["id"]] for r in GT] if len(FINAL) == 400 else []
    if not recs:
        return {"available": False}
    failed = [r for r in recs if r.get("status") in ("failed", "error") or r.get("error")]
    mis = [r for r in recs if r.get("label_scope") == "mainland_truth" and r.get("whole_match") == 0]
    ref_mis = [r for r in recs if r.get("label_scope") in ("hk_macau_truth", "foreign_reference")
               and r.get("ref_match") == 0]
    return {
        "available": True,
        "failed_count": len(failed),
        "failed_rows": [sample_row(r) for r in failed],
        "mainland_misrecognized_count": len(mis),
        "mainland_misrecognized": [
            {"id": r["id"], "cat_code": r["cat_code"], "sub_name": r["sub_name"], "eval_split": r["eval_split"],
             "gt_norm": r["gt_norm"], "pred_norm": r["pred_norm"], "edit": r.get("edit"),
             "status": r["status"], "confidence": r.get("confidence"), "det_count": r.get("det_count"),
             "input_mode": r.get("input_mode"), "rect_method": r.get("rect_method"),
             "enhancement_applied": r.get("enhancement_applied"), "warnings": r.get("warnings"),
             "issues": r.get("issues")}
            for r in mis
        ],
        "reference_mismatch_count": len(ref_mis),
        "reference_mismatch": [
            {"id": r["id"], "cat_code": r["cat_code"], "sub_name": r["sub_name"], "eval_split": r["eval_split"],
             "gt_norm": r["gt_norm"], "pred_norm": r["pred_norm"], "ref_edit": r.get("ref_edit"),
             "status": r["status"], "region_pred": r.get("region_pred"), "pending_extension": r.get("pending_extension")}
            for r in ref_mis
        ],
        "issue_counts": dict(Counter(i for r in recs for i in (r.get("issues") or []))),
        "warning_counts": dict(Counter(w for r in recs for w in (r.get("warnings") or []))),
        "by_cat_failed": dict(Counter(r["cat_code"] for r in failed)),
        "by_cat_misrecognized_mainland": dict(Counter(r["cat_code"] for r in mis)),
    }


# ══════════════════════════════════════════════════════════════
# 主流程
# ══════════════════════════════════════════════════════════════
def main() -> int:
    t0 = time.time()
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    load_sources()

    # 数据一致性检查
    checks: dict = {}
    if MASTER and PASS1:
        ids = [r["id"] for r in GT if r["eval_split"] != "blind" and r["id"] in MASTER and r["id"] in PASS1]
        diff = [i for i in ids if MASTER[i].get("pred_norm") != PASS1[i].get("pred_norm")]
        checks["master_vs_pass1_nonblind"] = {"n": len(ids), "pred_identical": len(ids) - len(diff),
                                              "pred_diff": len(diff), "diff_ids": diff}
    if len(FINAL) == 400:
        blind = [r for r in GT if r["eval_split"] == "blind"]
        bad = [r["id"] for r in blind if r["id"] not in PASS1]
        checks["blind_source"] = {"n_blind": len(blind), "missing_in_pass1": bad}
    SOURCES["checks"] = checks

    builders = [("exp01", build_exp01), ("exp02", build_exp02), ("exp03", build_exp03),
                ("exp04", build_exp04), ("exp05", build_exp05), ("exp06", build_exp06),
                ("exp07", build_exp07), ("exp08", build_exp08), ("exp09", build_exp09),
                ("exp10", build_exp10), ("exp11", build_exp11), ("exp12", build_exp12)]

    exps: dict = {}
    for name, fn in builders:
        try:
            exp, recs = fn()
            if recs and any(isinstance(r, dict) and "id" in r and "cat_code" in r for r in recs):
                try:
                    exp["detection_fallback"] = fallback_block(recs)
                except Exception:  # noqa: BLE001
                    pass
            exps[name] = exp
            d = EXP_DIR / name
            d.mkdir(parents=True, exist_ok=True)
            E.write_json(d / "metrics.json", exp)
            if recs:
                E.write_csv(d / "per_sample.csv", recs)
            print(f"  [{name}] ok  n_gt={exp.get('n_gt')}  rows_out={len(recs)}", flush=True)
        except Exception as exc:
            import traceback
            traceback.print_exc()
            exps[name] = {"experiment": name, "error": f"{type(exc).__name__}: {exc}"}
            print(f"  [{name}] FAILED: {exc}", flush=True)

    # 消融
    try:
        abl, abl_recs = build_ablation()
        d = EXP_DIR / "ablation"
        d.mkdir(parents=True, exist_ok=True)
        E.write_json(d / "metrics.json", abl)
        E.write_json(REPORT_DIR / "channel_order_ablation.json", abl)
        if abl_recs:
            E.write_csv(d / "per_sample.csv", abl_recs)
        print(f"  [ablation] ok  available={abl.get('available')}", flush=True)
    except Exception as exc:
        import traceback
        traceback.print_exc()
        abl = {"experiment": "ablation_channel_order", "available": False, "error": str(exc)}
        print(f"  [ablation] FAILED: {exc}", flush=True)

    failures = build_failures()

    # blind 30 独立小节
    blind_section = {}
    if len(FINAL) == 400:
        blind_rows = [r for r in GT if r["eval_split"] == "blind"]
        blind_recs = [FINAL[r["id"]] for r in blind_rows]
        blind_section = {
            "n": len(blind_rows),
            "note": "blind 30 行仅在最终一次运行（exp12 pass1，最终配置）出现；未用于调参/选型/阈值选择；分子/分母单列。",
            "by_cat": {c: {"n": sum(1 for r in blind_rows if r["cat_code"] == c),
                           "n_mainland_truth": sum(1 for r in blind_rows if r["cat_code"] == c and r["label_scope"] == "mainland_truth"),
                           "recognition": rec_metrics([FINAL[r["id"]] for r in blind_rows if r["cat_code"] == c]),
                           "status": compact_status([FINAL[r["id"]] for r in blind_rows if r["cat_code"] == c])}
                       for c in ("P1", "P2", "P3", "P4", "P5")},
            "recognition_mainland_18": rec_metrics(blind_recs),
            "status": compact_status(blind_recs),
            "rows": [sample_row(r) for r in blind_recs],
        }

    protocol = {
        "gt_source": "dataset/annotations/ground_truth.csv（400 行）+ dataset/annotations/dataset_stats.json；唯一数据口径",
        "text_normalization": "pred/gt 均 normalize：大写、去空格/连字符/间隔点（eval_lib.norm_text）；pred 取 pipeline 返回的 plate_text",
        "recognition_scope": "整牌/字符指标只在 label_scope=='mainland_truth' 计算（250 行；dev 175/test 57/blind 18）；其它行不计入、不剔除",
        "whole_plate": "整牌完全一致（normalize 后字符串相等）为正确；failed 预测为空串 → 整牌错误、计入分母；另报 Wilson 95% CI",
        "char_micro": "1 - Σ编辑距离 / Σlen(gt)；char_total=Σlen(gt)=1770（全量 mainland_truth 250 行）；另报 macro（逐图 1-edit/len 的均值）、7/8 位分开、逐位准确率",
        "detection": "GT=bbox 且 has_bbox==1 & bbox_space=='image'（221 行：C1 50, C2 50, C3-DB 20, C5 40, C6 30, AMVD 31）；IoU≥0.5 贪心匹配，单 GT/图；主口径 DET_CONF=0.25，附 0.10/0.50 与 IoU 0.3/0.7；top1 与 all 两口径；failed 计 FN",
        "reference_consistency": "港澳/外国只报参考一致率（探索性），不报准确率；foreign_reference 为弱标签；香港 8 行为 none 无参考",
        "status": "success / warning / failed（+ error=调用异常）；failed 计入错误、不剔除；needs_review 与 issues/warnings 单独统计",
        "blind": "30 行只在最终一次运行（exp12 pass1）计入并单列；不参与任何调参；报告分子/分母",
        "splits": "dev（开发/调参）、test（固定测试）、blind（最终一次）；main=dev+test",
        "enhancement": "none/adaptive/legacy_fixed；增强前后质量：before=矫正图 analyze_quality，after=增强图 analyze_quality",
        "timing": "wall_ms=调用 recognize_vehicle 端到端（不含读图）；total_ms=pipeline 的 total_inference_time_ms（检测+透视+增强+识别，不含质量分析）；各阶段单独计时",
    }

    results = {
        "generated_at": E.now_str(),
        "project": "数据结构-车牌识别（YOLOv11-Pose + 透视矫正 + 质量感知增强 + LPRNet + 地区感知校验）",
        "protocol": protocol,
        "environment": E.env_info(),
        "sources": SOURCES,
        "experiments": exps,
        "ablation_bgr_rgb": abl,
        "blind_30": blind_section,
        "failures": failures,
        "metric_definitions": {
            "whole": "整牌完全正确数/可评数（mainland_truth，failed 计错）",
            "char_micro": "字符正确数/字符总数 = 1 - Σedit/Σlen(gt)",
            "char_macro": "逐图字符准确率（1-ed/len）的宏平均",
            "per_position": "按 GT 位置对齐（Levenshtein 回溯）统计逐位正确率；7/8 位样本分别计入各位置",
            "detection_top1": "conf≥阈值候选中最高分者：IoU≥阈值→TP；否则 FP 且 FN；无候选→FN",
            "detection_all": "conf≥阈值全部候选按 conf 降序贪心：单 GT/图，最高分匹配者 TP，其余 FP；无 TP→FN",
            "pending_extension": "region_supported=False 且 issues 含『待扩展』；不是识别准确率",
            "reference_consistency": "pred_norm 与参考文本完全一致的比例（探索性，非准确率）",
        },
        "artifacts": {
            "metrics_per_exp": "results/experiments/expNN/metrics.json",
            "per_sample_per_exp": "results/experiments/expNN/per_sample.csv",
            "raw": {
                "master": "results/experiments/master/per_sample.json",
                "ablation": "results/experiments/ablation/per_sample.json",
                "exp10": "results/experiments/exp10/mode_{none,legacy_fixed}_per_sample.json",
                "exp11": "results/experiments/exp11/{gpu,cpu}_per_sample.json",
                "exp12": "results/experiments/exp12/{pass1,pass2}_per_sample.json, memory_timeline.csv",
                "detection": "results/experiments/detection/raw_detections.json",
            },
        },
    }
    E.write_json(REPORT_DIR / "experiment_results.json", results)

    # 运行摘要
    lines = [f"analysis @ {E.now_str()}  ({time.time() - t0:.1f}s)", f"sources: {json.dumps(SOURCES.get('checks', {}), ensure_ascii=False)}"]
    for name in ("exp01", "exp02", "exp03", "exp04", "exp05", "exp06", "exp07", "exp08", "exp09", "exp10", "exp11", "exp12"):
        e = exps.get(name, {})
        if name in ("exp01", "exp04", "exp05", "exp06", "exp07"):
            g = e.get("groups", {})
            txt = []
            for k, v in g.items():
                w = v.get("recognition", {}).get("whole", {})
                c = v.get("recognition", {}).get("char", {})
                if w.get("n"):
                    txt.append(f"{k}: {w.get('correct')}/{w.get('n')} char {c.get('correct')}/{c.get('total')}")
            lines.append(f"{name}: " + " | ".join(txt))
        elif name == "exp10":
            recs = e.get("modes", {})
            lines.append("exp10: " + " | ".join(
                f"{m}: whole {recs[m].get('recognition_mainland', {}).get('whole', {}).get('correct')}/{recs[m].get('recognition_mainland', {}).get('whole', {}).get('n')}"
                for m in ("none", "adaptive", "legacy_fixed") if recs.get(m, {}).get("available")))
        elif name == "exp11":
            sp = e.get("speedup", {}).get("all", {})
            walls = sp.get("wall_ms") or {}
            tot = sp.get("total_ms") or {}
            lines.append(f"exp11: wall gpu {walls.get('gpu_mean')} cpu {walls.get('cpu_mean')} speedup {walls.get('speedup_mean')}x | total gpu {tot.get('gpu_mean')} cpu {tot.get('cpu_mean')} speedup {tot.get('speedup_mean')}x")
        elif name == "exp12":
            p1 = e.get("pass1", {})
            w = p1.get("recognition_mainland_250", {}).get("whole", {})
            c = p1.get("recognition_mainland_250", {}).get("char", {})
            lines.append(f"exp12: whole {w.get('correct')}/{w.get('n')} char {c.get('correct')}/{c.get('total')} status {p1.get('status', {}).get('status')}")
        else:
            lines.append(f"{name}: n_gt={e.get('n_gt')}")
    if abl.get("available"):
        con = abl["conclusion"]
        lines.append(f"ablation: bgr {con['bgr_whole_correct']}/175 (char {con['bgr_char_acc_micro']}) vs rgb {con['rgb_whole_correct']}/175 (char {con['rgb_char_acc_micro']})")
    (REPORT_DIR / "analysis_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"analysis done in {time.time() - t0:.1f}s -> {REPORT_DIR / 'experiment_results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
