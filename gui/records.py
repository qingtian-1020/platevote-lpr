"""历史记录数据模型、CSV 字段与导出、人工修正比较。

设计要点
--------
* 记录与界面解耦：``HistoryRecord`` 是纯数据对象，主窗口只维护 ``list[HistoryRecord]``。
* 状态口径：
    - ``raw_status`` 为 pipeline 返回的 ``status``（success / warning / failed）；
    - ``review_state`` 为复核状态（reviewed / pending / none / failed）；
    - 人工修正后 ``review_state="reviewed"``，表格与 CSV 的「状态」显示为「已复核」，
      原始识别号码保留在「自动识别号码」，修正后号码写入「最终号码（人工修正后）」。
* CSV 使用 UTF-8 BOM（``utf-8-sig``），方便 Excel 直接打开中文。
* 人工修正比较优先调用 ``src.plate_validator.compare_correction``；若该模块暂不可用则使用
  本地等价回退，保证界面在 validator 未就绪时仍可工作。
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import statistics
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Sequence

from src.review_policy import (
    PRIORITY_LABELS,
    PRIORITY_ORDER,
    REVIEW_REASON_LABELS,
    compute_review_assessment,
    make_review_event,
    normalize_review_plate,
    validate_review_plate_input,
)

# ---------------------------------------------------------------------------
# 字段与显示映射
# ---------------------------------------------------------------------------
CSV_FIELDS: list[str] = [
    "序号",
    "文件名",
    "图片路径",
    "自动识别号码",
    "最终号码（人工修正后）",
    "是否人工修正",
    "车牌类别",
    "地区",
    "状态",
    "可信度评分",
    "识别置信度评分",
    "检测置信度",
    "检测耗时ms",
    "透视耗时ms",
    "增强耗时ms",
    "识别耗时ms",
    "总耗时ms",
    "端到端耗时ms",
    "原图质量耗时ms",
    "复核状态",
    "复核时间",
    "识别时间",
    "错误信息",
    "增强模式",
    "预警信息",
    "问题信息",
    # 第五阶段：识别决策追踪字段（追加在末尾，保持既有 26 列顺序兼容）
    "原始OCR文本",
    "修复前文本",
    "修复后文本",
    "修复操作",
    "修复原因",
    "删除字符位置",
    "删除字符置信度",
    "原始字符置信度",
    "最终字符置信度",
    "地区判定来源",
    "文本预判地区",
    "最终判定地区",
    "地区匹配规则",
    "地区判定原因",
    "置信度来源",
    "车牌样式证据",
    "检测框信息",
    "处理建议",
    "增强信息",
    # 人工复核中心：三层状态、风险分流与审计字段（追加在末尾，保持旧列顺序兼容）
    "处理状态",
    "复核状态码",
    "风险评分",
    "复核优先级",
    "复核原因",
    "复核说明",
    "复核人",
    "修正次数",
    "复核历史数",
    "复核耗时ms",
]

REGION_LABELS: dict[str, str] = {
    "mainland": "中国大陆",
    "hongkong": "中国香港",
    "macau": "中国澳门",
    "foreign": "外国",
    "unknown": "未知",
}

REGION_HINT_ITEMS: list[tuple[str, str]] = [
    ("auto", "自动判断"),
    ("mainland", "中国大陆"),
    ("hongkong", "中国香港"),
    ("macau", "中国澳门"),
    ("foreign", "外国"),
]

ENHANCEMENT_MODE_LABELS: dict[str, str] = {
    "none": "未增强",
    "adaptive": "自适应增强",
    "legacy_fixed": "固定增强",
    "": "—",
}

# 表格 / CSV 中的「状态」列（短标签）
STATUS_TABLE_LABELS: dict[str, str] = {
    "success": "成功",
    "warning": "待复核",
    "failed": "失败",
    "reviewed": "已复核",
}

# 徽章 / 提示中的状态全称
STATUS_FULL_LABELS: dict[str, str] = {
    "idle": "待识别",
    "loading": "模型加载中…",
    "ready": "模型就绪",
    "running": "识别中…",
    "success": "识别成功",
    "warning": "待人工复核",
    "failed": "识别失败",
    "reviewed": "已复核",
}

# 复核状态列（三层状态模型）
REVIEW_LABELS: dict[str, str] = {
    "not_required": "无需复核",
    "pending": "待复核",
    "in_progress": "复核中",
    "approved": "已确认",
    "rejected": "无法确认",
    "escalated": "已升级",
    # 兼容旧记录值
    "reviewed": "已确认",
    "none": "无需复核",
    "failed": "待复核",
}

EFFECTIVE_STATUS_LABELS: dict[str, str] = {
    "confirmed": "已确认",
    "pending": "待处理",
    "unresolved": "未解决",
    "manual_entry": "人工补录",
}

RAW_STATUS_LABELS: dict[str, str] = {
    "success": "自动成功",
    "warning": "自动存疑",
    "failed": "自动失败",
}

REVIEW_STATE_ORDER = {
    "pending": 0,
    "in_progress": 1,
    "not_required": 2,
    "approved": 3,
    "rejected": 4,
    "escalated": 5,
}


def normalize_review_state(value: Any) -> str:
    """把旧版 review_state 值迁移到新的六态模型。"""
    raw = str(value or "").strip().lower()
    if raw in ("none", ""):
        return "not_required"
    if raw == "reviewed":
        return "approved"
    if raw == "failed":
        return "pending"
    if raw in ("not_required", "pending", "in_progress", "approved", "rejected", "escalated"):
        return raw
    return "not_required"


# ---------------------------------------------------------------------------
# 时间工具
# ---------------------------------------------------------------------------
def now_text() -> str:
    """本地时间字符串（含毫秒），用于「识别时间」。"""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def now_iso() -> str:
    """ISO 8601 本地时间（含时区偏移），用于「复核时间」。"""
    return datetime.now().astimezone().isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# 人工修正比较
# ---------------------------------------------------------------------------
def _fallback_compare(auto_text: str, corrected_text: str) -> dict[str, Any]:
    auto = (auto_text or "").strip()
    corrected = (corrected_text or "").strip()
    if auto == corrected:
        return {"corrected": False, "changed_chars": [], "note": "未修改"}
    changed: list[str] = []
    if len(auto) == len(corrected):
        for a, b in zip(auto, corrected):
            if a != b:
                changed.append(f"{a}→{b}")
    else:
        common = min(len(auto), len(corrected))
        for i in range(common):
            if auto[i] != corrected[i]:
                changed.append(f"{auto[i]}→{corrected[i]}")
        if len(auto) > common:
            changed.append(f"删除「{auto[common:]}」")
        if len(corrected) > common:
            changed.append(f"补入「{corrected[common:]}」")
    note = f"人工修正：{auto or '（空）'} → {corrected}"
    return {"corrected": True, "changed_chars": changed, "note": note}


def compare_texts(auto_text: str, corrected_text: str) -> dict[str, Any]:
    """比较自动识别结果与人工最终号码。

    优先调用 ``src.plate_validator.compare_correction(auto_text, corrected_text)``；
    返回统一结构 ``{"corrected": bool, "changed_chars": list[str], "note": str}``。
    """
    auto = (auto_text or "").strip()
    corrected = (corrected_text or "").strip()
    try:  # 延迟导入：validator 由其他成员维护，缺失时不影响界面启动
        from src.plate_validator import compare_correction  # type: ignore

        info = compare_correction(auto, corrected)
        if isinstance(info, dict):
            raw_changed = info.get("changed_chars", [])
            if isinstance(raw_changed, (list, tuple)):
                changed = [str(x) for x in raw_changed]
            elif isinstance(raw_changed, (int, float)) and not isinstance(raw_changed, bool):
                # 校验模块的 changed_chars 是编辑距离（int）；界面/记录需要字符级差异列表，
                # 这里按 before/after 派生（仅用于展示「修正 N 处」与 record.json 记录）。
                fb = _fallback_compare(
                    str(info.get("before") if info.get("before") is not None else auto),
                    str(info.get("after") if info.get("after") is not None else corrected),
                )
                changed = list(fb["changed_chars"]) if fb.get("corrected") else []
            else:
                changed = []
            if "corrected" in info:
                corrected_flag = bool(info.get("corrected"))
            else:
                corrected_flag = auto != corrected
            note = str(info.get("note") or "")
            if not note:
                note = "未修改" if not corrected_flag else f"人工修正：{auto or '（空）'} → {corrected}"
            return {"corrected": corrected_flag, "changed_chars": changed, "note": note}
    except Exception:
        pass
    return _fallback_compare(auto, corrected)


# ---------------------------------------------------------------------------
# 记录
# ---------------------------------------------------------------------------
def _safe_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _safe_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _image_hw(image: Any) -> tuple[int, int]:
    """从 BGR ndarray 读取 (width, height)，异常时返回 (0, 0)。"""
    try:
        shape = getattr(image, "shape", None)
        if shape is not None and len(shape) >= 2:
            return int(shape[1]), int(shape[0])
    except Exception:
        pass
    return 0, 0


def _safe_float_list(value: Any) -> list[float]:
    """把字符置信度序列规范为 ``list[float]``；坏值跳过，不抛异常。"""
    if not isinstance(value, (list, tuple)):
        return []
    out: list[float] = []
    for item in value:
        parsed = _safe_float(item)
        if parsed is not None:
            out.append(float(parsed))
    return out


def _safe_dict(value: Any) -> dict[str, Any] | None:
    return dict(value) if isinstance(value, dict) else None


def _json_compact(value: Any) -> str:
    """CSV 里的嵌套证据字段：紧凑 JSON；空值输出空串。"""
    if value is None or value == "" or value == [] or value == {}:
        return ""
    try:
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)
    except (TypeError, ValueError):
        return str(value)


def _format_conf_list(values: Sequence[float]) -> str:
    return " ".join(f"{float(v):.4f}" for v in values)


def format_repair_action(postprocess: Any) -> str:
    """把 ``postprocess`` 中的删除动作格式化为 ``删除 'U' @4``（未修复返回空串）。"""
    if not isinstance(postprocess, dict) or not postprocess.get("repair_applied"):
        return ""
    removed = postprocess.get("removed_char")
    index = postprocess.get("removed_index")
    if removed is None or index is None:
        return "修复已应用"
    return f"删除 '{removed}' @{index}"


def format_trace_summary(record: "HistoryRecord") -> tuple[str, str]:
    """返回 (界面简短追踪文本, 完整 tooltip)。

    只读取 ``HistoryRecord`` 中已经保留的 pipeline 字段，不重新计算规则。
    """
    raw = record.raw_plate_text or ""
    auto = record.auto_plate or ""
    pp = record.postprocess if isinstance(record.postprocess, dict) else {}
    rd = record.region_decision if isinstance(record.region_decision, dict) else {}

    line1 = f"原始 OCR：{raw or '—'}  ·  自动识别（规则处理后）：{auto or '—'}"
    if pp.get("repair_applied"):
        removed_conf = _safe_float(pp.get("removed_confidence"))
        conf_text = f"{removed_conf:.4f}" if removed_conf is not None else "—"
        line1 += (
            f"  ·  修复：{pp.get('original_text') or raw or '—'} → "
            f"{pp.get('corrected_text') or auto or '—'}"
            f"（{format_repair_action(pp) or '已修复'}，删除位置信度 {conf_text}）"
        )
    else:
        line1 += "  ·  修复：未触发"

    if rd:
        line2 = (
            f"地区决策：{rd.get('source') or '—'} · "
            f"{rd.get('text_region') or '—'} → {rd.get('final_region') or '—'} · "
            f"{rd.get('matched_rule') or '—'}"
        )
    else:
        line2 = "地区决策：—"

    if record.char_confidences:
        pairs = " ".join(
            f"{ch}:{conf:.2f}"
            for ch, conf in zip(record.auto_plate or "", record.char_confidences)
        )
        if pairs:
            line2 += f"  ·  字符置信度：{pairs}"

    tooltip_lines = [
        f"原始 OCR 文本：{raw or '（空）'}",
        f"自动识别号码（规则处理后）：{auto or '（空）'}",
        f"最终号码（人工修正后）：{record.final_plate or '（空）'}",
        f"修复动作：{format_repair_action(pp) or '未触发'}",
        f"修复原因：{pp.get('repair_reason') or '—'}",
        f"原始字符置信度：{_format_conf_list(record.raw_char_confidences) or '—'}",
        f"最终字符置信度：{_format_conf_list(record.char_confidences) or '—'}",
        f"地区决策来源：{rd.get('source') or '—'}",
        f"文本预判地区：{rd.get('text_region') or '—'}",
        f"最终判定地区：{rd.get('final_region') or '—'}",
        f"地区匹配规则：{rd.get('matched_rule') or '—'}",
        f"地区判定原因：{rd.get('reason') or '—'}",
        f"置信度来源：{record.confidence_source or '—'}",
        f"车牌样式证据：{_json_compact(record.plate_style) or '—'}",
        f"处理建议：{record.suggestion or '—'}",
    ]
    return f"{line1}\n{line2}", "\n".join(tooltip_lines)


def compare_record_result(record: "HistoryRecord", result: dict[str, Any] | None) -> dict[str, Any]:
    """核对 GUI 记录与保存时重跑 pipeline 的核心结果是否一致。

    比较“自动识别号码”而不是人工最终号码，避免把人工修正误报为不一致。
    """
    res = result if isinstance(result, dict) else {}
    mismatches: list[dict[str, Any]] = []

    def text_pair(field: str, left: Any, right: Any) -> None:
        a = str(left or "").strip()
        b = str(right or "").strip()
        if a != b:
            mismatches.append({"field": field, "ui": a, "saved": b})

    text_pair("auto_plate", record.auto_plate, res.get("plate_text"))
    saved_raw = res.get("raw_plate_text")
    if saved_raw is None:
        saved_raw = res.get("plate_text")
    text_pair("raw_plate_text", record.raw_plate_text or record.auto_plate, saved_raw)
    text_pair("plate_type", record.plate_type or "未知", res.get("plate_type") or "未知")
    text_pair("region", record.region or "unknown", res.get("region") or "unknown")
    if bool(record.format_valid) != bool(res.get("format_valid", False)):
        mismatches.append(
            {"field": "format_valid", "ui": bool(record.format_valid), "saved": bool(res.get("format_valid", False))}
        )
    saved_trust = _safe_float(res.get("trust_score"))
    if record.trust_score is not None and saved_trust is not None:
        if abs(float(record.trust_score) - float(saved_trust)) > 1e-6:
            mismatches.append({"field": "trust_score", "ui": float(record.trust_score), "saved": float(saved_trust)})
    return {"consistent": not mismatches, "mismatches": mismatches}


# ---------------------------------------------------------------------------
# 计时口径（推理耗时 vs 端到端耗时）
# ---------------------------------------------------------------------------
#: 推理耗时由四项分项构成：检测 + 透视 + 增强 + 识别。
COMPONENT_TIME_FIELDS: dict[str, str] = {
    "detect_ms": "detection_time_ms",
    "perspective_ms": "perspective_time_ms",
    "enhancement_ms": "enhancement_time_ms",
    "recognition_ms": "recognition_time_ms",
}
#: 端到端 wall 字段的兼容顺序：GUI worker 实测的 ``wall_ms`` 优先；
#: 其次兼容 pipeline 可能新增的 wall 字段名；最后才是通用 elapsed。
WALL_TIME_FIELDS: tuple[str, ...] = (
    "wall_ms",
    "wall_time_ms",
    "e2e_time_ms",
    "end_to_end_time_ms",
    "total_wall_time_ms",
)
#: 若 pipeline 显式给出「推理耗时」独立字段，优先采用。
INFERENCE_TIME_FIELDS: tuple[str, ...] = ("inference_time_ms", "inference_ms")


def derive_timings(res: dict[str, Any] | None) -> dict[str, Any]:
    """从 pipeline / worker 结果字典推导统一的计时口径（界面、CSV、批量统计共用）。

    口径
    ----
    * **推理耗时** (``inference_ms``) = 检测 + 透视 + 增强 + 识别（四项分项之和）。
      冻结 B 起 pipeline 的 ``total_inference_time_ms`` 在所有路径统一为四阶段之和
      （失败行 = 已执行分项之和），因此优先采用 pipeline 字段（``inference_source="pipeline_total"``）；
      仅当该字段缺失时才按四分量求和回退（``components``）；显式 ``inference_time_ms``
      最优先（``explicit``）。旧版 pipeline 在失败分支曾把 wall 写进 total，本函数按分项求和
      回退可避免把 wall 当推理（历史误解见 gui_design §7.4）。
    * **端到端耗时** (``wall_ms``) = 从读图到结果返回的 wall（含读图、原图质量分析、推理、
      校验与保存落盘）；由 GUI worker 实测写入 ``result["wall_ms"]``，若缺失则兼容读取
      pipeline 的 wall 字段。
    * **原图质量耗时** (``quality_ms``) = ``quality_time_ms``（原图 + 矫正车牌质量分析，
      不计入推理耗时，计入端到端）。
    """
    data = res or {}
    comps: dict[str, float | None] = {key: _safe_float(data.get(src)) for key, src in COMPONENT_TIME_FIELDS.items()}
    values = [float(v) for v in comps.values() if v is not None]
    reported_total = _safe_float(data.get("total_inference_time_ms"))
    explicit_inference: float | None = None
    for key in INFERENCE_TIME_FIELDS:
        explicit_inference = _safe_float(data.get(key))
        if explicit_inference is not None:
            break
    if explicit_inference is not None:
        inference: float | None = float(explicit_inference)
        inference_source = "explicit"
    elif reported_total is not None:
        # 冻结 B 起 pipeline 的 total_inference_time_ms 在所有路径统一为四阶段之和
        # （失败行 = 已执行分项之和），以 pipeline 字段为准；缺失时才回退分项求和。
        inference = float(reported_total)
        inference_source = "pipeline_total"
    elif values:
        inference = round(float(sum(values)), 3)
        inference_source = "components"
    else:
        inference = None
        inference_source = "none"
    wall: float | None = None
    wall_source = ""
    for key in WALL_TIME_FIELDS:
        value = _safe_float(data.get(key))
        if value is not None:
            wall = float(value)
            wall_source = key
            break
    return {
        "detect_ms": comps["detect_ms"],
        "perspective_ms": comps["perspective_ms"],
        "enhancement_ms": comps["enhancement_ms"],
        "recognition_ms": comps["recognition_ms"],
        "quality_ms": _safe_float(data.get("quality_time_ms")),
        "inference_ms": inference,
        "inference_source": inference_source,
        "reported_total_ms": reported_total,
        "wall_ms": wall,
        "wall_source": wall_source,
    }


def _stat_block(values: Iterable[float]) -> dict[str, Any]:
    """一组耗时值的统计：n / mean / median / p95 / max（空集各项为 None）。"""
    ordered = sorted(float(v) for v in values if v is not None)
    n = len(ordered)
    if n == 0:
        return {"n": 0, "mean": None, "median": None, "p95": None, "max": None}
    p95_index = max(0, min(n - 1, int(math.ceil(0.95 * n)) - 1))
    return {
        "n": n,
        "mean": round(sum(ordered) / n, 3),
        "median": round(float(statistics.median(ordered)), 3),
        "p95": round(ordered[p95_index], 3),
        "max": round(ordered[-1], 3),
    }


def summarize_timings(records: Sequence["HistoryRecord"]) -> dict[str, Any]:
    """按状态汇总一组记录的耗时：整体 + 按状态（success/warning/failed/reviewed）。

    每组返回：
    * ``inference``：推理耗时的 mean / median / p95 / max / n；
    * ``wall``：端到端耗时的 mean / median / p95 / max / n；
    * ``components``：检测 / 透视 / 质量分析 / 增强 / 识别 五项分项的 mean / median / p95 / max / n。
    """

    def group(recs: Sequence["HistoryRecord"]) -> dict[str, Any]:
        data = {
            "count": len(recs),
            "inference": _stat_block(r.total_ms for r in recs if r.total_ms is not None),
            "wall": _stat_block(r.wall_ms for r in recs if r.wall_ms is not None),
            "components": {
                "detect": _stat_block(r.detect_ms for r in recs if r.detect_ms is not None),
                "perspective": _stat_block(r.perspective_ms for r in recs if r.perspective_ms is not None),
                "quality": _stat_block(r.quality_ms for r in recs if r.quality_ms is not None),
                "enhancement": _stat_block(r.enhancement_ms for r in recs if r.enhancement_ms is not None),
                "recognition": _stat_block(r.recognition_ms for r in recs if r.recognition_ms is not None),
            },
        }
        return data

    recs = list(records)
    summary = group(recs)
    summary["by_status"] = {
        status: group([r for r in recs if r.effective_status == status])
        for status in ("success", "warning", "failed", "reviewed")
    }
    return summary


@dataclass
class BatchGroup:
    """历史记录的识别批次分组（按首次出现顺序）。"""

    batch_id: str
    label: str
    records: list["HistoryRecord"] = field(default_factory=list)
    counts: dict[str, int] = field(default_factory=dict)

    def summary_text(self) -> str:
        count = len(self.records)
        parts = [
            self.label,
            self.batch_id or "未标记批次",
            f"{count} 张",
            f"成功 {self.counts.get('success', 0)}",
            f"待复核 {self.counts.get('warning', 0)}",
            f"失败 {self.counts.get('failed', 0)}",
        ]
        if self.counts.get("reviewed", 0):
            parts.append(f"已复核 {self.counts.get('reviewed', 0)}")
        return " · ".join(parts)


def batch_display_label(batch_id: str) -> str:
    """把批次 ID 转成界面可读名称（不改写原始 ID）。"""
    value = str(batch_id or "").strip()
    if not value:
        return "未标记批次"
    if value.startswith("single_"):
        return "单张识别"
    if value.startswith("batch_") or value.startswith("batch_dev"):
        return "批量识别"
    return "识别批次"


def group_records_by_batch(records: Sequence["HistoryRecord"]) -> list[BatchGroup]:
    """按 ``batch_id`` 将记录分组，保持批次与组内记录的原始顺序。

    同一批次在界面上连续显示；空 ``batch_id``（旧记录/测试夹具）归入同一个
    “未标记批次”组，不丢弃任何记录。
    """
    groups: list[BatchGroup] = []
    by_key: dict[str, BatchGroup] = {}
    for record in records:
        key = str(record.batch_id or "").strip()
        group = by_key.get(key)
        if group is None:
            group = BatchGroup(batch_id=key, label=batch_display_label(key))
            by_key[key] = group
            groups.append(group)
        group.records.append(record)
    for group in groups:
        group.counts = count_records(group.records)
    return groups


# ---------------------------------------------------------------------------
# 图片身份与识别版本
# ---------------------------------------------------------------------------
_SHA256_CACHE: dict[tuple[str, int, int], str] = {}


def normalize_image_identity_path(path: Any) -> str:
    """规范化图片路径（绝对路径 + 平台大小写归一），作为图片身份的一部分。"""
    text = str(path or "").strip()
    if not text:
        return ""
    try:
        resolved = Path(text).expanduser().resolve(strict=False)
    except (OSError, RuntimeError):
        resolved = Path(text)
    return os.path.normcase(str(resolved))


def compute_image_sha256(path: Any) -> str:
    """计算图片文件 SHA-256（按路径+mtime+size 缓存）；文件不可读返回空串。"""
    text = str(path or "").strip()
    if not text:
        return ""
    p = Path(text)
    try:
        stat = p.stat()
    except OSError:
        return ""
    key = (normalize_image_identity_path(text), int(stat.st_mtime_ns), int(stat.st_size))
    cached = _SHA256_CACHE.get(key)
    if cached:
        return cached
    digest = hashlib.sha256()
    try:
        with open(p, "rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError:
        return ""
    value = digest.hexdigest()
    _SHA256_CACHE[key] = value
    return value


def image_identity_of(record: "HistoryRecord") -> str:
    """图片身份：优先内容 SHA-256（同内容不同路径视为同一张图），否则规范化路径。"""
    sha = str(getattr(record, "image_sha256", "") or "").strip().lower()
    if sha:
        return f"sha256:{sha}"
    path_key = normalize_image_identity_path(getattr(record, "image_path", ""))
    if path_key:
        return f"path:{path_key}"
    name = Path(str(getattr(record, "filename", "") or "")).name
    return f"name:{name}" if name else ""


def latest_version_map(records: Iterable["HistoryRecord"]) -> dict[str, "HistoryRecord"]:
    """图片身份 → 该图片在列表中的最新识别版本（按出现顺序最后一条）。"""
    latest: dict[str, HistoryRecord] = {}
    for record in records:
        latest[image_identity_of(record)] = record
    return latest


def latest_versions(records: Iterable["HistoryRecord"]) -> list["HistoryRecord"]:
    """只保留每张图片的最新识别版本，保持其出现顺序；旧版本不删除、仅不计入默认统计。"""
    items = list(records)
    latest = latest_version_map(items)
    return [record for record in items if latest.get(image_identity_of(record)) is record]


def version_role_map(records: Iterable["HistoryRecord"]) -> dict[int, str]:
    """``id(record) -> "latest" / "historical"``，用于界面区分最新与历史版本。"""
    items = list(records)
    latest = latest_version_map(items)
    return {
        id(record): ("latest" if latest.get(image_identity_of(record)) is record else "historical")
        for record in items
    }


@dataclass(eq=False)
class HistoryRecord:
    """一条识别记录（同时对应历史表中的一行与 CSV 中的一行）。

    注意：``eq=False`` 使用对象身份比较——``result`` 内可能含 numpy 数组，
    若按字段比较会在 ``record in records`` / ``list.index`` 时触发歧义异常。
    """

    index: int
    filename: str
    image_path: str
    image_sha256: str = ""  # 图片内容 SHA-256（可读文件时计算；与规范化路径共同构成图片身份）
    auto_plate: str = ""
    final_plate: str = ""
    corrected: bool = False
    changed_chars: list[str] = field(default_factory=list)
    correction_note: str = ""
    plate_type: str = ""
    region: str = "unknown"
    raw_status: str = "success"
    region_supported: bool = False
    format_valid: bool = False
    trust_score: float | None = None
    confidence: float | None = None
    detection_confidence: float | None = None
    detect_ms: float | None = None
    perspective_ms: float | None = None
    enhancement_ms: float | None = None
    recognition_ms: float | None = None
    total_ms: float | None = None  # 推理耗时 = 检测 + 透视 + 增强 + 识别（不含读图/质量分析/保存）
    wall_ms: float | None = None  # 端到端耗时 = 读图 → 结果返回（含原图质量分析、推理、校验与保存落盘）
    quality_ms: float | None = None  # 原图 + 矫正车牌质量分析耗时（不计入推理，计入端到端）
    pipeline_total_ms: float | None = None  # pipeline 原始 total_inference_time_ms（仅诊断；旧版失败路径可能为 wall）
    inference_source: str = ""
    wall_source: str = ""
    enhancement_mode: str = ""
    enhance_enabled: bool = True
    enhancement_applied: bool | None = None
    region_hint: str = "auto"
    # 第五阶段：识别决策追踪字段（与 pipeline 返回契约对齐，只读消费，不在 GUI 重算规则）
    raw_plate_text: str = ""
    raw_char_confidences: list[float] = field(default_factory=list)
    char_confidences: list[float] = field(default_factory=list)
    postprocess: dict[str, Any] | None = None
    region_decision: dict[str, Any] | None = None
    plate_style: dict[str, Any] | None = None
    detections: list[dict[str, Any]] = field(default_factory=list)
    suggestion: str = ""
    confidence_source: str = ""
    enhancement: dict[str, Any] | None = None
    save_consistency: dict[str, Any] | None = None
    warnings: list[str] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)
    error: str = ""
    record_id: str = ""
    review_state: str = "not_required"
    review_time: str = ""
    # 人工复核中心：风险分流、原因、审计历史与耗时
    review_score: int = 0
    review_priority: str = ""
    review_reasons: list[str] = field(default_factory=list)
    reviewer_id: str = ""
    review_history: list[dict[str, Any]] = field(default_factory=list)
    review_version: int = 0
    correction_count: int = 0
    review_reason_code: str = ""
    review_reason_note: str = ""
    review_started_at: str = ""
    review_finished_at: str = ""
    review_duration_ms: float | None = None
    recognized_at: str = ""
    image_width: int = 0
    image_height: int = 0
    saved_paths: dict[str, str] = field(default_factory=dict)
    batch_id: str = ""
    # 运行期结果（BGR ndarray 等），不参与 CSV/表格展示
    result: dict[str, Any] | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        self.review_state = normalize_review_state(self.review_state)
        if not self.record_id:
            self.record_id = f"R{int(self.index):04d}"

    # ---- 派生属性 ---------------------------------------------------------
    @property
    def region_label(self) -> str:
        return REGION_LABELS.get(self.region, self.region or "未知")

    @property
    def inference_ms(self) -> float | None:
        """推理耗时别名（= ``total_ms``；检测+透视+增强+识别）。"""
        return self.total_ms

    @property
    def is_reviewed(self) -> bool:
        """是否已经人工确认/补录（approved）。无法确认/升级不算完成。"""
        return self.review_state == "approved"

    @property
    def is_failed(self) -> bool:
        """自动失败且尚未完成人工补录/确认。"""
        return self.raw_status == "failed" and self.review_state != "approved"

    @property
    def effective_status(self) -> str:
        """最终业务处理状态：confirmed / pending / unresolved / manual_entry。

        映射规则：
        - success + not_required -> confirmed
        - warning/failed + pending/in_progress -> pending
        - approved：raw=failed -> manual_entry，其余 -> confirmed
        - rejected / escalated -> unresolved
        """
        state = normalize_review_state(self.review_state)
        if state == "approved":
            return "manual_entry" if self.raw_status == "failed" else "confirmed"
        if state in ("rejected", "escalated"):
            return "unresolved"
        if state == "not_required":
            return "confirmed" if self.raw_status == "success" else "pending"
        return "pending"

    @property
    def display_state(self) -> str:
        """界面徽章/历史筛选用的四分法状态（兼容旧视觉）：success/warning/failed/reviewed。"""
        state = normalize_review_state(self.review_state)
        if state == "approved":
            return "reviewed"
        if state in ("rejected", "escalated"):
            return "failed"
        if self.raw_status == "failed":
            return "failed"
        if self.raw_status == "warning":
            return "warning"
        if state in ("pending", "in_progress"):
            return "warning"
        return "success"

    @property
    def status_table_label(self) -> str:
        return STATUS_TABLE_LABELS.get(self.display_state, "失败")

    @property
    def status_full_label(self) -> str:
        return STATUS_FULL_LABELS.get(self.display_state, "识别失败")

    @property
    def effective_label(self) -> str:
        return EFFECTIVE_STATUS_LABELS.get(self.effective_status, self.effective_status)

    @property
    def raw_status_label(self) -> str:
        return RAW_STATUS_LABELS.get(self.raw_status, self.raw_status)

    @property
    def review_label(self) -> str:
        return REVIEW_LABELS.get(self.review_state, "—")

    @property
    def review_priority_label(self) -> str:
        return PRIORITY_LABELS.get(self.review_priority, "自动通过")

    @property
    def review_reason_text(self) -> str:
        labels = [REVIEW_REASON_LABELS.get(code, code) for code in self.review_reasons]
        return "；".join(dict.fromkeys(labels)) if labels else "—"

    @property
    def review_state_base(self) -> str:
        """未人工处理时按自动结果与风险分流给出的初始复核状态。"""
        if self.raw_status == "success" and not self.review_priority:
            return "not_required"
        if self.raw_status == "success" and self.review_priority not in ("P0", "P1", "P2", "P3"):
            return "not_required"
        return "pending"

    @property
    def enhancement_mode_label(self) -> str:
        label = ENHANCEMENT_MODE_LABELS.get(self.enhancement_mode, self.enhancement_mode or "—")
        if (
            self.enhance_enabled
            and self.enhancement_mode not in ("", "none")
            and self.enhancement_applied is False
        ):
            return f"{label}（未触发）"
        return label

    def set_auto_plate(self, plate_text: str) -> None:
        """初始化自动识别号码与最终号码（自动结果只读，不因复核而改写）。"""
        self.auto_plate = (plate_text or "").strip()
        self.final_plate = self.auto_plate

    def refresh_review_assessment(self, *, sample_key: str | None = None) -> dict[str, Any]:
        """按当前记录内容重算风险评分、优先级与复核原因。"""
        detections = self.detections
        mode = str((self.region_decision or {}).get("mode") or "")
        current = self.result if isinstance(self.result, dict) else {}
        payload = {
            "raw_status": self.raw_status,
            "plate_text": self.auto_plate or self.final_plate,
            "confidence": self.confidence,
            "detection_confidence": self.detection_confidence,
            "trust_score": self.trust_score,
            "format_valid": self.format_valid,
            "region_supported": self.region_supported,
            "detections": detections,
            "detection_confidence_present": True,
            "image_width": self.image_width,
            "image_height": self.image_height,
            "warnings": list(self.warnings),
            "issues": list(self.issues),
            "error": self.error,
            "detection_fallback_mode": str(
                current.get("detection_fallback_mode")
                or (self.postprocess or {}).get("detection_fallback_mode")
                or ""
            ),
            "source_mode": str(current.get("source_mode") or current.get("mode") or mode),
            "plate_crop": bool(current.get("plate_crop")),
            "filename": sample_key or self.filename or self.record_id,
        }
        assessment = compute_review_assessment(payload)
        self.review_score = int(assessment["review_score"])
        self.review_priority = str(assessment["review_priority"])
        self.review_reasons = list(assessment["review_reasons"])
        return assessment

    # ---- 复核操作与审计 ---------------------------------------------------
    def _last_event_id(self) -> str | None:
        if not self.review_history:
            return None
        return str(self.review_history[-1].get("event_id") or "") or None

    def _append_event(
        self,
        *,
        action: str,
        before_plate: str,
        after_plate: str,
        reason_code: str = "",
        reason_note: str = "",
        reviewer_id: str = "",
        before_state: str | None = None,
        before_effective: str | None = None,
        before_corrected: bool | None = None,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        reviewer = reviewer_id or self.reviewer_id or "local_reviewer"
        payload_extra: dict[str, Any] = {
            "before_state": normalize_review_state(before_state if before_state is not None else self.review_state),
            "before_effective": before_effective if before_effective is not None else self.effective_status,
            "before_corrected": bool(self.corrected if before_corrected is None else before_corrected),
        }
        if extra:
            payload_extra.update(extra)
        event = make_review_event(
            record_id=self.record_id or f"R{int(self.index):04d}",
            before_plate=before_plate,
            after_plate=after_plate,
            action=action,
            reason_code=reason_code,
            reason_note=reason_note,
            reviewer_id=reviewer,
            previous_event_id=self._last_event_id(),
            extra=payload_extra,
        )
        self.review_history.append(event)
        self.reviewer_id = reviewer
        self.review_time = str(event["review_time"])
        self.review_version += 1
        self._refresh_correction_fields()
        return event

    def _refresh_correction_fields(self) -> None:
        info = compare_texts(self.auto_plate, self.final_plate)
        self.corrected = bool(info.get("corrected", False))
        self.changed_chars = list(info.get("changed_chars") or [])
        if self.corrected:
            self.correction_note = str(info.get("note") or f"人工修正：{self.auto_plate} → {self.final_plate}")
        elif self.review_state == "approved":
            self.correction_note = self.correction_note or "人工复核确认无误（未修改号码）"
        self.correction_count = sum(
            1
            for e in self.review_history
            if e.get("action") in ("correct", "manual_entry", "revert")
            and e.get("before_plate") != e.get("after_plate")
        )

    def _finish_timing(self) -> None:
        self.review_finished_at = now_iso()
        if self.review_started_at:
            try:
                start = datetime.fromisoformat(self.review_started_at)
                end = datetime.fromisoformat(self.review_finished_at)
                self.review_duration_ms = max(0.0, (end - start).total_seconds() * 1000.0)
            except ValueError:
                self.review_duration_ms = None

    def start_review(self) -> None:
        """进入复核工作台时标记 in_progress，不改动历史与自动结果。"""
        if self.review_state in ("pending", "in_progress"):
            if self.review_state == "pending":
                self.review_state = "in_progress"
            if not self.review_started_at:
                self.review_started_at = now_iso()

    def submit_review(
        self,
        decision: str,
        final_plate: str | None = None,
        *,
        reason_code: str = "",
        reason_note: str = "",
        reviewer_id: str = "",
    ) -> dict[str, Any]:
        """提交一次人工复核决定，追加不可覆盖的审计事件。

        decision: confirm / correct / manual_entry / reject / escalate
        - confirm/correct/manual_entry -> review_state=approved
        - reject -> rejected；escalate -> escalated（最终均 unresolved）
        - 自动失败记录人工补录成功后 raw_status 仍保持 failed，不伪装自动成功。
        """
        decision = str(decision or "").strip().lower()
        aliases = {
            "confirm_correct": "confirm",
            "manual": "manual_entry",
            "reject_manual": "reject",
            "unable": "reject",
            "escalate_review": "escalate",
        }
        decision = aliases.get(decision, decision)
        if decision not in ("confirm", "correct", "manual_entry", "reject", "escalate"):
            raise ValueError(f"不支持的复核操作：{decision}")

        before = self.final_plate
        before_state = self.review_state
        before_effective = self.effective_status
        before_corrected = self.corrected
        if not self.review_started_at:
            self.review_started_at = now_iso()

        if decision == "confirm":
            if self.raw_status == "failed":
                raise ValueError("自动识别失败的记录不能直接确认无误，请使用人工补录或无法确认")
            target = normalize_review_plate(final_plate if final_plate is not None else self.auto_plate)
            if not target:
                target = normalize_review_plate(self.auto_plate)
            auto_norm = normalize_review_plate(self.auto_plate)
            if target and auto_norm and target != auto_norm:
                raise ValueError("确认无误要求最终号码与自动识别号码一致；如需修改请使用“确认修正”")
            self.final_plate = self.auto_plate if not target else target
            self.review_state = "approved"
            self.review_reason_code = reason_code or "other"
            self.review_reason_note = reason_note
            if before != self.final_plate:
                self.corrected = True
                self.correction_note = "人工复核确认无误"
            self._append_event(
                action="confirm",
                before_plate=before,
                after_plate=self.final_plate,
                reason_code=self.review_reason_code,
                reason_note=reason_note,
                reviewer_id=reviewer_id,
                before_state=before_state,
                before_effective=before_effective,
                before_corrected=before_corrected,
            )
            self._finish_timing()
            return {"event": self.review_history[-1], "effective_status": self.effective_status}

        if decision in ("correct", "manual_entry"):
            if self.raw_status == "failed" and decision == "correct":
                decision = "manual_entry"
            target = final_plate if final_plate is not None else self.final_plate
            check = validate_review_plate_input(target, region=self.region, strict=False)
            if not check["valid"]:
                raise ValueError("；".join(check["errors"]))
            normalized = check["normalized"]
            if decision == "correct" and normalize_review_plate(self.auto_plate) == normalized:
                # 与自动号码相同：语义上属于确认无误，避免制造一条无变化的修正日志
                self.final_plate = self.auto_plate if self.auto_plate else normalized
                self.review_state = "approved"
                self.review_reason_code = reason_code or "other"
                self.review_reason_note = reason_note
                self._append_event(
                    action="confirm",
                    before_plate=before,
                    after_plate=self.final_plate,
                    reason_code=self.review_reason_code,
                    reason_note=reason_note or "确认修正内容与自动结果一致",
                    reviewer_id=reviewer_id,
                    before_state=before_state,
                    before_effective=before_effective,
                    before_corrected=before_corrected,
                )
                self._finish_timing()
                return {"event": self.review_history[-1], "effective_status": self.effective_status}
            self.final_plate = normalized
            self.review_state = "approved"
            self.review_reason_code = reason_code or (
                "foreign_plate" if self.region in ("foreign", "hongkong", "macau") else "character_misrecognition"
            )
            self.review_reason_note = reason_note
            self.correction_note = (
                f"人工补录：{before or '（空）'} → {normalized}"
                if decision == "manual_entry"
                else f"人工修正：{self.auto_plate or '（空）'} → {normalized}"
            )
            self._append_event(
                action=decision,
                before_plate=before,
                after_plate=normalized,
                reason_code=self.review_reason_code,
                reason_note=reason_note,
                reviewer_id=reviewer_id,
                before_state=before_state,
                before_effective=before_effective,
                before_corrected=before_corrected,
                extra={"input_warnings": check.get("warnings") or []},
            )
            self._finish_timing()
            return {"event": self.review_history[-1], "effective_status": self.effective_status}

        if decision == "reject":
            self.review_state = "rejected"
            self.review_reason_code = reason_code or "manual_rejected"
            self.review_reason_note = reason_note or "人工无法确认（模糊/遮挡/信息不足）"
            self.correction_note = self.review_reason_note
            self._append_event(
                action="reject",
                before_plate=before,
                after_plate=self.final_plate,
                reason_code=self.review_reason_code,
                reason_note=self.review_reason_note,
                reviewer_id=reviewer_id,
                before_state=before_state,
                before_effective=before_effective,
                before_corrected=before_corrected,
            )
            self._finish_timing()
            return {"event": self.review_history[-1], "effective_status": self.effective_status}

        # escalate
        self.review_state = "escalated"
        self.review_reason_code = reason_code or "manual_escalated"
        self.review_reason_note = reason_note or "转交高级复核"
        self.correction_note = self.review_reason_note
        self._append_event(
            action="escalate",
            before_plate=before,
            after_plate=self.final_plate,
            reason_code=self.review_reason_code,
            reason_note=self.review_reason_note,
            reviewer_id=reviewer_id,
            before_state=before_state,
            before_effective=before_effective,
            before_corrected=before_corrected,
        )
        self._finish_timing()
        return {"event": self.review_history[-1], "effective_status": self.effective_status}

    def undo_last_review(self, *, reason_note: str = "", reviewer_id: str = "") -> dict[str, Any]:
        """撤销上一次复核操作：追加 revert 事件并恢复之前的号码/状态，不删除历史。"""
        target_event: dict[str, Any] | None = None
        for event in reversed(self.review_history):
            if event.get("action") in ("confirm", "correct", "manual_entry", "reject", "escalate", "revert"):
                target_event = event
                break
        if target_event is None:
            raise ValueError("没有可撤销的复核操作")
        current_plate = self.final_plate
        current_state = self.review_state
        current_effective = self.effective_status
        current_corrected = self.corrected
        restored_plate = str(target_event.get("before_plate") or "")
        restored_state = normalize_review_state(target_event.get("before_state") or "pending")
        self.final_plate = restored_plate
        self.review_state = restored_state
        self.correction_note = f"撤销上一次操作（{target_event.get('action')}）"
        self._append_event(
            action="revert",
            before_plate=current_plate,
            after_plate=restored_plate,
            reason_code="other",
            reason_note=reason_note or f"撤销事件 {target_event.get('event_id', '')[:8]}",
            reviewer_id=reviewer_id,
            before_state=current_state,
            before_effective=current_effective,
            before_corrected=current_corrected,
            extra={"reverted_event_id": target_event.get("event_id")},
        )
        if restored_state == "approved":
            self._finish_timing()
        else:
            self.review_finished_at = ""
            self.review_duration_ms = None
        return {"event": self.review_history[-1], "effective_status": self.effective_status}

    def restore_auto_result(self, *, reason_note: str = "恢复原始 AI 结果", reviewer_id: str = "") -> dict[str, Any]:
        """恢复原始自动识别号码，保留全部复核历史（追加 restore_auto 事件）。"""
        before = self.final_plate
        before_state = self.review_state
        before_effective = self.effective_status
        before_corrected = self.corrected
        self.final_plate = self.auto_plate
        self.corrected = False
        self.changed_chars = []
        self.review_state = "in_progress"
        self.review_reason_code = "other"
        self.review_reason_note = reason_note
        self.correction_note = reason_note
        self._append_event(
            action="restore_auto",
            before_plate=before,
            after_plate=self.final_plate,
            reason_code="other",
            reason_note=reason_note,
            reviewer_id=reviewer_id,
            before_state=before_state,
            before_effective=before_effective,
            before_corrected=before_corrected,
        )
        self.review_finished_at = ""
        self.review_duration_ms = None
        return {"event": self.review_history[-1], "effective_status": self.effective_status}

    def reopen_review(self, *, reason_note: str = "", reviewer_id: str = "") -> dict[str, Any]:
        """重新打开已完成/未解决任务，必须记录重新复核原因。"""
        if not str(reason_note or "").strip():
            raise ValueError("重新复核必须填写原因")
        before_state = self.review_state
        before_effective = self.effective_status
        before_plate = self.final_plate
        self.review_state = "in_progress"
        self.review_finished_at = ""
        self.review_duration_ms = None
        self.review_reason_note = reason_note
        self._append_event(
            action="reopen",
            before_plate=before_plate,
            after_plate=self.final_plate,
            reason_code="other",
            reason_note=reason_note,
            reviewer_id=reviewer_id,
            before_state=before_state,
            before_effective=before_effective,
            before_corrected=self.corrected,
        )
        return {"event": self.review_history[-1], "effective_status": self.effective_status}

    def apply_correction(self, corrected_text: str, *, record_time: bool = True) -> dict[str, Any]:
        """兼容旧主界面的人工修正入口：更新最终号码并走新的复核状态机。"""
        new_text = (corrected_text or "").strip()
        info = compare_texts(self.auto_plate, new_text)
        if new_text != self.auto_plate and new_text:
            decision = "manual_entry" if self.raw_status == "failed" else "correct"
            self.submit_review(decision, new_text)
        elif self.raw_status == "failed":
            # 失败且号码仍为空：保持待处理，不假装已复核
            self.final_plate = new_text
            self.corrected = False
            self.changed_chars = []
            self.review_state = self.review_state_base
            self.review_time = ""
        elif self.raw_status == "warning" or self.effective_status == "pending":
            self.final_plate = self.auto_plate if not new_text else new_text
            self.submit_review("confirm", self.final_plate, reason_note="人工复核确认无误（未修改号码）")
            info = compare_texts(self.auto_plate, self.final_plate)
            info["note"] = "人工复核确认无误（未修改号码）"
        else:
            # 成功结果、号码未变且未处于待复核：不改变复核状态
            self.final_plate = new_text or self.auto_plate
            self.corrected = False
            self.changed_chars = []
            self.review_state = self.review_state_base
            if self.review_state != "approved":
                self.review_time = ""
        if not record_time and self.review_history:
            self.review_time = ""
        return info

    def to_row(self) -> dict[str, str]:
        """转换为 CSV 一行（全部字符串，缺失值留空）。"""

        def score(value: float | None) -> str:
            return "" if value is None else f"{value:.3f}"

        def ms(value: float | None) -> str:
            return "" if value is None else f"{value:.1f}"

        pp = self.postprocess if isinstance(self.postprocess, dict) else {}
        rd = self.region_decision if isinstance(self.region_decision, dict) else {}
        return {
            "序号": str(self.index),
            "文件名": self.filename,
            "图片路径": self.image_path,
            "自动识别号码": self.auto_plate,
            "最终号码（人工修正后）": self.final_plate,
            "是否人工修正": "是" if self.corrected else "否",
            "车牌类别": self.plate_type or "未知",
            "地区": self.region_label,
            "状态": self.status_table_label,
            "可信度评分": score(self.trust_score),
            "识别置信度评分": score(self.confidence),
            "检测置信度": score(self.detection_confidence),
            "检测耗时ms": ms(self.detect_ms),
            "透视耗时ms": ms(self.perspective_ms),
            "增强耗时ms": ms(self.enhancement_ms),
            "识别耗时ms": ms(self.recognition_ms),
            # 「总耗时ms」= 推理耗时（检测+透视+增强+识别）；端到端 wall 单独成列，避免把失败路径 wall 误当识别耗时
            "总耗时ms": ms(self.total_ms),
            "端到端耗时ms": ms(self.wall_ms),
            "原图质量耗时ms": ms(self.quality_ms),
            "复核状态": self.review_label,
            "复核时间": self.review_time,
            "识别时间": self.recognized_at,
            "错误信息": " ".join((self.error or "").split()),
            "增强模式": self.enhancement_mode or "",
            "预警信息": "；".join(self.warnings),
            "问题信息": "；".join(self.issues),
            # 第五阶段：追踪字段；嵌套证据用紧凑 JSON，避免 CSV 丢失信息
            "原始OCR文本": self.raw_plate_text,
            "修复前文本": str(pp.get("original_text") or ""),
            "修复后文本": str(pp.get("corrected_text") or ""),
            "修复操作": format_repair_action(pp),
            "修复原因": str(pp.get("repair_reason") or ""),
            "删除字符位置": "" if pp.get("removed_index") is None else str(pp.get("removed_index")),
            "删除字符置信度": (
                ""
                if _safe_float(pp.get("removed_confidence")) is None
                else f"{float(_safe_float(pp.get('removed_confidence'))):.4f}"
            ),
            "原始字符置信度": _format_conf_list(self.raw_char_confidences),
            "最终字符置信度": _format_conf_list(self.char_confidences),
            "地区判定来源": str(rd.get("source") or ""),
            "文本预判地区": str(rd.get("text_region") or ""),
            "最终判定地区": str(rd.get("final_region") or ""),
            "地区匹配规则": str(rd.get("matched_rule") or ""),
            "地区判定原因": str(rd.get("reason") or ""),
            "置信度来源": self.confidence_source,
            "车牌样式证据": _json_compact(self.plate_style),
            "检测框信息": _json_compact(self.detections),
            "处理建议": self.suggestion,
            "增强信息": _json_compact(self.enhancement),
            "处理状态": self.effective_label,
            "复核状态码": self.review_state,
            "风险评分": str(self.review_score),
            "复核优先级": self.review_priority_label,
            "复核原因": self.review_reason_text,
            "复核说明": self.review_reason_note or self.correction_note,
            "复核人": self.reviewer_id,
            "修正次数": str(self.correction_count),
            "复核历史数": str(len(self.review_history)),
            "复核耗时ms": ms(self.review_duration_ms),
        }

    def to_csv_row(self) -> dict[str, str]:
        """按 ``CSV_FIELDS`` 顺序输出一行。"""
        row = self.to_row()
        return {key: row.get(key, "") for key in CSV_FIELDS}


def _tracking_from_mapping(data: dict[str, Any], plate_text: str) -> dict[str, Any]:
    """从 pipeline/失败模板/旧记录字典中提取追踪字段（不修改原字典）。"""
    raw_value = data.get("raw_plate_text")
    raw_text = plate_text if raw_value is None else str(raw_value or "").strip()
    final_chars = _safe_float_list(data.get("char_confidences"))
    raw_chars = _safe_float_list(data.get("raw_char_confidences"))
    # 兼容旧记录：没有 raw 字段时回退当前自动号码与字符置信度
    if not raw_chars and raw_value is None and raw_text == plate_text:
        raw_chars = list(final_chars)

    detections: list[dict[str, Any]] = []
    raw_detections = data.get("detections")
    if isinstance(raw_detections, (list, tuple)):
        for item in raw_detections:
            if isinstance(item, dict):
                detections.append(dict(item))

    return {
        "raw_plate_text": raw_text,
        "raw_char_confidences": raw_chars,
        "char_confidences": final_chars,
        "postprocess": _safe_dict(data.get("postprocess")),
        "region_decision": _safe_dict(data.get("region_decision")),
        "plate_style": _safe_dict(data.get("plate_style")),
        "detections": detections,
        "suggestion": str(data.get("suggestion") or ""),
        "confidence_source": str(data.get("confidence_source") or ""),
        "enhancement": _safe_dict(data.get("enhancement")),
    }


def record_from_result(
    result: dict[str, Any],
    index: int,
    *,
    image_path: str | None = None,
    enhance_enabled: bool = True,
    region_hint: str = "auto",
    batch_id: str = "",
    recognized_at: str | None = None,
) -> HistoryRecord:
    """把 pipeline 返回的结果字典封装为 ``HistoryRecord``。"""
    res = result or {}
    path_text = str(image_path or res.get("image_path") or "")
    filename = Path(path_text).name if path_text else "（未知图片）"
    width, height = _image_hw(res.get("original_image"))
    raw_status = str(res.get("status") or "failed")
    if raw_status not in ("success", "warning", "failed"):
        raw_status = "failed"
    plate_text = str(res.get("plate_text") or "").strip()
    error_text = str(res.get("error") or "").strip()
    if raw_status == "failed" and not error_text:
        error_text = "识别失败：未能定位或识别车牌。"

    warnings = [str(w) for w in (res.get("warnings") or []) if str(w).strip()]
    issues = [str(w) for w in (res.get("issues") or []) if str(w).strip()]

    saved = res.get("saved_paths") or {}
    if not isinstance(saved, dict):
        saved = {}
    saved_paths = {str(k): str(v) for k, v in saved.items() if v}

    enh_info = res.get("enhancement") if isinstance(res.get("enhancement"), dict) else {}
    applied_raw = enh_info.get("applied") if "applied" in enh_info else None
    enhancement_applied = bool(applied_raw) if applied_raw is not None else None

    timings = derive_timings(res)
    tracking = _tracking_from_mapping(res, plate_text)
    record = HistoryRecord(
        index=int(index),
        filename=filename,
        image_path=path_text,
        image_sha256=compute_image_sha256(path_text),
        plate_type=str(res.get("plate_type") or "未知"),
        region=str(res.get("region") or "unknown"),
        raw_status=raw_status,
        region_supported=bool(res.get("region_supported", False)),
        format_valid=bool(res.get("format_valid", False)),
        trust_score=_safe_float(res.get("trust_score")),
        confidence=_safe_float(res.get("confidence")),
        detection_confidence=_safe_float(res.get("detection_confidence")),
        **tracking,
        detect_ms=timings["detect_ms"],
        perspective_ms=timings["perspective_ms"],
        enhancement_ms=timings["enhancement_ms"],
        recognition_ms=timings["recognition_ms"],
        total_ms=timings["inference_ms"],
        wall_ms=timings["wall_ms"],
        quality_ms=timings["quality_ms"],
        pipeline_total_ms=timings["reported_total_ms"],
        inference_source=timings["inference_source"],
        wall_source=timings["wall_source"],
        enhancement_mode=str(res.get("enhancement_mode") or ""),
        enhance_enabled=bool(enhance_enabled),
        enhancement_applied=enhancement_applied,
        region_hint=str(region_hint or "auto"),
        warnings=warnings,
        issues=issues,
        error=error_text,
        recognized_at=recognized_at or now_text(),
        image_width=width,
        image_height=height,
        saved_paths=saved_paths,
        batch_id=batch_id,
        result=res,
    )
    record.set_auto_plate(plate_text)
    record.refresh_review_assessment(sample_key=filename)
    record.review_state = record.review_state_base
    return record


def record_from_dict(data: dict[str, Any], index: int, *, result: dict[str, Any] | None = None) -> HistoryRecord:
    """从（冒烟脚本/测试用的）结果字典构造记录，便于无模型环境做界面联调。"""
    width, height = _image_hw((result or {}).get("original_image"))
    raw_status = str(data.get("status") or "success")
    if raw_status not in ("success", "warning", "failed"):
        raw_status = "failed"
    timings = derive_timings(data)
    plate_text = str(data.get("plate_text") or "").strip()
    tracking = _tracking_from_mapping(data, plate_text)
    record = HistoryRecord(
        index=int(index),
        filename=str(data.get("filename") or Path(str(data.get("image_path") or "")).name or "（未知图片）"),
        image_path=str(data.get("image_path") or ""),
        image_sha256=compute_image_sha256(data.get("image_path")),
        plate_type=str(data.get("plate_type") or "未知"),
        region=str(data.get("region") or "unknown"),
        raw_status=raw_status,
        region_supported=bool(data.get("region_supported", True)),
        format_valid=bool(data.get("format_valid", raw_status != "failed")),
        trust_score=_safe_float(data.get("trust_score")),
        confidence=_safe_float(data.get("confidence")),
        detection_confidence=_safe_float(data.get("detection_confidence")),
        **tracking,
        detect_ms=timings["detect_ms"],
        perspective_ms=timings["perspective_ms"],
        enhancement_ms=timings["enhancement_ms"],
        recognition_ms=timings["recognition_ms"],
        total_ms=timings["inference_ms"],
        wall_ms=timings["wall_ms"],
        quality_ms=timings["quality_ms"],
        pipeline_total_ms=timings["reported_total_ms"],
        inference_source=timings["inference_source"],
        wall_source=timings["wall_source"],
        enhancement_mode=str(data.get("enhancement_mode") or ""),
        enhance_enabled=bool(data.get("enhance_enabled", True)),
        enhancement_applied=(
            bool(data["enhancement_applied"]) if data.get("enhancement_applied") is not None else None
        ),
        region_hint=str(data.get("region_hint") or "auto"),
        warnings=[str(w) for w in (data.get("warnings") or [])],
        issues=[str(w) for w in (data.get("issues") or [])],
        error=str(data.get("error") or ""),
        recognized_at=str(data.get("recognized_at") or now_text()),
        image_width=_safe_int(data.get("image_width")) or width,
        image_height=_safe_int(data.get("image_height")) or height,
        saved_paths={str(k): str(v) for k, v in (data.get("saved_paths") or {}).items()},
        batch_id=str(data.get("batch_id") or ""),
        result=result,
    )
    record.set_auto_plate(str(data.get("plate_text") or ""))
    record.refresh_review_assessment(sample_key=record.filename)
    record.review_state = record.review_state_base
    return record


# ---------------------------------------------------------------------------
# 导出
# ---------------------------------------------------------------------------
def export_records_csv(path: str | Path, records: Sequence[HistoryRecord]) -> Path:
    """把记录导出为 CSV（UTF-8 BOM），返回实际写入路径。"""
    target = Path(path)
    if target.suffix.lower() != ".csv":
        target = target.with_suffix(".csv")
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for record in records:
            writer.writerow(record.to_csv_row())
    return target


def read_records_csv(path: str | Path) -> tuple[list[str], list[dict[str, str]]]:
    """读取 CSV（供冒烟脚本断言），返回 (表头, 行列表)。"""
    with open(Path(path), "r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = [dict(row) for row in reader]
        return list(reader.fieldnames or []), rows


def count_records(records: Iterable[HistoryRecord]) -> dict[str, int]:
    """统计互斥结果分区（与界面底部计数口径一致）。"""
    counts = {"success": 0, "warning": 0, "failed": 0, "reviewed": 0, "total": 0}
    for record in records:
        counts["total"] += 1
        status = record.display_state
        counts[status] = counts.get(status, 0) + 1
    return counts


# ---------------------------------------------------------------------------
# 人工复核审计、统计与 JSON 导出
# ---------------------------------------------------------------------------
_AUDIT_LOCK = threading.Lock()
DEFAULT_REVIEW_AUDIT_LOG = (
    Path(__file__).resolve().parents[1] / "results" / "review_audit" / "review_history.jsonl"
)


def append_review_audit(event: dict[str, Any], log_path: str | Path | None = None) -> Path:
    """把一次复核事件追加到 JSONL 审计日志并落盘；失败时抛出 OSError。"""
    target = Path(log_path) if log_path is not None else DEFAULT_REVIEW_AUDIT_LOG
    target.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(event, ensure_ascii=False)
    with _AUDIT_LOCK:
        with open(target, "a", encoding="utf-8") as handle:
            handle.write(line + "\n")
            handle.flush()
            try:
                os.fsync(handle.fileno())
            except OSError:
                pass
    return target


def review_statistics(records: Sequence[HistoryRecord], ground_truth: dict[str, str] | None = None) -> dict[str, Any]:
    """质量统计：待复核、已复核、修正率、未解决比例、原因分布与平均复核耗时。"""
    total = len(records)
    pending = sum(1 for r in records if r.effective_status == "pending")
    high_risk = sum(
        1 for r in records if r.effective_status == "pending" and r.review_priority in ("P0", "P1")
    )
    approved = sum(1 for r in records if r.review_state == "approved")
    rejected = sum(1 for r in records if r.review_state == "rejected")
    escalated = sum(1 for r in records if r.review_state == "escalated")
    unresolved = sum(1 for r in records if r.effective_status == "unresolved")
    manual_entry = sum(1 for r in records if r.effective_status == "manual_entry")
    confirmed = sum(1 for r in records if r.effective_status == "confirmed")
    reviewed_decisions = approved + rejected + escalated
    corrected_count = sum(
        1
        for r in records
        if r.corrected or r.review_state == "approved" and r.correction_count > 0
    )
    durations = [r.review_duration_ms for r in records if r.review_duration_ms is not None]
    reason_counts: dict[str, int] = {}
    for r in records:
        if r.review_state in ("approved", "rejected", "escalated") and r.review_reason_code:
            reason_counts[r.review_reason_code] = reason_counts.get(r.review_reason_code, 0) + 1
    priority_counts: dict[str, int] = {}
    for r in records:
        if r.review_priority:
            priority_counts[r.review_priority] = priority_counts.get(r.review_priority, 0) + 1
    accuracy = compute_accuracy(records, ground_truth)
    return {
        "total": total,
        "pending": pending,
        "high_risk": high_risk,
        "approved": approved,
        "rejected": rejected,
        "escalated": escalated,
        "reviewed": reviewed_decisions,
        "unresolved": unresolved,
        "resolved": confirmed + manual_entry,
        "manual_entry": manual_entry,
        "confirmed": confirmed,
        "corrected_count": corrected_count,
        "correction_rate": (corrected_count / reviewed_decisions) if reviewed_decisions else None,
        "unresolved_rate": (unresolved / total) if total else None,
        "avg_review_ms": statistics.mean(durations) if durations else None,
        "reason_counts": reason_counts,
        "priority_counts": priority_counts,
        "auto_accuracy": accuracy.auto_accuracy,
        "final_accuracy": accuracy.final_accuracy,
        "plate_accuracy": accuracy.plate_accuracy,
        "char_accuracy": accuracy.char_accuracy,
        "auto_coverage": accuracy.auto_coverage,
        "auto_success_accuracy": accuracy.auto_success_accuracy,
        "false_auto_success_rate": accuracy.false_auto_success_rate,
        "pending_rate": accuracy.pending_rate,
        "accuracy": accuracy,
        "metrics": accuracy.to_dict(),
    }


def export_review_json(path: str | Path, records: Sequence[HistoryRecord]) -> Path:
    """按 record_id 导出 JSON：auto_result 只读 / final_result 可更新 / review_history 追加。"""
    target = Path(path)
    if target.suffix.lower() != ".json":
        target = target.with_suffix(".json")
    target.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {}
    for record in records:
        rid = record.record_id or f"R{int(record.index):04d}"
        payload[rid] = {
            "image_name": record.filename,
            "image_path": record.image_path,
            "image_sha256": record.image_sha256,
            "batch_id": record.batch_id,
            "auto_result": {
                "auto_plate": record.auto_plate,
                "raw_status": record.raw_status,
                "detection_confidence": record.detection_confidence,
                "recognition_confidence": record.confidence,
                "trust_score": record.trust_score,
                "detections": record.detections,
                "total_inference_time_ms": record.total_ms,
                "recognized_at": record.recognized_at,
                "review_score": record.review_score,
                "review_priority": record.review_priority,
                "review_reasons": record.review_reasons,
            },
            "final_result": {
                "final_plate": record.final_plate,
                "review_state": record.review_state,
                "effective_status": record.effective_status,
                "is_corrected": record.corrected,
                "correction_count": record.correction_count,
                "reviewer_id": record.reviewer_id,
                "review_time": record.review_time,
                "reason_code": record.review_reason_code,
                "reason_note": record.review_reason_note,
            },
            "review_history": list(record.review_history),
        }
    tmp = target.with_suffix(target.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.flush()
        try:
            os.fsync(handle.fileno())
        except OSError:
            pass
    os.replace(tmp, target)
    return target


# ---------------------------------------------------------------------------
# 已知真值正确率
# ---------------------------------------------------------------------------
DEFAULT_GROUND_TRUTH_PATH = (
    Path(__file__).resolve().parents[1] / "dataset" / "annotations" / "ground_truth.csv"
)


def normalize_plate_for_compare(text: Any) -> str:
    """比较号码时忽略大小写、空格与分隔符（保留汉字和字母数字）。"""
    value = str(text or "").strip().upper()
    return "".join(
        ch for ch in value if ch.isalnum() or ("\u4e00" <= ch <= "\u9fff")
    )


def load_ground_truth(path: str | Path | None = None) -> dict[str, str]:
    """读取有可靠号码真值的样本，返回 ``filename -> 归一化真值``。

    只纳入 ``label_level == reliable`` 且号码非空的记录；``none``（无号码）
    与 ``weak``（外国车牌参考文本）不参与正确率计算，避免把参考值当标准答案。
    真值文件缺失时返回空字典，界面显示“无已知真值”而不是报错。
    """
    target = Path(path) if path is not None else DEFAULT_GROUND_TRUTH_PATH
    if not target.is_file():
        return {}
    mapping: dict[str, str] = {}
    try:
        with open(target, "r", encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                if str(row.get("label_level") or "").strip().lower() != "reliable":
                    continue
                filename = str(row.get("filename") or "").strip()
                gt = normalize_plate_for_compare(
                    row.get("plate_text_norm") or row.get("plate_text")
                )
                if filename and gt:
                    mapping[filename] = gt
    except OSError:
        return {}
    return mapping


def load_ground_truth_details(path: str | Path | None = None) -> dict[str, dict[str, str]]:
    """读取 ground_truth.csv 全部行，供 GUI 直接显示“真实号码（真值）”。

    返回 ``filename -> {"text": 显示号码, "level": reliable/none/weak, "note": 说明}``。
    ``none`` 行显示「无效」；``weak`` 行标注为参考（不参与准确率）；
    该函数只用于界面展示与追溯，不改变统计口径（准确率只认 reliable）。
    """
    target = Path(path) if path is not None else DEFAULT_GROUND_TRUTH_PATH
    if not target.is_file():
        return {}
    details: dict[str, dict[str, str]] = {}
    try:
        with open(target, "r", encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                filename = str(row.get("filename") or "").strip()
                if not filename:
                    continue
                level = str(row.get("label_level") or "").strip().lower() or "none"
                raw = str(
                    row.get("plate_text_norm")
                    or row.get("plate_text_raw")
                    or row.get("plate_text")
                    or ""
                ).strip()
                if level == "none":
                    text = raw or "无效"
                    if text != "无效":
                        text = "无效"
                    note = "真值标注：无有效车牌号码（不参与正确率）"
                elif level == "weak":
                    norm = normalize_plate_for_compare(
                        row.get("plate_text_norm") or row.get("plate_text_raw") or row.get("plate_text")
                    )
                    text = (norm or raw or "—") + "（参考）"
                    note = "真值标注：弱真值/外国车牌参考文本（不参与正确率）"
                else:
                    norm = normalize_plate_for_compare(
                        row.get("plate_text_norm") or row.get("plate_text") or row.get("plate_text_raw")
                    )
                    text = norm or raw or "—"
                    note = "真值标注：可靠（参与正确率）"
                details[filename] = {"text": text, "level": level, "note": note}
    except OSError:
        return {}
    return details


def _percentile(sorted_values: Sequence[float], pct: float) -> float | None:
    if not sorted_values:
        return None
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    rank = (len(sorted_values) - 1) * (pct / 100.0)
    low = int(math.floor(rank))
    high = min(low + 1, len(sorted_values) - 1)
    return float(sorted_values[low] + (sorted_values[high] - sorted_values[low]) * (rank - low))


@dataclass(frozen=True)
class AccuracyStats:
    """识别质量指标（统一口径：先按图片身份去重，每张图只取最新版本）。

    * 整牌准确率：自动号码与可靠真值完全一致的图片数 / 有可靠真值的唯一图片数；
    * 字符准确率：逐位对齐命中字符数 / 可靠真值字符总数；
    * 自动覆盖率：自动成功（raw_status=success）图片数 / 当前范围唯一图片总数；
    * 自动成功准确率：自动成功且整牌正确 / 有可靠真值的自动成功图片数；
    * 错误自动成功率：自动成功但整牌错误 / 有可靠真值的自动成功图片数；
    * 待复核率：待复核图片数 / 当前范围唯一图片总数；
    * 耗时：推理耗时 ``total_ms`` 的均值 / P95 / P99。
    """

    total: int = 0
    known: int = 0
    auto_correct: int = 0
    final_correct: int = 0
    reviewed: int = 0
    char_correct: int = 0
    char_total: int = 0
    auto_success_total: int = 0
    auto_success_known: int = 0
    auto_success_correct: int = 0
    pending: int = 0
    failed: int = 0
    timing_mean_ms: float | None = None
    timing_p95_ms: float | None = None
    timing_p99_ms: float | None = None
    wall_mean_ms: float | None = None
    wall_p95_ms: float | None = None
    wall_p99_ms: float | None = None

    @property
    def auto_accuracy(self) -> float | None:
        return (self.auto_correct / self.known) if self.known else None

    # 语义更明确的别名
    @property
    def plate_accuracy(self) -> float | None:
        return self.auto_accuracy

    @property
    def final_accuracy(self) -> float | None:
        return (self.final_correct / self.known) if self.known else None

    @property
    def char_accuracy(self) -> float | None:
        return (self.char_correct / self.char_total) if self.char_total else None

    @property
    def auto_coverage(self) -> float | None:
        return (self.auto_success_total / self.total) if self.total else None

    @property
    def auto_success_accuracy(self) -> float | None:
        return (self.auto_success_correct / self.auto_success_known) if self.auto_success_known else None

    @property
    def false_auto_success_rate(self) -> float | None:
        if not self.auto_success_known:
            return None
        return (self.auto_success_known - self.auto_success_correct) / self.auto_success_known

    @property
    def pending_rate(self) -> float | None:
        return (self.pending / self.total) if self.total else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_images": self.total,
            "known_gt": self.known,
            "plate_accuracy": self.plate_accuracy,
            "auto_correct": self.auto_correct,
            "char_accuracy": self.char_accuracy,
            "char_correct": self.char_correct,
            "char_total": self.char_total,
            "auto_success_total": self.auto_success_total,
            "auto_success_known": self.auto_success_known,
            "auto_success_correct": self.auto_success_correct,
            "auto_success_accuracy": self.auto_success_accuracy,
            "auto_coverage": self.auto_coverage,
            "false_auto_success_rate": self.false_auto_success_rate,
            "pending": self.pending,
            "pending_rate": self.pending_rate,
            "failed": self.failed,
            "final_accuracy": self.final_accuracy,
            "reviewed": self.reviewed,
            "timing_mean_ms": self.timing_mean_ms,
            "timing_p95_ms": self.timing_p95_ms,
            "timing_p99_ms": self.timing_p99_ms,
            "wall_mean_ms": self.wall_mean_ms,
            "wall_p95_ms": self.wall_p95_ms,
            "wall_p99_ms": self.wall_p99_ms,
        }


def compute_accuracy(
    records: Iterable[HistoryRecord],
    ground_truth: dict[str, str] | None = None,
) -> AccuracyStats:
    """用可靠真值核对记录，统计整牌/字符/自动覆盖/自动成功/待复核与耗时指标。

    统计前按图片身份（SHA-256 或规范化路径）去重，只取每张图片的最新版本，
    因此同一张图片的多个历史版本不会重复计入分母；无可靠真值的图片不计入
    整牌/字符/自动成功准确率，但计入自动覆盖率与待复核率的图片总数。
    """
    gt_map = ground_truth if ground_truth is not None else load_ground_truth()
    unique_records = latest_versions(records)
    total = len(unique_records)
    known = auto_correct = final_correct = reviewed = 0
    char_correct = char_total = 0
    auto_success_total = auto_success_known = auto_success_correct = 0
    pending = failed = 0
    infer_ms: list[float] = []
    wall_ms: list[float] = []
    for record in unique_records:
        if record.effective_status == "pending":
            pending += 1
        if record.raw_status == "failed":
            failed += 1
        is_auto_success = record.raw_status == "success"
        if is_auto_success:
            auto_success_total += 1
        if record.total_ms is not None:
            try:
                infer_ms.append(float(record.total_ms))
            except (TypeError, ValueError):
                pass
        if record.wall_ms is not None:
            try:
                wall_ms.append(float(record.wall_ms))
            except (TypeError, ValueError):
                pass
        gt = gt_map.get(Path(str(record.filename or "")).name)
        if not gt:
            continue
        known += 1
        auto_norm = normalize_plate_for_compare(record.auto_plate)
        final_norm = normalize_plate_for_compare(record.final_plate)
        if auto_norm == gt:
            auto_correct += 1
        if final_norm == gt:
            final_correct += 1
        if record.is_reviewed:
            reviewed += 1
        # 字符级对齐（按位比较，预测缺位/空号码计错；GT 有效字符总数为分母）
        char_total += len(gt)
        char_correct += sum(1 for a, b in zip(auto_norm, gt) if a == b)
        if is_auto_success:
            auto_success_known += 1
            if auto_norm == gt:
                auto_success_correct += 1
    infer_ms.sort()
    wall_ms.sort()
    return AccuracyStats(
        total=total,
        known=known,
        auto_correct=auto_correct,
        final_correct=final_correct,
        reviewed=reviewed,
        char_correct=char_correct,
        char_total=char_total,
        auto_success_total=auto_success_total,
        auto_success_known=auto_success_known,
        auto_success_correct=auto_success_correct,
        pending=pending,
        failed=failed,
        timing_mean_ms=(statistics.mean(infer_ms) if infer_ms else None),
        timing_p95_ms=_percentile(infer_ms, 95.0),
        timing_p99_ms=_percentile(infer_ms, 99.0),
        wall_mean_ms=(statistics.mean(wall_ms) if wall_ms else None),
        wall_p95_ms=_percentile(wall_ms, 95.0),
        wall_p99_ms=_percentile(wall_ms, 99.0),
    )


def timestamp_tag() -> str:
    """目录/批次命名用的时间戳。"""
    return time.strftime("%Y%m%d_%H%M%S")
