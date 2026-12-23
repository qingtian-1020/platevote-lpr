"""人工复核策略：风险评分、分流队列、原因分类与输入校验。

集中放置纯逻辑，便于 GUI、CSV/JSON 落盘和单元测试复用：
- 自动识别状态 raw_status：success / warning / failed
- 人工复核状态 review_state：not_required / pending / in_progress / approved /
  rejected / escalated
- 最终处理状态 effective_status：confirmed / pending / unresolved / manual_entry
"""
from __future__ import annotations

import difflib
import hashlib
import re
import uuid
from datetime import datetime
from typing import Any

# 人工复核原因分类（代码 -> 中文展示）
REVIEW_REASON_LABELS: dict[str, str] = {
    "auto_failed": "自动识别失败",
    "empty_detection": "未检测到车牌",
    "invalid_rectification": "车牌区域无法有效矫正",
    "empty_or_abnormal_text": "识别结果为空或长度异常",
    "unsupported_region": "地区不支持",
    "false_detection": "检测框疑似误检",
    "low_recognition": "识别置信度偏低",
    "low_detection": "检测置信度偏低",
    "low_trust": "可信度评分偏低",
    "format_invalid": "格式校验未通过",
    "character_ambiguity": "字符存在易混淆（0/O、1/I、8/B 等）",
    "image_quality": "图像质量一般（模糊/偏暗/过曝）",
    "geometry_risk": "车牌角点或几何质量风险",
    "sampling": "自动通过随机抽检",
    "character_misrecognition": "字符识别错误",
    "plate_detection_error": "车牌检测框错误",
    "perspective_error": "透视矫正异常",
    "image_blur": "图片模糊",
    "low_light": "光照不足",
    "occlusion": "车牌遮挡",
    "foreign_plate": "外国车牌",
    "manual_rejected": "人工无法确认",
    "manual_escalated": "人工升级处理",
    "other": "其他原因",
}

PRIORITY_LABELS: dict[str, str] = {
    "P0": "P0 · 紧急复核",
    "P1": "P1 · 高风险",
    "P2": "P2 · 普通复核",
    "P3": "P3 · 抽样复核",
}

PRIORITY_ORDER = {"P0": 0, "P1": 1, "P2": 2, "P3": 3, "": 9}

AMBIGUOUS_CHARS = frozenset("0O1I8B5S2Z")
_AMBIGUOUS_PAIRS = (("0", "O"), ("1", "I"), ("8", "B"), ("5", "S"), ("2", "Z"))
_ALLOWED_REVIEW_CHARS = re.compile(r"^[A-Z0-9\u4e00-\u9fff]+$")
_PROVINCE_CHARS = frozenset(
    "京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼西"
)


def _float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or value == "":
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _has_ambiguity(text: str) -> bool:
    """是否命中容易混淆字符或同时出现易混字符对。"""
    t = str(text or "").upper()
    if not t:
        return False
    # 同时出现易混字符对（如 0 与 O、1 与 I、8 与 B）时提示复核
    if any(pair[0] in t and pair[1] in t for pair in _AMBIGUOUS_PAIRS):
        return True
    # 大陆车牌规则不使用字母 I / O，出现时通常意味着 1/0 混淆
    return any(ch in t for ch in ("O", "I"))


def _bbox_risk(recordish: dict[str, Any]) -> tuple[bool, float]:
    """检测框面积/长宽比异常时返回 (false_detection, geometry_risk_score)。"""
    dets = recordish.get("detections") or []
    if not isinstance(dets, (list, tuple)) or not dets:
        return False, 0.0
    det = dets[0] if isinstance(dets[0], dict) else {}
    bbox = det.get("bbox")
    if not isinstance(bbox, (list, tuple)) or len(bbox) < 4:
        return False, 0.0
    try:
        x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
    except (TypeError, ValueError):
        return False, 20.0
    bw, bh = max(0.0, x2 - x1), max(0.0, y2 - y1)
    if bw <= 0 or bh <= 0:
        return True, 100.0
    img_w = _float(recordish.get("image_width") or recordish.get("width"), 0.0)
    img_h = _float(recordish.get("image_height") or recordish.get("height"), 0.0)
    if img_w <= 0 or img_h <= 0:
        # 缺少原图尺寸时无法判断检测框占比，避免把测试/旧记录的小坐标误判成误检
        return False, 0.0
    aspect = bw / bh
    area_ratio = (bw * bh) / (img_w * img_h)
    false_detection = False
    geo = 0.0
    if aspect < 1.2 or aspect > 7.5:
        false_detection = True
        geo = max(geo, 95.0)
    if area_ratio > 0.20:
        false_detection = True
        geo = max(geo, 95.0)
    if img_w > 0 and bw > img_w * 0.92:
        false_detection = True
        geo = max(geo, 90.0)
    if img_h > 0 and bh > img_h * 0.55:
        false_detection = True
        geo = max(geo, 90.0)
    if area_ratio and area_ratio < 0.0005:
        geo = max(geo, 55.0)
    return false_detection, geo


def compute_review_assessment(data: dict[str, Any]) -> dict[str, Any]:
    """计算 0–100 复核风险分、P0–P3 优先级与复核原因列表。

    风险分与识别置信度是两个不同概念；这里只做规则分流，阈值需以标注数据校准。
    """
    raw_status = str(data.get("raw_status") or data.get("status") or "failed").lower()
    if raw_status not in ("success", "warning", "failed"):
        raw_status = "failed"
    text = str(data.get("plate_text") or data.get("final_plate") or data.get("auto_plate") or "").strip()
    rec_conf = _clamp01(_float(data.get("confidence"), 0.0))
    det_conf_raw = data.get("detection_confidence")
    det_conf_known = det_conf_raw is not None and str(det_conf_raw).strip() != ""
    det_conf = _clamp01(_float(det_conf_raw, 0.0))
    trust = _clamp01(_float(data.get("trust_score"), 0.0))
    format_valid = bool(data.get("format_valid", True))
    region_supported = bool(data.get("region_supported", True))
    source_mode = str(data.get("source_mode") or data.get("mode") or "").lower()
    passthrough = source_mode == "crop_passthrough" or bool(data.get("plate_crop"))
    trigger_text = " ".join(
        [str(s) for s in (data.get("warnings") or [])]
        + [str(s) for s in (data.get("issues") or [])]
        + [str(data.get("error") or "")]
    )

    reasons: list[str] = []
    priority = ""
    forced_p0 = False
    forced_p1 = False
    forced_p2 = False

    # ---------- 强制触发项（不能被其他高分抵消） ----------
    if raw_status == "failed":
        reasons.append("auto_failed")
        forced_p0 = True
    det_present = bool(data.get("detections")) or det_conf > 0 or passthrough
    if not det_present and not passthrough and raw_status == "failed":
        reasons.append("empty_detection")
        forced_p0 = True
    if "无法完成有效矫正" in trigger_text or "矫正失败" in trigger_text:
        reasons.append("invalid_rectification")
        forced_p0 = True
    if raw_status != "failed" and (not text or len(text) < 2 or len(text) > 12):
        reasons.append("empty_or_abnormal_text")
        forced_p0 = True
    if not region_supported:
        reasons.append("unsupported_region")
        forced_p2 = True
    false_detection, geo_risk = _bbox_risk(data)
    if false_detection:
        reasons.append("false_detection")
        forced_p0 = True
    fallback_mode = str(data.get("detection_fallback_mode") or "")
    if fallback_mode.startswith("recognition_scan"):
        # YOLO-Pose 检测失败后靠滑窗粗扫兜底：检测框不可信，必须进入 P0 人工确认
        reasons.append("plate_detection_error")
        forced_p0 = True
        geo_risk = max(geo_risk, 85.0)
    if raw_status != "failed" and not format_valid:
        reasons.append("format_invalid")
        forced_p1 = True

    # ---------- 加权风险分 ----------
    rec_risk = max(0.0, (0.85 - rec_conf) / 0.85 * 100.0)
    det_risk = 0.0 if (passthrough or not det_conf_known) else max(0.0, (0.75 - det_conf) / 0.75 * 100.0)
    trust_risk = max(0.0, (0.82 - trust) / 0.82 * 100.0)
    format_risk = 0.0 if format_valid else 80.0
    region_risk = 0.0 if region_supported else 80.0
    quality_risk = 45.0 if any(k in trigger_text for k in ("模糊", "偏暗", "过曝", "夜间", "雾")) else 0.0
    fallback_mode = str(data.get("detection_fallback_mode") or "")
    geometry_risk = max(geo_risk, 40.0 if fallback_mode.startswith("recognition_scan") else 0.0)
    ambiguity_risk = 45.0 if _has_ambiguity(text) else 0.0

    if passthrough:
        components = {
            "recognition": (rec_risk, 0.34),
            "trust": (trust_risk, 0.24),
            "format": (format_risk, 0.18),
            "region": (region_risk, 0.16),
            "quality": (quality_risk, 0.05),
            "geometry": (geometry_risk, 0.03),
            "ambiguity": (ambiguity_risk, 0.10),
        }
    else:
        components = {
            "recognition": (rec_risk, 0.28),
            "detection": (det_risk, 0.16),
            "trust": (trust_risk, 0.14),
            "format": (format_risk, 0.14),
            "region": (region_risk, 0.14),
            "quality": (quality_risk, 0.06),
            "geometry": (geometry_risk, 0.04),
            "ambiguity": (ambiguity_risk, 0.04),
        }
    score = sum(v * w for v, w in components.values())
    score = min(100.0, max(0.0, score))

    # 低置信度/质量/歧义原因记录
    if raw_status != "failed":
        if rec_conf < 0.65:
            reasons.append("low_recognition")
            forced_p1 = True
        if "低置信度字符" in trigger_text:
            reasons.append("low_recognition")
            forced_p1 = True
        if det_conf_known and not passthrough and det_conf < 0.70:
            reasons.append("low_detection")
            forced_p1 = True
        if trust < 0.80:
            reasons.append("low_trust")
        if not format_valid:
            forced_p1 = True
        if any(k in trigger_text for k in ("模糊", "偏暗", "过曝", "夜间", "雾")):
            reasons.append("image_quality")
            forced_p2 = True
        if geometry_risk >= 40:
            reasons.append("geometry_risk")
        if ambiguity_risk > 0:
            reasons.append("character_ambiguity")

    # 去重并保持顺序
    reasons = list(dict.fromkeys(reasons))

    # ---------- 风险分 -> 优先级 ----------
    if forced_p0 or score >= 80:
        priority = "P0"
    elif forced_p1 or score >= 50:
        priority = "P1"
    elif forced_p2 or raw_status in ("warning", "failed") or score >= 20:
        priority = "P2"
    elif raw_status == "success" and not reasons:
        # P3 抽样复核：对自动通过结果按稳定哈希抽 10%，避免只复核 AI 自认为有问题的图
        key = str(data.get("filename") or data.get("review_sample_key") or text or "empty")
        digest = hashlib.sha1(key.encode("utf-8")).hexdigest()
        if int(digest[:8], 16) % 10 == 0:
            priority = "P3"
            reasons.append("sampling")
            score = max(score, 5.0)

    review_required = priority in ("P0", "P1", "P2", "P3")
    if raw_status == "failed" and score < 80:
        score = 80.0
    if priority == "P0":
        score = max(score, 80.0)
    elif priority == "P1":
        score = max(score, 50.0)
    elif priority == "P2" and raw_status in ("warning", "failed"):
        score = max(score, 20.0)
    elif priority == "P2":
        score = max(score, 20.0)

    return {
        "review_score": int(round(min(100.0, max(0.0, score)))),
        "review_priority": priority,
        "review_reasons": reasons,
        "review_reason_labels": [REVIEW_REASON_LABELS.get(r, r) for r in reasons],
        "review_required": review_required,
        "sampled": "sampling" in reasons,
        "factors": {k: round(v, 2) for k, (v, _w) in components.items()},
    }


def normalize_review_plate(text: Any) -> str:
    """复核输入标准化：去首尾空白/分隔符，转大写；保留中文省份简称。"""
    raw = str(text or "").strip().upper()
    return re.sub(r"[\s\-·.]+", "", raw)


def validate_review_plate_input(
    text: Any,
    *,
    region: str = "unknown",
    strict: bool = False,
) -> dict[str, Any]:
    """提交前校验人工输入的最终号码；返回 errors/warnings/normalized。"""
    original = str(text or "")
    norm = normalize_review_plate(text)
    errors: list[str] = []
    warnings: list[str] = []
    if not norm:
        errors.append("车牌号码不能为空")
        return {"valid": False, "normalized": norm, "original": original, "errors": errors, "warnings": warnings}
    if not _ALLOWED_REVIEW_CHARS.fullmatch(norm):
        errors.append("号码包含非法字符（仅允许中文省份简称、字母和数字）")
    if len(norm) < 2:
        errors.append("车牌号码过短（至少 2 位）")
    if len(norm) > 16:
        errors.append("车牌号码过长（最多 16 位）")

    region_key = str(region or "unknown").lower()
    if region_key == "foreign":
        if not re.fullmatch(r"[A-Z0-9]{3,12}", norm):
            msg = "外国车牌通常为 3–12 位字母数字（不使用中国大陆省份规则）"
            (errors if strict else warnings).append(msg)
    elif region_key == "hongkong":
        if not re.fullmatch(r"[A-Z]{1,2}\d{1,4}", norm) and not norm.isalnum():
            warnings.append("号码不符合常见香港车牌格式（1–2 字母 + 1–4 数字）")
    elif region_key == "macau":
        if not re.fullmatch(r"M[A-Z]\d{4}", norm):
            warnings.append("号码不符合常见澳门车牌格式（M+字母+4 数字）")
    elif region_key == "mainland":
        if norm[0] not in _PROVINCE_CHARS:
            msg = "号码首字符不是中国大陆省级简称，请确认地区或人工补录"
            (errors if strict else warnings).append(msg)

    valid = not errors
    return {
        "valid": valid,
        "normalized": norm,
        "original": original,
        "errors": errors,
        "warnings": warnings,
    }


def changed_char_details(before: str, after: str) -> list[dict[str, Any]]:
    """生成字符级差异明细（位置从 1 开始，兼容插入/删除/替换）。"""
    a = normalize_review_plate(before)
    b = normalize_review_plate(after)
    if a == b:
        return []
    details: list[dict[str, Any]] = []
    matcher = difflib.SequenceMatcher(None, a, b)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        old = a[i1:i2]
        new = b[j1:j2]
        if tag == "replace" and len(old) == len(new):
            for k, (x, y) in enumerate(zip(old, new)):
                details.append({"position": i1 + k + 1, "before": x, "after": y})
        elif tag == "insert":
            for k, ch in enumerate(new):
                details.append({"position": j1 + k + 1, "before": "", "after": ch})
        elif tag == "delete":
            for k, ch in enumerate(old):
                details.append({"position": i1 + k + 1, "before": ch, "after": ""})
        else:
            details.append({"position": i1 + 1, "before": old, "after": new})
    return details


def make_review_event(
    *,
    record_id: str,
    before_plate: str,
    after_plate: str,
    action: str,
    reason_code: str = "",
    reason_note: str = "",
    reviewer_id: str = "local_reviewer",
    previous_event_id: str | None = None,
    review_time: str | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    event = {
        "event_id": uuid.uuid4().hex,
        "record_id": str(record_id),
        "before_plate": str(before_plate or ""),
        "after_plate": str(after_plate or ""),
        "action": str(action),
        "changed_chars": changed_char_details(before_plate, after_plate),
        "reason_code": str(reason_code or ""),
        "reason_note": str(reason_note or ""),
        "reviewer_id": str(reviewer_id or "local_reviewer"),
        "review_time": review_time or datetime.now().astimezone().isoformat(timespec="seconds"),
        "previous_event_id": previous_event_id,
    }
    if extra:
        event.update(extra)
    return event