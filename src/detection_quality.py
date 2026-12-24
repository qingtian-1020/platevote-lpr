"""检测框几何质量校验（E1）。

只做几何/来源/重叠层面的候选筛选与可追溯记录，不修改检测阈值、模型权重或数据集。
评估结果：
    - accept：无硬规则与软预警，可直接进入后续流程；
    - review：无硬规则但有软预警，保留并送入识别，同时提示人工复核；
    - reject：触发硬规则，不允许作为有效检测框进入矫正/识别。

阶段六说明：E1 几何质量校验成本低（约 0.65ms 量级）且对误检抑制/可解释性明确，
A/B/C 三版均保留（不是被删除的功能）。其中 recognition_scan 专项阈值只在 C 版开启
扫描兜底时使用；A/B 关闭扫描后该分支不会触发。A/B 的失败路径标识为 ``failed_fast``，
不会把被 E1 reject 的候选强行送入识别，也不会伪造成功结果。
"""

from __future__ import annotations

import math
from typing import Any, Iterable

# ── 全局（YOLO）硬阈值 ─────────────────────────────────────────
MIN_AREA_RATIO = 0.001            # 与 plate_validator.MIN_BBOX_AREA_RATIO 保持一致
MAX_AREA_RATIO = 0.85            # 与 plate_validator.MAX_BBOX_AREA_RATIO 保持一致；避免误伤被误路由的小图
HIGH_AREA_SOFT_RATIO = 0.35      # 仅软预警（dev 整车 GT 最大 30%，但 P 类裁剪图/近景可超过 35%）
YOLO_ASPECT_HARD = (0.5, 7.0)
KEYPOINT_POLY_MIN_RATIO = 0.25   # 仅作软预警，避免误伤角点退化但 bbox 可用的正常牌

# ── recognition_scan 专项硬阈值（scan 无 YOLO 形状/关键点证据，需更严格）──
SCAN_MIN_AREA_RATIO = 0.0015
SCAN_MAX_AREA_RATIO = 0.06
SCAN_ASPECT_HARD = (1.8, 6.2)

# ── 软预警阈值 ────────────────────────────────────────────────
LOW_AREA_MARGIN = 0.004
SHORT_SIDE_PX = 24.0
ASPECT_SOFT_RANGE = (1.7, 5.2)
POSITION_X_SOFT_RANGE = (0.05, 0.95)
POSITION_Y_SOFT_RANGE = (0.08, 0.95)

EDGE_TOLERANCE_PX = 2.0
OUTSIDE_TOLERANCE_RATIO = 0.01
DUPLICATE_IOU = 0.6
YOLO_OVERLAP_IOU = 0.5

__all__ = [
    "evaluate_detection_candidate",
    "evaluate_detection_candidates",
    "summarize_detection_quality",
    "bbox_iou",
]


def _safe_float(value: Any) -> float | None:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _as_bbox(raw: Any) -> list[float] | None:
    if raw is None:
        return None
    try:
        vals = list(raw)
    except TypeError:
        return None
    if len(vals) < 4:
        return None
    out = []
    for v in vals[:4]:
        f = _safe_float(v)
        if f is None:
            return None
        out.append(f)
    return out


def bbox_iou(a: Any, b: Any) -> float:
    """轴对齐 bbox IoU；坐标非法时返回 0。"""
    ba, bb = _as_bbox(a), _as_bbox(b)
    if ba is None or bb is None:
        return 0.0
    x1 = max(ba[0], bb[0])
    y1 = max(ba[1], bb[1])
    x2 = min(ba[2], bb[2])
    y2 = min(ba[3], bb[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, ba[2] - ba[0]) * max(0.0, ba[3] - ba[1])
    area_b = max(0.0, bb[2] - bb[0]) * max(0.0, bb[3] - bb[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def _normalize_source(source: Any) -> str:
    s = str(source or "yolo_fast")
    return s.strip() or "yolo_fast"


def _is_scan_source(source: str) -> bool:
    return source == "recognition_scan" or source.startswith("recognition_scan:")


def _reason(code: str, severity: str, message: str) -> dict:
    return {"code": code, "severity": severity, "message": message}


def _keypoint_metrics(keypoints: Any, bbox: list[float]) -> dict:
    """返回角点有效性与四边形比例/面积一致性；无效时 ok=False。"""
    out = {
        "valid": False,
        "poly_area": None,
        "poly_to_bbox": None,
        "quad_aspect": None,
    }
    if keypoints is None:
        return out
    try:
        pts = list(keypoints)
        if len(pts) < 4:
            return out
        xy = []
        for p in pts[:4]:
            pv = list(p)
            if len(pv) < 2:
                return out
            x, y = _safe_float(pv[0]), _safe_float(pv[1])
            if x is None or y is None:
                return out
            xy.append((x, y))
    except (TypeError, ValueError):
        return out

    area2 = 0.0
    for i in range(4):
        x1, y1 = xy[i]
        x2, y2 = xy[(i + 1) % 4]
        area2 += x1 * y2 - x2 * y1
    poly_area = abs(area2) * 0.5
    bbox_area = max(0.0, bbox[2] - bbox[0]) * max(0.0, bbox[3] - bbox[1])
    if poly_area <= 0 or bbox_area <= 0:
        return out

    def dist(p, q):
        return math.hypot(p[0] - q[0], p[1] - q[1])

    u = 0.5 * (dist(xy[0], xy[1]) + dist(xy[2], xy[3]))
    v = 0.5 * (dist(xy[1], xy[2]) + dist(xy[3], xy[0]))
    if min(u, v) <= 1e-9:
        return out
    out.update(
        {
            "valid": True,
            "poly_area": round(float(poly_area), 2),
            "poly_to_bbox": round(float(poly_area / bbox_area), 4),
            "quad_aspect": round(float(max(u, v) / min(u, v)), 4),
        }
    )
    return out


def _overlap_metrics(candidate_bbox: list[float], other_candidates: Iterable[dict] | None) -> dict:
    overlaps = []
    if other_candidates:
        for i, other in enumerate(other_candidates):
            if not isinstance(other, dict):
                continue
            other_bbox = _as_bbox(other.get("bbox"))
            if other_bbox is None:
                continue
            overlaps.append(
                {
                    "index": i,
                    "source": _normalize_source(other.get("source")),
                    "iou": round(bbox_iou(candidate_bbox, other_bbox), 4),
                }
            )
    max_all = max((o["iou"] for o in overlaps), default=0.0)
    yolo_overlaps = [o["iou"] for o in overlaps if not _is_scan_source(o["source"])]
    return {
        "overlaps": overlaps,
        "max_overlap_iou": round(float(max_all), 4),
        "max_yolo_overlap_iou": round(float(max(yolo_overlaps, default=0.0)), 4),
    }


def evaluate_detection_candidate(
    candidate: dict,
    image_shape: tuple[int, int] | list[int],
    *,
    source: str | None = None,
    other_candidates: Iterable[dict] | None = None,
) -> dict:
    """评估单个检测候选，返回可序列化的质量记录。

    ``image_shape`` 使用 ``(H, W)``，与项目其余模块一致。
    """
    if not isinstance(candidate, dict):
        candidate = {}
    src = _normalize_source(source if source is not None else candidate.get("source"))
    is_scan = _is_scan_source(src)
    try:
        h = float(image_shape[0])
        w = float(image_shape[1])
    except (TypeError, ValueError, IndexError):
        h = w = 0.0

    hard: list[dict] = []
    soft: list[dict] = []
    metrics: dict[str, Any] = {
        "image_shape": [int(h), int(w)],
        "bbox": _as_bbox(candidate.get("bbox")),
        "source": src,
    }
    raw_bbox = candidate.get("bbox")
    bbox = _as_bbox(raw_bbox)
    if bbox is None or h <= 0 or w <= 0:
        hard.append(_reason("invalid_bbox", "hard", "检测框坐标缺失、非法或图像尺寸无效"))
        return {
            "source": src,
            "decision": "reject",
            "score": 0.0,
            "reasons": hard + soft,
            "metrics": metrics,
        }

    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    if bw <= 0 or bh <= 0:
        hard.append(_reason("invalid_bbox", "hard", "检测框宽高必须大于 0"))
        return {
            "source": src,
            "decision": "reject",
            "score": 0.0,
            "reasons": hard + soft,
            "metrics": metrics,
        }

    area_ratio = (bw * bh) / (w * h)
    bbox_aspect = bw / bh

    # 边界/位置
    touch_l = x1 <= EDGE_TOLERANCE_PX
    touch_r = x2 >= w - EDGE_TOLERANCE_PX
    touch_t = y1 <= EDGE_TOLERANCE_PX
    touch_b = y2 >= h - EDGE_TOLERANCE_PX
    clipped_sides = int(touch_l) + int(touch_r) + int(touch_t) + int(touch_b)
    out_l = max(0.0, -x1)
    out_r = max(0.0, x2 - w)
    out_t = max(0.0, -y1)
    out_b = max(0.0, y2 - h)
    outside_beyond = (
        out_l > OUTSIDE_TOLERANCE_RATIO * w
        or out_r > OUTSIDE_TOLERANCE_RATIO * w
        or out_t > OUTSIDE_TOLERANCE_RATIO * h
        or out_b > OUTSIDE_TOLERANCE_RATIO * h
    )
    center_x = 0.5 * (x1 + x2) / w
    center_y = 0.5 * (y1 + y2) / h

    kp = _keypoint_metrics(candidate.get("keypoints"), bbox)
    # 只有角点与 bbox 面积一致性达到阈值时才采用四边形长宽比；
    # v083/v094 的角点退化（poly_to_bbox≈0.04）若强行用四边形比例会被误拒。
    use_quad_aspect = (
        kp["valid"]
        and kp["quad_aspect"] is not None
        and kp["poly_to_bbox"] is not None
        and kp["poly_to_bbox"] >= KEYPOINT_POLY_MIN_RATIO
        and 0.2 <= float(kp["quad_aspect"]) <= 20.0
    )
    if use_quad_aspect:
        aspect = float(kp["quad_aspect"])
        aspect_metric = "quad"
    else:
        aspect = float(bbox_aspect)
        aspect_metric = "bbox"

    overlap = _overlap_metrics(bbox, other_candidates)
    metrics.update(
        {
            "bbox_width": round(bw, 2),
            "bbox_height": round(bh, 2),
            "min_side": round(min(bw, bh), 2),
            "area_ratio": round(area_ratio, 6),
            "bbox_aspect": round(bbox_aspect, 4),
            "aspect": round(aspect, 4),
            "aspect_metric": aspect_metric,
            "quad_aspect": kp.get("quad_aspect"),
            "poly_to_bbox": kp.get("poly_to_bbox"),
            "keypoints_valid": bool(kp["valid"]),
            "touch_left": bool(touch_l),
            "touch_right": bool(touch_r),
            "touch_top": bool(touch_t),
            "touch_bottom": bool(touch_b),
            "clipped_sides": int(clipped_sides),
            "outside_overflow_px": [round(out_l, 2), round(out_r, 2), round(out_t, 2), round(out_b, 2)],
            "center": [round(center_x, 4), round(center_y, 4)],
            "max_overlap_iou": overlap["max_overlap_iou"],
            "max_yolo_overlap_iou": overlap["max_yolo_overlap_iou"],
            "overlaps": overlap["overlaps"],
        }
    )

    # ── 硬规则 ─────────────────────────────────────────────────
    if outside_beyond:
        hard.append(_reason("bbox_outside", "hard", "检测框超出图像边界超过 1%"))

    if is_scan:
        if clipped_sides >= 1:
            hard.append(
                _reason(
                    "scan_touches_border",
                    "hard",
                    "识别滑窗候选接触图像边界，车牌可能被截断且无法可靠矫正",
                )
            )
        if area_ratio < SCAN_MIN_AREA_RATIO or area_ratio > SCAN_MAX_AREA_RATIO:
            hard.append(
                _reason(
                    "scan_area_out_of_range",
                    "hard",
                    f"识别滑窗候选面积占比 {area_ratio:.4f} 不在允许范围 "
                    f"[{SCAN_MIN_AREA_RATIO}, {SCAN_MAX_AREA_RATIO}] 内",
                )
            )
        if bbox_aspect < SCAN_ASPECT_HARD[0] or bbox_aspect > SCAN_ASPECT_HARD[1]:
            hard.append(
                _reason(
                    "scan_aspect_out_of_range",
                    "hard",
                    f"识别滑窗候选长宽比 {bbox_aspect:.2f} 不在允许范围 "
                    f"[{SCAN_ASPECT_HARD[0]}, {SCAN_ASPECT_HARD[1]}] 内",
                )
            )
    else:
        if area_ratio < MIN_AREA_RATIO:
            hard.append(
                _reason(
                    "area_too_small",
                    "hard",
                    f"检测框面积占比 {area_ratio:.4f} 小于下限 {MIN_AREA_RATIO}",
                )
            )
        elif area_ratio > MAX_AREA_RATIO:
            hard.append(
                _reason(
                    "area_too_large",
                    "hard",
                    f"检测框面积占比 {area_ratio:.4f} 大于上限 {MAX_AREA_RATIO}",
                )
            )
        if aspect < YOLO_ASPECT_HARD[0] or aspect > YOLO_ASPECT_HARD[1]:
            hard.append(
                _reason(
                    "aspect_extreme",
                    "hard",
                    f"检测框长宽比 {aspect:.2f} 超出正常车牌范围 "
                    f"[{YOLO_ASPECT_HARD[0]}, {YOLO_ASPECT_HARD[1]}]",
                )
            )
        if clipped_sides >= 2:
            hard.append(
                _reason(
                    "edge_clipped_multi",
                    "hard",
                    f"检测框同时接触 {clipped_sides} 条图像边界，车牌区域不完整",
                )
            )

    # ── 软规则（review，不阻断识别）──────────────────────────────
    if area_ratio < LOW_AREA_MARGIN:
        soft.append(
            _reason(
                "low_area_margin",
                "soft",
                f"检测框面积偏小（占比 {area_ratio:.4f}），建议人工复核",
            )
        )
    if min(bw, bh) < SHORT_SIDE_PX:
        soft.append(
            _reason(
                "short_side",
                "soft",
                f"检测框短边仅 {min(bw, bh):.1f} px，分辨率偏低，建议人工复核",
            )
        )
    if not is_scan and clipped_sides == 1:
        soft.append(
            _reason(
                "edge_touch_single",
                "soft",
                "检测框接触一条图像边界，可能影响边缘字符，建议人工复核",
            )
        )
    if area_ratio > HIGH_AREA_SOFT_RATIO:
        soft.append(
            _reason(
                "high_area_margin",
                "soft",
                f"检测框面积占比 {area_ratio:.2f} 偏大，建议人工复核是否为车头/裁剪图区域",
            )
        )
    if aspect < ASPECT_SOFT_RANGE[0] or aspect > ASPECT_SOFT_RANGE[1]:
        soft.append(
            _reason(
                "aspect_unusual",
                "soft",
                f"检测框长宽比 {aspect:.2f} 超出常见区间，建议人工复核",
            )
        )
    if (
        center_x < POSITION_X_SOFT_RANGE[0]
        or center_x > POSITION_X_SOFT_RANGE[1]
        or center_y < POSITION_Y_SOFT_RANGE[0]
        or center_y > POSITION_Y_SOFT_RANGE[1]
    ):
        soft.append(
            _reason(
                "position_unusual",
                "soft",
                f"检测框中心位置 ({center_x:.2f}, {center_y:.2f}) 偏边缘，建议人工复核",
            )
        )
    if not kp["valid"]:
        if not is_scan:
            soft.append(
                _reason("keypoints_missing", "soft", "缺少有效四角点，透视矫正将回退为检测框四角")
            )
    elif kp["poly_to_bbox"] is not None and kp["poly_to_bbox"] < KEYPOINT_POLY_MIN_RATIO:
        soft.append(
            _reason(
                "keypoints_degenerate",
                "soft",
                f"四角点退化（多边形/框面积比 {kp['poly_to_bbox']:.2f}），建议人工复核",
            )
        )
    if is_scan and overlap["max_yolo_overlap_iou"] < YOLO_OVERLAP_IOU:
        soft.append(
            _reason(
                "scan_uncorroborated",
                "soft",
                "识别滑窗候选没有重叠的 YOLO 检测候选佐证，仅通过严格几何门后接受",
            )
        )

    if hard:
        decision = "reject"
        score = 0.0
    elif soft:
        decision = "review"
        score = round(max(0.3, 1.0 - 0.12 * len(soft)), 4)
    else:
        decision = "accept"
        score = 1.0
    return {
        "source": src,
        "decision": decision,
        "score": score,
        "reasons": hard + soft,
        "metrics": metrics,
    }


def _priority(trace: dict, candidate: dict) -> tuple:
    rank = {"accept": 2, "review": 1, "reject": 0}.get(trace.get("decision"), 0)
    is_yolo = 0 if _is_scan_source(str(trace.get("source", ""))) else 1
    conf = _safe_float(candidate.get("confidence")) or 0.0
    # 同一位置已有非拒绝 YOLO 候选时优先保留 YOLO 几何与关键点，避免 scan 窗口覆盖它
    return (is_yolo, rank, float(trace.get("score") or 0.0), conf)


def evaluate_detection_candidates(
    candidates: Iterable[dict],
    image_shape: tuple[int, int] | list[int],
) -> tuple[list[dict], list[dict]]:
    """批量评估候选，返回 ``(traces, accepted_candidates)``。

    - traces：所有原始候选的评估记录（用于追溯，不丢被拒绝候选）。
    - accepted_candidates：按原顺序保留的候选副本（带 ``quality`` 字段），供 pipeline 选用。
    """
    raw = [c for c in (candidates or []) if isinstance(c, dict)]
    traces: list[dict] = []
    for i, cand in enumerate(raw):
        others = [c for j, c in enumerate(raw) if j != i]
        tr = evaluate_detection_candidate(
            cand,
            image_shape,
            source=cand.get("source"),
            other_candidates=others,
        )
        tr["index"] = i
        tr["kept"] = tr["decision"] != "reject"
        tr["selected"] = False
        tr["duplicate_of"] = None
        if cand.get("scan_text"):
            tr["scan_text"] = cand.get("scan_text")
        if cand.get("scan_confidence") is not None:
            tr["scan_confidence"] = cand.get("scan_confidence")
        # 滑窗候选的原始排名、几何分、粗/细化坐标与边界状态：仅追溯，不参与放宽规则。
        for key in (
            "detection_source",
            "scan_rank",
            "scan_rank_score",
            "scan_geometry_score",
            "scan_support_count",
            "scan_stage",
            "scan_coarse_bbox",
            "scan_refined_bbox",
            "scan_geometry",
        ):
            if cand.get(key) is not None:
                tr[key] = cand.get(key)
        traces.append(tr)

    # 记录 scan 与已拒绝 YOLO 候选的重叠（仅追溯，不放宽 scan 自身硬规则）
    for tr in traces:
        if not _is_scan_source(str(tr.get("source", ""))):
            continue
        for other in traces:
            if other is tr or _is_scan_source(str(other.get("source", ""))):
                continue
            if other.get("decision") == "reject":
                if bbox_iou(tr["metrics"].get("bbox"), other["metrics"].get("bbox")) >= YOLO_OVERLAP_IOU:
                    tr["reasons"].append(
                        _reason(
                            "overlap_rejected_yolo",
                            "soft",
                            "识别滑窗候选与已拒绝的 YOLO 候选重叠，建议人工复核",
                        )
                    )
                    break

    # 对未拒绝候选做 IoU 去重：accept > review，YOLO > scan，质量分 > 置信度
    survivor_indices: list[int] = []
    for tr in traces:
        if not tr["kept"]:
            continue
        duplicate_idx = None
        for kept_idx in survivor_indices:
            if bbox_iou(tr["metrics"].get("bbox"), traces[kept_idx]["metrics"].get("bbox")) >= DUPLICATE_IOU:
                duplicate_idx = kept_idx
                break
        if duplicate_idx is None:
            survivor_indices.append(tr["index"])
            continue
        old = traces[duplicate_idx]
        if _priority(tr, raw[tr["index"]]) > _priority(old, raw[old["index"]]):
            old["kept"] = False
            old["duplicate_of"] = tr["index"]
            old["reasons"].append(
                _reason("duplicate_overlap", "soft", f"与更优候选 #{tr['index']} 高度重叠，未采用")
            )
            survivor_indices = [i for i in survivor_indices if i != duplicate_idx]
            survivor_indices.append(tr["index"])
        else:
            tr["kept"] = False
            tr["duplicate_of"] = duplicate_idx
            tr["reasons"].append(
                _reason("duplicate_overlap", "soft", f"与更优候选 #{duplicate_idx} 高度重叠，未采用")
            )

    survivor_indices.sort()
    if survivor_indices:
        traces[survivor_indices[0]]["selected"] = True

    accepted: list[dict] = []
    for idx in survivor_indices:
        cand = dict(raw[idx])
        cand["source"] = traces[idx]["source"]
        cand["quality"] = traces[idx]
        accepted.append(cand)
    return traces, accepted


def summarize_detection_quality(traces: Iterable[dict]) -> dict:
    """汇总候选质量，写入 result['detection_quality']。"""
    tr_list = [t for t in (traces or []) if isinstance(t, dict)]
    counts = {"accept": 0, "review": 0, "reject": 0}
    for t in tr_list:
        d = t.get("decision")
        if d in counts:
            counts[d] += 1
    selected = next((t for t in tr_list if t.get("selected")), None)
    kept = [t for t in tr_list if t.get("kept")]
    return {
        "candidate_count": len(tr_list),
        "accepted_count": counts["accept"],
        "review_count": counts["review"],
        "rejected_count": counts["reject"],
        "kept_count": len(kept),
        "decision": selected.get("decision") if selected else ("reject" if counts["reject"] else None),
        "score": selected.get("score") if selected else None,
        "selected_source": selected.get("source") if selected else None,
        "selected_reasons": [r.get("message") for r in (selected.get("reasons") or [])] if selected else [],
    }