"""recognition_scan 滑窗候选生成、几何预筛、评分与去重。

本模块只负责“候选框生成与排序”，不做 OCR，也不改变 E1 的接受/拒绝规则：
- 生成的窗口必须在图像内（越界直接丢弃，不做坐标夹紧）；
- 窗口面积/长宽比必须落在 E1 对 scan 候选的允许范围内，并额外留出更严格的
  生成上限，避免把必然被 E1 拒绝的大框送进 LPRNet；
- 边界附近的合法窗口保留，由 E1 的 ``scan_touches_border`` 等规则最终裁决；
- 排序分 ``scan_rank_score`` 与模型识别置信度 ``scan_confidence`` 分离，
  不把几何分或字符置信度冒充 YOLO 检测置信度。
"""

from __future__ import annotations

from typing import Any, Iterable

from src.config import (
    SCAN_ACCEPT_MIN_CONF,
    SCAN_ADAPTIVE_COARSE_ASPECTS,
    SCAN_ADAPTIVE_COARSE_WIDTH_FRACTIONS,
    SCAN_COARSE_ASPECTS,
    SCAN_COARSE_ASPECTS_SMALL,
    SCAN_COARSE_SEED_DIVERSITY_IOU,
    SCAN_COARSE_SMALL_MAX_FRACTION,
    SCAN_COARSE_SMALL_STEP_X,
    SCAN_COARSE_SMALL_STEP_Y,
    SCAN_COARSE_SMALL_Y_START_RATIO,
    SCAN_COARSE_STEP_X,
    SCAN_COARSE_STEP_Y,
    SCAN_COMPLETE_CONF_SLACK,
    SCAN_COARSE_WIDTH_FRACTIONS,
    SCAN_DEDUP_ALIGNED_HEIGHT,
    SCAN_DEDUP_ALIGNED_WIDTH,
    SCAN_DEDUP_CONTAINMENT,
    SCAN_DEDUP_IOU,
    SCAN_FINE_ASPECT_FACTORS,
    SCAN_FINE_DX,
    SCAN_FINE_DY,
    SCAN_FINE_WIDTH_FACTORS,
    SCAN_GEN_MAX_AREA_RATIO,
    SCAN_MAX_TEXT_LEN,
    SCAN_MIN_PATCH_H,
    SCAN_MIN_PATCH_W,
    SCAN_MIN_TEXT_DIGITS,
    SCAN_MIN_TEXT_LEN,
    SCAN_MIN_TEXT_LETTERS,
    SCAN_MIN_TEXT_SUPPORT,
    SCAN_STRATEGY,
    SCAN_Y_START_RATIO,
)
from src.detection_quality import (
    SCAN_ASPECT_HARD,
    SCAN_MIN_AREA_RATIO,
)

__all__ = [
    "bbox_iou",
    "bbox_containment",
    "box_metrics",
    "box_is_inside",
    "box_allowed",
    "generate_coarse_windows",
    "generate_fine_windows",
    "compute_geometry_score",
    "select_coarse_seeds",
    "text_is_plausible",
    "text_compatible",
    "compute_text_support",
    "boxes_overlap_for_dedup",
    "select_topk_candidates",
]


def bbox_iou(a: Any, b: Any) -> float:
    """轴对齐 bbox IoU，非法坐标返回 0。"""
    try:
        ax1, ay1, ax2, ay2 = [float(v) for v in a[:4]]
        bx1, by1, bx2, by2 = [float(v) for v in b[:4]]
    except (TypeError, ValueError):
        return 0.0
    x1, y1 = max(ax1, bx1), max(ay1, by1)
    x2, y2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def bbox_containment(a: Any, b: Any) -> float:
    """交集占较小框面积的比例；用于识别“大框套小框”的片段重复。"""
    try:
        ax1, ay1, ax2, ay2 = [float(v) for v in a[:4]]
        bx1, by1, bx2, by2 = [float(v) for v in b[:4]]
    except (TypeError, ValueError):
        return 0.0
    x1, y1 = max(ax1, bx1), max(ay1, by1)
    x2, y2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = min(area_a, area_b)
    return float(inter / denom) if denom > 0 else 0.0


def box_metrics(box: tuple[int, int, int, int], width: int, height: int) -> dict[str, Any]:
    """返回窗口在原图/工作图坐标下的面积比、长宽比与边界状态。"""
    x1, y1, x2, y2 = [float(v) for v in box[:4]]
    bw = max(0.0, x2 - x1)
    bh = max(0.0, y2 - y1)
    img_area = float(width) * float(height)
    area_ratio = (bw * bh) / img_area if img_area > 0 else 0.0
    aspect = bw / bh if bh > 0 else 0.0
    margin_l = x1
    margin_t = y1
    margin_r = float(width) - x2
    margin_b = float(height) - y2
    min_margin = min(margin_l, margin_t, margin_r, margin_b)
    return {
        "area_ratio": round(area_ratio, 6),
        "bbox_aspect": round(aspect, 4),
        "bbox_width": round(bw, 2),
        "bbox_height": round(bh, 2),
        "min_border_margin_px": round(min_margin, 2),
        "min_border_margin_ratio": round(
            min_margin / max(1.0, min(float(width), float(height))), 6
        ),
        "touches_border": bool(min_margin <= 0.0),
    }


def box_is_inside(box: tuple[int, int, int, int], width: int, height: int) -> bool:
    """窗口是否完整位于图像内；越界返回 False（调用方必须丢弃而不是夹紧）。"""
    x1, y1, x2, y2 = box
    return x1 >= 0 and y1 >= 0 and x2 <= width and y2 <= height and x2 > x1 and y2 > y1


def box_allowed(box: tuple[int, int, int, int], width: int, height: int) -> bool:
    """生成阶段几何预筛：与 E1 同向且更严格，不放宽 E1 规则。"""
    if not box_is_inside(box, width, height):
        return False
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    if bw < SCAN_MIN_PATCH_W or bh < SCAN_MIN_PATCH_H:
        return False
    m = box_metrics(box, width, height)
    if m["area_ratio"] < SCAN_MIN_AREA_RATIO:
        return False
    if m["area_ratio"] > SCAN_GEN_MAX_AREA_RATIO:
        return False
    if m["bbox_aspect"] < SCAN_ASPECT_HARD[0] or m["bbox_aspect"] > SCAN_ASPECT_HARD[1]:
        return False
    return True


def _positions(start: int, end: int, step: int) -> list[int]:
    """覆盖闭区间 [start, end] 的网格位置；保证两端都被覆盖。"""
    if end < start:
        return []
    step = max(1, int(step))
    out = list(range(start, end + 1, step))
    if out[-1] != end:
        out.append(end)
    return out


def generate_coarse_windows(
    width: int,
    height: int,
    *,
    width_fractions: Iterable[float] | None = None,
    aspects: Iterable[float] | None = None,
) -> list[dict[str, Any]]:
    """生成多尺度粗扫窗口（工作图坐标），每个窗口对应一个搜索区域。

    粗扫窗口只作为搜索区域，后续会在 top 粗扫框附近做缩小/位移细化；
    所有窗口均不越界、不夹紧，且面积/长宽比满足生成阶段预筛。
    """
    strategy = str(SCAN_STRATEGY or "baseline").strip().lower()
    adaptive = strategy == "adaptive_v1"
    if width_fractions is None:
        wf_list = (
            tuple(SCAN_ADAPTIVE_COARSE_WIDTH_FRACTIONS)
            if adaptive
            else tuple(SCAN_COARSE_WIDTH_FRACTIONS)
        )
    else:
        wf_list = tuple(width_fractions)
    windows: list[dict[str, Any]] = []
    seen: set[tuple[int, int, int, int]] = set()
    for wf in wf_list:
        is_small = float(wf) <= float(SCAN_COARSE_SMALL_MAX_FRACTION)
        if aspects is not None:
            ar_list = tuple(aspects)
        elif is_small:
            ar_list = tuple(SCAN_COARSE_ASPECTS_SMALL)
        elif adaptive:
            ar_list = tuple(SCAN_ADAPTIVE_COARSE_ASPECTS)
        else:
            ar_list = tuple(SCAN_COARSE_ASPECTS)
        for ar in ar_list:
            bw = max(1, int(round(width * float(wf))))
            bh = max(1, int(round(bw / float(ar))))
            if bw > width or bh > height:
                continue
            probe = (0, 0, bw, bh)
            if not box_allowed(probe, width, height):
                continue
            sx_ratio = SCAN_COARSE_SMALL_STEP_X if is_small else SCAN_COARSE_STEP_X
            sy_ratio = SCAN_COARSE_SMALL_STEP_Y if is_small else SCAN_COARSE_STEP_Y
            y_start_ratio = (
                SCAN_COARSE_SMALL_Y_START_RATIO if is_small else SCAN_Y_START_RATIO
            )
            sx = max(6, int(round(bw * float(sx_ratio))))
            sy = max(4, int(round(bh * float(sy_ratio))))
            y_start = min(max(0, int(round(height * float(y_start_ratio)))), height - bh)
            xs = _positions(0, width - bw, sx)
            ys = _positions(y_start, height - bh, sy)
            for y in ys:
                for x in xs:
                    box = (x, y, x + bw, y + bh)
                    if box in seen or not box_allowed(box, width, height):
                        continue
                    seen.add(box)
                    windows.append(
                        {
                            "bbox": box,
                            "stage": "coarse",
                            "coarse_bbox": box,
                            "parent_rank": None,
                            "wf": float(wf),
                            "aspect": float(ar),
                        }
                    )
    return windows


def generate_fine_windows(
    seeds: Iterable[dict[str, Any]],
    width: int,
    height: int,
) -> list[dict[str, Any]]:
    """围绕粗扫 top 种子生成细化窗口：包含缩小、原尺度与小幅放大。

    任一细化框越界或几何不合格时直接丢弃，不通过坐标夹紧制造候选。
    """
    fine: list[dict[str, Any]] = []
    seen: set[tuple[int, int, int, int]] = set()
    for seed_rank, seed in enumerate(seeds):
        bx1, by1, bx2, by2 = seed["bbox"]
        cx, cy = (bx1 + bx2) / 2.0, (by1 + by2) / 2.0
        bw, bh = bx2 - bx1, by2 - by1
        base_aspect = bw / max(1.0, bh)
        for wf_factor in SCAN_FINE_WIDTH_FACTORS:
            nbw = int(round(bw * float(wf_factor)))
            for af in SCAN_FINE_ASPECT_FACTORS:
                ratio = max(1e-6, base_aspect * float(af))
                nbh = int(round(nbw / ratio))
                if nbw < 1 or nbh < 1:
                    continue
                for dx in SCAN_FINE_DX:
                    for dy in SCAN_FINE_DY:
                        nx = int(round(cx + float(dx) * bw - nbw / 2.0))
                        ny = int(round(cy + float(dy) * bh - nbh / 2.0))
                        box = (nx, ny, nx + nbw, ny + nbh)
                        if not box_is_inside(box, width, height):
                            continue  # 越界直接丢弃；不夹紧到 0 / w-nbw
                        if box in seen or not box_allowed(box, width, height):
                            continue
                        seen.add(box)
                        fine.append(
                            {
                                "bbox": box,
                                "stage": "fine",
                                "coarse_bbox": tuple(int(v) for v in seed["bbox"]),
                                "parent_rank": seed.get("parent_rank", seed_rank),
                                "wf": float(seed.get("wf", wf_factor)),
                                "aspect": float(ratio),
                            }
                        )
    return fine


def compute_geometry_score(box: tuple[int, int, int, int], width: int, height: int) -> float:
    """纯几何合理性分（0–1），仅用于候选排序，不作为模型置信度。"""
    m = box_metrics(box, width, height)
    aspect = float(m["bbox_aspect"])
    lo_soft, hi_soft = 2.2, 5.2
    lo_hard, hi_hard = SCAN_ASPECT_HARD
    if lo_soft <= aspect <= hi_soft:
        aspect_score = 1.0
    elif aspect < lo_soft:
        span = max(1e-6, lo_soft - lo_hard)
        aspect_score = 0.75 + 0.25 * max(0.0, (aspect - lo_hard) / span)
    else:
        span = max(1e-6, hi_hard - hi_soft)
        aspect_score = 0.75 + 0.25 * max(0.0, (hi_hard - aspect) / span)

    area = float(m["area_ratio"])
    area_lo, area_hi = 0.002, 0.030
    if area_lo <= area <= area_hi:
        area_score = 1.0
    elif area < area_lo:
        span = max(1e-6, area_lo - SCAN_MIN_AREA_RATIO)
        area_score = 0.85 + 0.15 * max(0.0, (area - SCAN_MIN_AREA_RATIO) / span)
    else:
        span = max(1e-6, SCAN_GEN_MAX_AREA_RATIO - area_hi)
        area_score = 0.85 + 0.15 * max(0.0, (SCAN_GEN_MAX_AREA_RATIO - area) / span)

    margin_ratio = float(m["min_border_margin_ratio"])
    edge_score = 0.85 + 0.15 * min(1.0, max(0.0, margin_ratio / 0.02))
    score = max(0.5, min(1.0, aspect_score * area_score * edge_score))
    return round(float(score), 4)


def select_coarse_seeds(
    coarse_sorted: Iterable[dict[str, Any]],
    *,
    top_n: int = 5,
    diversity_iou: float = SCAN_COARSE_SEED_DIVERSITY_IOU,
) -> list[dict[str, Any]]:
    """从粗扫排名中挑出空间分散的细化种子，避免多个种子挤在同一区域。"""
    items = [dict(c) for c in (coarse_sorted or []) if isinstance(c, dict) and c.get("bbox") is not None]
    seeds: list[dict[str, Any]] = []
    used_boxes: list[Any] = []
    deferred: list[dict[str, Any]] = []
    for item in items:
        box = item.get("bbox")
        if any(
            bbox_iou(box, kept) >= float(diversity_iou)
            or bbox_containment(box, kept) >= float(SCAN_DEDUP_CONTAINMENT)
            for kept in used_boxes
        ):
            deferred.append(item)
            continue
        item["parent_rank"] = len(seeds) + 1
        seeds.append(item)
        used_boxes.append(box)
        if len(seeds) >= int(top_n):
            return seeds
    # 图像/候选很少时，允许补充空间重叠的剩余种子，保证仍有机会细化。
    for item in deferred:
        if len(seeds) >= int(top_n):
            break
        item["parent_rank"] = len(seeds) + 1
        seeds.append(item)
    return seeds


def text_is_plausible(text: Any) -> bool:
    """滑窗候选的文本形态过滤：保留常规字母+数字混合牌型，抑制纹理幻觉。"""
    t = str(text or "").strip().upper()
    if not (int(SCAN_MIN_TEXT_LEN) <= len(t) <= int(SCAN_MAX_TEXT_LEN)):
        return False
    letters = sum(1 for ch in t if "A" <= ch <= "Z")
    digits = sum(1 for ch in t if "0" <= ch <= "9")
    return letters >= int(SCAN_MIN_TEXT_LETTERS) and digits >= int(SCAN_MIN_TEXT_DIGITS)


def text_compatible(a: Any, b: Any) -> bool:
    """两个窗口的识别文本是否可视为同一目标（完全相同或互相包含）。"""
    ta = str(a or "").strip().upper()
    tb = str(b or "").strip().upper()
    if not ta or not tb:
        return False
    if ta == tb:
        return True
    short, long = (ta, tb) if len(ta) <= len(tb) else (tb, ta)
    return len(short) >= 3 and short in long


def compute_text_support(scored: Iterable[dict[str, Any]]) -> dict[str, int]:
    """统计每个文本在多少个不同窗口框上获得兼容文本支持。

    等价实现：先按唯一文本聚合 boxes，再在唯一文本集合上判断兼容并求并集。
    原实现是“唯一文本 × 全部 entries”，当同一文本出现很多窗口时重复调用
    ``text_compatible`` 造成明显 Python 开销；新实现保持 ``supports[text]``
    的集合语义完全一致（只统计文本兼容的不同窗口框）。
    """
    boxes_by_text: dict[str, set[tuple[float, float, float, float]]] = {}
    for cand in scored or []:
        if not isinstance(cand, dict) or cand.get("bbox") is None:
            continue
        text = str(cand.get("scan_text") or "").strip().upper()
        if not text:
            continue
        box = tuple(float(v) for v in cand.get("bbox", (0, 0, 0, 0))[:4])
        boxes_by_text.setdefault(text, set()).add(box)
    unique_texts = sorted(boxes_by_text)
    supports: dict[str, int] = {}
    for text in unique_texts:
        boxes = set(boxes_by_text[text])
        for other_text in unique_texts:
            if other_text != text and text_compatible(text, other_text):
                boxes.update(boxes_by_text[other_text])
        supports[text] = len(boxes)
    return supports


def boxes_overlap_for_dedup(
    a: Any,
    b: Any,
    *,
    iou_threshold: float = SCAN_DEDUP_IOU,
    containment_threshold: float = SCAN_DEDUP_CONTAINMENT,
) -> str | None:
    """返回两框的去重关系原因；不重叠/不相近时返回 None。"""
    if bbox_iou(a, b) >= float(iou_threshold):
        return "iou_overlap"
    if bbox_containment(a, b) >= float(containment_threshold):
        return "containment_overlap"
    try:
        ax1, ay1, ax2, ay2 = [float(v) for v in a[:4]]
        bx1, by1, bx2, by2 = [float(v) for v in b[:4]]
        iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
        ih = max(0.0, min(ay2, by2) - max(ay1, by1))
        min_w = min(ax2 - ax1, bx2 - bx1)
        min_h = min(ay2 - ay1, by2 - by1)
        if (
            min_w > 0
            and min_h > 0
            and iw / min_w >= float(SCAN_DEDUP_ALIGNED_WIDTH)
            and ih / min_h >= float(SCAN_DEDUP_ALIGNED_HEIGHT)
        ):
            return "aligned_overlap"
    except (TypeError, ValueError):
        pass
    return None


def select_topk_candidates(
    scored: Iterable[dict[str, Any]],
    *,
    k: int = 5,
    iou_threshold: float = SCAN_DEDUP_IOU,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """按排名选择全局去重后的 TopK 候选。

    先在全部窗口结果上统计跨窗口文本支持，过滤掉低支持/不合理文本；
    再按“IoU 或包含度”做全局空间去重，同一真实车牌的相似框/片段框只保留
    质量最高的代表，避免 TopK 名额被同一区域占满。

    返回 ``(selected, discarded)``；所有被丢弃候选都保留原始 ``scan_rank``、
    ``scan_support_count`` 与拒绝/去重原因，便于追溯。
    """
    ranked = sorted(
        [c for c in (scored or []) if isinstance(c, dict) and c.get("bbox") is not None],
        key=lambda c: (
            -float(c.get("scan_rank_score") or 0.0),
            -float(c.get("scan_confidence") or 0.0),
            0 if c.get("stage") == "fine" else 1,
            tuple(float(v) for v in c.get("bbox", (0, 0, 0, 0))[:4]),
        ),
    )
    for rank, cand in enumerate(ranked, start=1):
        cand["scan_rank"] = rank

    supports = compute_text_support(ranked)
    candidates: list[dict[str, Any]] = []
    discarded: list[dict[str, Any]] = []
    for cand in ranked:
        text = str(cand.get("scan_text") or "").strip().upper()
        support = int(supports.get(text, 0))
        cand["scan_support_count"] = support
        if not text_is_plausible(text):
            cand["dedup_reason"] = "implausible_text"
            cand["duplicate_of"] = None
            discarded.append(cand)
            continue
        if support < int(SCAN_MIN_TEXT_SUPPORT):
            cand["dedup_reason"] = "low_window_support"
            cand["duplicate_of"] = None
            discarded.append(cand)
            continue
        if float(cand.get("scan_confidence") or 0.0) < float(SCAN_ACCEPT_MIN_CONF):
            cand["dedup_reason"] = "low_scan_confidence"
            cand["duplicate_of"] = None
            discarded.append(cand)
            continue
        candidates.append(cand)

    # 先按空间重叠/包含聚簇，再在簇内选代表，避免同一牌面的片段框抢占多个名额。
    clusters: list[list[dict[str, Any]]] = []
    for cand in candidates:
        matched: list[dict[str, Any]] | None = None
        for cluster in clusters:
            if any(
                boxes_overlap_for_dedup(
                    cand.get("bbox"), member.get("bbox"), iou_threshold=float(iou_threshold)
                )
                is not None
                for member in cluster
            ):
                matched = cluster
                break
        if matched is None:
            clusters.append([cand])
        else:
            matched.append(cand)

    reps: list[dict[str, Any]] = []
    for cluster in clusters:
        base_conf = float(cluster[0].get("scan_confidence") or 0.0)
        near_best = [
            c
            for c in cluster
            if float(c.get("scan_confidence") or 0.0) >= base_conf - float(SCAN_COMPLETE_CONF_SLACK)
        ]
        # 置信度接近时优先文本更完整的候选（修复截断字符）；否则保留最高分候选。
        rep = max(
            near_best,
            key=lambda c: (
                len(str(c.get("scan_text") or "")),
                float(c.get("scan_rank_score") or 0.0),
                -int(c.get("scan_rank") or 0),
            ),
        )
        for cand in cluster:
            if cand is rep:
                cand["dedup_reason"] = None
                cand["duplicate_of"] = None
                continue
            reason = boxes_overlap_for_dedup(
                cand.get("bbox"), rep.get("bbox"), iou_threshold=float(iou_threshold)
            ) or "spatial_overlap"
            cand["dedup_reason"] = reason
            cand["duplicate_of"] = rep.get("scan_rank")
            discarded.append(cand)
        reps.append(rep)

    reps.sort(
        key=lambda c: (
            -float(c.get("scan_rank_score") or 0.0),
            -float(c.get("scan_confidence") or 0.0),
            int(c.get("scan_rank") or 0),
        )
    )
    selected = reps[: int(k)]
    for cand in reps[int(k) :]:
        cand["dedup_reason"] = "below_topk"
        cand["duplicate_of"] = None
        discarded.append(cand)
    return selected, discarded