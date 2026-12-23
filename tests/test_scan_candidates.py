"""第一阶段滑窗候选生成单元测试：尺度、边界、去重与排序契约。"""

from __future__ import annotations

import pytest

from src.config import (
    SCAN_COARSE_SMALL_MAX_FRACTION,
    SCAN_COARSE_WIDTH_FRACTIONS,
    SCAN_MIN_PATCH_W,
    SCAN_TOP_K,
    SCAN_WORK_MAX_SIDE,
)
from src.scan_candidates import (
    bbox_containment,
    bbox_iou,
    box_allowed,
    box_is_inside,
    box_metrics,
    compute_geometry_score,
    generate_coarse_windows,
    generate_fine_windows,
    select_coarse_seeds,
    select_topk_candidates,
    text_compatible,
    text_is_plausible,
)


def test_out_of_bounds_window_rejected_not_clamped():
    assert box_is_inside((-1, 0, 10, 10), 100, 100) is False
    assert box_is_inside((0, 0, 101, 10), 100, 100) is False
    assert box_allowed((-5, 20, 80, 50), 960, 540) is False


def test_coarse_windows_cover_small_scale_and_stay_inside():
    w, h = SCAN_WORK_MAX_SIDE, int(SCAN_WORK_MAX_SIDE * 9 / 16)
    windows = generate_coarse_windows(w, h)
    assert windows
    assert all(box_is_inside(tuple(x["bbox"]), w, h) for x in windows)
    assert all(box_allowed(tuple(x["bbox"]), w, h) for x in windows)
    min_bw = min(x["bbox"][2] - x["bbox"][0] for x in windows)
    assert min_bw <= int(round(w * min(SCAN_COARSE_WIDTH_FRACTIONS)))
    assert any(x["wf"] <= SCAN_COARSE_SMALL_MAX_FRACTION for x in windows)
    # 所有粗扫窗口都只作为搜索区域；面积上限不得突破生成阶段约束。
    assert max(box_metrics(tuple(x["bbox"]), w, h)["area_ratio"] for x in windows) <= 0.045


def test_fine_refinement_shrinks_below_coarse_and_never_clamps_at_edge():
    w, h = 960, 540
    seed = {"bbox": (0, 200, 72, 232), "coarse_bbox": (0, 200, 72, 232), "parent_rank": 1}
    fine = generate_fine_windows([seed], w, h)
    assert fine
    assert all(box_is_inside(tuple(x["bbox"]), w, h) for x in fine)
    assert all(box_allowed(tuple(x["bbox"]), w, h) for x in fine)
    assert all(tuple(x["bbox"])[0] >= 0 for x in fine)
    # 细化包含 0.70 缩小尺度，使 960 工作图中的 ~62px 小车牌也能被覆盖。
    assert min(x["bbox"][2] - x["bbox"][0] for x in fine) <= 51
    # 不走“越界后夹紧”路径：不存在因 clamp 产生的大量 x=0 重复框。
    assert len({tuple(x["bbox"]) for x in fine}) == len(fine)


def test_geometry_score_bounded_and_not_confidence():
    m = box_metrics((100, 100, 220, 132), 960, 540)
    assert m["bbox_aspect"] == pytest.approx(120 / 32, rel=1e-3)
    score = compute_geometry_score((100, 100, 220, 132), 960, 540)
    assert 0.5 <= score <= 1.0


def test_global_dedup_keeps_diverse_candidates_and_trace():
    parent = (100, 100, 260, 145)
    scored = []
    for i, conf in enumerate((0.97, 0.96, 0.95, 0.94)):
        box = (100 + i, 100 + i % 2, 260 + i, 145 + i % 2)
        scored.append({"bbox": box, "coarse_bbox": box, "scan_text": "AB1234",
                       "scan_confidence": conf, "scan_rank_score": conf * 0.98,
                       "scan_geometry_score": 1.0, "stage": "fine"})
    for i, conf in enumerate((0.96, 0.95, 0.94, 0.93)):
        box = (500 + i, 300 + i % 2, 650 + i, 342 + i % 2)
        scored.append({"bbox": box, "coarse_bbox": box, "scan_text": "CD5678",
                       "scan_confidence": conf, "scan_rank_score": conf * 0.95,
                       "scan_geometry_score": 1.0, "stage": "coarse"})
    selected, discarded = select_topk_candidates(scored, k=SCAN_TOP_K)
    assert len(selected) == 2
    assert {c["scan_text"] for c in selected} == {"AB1234", "CD5678"}
    assert all("scan_rank" in c and "scan_support_count" in c for c in selected + discarded)
    dup = [c for c in discarded if c.get("duplicate_of") is not None]
    assert dup and dup[0]["dedup_reason"] in {"iou_overlap", "containment_overlap", "aligned_overlap"}
    assert bbox_iou(selected[0]["bbox"], selected[1]["bbox"]) == 0.0
    assert bbox_containment((100, 100, 260, 145), (102, 101, 262, 146)) > 0.9


def test_coarse_seed_selection_prefers_spatial_diversity():
    cands = [
        {"bbox": (0, 0, 100, 30), "scan_rank_score": 0.9},
        {"bbox": (5, 0, 105, 30), "scan_rank_score": 0.88},
        {"bbox": (400, 200, 500, 230), "scan_rank_score": 0.85},
    ]
    seeds = select_coarse_seeds(cands, top_n=2)
    assert len(seeds) == 2
    assert seeds[1]["bbox"][0] == 400


def test_text_plausibility_and_compatibility():
    assert text_is_plausible("MP2622")
    assert not text_is_plausible("123456")
    assert not text_is_plausible("AB")
    assert text_compatible("MP262", "MP2622")
    assert not text_compatible("MP22", "SB4650")