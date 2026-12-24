# -*- coding: utf-8 -*-
"""E2-D 扫描策略开关与自适应粗扫网格的回归测试。"""

from __future__ import annotations

from src import pipeline as pm
from src import scan_candidates as sc
from src.config import SCAN_ADAPTIVE_COARSE_ASPECTS, SCAN_ADAPTIVE_COARSE_WIDTH_FRACTIONS


def test_adaptive_coarse_grid_is_subset_and_keeps_small_scales():
    w, h = 960, 540
    windows = sc.generate_coarse_windows(w, h)
    assert windows
    wfs = {round(float(x["wf"]), 3) for x in windows}
    aspects = {round(float(x["aspect"]), 3) for x in windows if x["wf"] > 0.105}
    small_aspects = {round(float(x["aspect"]), 3) for x in windows if x["wf"] <= 0.105}
    assert {0.075, 0.10}.issubset(wfs)
    assert {0.21, 0.34, 0.42}.isdisjoint(wfs)
    assert {round(float(v), 3) for v in SCAN_ADAPTIVE_COARSE_WIDTH_FRACTIONS} == wfs
    assert aspects == {round(float(v), 3) for v in SCAN_ADAPTIVE_COARSE_ASPECTS}
    assert {2.4, 4.4}.issubset(small_aspects)
    assert len(windows) < 2205


def test_baseline_strategy_restores_original_coarse_grid(monkeypatch):
    w, h = 960, 540
    adaptive_n = len(sc.generate_coarse_windows(w, h))
    monkeypatch.setattr(sc, "SCAN_STRATEGY", "baseline")
    base = sc.generate_coarse_windows(w, h)
    assert len(base) == 2205
    assert len(base) > adaptive_n
    assert {0.075, 0.10, 0.16, 0.21, 0.27, 0.34}.issubset(
        {round(float(x["wf"]), 3) for x in base}
    )
    # 显式 width_fractions 仍然优先，测试与实验可独立覆盖。
    explicit = sc.generate_coarse_windows(w, h, width_fractions=(0.16,), aspects=(3.4,))
    assert {round(float(x["wf"]), 3) for x in explicit} == {0.16}
    assert {round(float(x["aspect"]), 3) for x in explicit} == {3.4}


def test_scan_batch_size_follows_strategy_and_is_fallback_safe(monkeypatch):
    monkeypatch.setattr(pm, "SCAN_STRATEGY", "adaptive_v1")
    # 阶段五 Shadow 实测 batch=16 最优且全 400 张签名一致（原 32 见 phase5 审计）。
    assert pm._scan_ocr_batch_size(legacy=False) == 16
    assert pm._scan_ocr_batch_size(legacy=True) == 16
    monkeypatch.setattr(pm, "SCAN_STRATEGY", "baseline")
    assert pm._scan_ocr_batch_size(legacy=False) == 384
    assert pm._scan_ocr_batch_size(legacy=True) == 192