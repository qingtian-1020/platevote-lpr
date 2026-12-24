"""阶段六 A/B/C 独立推理配置的单元测试（不加载模型权重）。"""
from __future__ import annotations

import pytest

from src.detector import PlateDetector
from src.phase6_profiles import (
    DEFAULT_PROFILE,
    PROFILES,
    FastPlateDetector,
    ProfileAPipeline,
    ProfileBPipeline,
    ProfileCPipeline,
    create_pipeline,
    get_profile_pipeline,
    normalize_profile,
    resolve_default_profile,
)
from src.pipeline import PlateRecognitionPipeline


@pytest.fixture
def pipelines():
    created = []
    yield created
    for p in created:
        try:
            p.close()
        except Exception:
            pass


def test_normalize_profile():
    assert normalize_profile("a") == "A"
    assert normalize_profile(" B ") == "B"
    assert normalize_profile(None) == "B"
    with pytest.raises(ValueError):
        normalize_profile("Z")


def test_default_profile_is_b(monkeypatch):
    assert DEFAULT_PROFILE == "B"
    monkeypatch.delenv("PLATE_PROFILE", raising=False)
    assert resolve_default_profile() == "B"
    b = create_pipeline(auto_warmup=False)
    try:
        assert isinstance(b, ProfileBPipeline)
        assert b.PROFILE == "B"
    finally:
        b.close()
    monkeypatch.setenv("PLATE_PROFILE", "a")
    assert resolve_default_profile() == "A"
    monkeypatch.setenv("PLATE_PROFILE", "C")
    assert resolve_default_profile() == "C"


def test_default_get_profile_pipeline_is_b(monkeypatch):
    from src.phase6_profiles import close_profile_pipelines

    monkeypatch.delenv("PLATE_PROFILE", raising=False)
    close_profile_pipelines()
    p = get_profile_pipeline(auto_warmup=False)
    try:
        assert isinstance(p, ProfileBPipeline)
        assert p.PROFILE == "B"
    finally:
        close_profile_pipelines()


def test_factory_creates_distinct_profile_classes(pipelines):
    a = create_pipeline("A", auto_warmup=False)
    b = create_pipeline("B", auto_warmup=False)
    c = create_pipeline("C", auto_warmup=False)
    pipelines.extend([a, b, c])
    assert isinstance(a, ProfileAPipeline)
    assert isinstance(b, ProfileBPipeline)
    assert isinstance(c, ProfileCPipeline)
    assert isinstance(c, PlateRecognitionPipeline)
    assert a.PROFILE == "A" and b.PROFILE == "B" and c.PROFILE == "C"
    assert len({type(a), type(b), type(c)}) == 3


def test_profile_flags_and_detector_types(pipelines):
    a = create_pipeline("A", auto_warmup=False)
    b = create_pipeline("B", auto_warmup=False)
    c = create_pipeline("C", auto_warmup=False)
    pipelines.extend([a, b, c])
    for p in (a, b):
        assert p.skip_quality is True
        assert p.enable_enhancement is False
        assert p.enhancement_mode == "none"
        assert isinstance(p.detector, FastPlateDetector)
    assert a.tilt_dual_geometry is False
    assert b.tilt_dual_geometry is True
    assert c.skip_quality is False
    assert c.enable_enhancement is True
    assert c.tilt_dual_geometry is True
    assert isinstance(c.detector, PlateDetector)
    assert not isinstance(c.detector, FastPlateDetector)


def test_fast_profiles_disable_scan_and_enhancement(pipelines):
    for name in ("A", "B"):
        p = create_pipeline(name, auto_warmup=False)
        pipelines.append(p)
        assert p._scan_plate_with_intl(None) is None
        assert p._resolve_mode(True, "adaptive") == "none"
        assert p._resolve_mode(None, None) == "none"
    c = create_pipeline("C", auto_warmup=False)
    pipelines.append(c)
    assert c._resolve_mode(None, None) == "adaptive"


def test_fast_detector_disables_retry_without_touching_original():
    d = FastPlateDetector()
    assert d._retry_for_missing_detection(None) == ([], None, None)
    assert PlateDetector._retry_for_missing_detection is not FastPlateDetector._retry_for_missing_detection


def test_profile_metadata_lists_disabled_features():
    assert set(PROFILES) == {"A", "B", "C"}
    assert "recognition_scan" in PROFILES["A"]["disabled"]
    assert "legacy_scan" in PROFILES["A"]["disabled"]
    assert "high_res_retry" in PROFILES["A"]["disabled"]
    assert "rotate_retry" in PROFILES["A"]["disabled"]
    assert "recognition_scan" in PROFILES["B"]["disabled"]
    assert PROFILES["C"]["disabled"] == []