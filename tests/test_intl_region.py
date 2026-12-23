"""非大陆识别模型接入后的地区支持/校验回归。"""
import numpy as np

from src.plate_region import classify_region
from src.plate_validator import validate_plate


def _yellow_plate() -> np.ndarray:
    img = np.full((48, 140, 3), (25, 190, 225), dtype=np.uint8)  # BGR 黄色
    img[14:34, 10:130] = (20, 20, 20)
    return img


def test_non_mainland_region_stays_unsupported_by_default():
    """旧调用不传 intl_supported 时保持原语义，避免影响已有规则/测试。"""
    for text, hint in (("MH5738", "macau"), ("AB1234", "hongkong"), ("G526JHD", "foreign")):
        cls = classify_region(text, hint=hint)
        assert cls["supported"] is False


def test_non_mainland_region_supported_when_intl_model_enabled():
    cls = classify_region("G526JHD", hint="foreign", intl_supported=True)
    assert cls["region"] == "foreign"
    assert cls["supported"] is True
    assert cls["plate_type"] == "外国车牌"

    cls_hk = classify_region("AB1234", hint="hongkong", intl_supported=True)
    assert cls_hk["region"] == "hongkong" and cls_hk["supported"] is True


def test_foreign_plate_can_pass_when_intl_model_enabled():
    val = validate_plate(
        "G526JHD",
        hint="foreign",
        detection_confidence=0.9,
        recognition_score=0.95,
        char_scores=[0.95] * 7,
        quality={"quality_score": 0.9, "issues": []},
        plate_bgr=_yellow_plate(),
        source_mode="detected",
        intl_supported=True,
    )
    assert val["region"] == "foreign"
    assert val["region_supported"] is True
    assert val["format_valid"] is True
    assert val["status"] == "success"


def test_foreign_plate_rejects_non_alnum_text_when_intl_model_enabled():
    val = validate_plate(
        "G526-!",
        hint="foreign",
        detection_confidence=0.9,
        recognition_score=0.95,
        quality={"quality_score": 0.9, "issues": []},
        plate_bgr=_yellow_plate(),
        source_mode="detected",
        intl_supported=True,
    )
    assert val["region_supported"] is True
    assert val["format_valid"] is False
    assert val["status"] == "warning"