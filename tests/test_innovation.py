"""创新模块单元测试（pytest）。

覆盖范围
--------
- ``src/image_quality.py``     : 质量指标/标签/评分公式（合成图 暗/低对比度/模糊/噪声/正常）。
- ``src/image_enhancement.py`` : ``adaptive_enhance`` 各分支与「正常图原样返回」、
  ``legacy_fixed_enhance`` 与原 demo 公式逐像素一致、四个组件函数、440×140 耗时。
- ``src/plate_region.py``      : 地区规则边界、hint 覆盖、颜色分类（合成色块 + P1/P2 真实图）、
  类别提示、规范化、``register_region``/``get_region_spec``。
- ``src/plate_validator.py``   : ``validate_detection``、``validate_plate`` 三态状态机、
  ``trust_score`` 公式与数值、``crop_passthrough`` 直通模式、``compare_correction``、异常输入。

真实数据与统计口径（重要）
--------------------------
只使用 ``dataset/manifest.csv`` 中 ``side == "dev"`` 的“开发测试”行（不触碰盲测/独立测试）。
- 车牌裁剪图（P1/P2、C1/C3/C5 的 ``plate_crop``）：按 manifest 的 ``plate_bbox`` 裁剪后
  ``cv2.resize(..., (440, 140), INTER_CUBIC)``，**直接**对 440×140 裁剪图调用
  ``analyze_quality`` / ``adaptive_enhance``（C3 裁剪图即“矫正后车牌图”口径）。
- 整图（C1/C3/C5 的 ``full``）：按长边 ≤1280 等比缩小后直接分析（模拟整帧诊断）。
- C3 的 14 张裁剪图来自 CCPD-DB 极暗光（仅它们带 ``plate_bbox``）；C5 的 28 张裁剪图
  覆盖 CCPD-Blur 14 + CCPD-FN 14。

阈值敏感性
----------
标定断言（标签/level/状态机/阈值告警）在 ``src/config.py`` 默认阈值下生效；若 lead 调整
``QUALITY_*`` 或 ``TRUST_*``/``RECOG_WARN_MIN``/``DET_*``，对应测试类自动 skip，而
指标数值、trust 公式、格式/地区规则、颜色分类、逐像素复现等与阈值无关的断言仍执行。

运行：``.venv/Scripts/python.exe -m pytest tests/test_innovation.py -q``
"""

from __future__ import annotations

import csv
import math
import statistics
import sys
import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config
from src import image_enhancement as enh
from src import image_quality as iq
from src import plate_region as region
from src import plate_validator as validator

# ── 阈值是否仍为标定时的默认值（决定阈值敏感断言是否运行）──────────
_QUALITY_DEFAULTS = (
    config.QUALITY_DARK_BRIGHTNESS == 70.0
    and config.QUALITY_LOW_CONTRAST == 40.0
    and config.QUALITY_BLUR_SHARPNESS == 100.0
    and config.QUALITY_NOISE_SIGMA == 12.0
)
_VALIDATOR_DEFAULTS = (
    config.TRUST_SUCCESS_MIN == 0.8
    and config.TRUST_REVIEW_MIN == 0.55
    and config.RECOG_WARN_MIN == 0.65
    and config.DET_WARN_MIN == 0.3
    and config.DET_LOW_CONF == 0.35
)
require_quality_defaults = pytest.mark.skipif(
    not _QUALITY_DEFAULTS, reason="QUALITY_* 阈值已调整：默认阈值下的标定断言跳过"
)
require_validator_defaults = pytest.mark.skipif(
    not _VALIDATOR_DEFAULTS, reason="校验阈值已调整：默认阈值下的状态机断言跳过"
)

# ══════════════════════════════════════════════════════════════
# 公共工具：真实数据读取与缓存
# ══════════════════════════════════════════════════════════════
DATASET_DIR = ROOT / "dataset"
MANIFEST_PATH = DATASET_DIR / "manifest.csv"
_HAS_DATASET = MANIFEST_PATH.is_file()
require_dataset = pytest.mark.skipif(not _HAS_DATASET, reason="dataset/manifest.csv 不存在")
CROP_W, CROP_H = 440, 140
FULL_MAX_SIDE = 1280


@lru_cache(maxsize=1)
def _dev_rows() -> tuple[dict, ...]:
    """读取开发测试集（side == 'dev'）清单；只读，不修改数据集。"""
    rows: list[dict] = []
    with MANIFEST_PATH.open("r", encoding="utf-8-sig", newline="") as f:
        for raw in csv.DictReader(f):
            if raw.get("side") != "dev":
                continue
            raw["path"] = DATASET_DIR / raw["rel_path"]
            rows.append(raw)
    return tuple(rows)


def _rows_of(cat_code: str) -> list[dict]:
    return [r for r in _dev_rows() if r["cat_code"] == cat_code]


def _row_by_id(row_id: str) -> dict:
    for r in _dev_rows():
        if r["id"] == row_id:
            return r
    raise KeyError(f"开发集清单中不存在 id={row_id}")


def _bbox(row: dict) -> tuple[int, int, int, int] | None:
    s = (row.get("plate_bbox") or "").strip()
    if not s:
        return None
    x1, y1, x2, y2 = (int(round(float(v))) for v in s.split(","))
    return x1, y1, x2, y2


@lru_cache(maxsize=8)
def _load(rel_path: str) -> np.ndarray:
    """读图（路径含中文，统一 np.fromfile + cv2.imdecode）；返回 BGR uint8。"""
    data = np.fromfile(str(DATASET_DIR / rel_path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise AssertionError(f"无法读取图片：{rel_path}")
    return img


@lru_cache(maxsize=64)
def _full_capped(rel_path: str, max_side: int = FULL_MAX_SIDE) -> np.ndarray:
    """整帧图按长边 max_side 等比缩小（不放大），用于整图质量分布统计。"""
    img = _load(rel_path)
    h, w = img.shape[:2]
    if max(h, w) <= max_side:
        return img
    scale = max_side / max(h, w)
    return cv2.resize(
        img, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA
    )


@lru_cache(maxsize=64)
def _plate_crop(rel_path: str) -> np.ndarray:
    """车牌裁剪图：按 manifest 的 plate_bbox 裁剪并缩放到 440×140（矫正后车牌图口径）。"""
    row = next(r for r in _dev_rows() if r["rel_path"] == rel_path)
    bb = _bbox(row)
    if bb is None:
        raise AssertionError(f"清单行缺少 plate_bbox：{row['id']}")
    img = _load(rel_path)
    h, w = img.shape[:2]
    x1, y1, x2, y2 = bb
    x1, x2 = max(0, min(w - 1, x1)), max(0, min(w, x2))
    y1, y2 = max(0, min(h - 1, y1)), max(0, min(h, y2))
    crop = img[y1:y2, x1:x2]
    if crop.size == 0:
        raise AssertionError(f"空裁剪：{row['id']} bbox={bb}")
    return cv2.resize(crop, (CROP_W, CROP_H), interpolation=cv2.INTER_CUBIC)


# ── 真实数据质量/增强结果缓存（一次计算，多处断言复用）──────────────
@lru_cache(maxsize=16)
def _plate_qualities(cat: str) -> tuple[tuple[dict, dict], ...]:
    """P1/P2 车牌图直接质量分析（不对原图缩放，与 pipeline 对裁剪图输入口径一致）。"""
    return tuple((r, iq.analyze_quality(_load(r["rel_path"]))) for r in _rows_of(cat))


@lru_cache(maxsize=16)
def _full_qualities(cat: str) -> tuple[tuple[dict, dict], ...]:
    return tuple((r, iq.analyze_quality(_full_capped(r["rel_path"]))) for r in _rows_of(cat))


@lru_cache(maxsize=16)
def _crop_qualities(cat: str) -> tuple[tuple[dict, dict], ...]:
    """仅取带 plate_bbox 的行；对 440×140 裁剪图直接分析。"""
    out = []
    for r in _rows_of(cat):
        if _bbox(r) is None:
            continue
        out.append((r, iq.analyze_quality(_plate_crop(r["rel_path"]))))
    return tuple(out)


@lru_cache(maxsize=16)
def _crop_adaptive(cat: str) -> tuple[tuple[dict, np.ndarray, dict, dict], ...]:
    """对 440×140 裁剪图跑 adaptive_enhance；返回 (row, out, info, before_quality)。"""
    out = []
    for r in _rows_of(cat):
        if _bbox(r) is None:
            continue
        img = _plate_crop(r["rel_path"])
        q = iq.analyze_quality(img)
        enh_img, info = enh.adaptive_enhance(img, quality=q)
        out.append((r, enh_img, info, q))
    return tuple(out)


@lru_cache(maxsize=1)
def _plate_adaptive() -> tuple[tuple[dict, np.ndarray, np.ndarray, dict, dict], ...]:
    """P1/P2 车牌图跑 adaptive_enhance；返回 (row, img, out, info, before_quality)。"""
    out = []
    for cat in ("P1", "P2"):
        for r in _rows_of(cat):
            img = _load(r["rel_path"])
            q = iq.analyze_quality(img)
            enh_img, info = enh.adaptive_enhance(img, quality=q)
            out.append((r, img, enh_img, info, q))
    return tuple(out)


# ── 统计与断言小工具 ────────────────────────────────────────────
def _stats(qualities, key: str) -> dict:
    vals = [float(q[key]) for q in qualities]
    return {
        "min": round(min(vals), 2),
        "median": round(statistics.median(vals), 2),
        "max": round(max(vals), 2),
    }


def _assert_stats(actual: dict, expected: dict, *, label: str, rel: float = 0.10, abs_: float = 1.0) -> None:
    """min/median/max 与标定值比对（容差覆盖不同 OpenCV 小版本的舍入差异）。"""
    for k in ("min", "median", "max"):
        assert actual[k] == pytest.approx(expected[k], rel=rel, abs=abs_), (
            f"{label}.{k} 实测 {actual[k]}，标定≈{expected[k]}（整组 {actual}）"
        )


def _count(qualities, flag: str) -> int:
    return sum(1 for q in qualities if q[flag])


def _level_counts(qualities) -> dict:
    out: dict[str, int] = {}
    for q in qualities:
        out[q["level"]] = out.get(q["level"], 0) + 1
    return out


def _strip_elapsed(q: dict) -> dict:
    return {k: v for k, v in q.items() if k != "elapsed_ms"}


def _expected_quality_score(q: dict) -> float:
    """按 image_quality 模块 docstring 的公式独立重算 quality_score（阈值取自 config）。"""
    b, c, s, n = q["brightness"], q["contrast"], q["sharpness"], q["noise"]
    bs = 1.0 - min(1.0, abs(b - 128.0) / 128.0)
    cs = min(1.0, c / (1.5 * config.QUALITY_LOW_CONTRAST))
    ss = min(1.0, math.log1p(s) / math.log1p(6.0 * config.QUALITY_BLUR_SHARPNESS))
    ns = 1.0 - min(1.0, n / (2.5 * config.QUALITY_NOISE_SIGMA))
    return 0.25 * bs + 0.25 * cs + 0.30 * ss + 0.20 * ns


# ══════════════════════════════════════════════════════════════
# 合成测试图（暗 / 低对比度 / 模糊 / 噪声 / 正常）
# ══════════════════════════════════════════════════════════════
SYNTH_W, SYNTH_H = 420, 140


def _base_plate(
    bg=(190, 120, 70),
    fg=(245, 245, 240),
    text="A12345",
    scale=3.0,
    thick=5,
    border=3,
    gradient=True,
) -> np.ndarray:
    """合成蓝牌风格测试图：彩色底 + 边框 + 字符。

    注意：OpenCV 5.1 中 putText/rectangle 的 int 标量颜色会被当成 BGR 只写 B 通道，
    因此颜色一律传元组。
    """
    img = np.empty((SYNTH_H, SYNTH_W, 3), dtype=np.float32)
    img[:, :] = np.asarray(bg, dtype=np.float32)
    if gradient:
        x = np.linspace(-1.0, 1.0, SYNTH_W, dtype=np.float32)
        img = img + 10.0 * x[None, :, None]
    out = np.clip(img, 0, 255).astype(np.uint8)
    if border > 0:
        cv2.rectangle(out, (6, 6), (SYNTH_W - 7, SYNTH_H - 7), fg, border)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    origin = ((SYNTH_W - tw) // 2, (SYNTH_H + th) // 2)
    cv2.putText(out, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, fg, thick, cv2.LINE_AA)
    return out


def _scale(img: np.ndarray, factor: float) -> np.ndarray:
    return np.clip(img.astype(np.float32) * factor, 0, 255).astype(np.uint8)


def _add_noise(img: np.ndarray, sigma: float = 30.0) -> np.ndarray:
    rng = np.random.default_rng(0)
    noisy = img.astype(np.float32) + rng.normal(0.0, sigma, img.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def _low_contrast_plate() -> np.ndarray:
    """低对比度图：均匀灰底 (128) + 深灰字符 (75)，无渐变。"""
    return _base_plate(bg=(128, 128, 128), fg=(75, 75, 75), scale=3.6, thick=8, border=6, gradient=False)


@lru_cache(maxsize=1)
def _synth() -> dict:
    base = _base_plate()
    blur_src = _base_plate(thick=7, border=5)
    return {
        "normal": base,
        "dark": _scale(base, 0.28),
        "low_contrast": _low_contrast_plate(),
        "blur_mild": cv2.GaussianBlur(blur_src, (0, 0), 1.2),
        "blur_heavy": cv2.GaussianBlur(blur_src, (0, 0), 3.0),
        "noisy": _add_noise(base, 30.0),
        "dark_noisy": _add_noise(_scale(base, 0.34), 30.0),
    }


# ══════════════════════════════════════════════════════════════
# 1. 质量分析（合成图）
# ══════════════════════════════════════════════════════════════
class TestSyntheticQuality:
    """合成图质量指标/标签/评分。指标数值与阈值无关；标签与 level 依赖默认阈值。"""

    KEYS = {
        "brightness",
        "contrast",
        "sharpness",
        "noise",
        "is_dark",
        "is_low_contrast",
        "is_blurry",
        "is_noisy",
        "level",
        "issues",
        "quality_score",
        "elapsed_ms",
    }

    @pytest.mark.parametrize(
        "name, metric, expected, abs_, rel",
        [
            ("normal", "brightness", 146.6, 1.5, 0.0),
            ("normal", "contrast", 57.13, 1.5, 0.0),
            ("normal", "sharpness", 1879.94, 0.0, 0.15),
            ("normal", "noise", 0.0, 0.8, 0.0),
            ("dark", "brightness", 40.59, 1.5, 0.0),
            ("dark", "contrast", 16.08, 1.5, 0.0),
            ("dark", "sharpness", 148.85, 0.0, 0.15),
            ("low_contrast", "brightness", 108.49, 1.5, 0.0),
            ("low_contrast", "contrast", 25.27, 1.5, 0.0),
            ("blur_mild", "sharpness", 87.71, 0.0, 0.15),
            ("blur_heavy", "sharpness", 9.26, 2.0, 0.0),
            ("noisy", "noise", 20.22, 1.5, 0.0),
            ("noisy", "sharpness", 8727.22, 0.0, 0.20),
            ("dark_noisy", "brightness", 50.27, 1.5, 0.0),
            ("dark_noisy", "noise", 19.23, 1.5, 0.0),
        ],
    )
    def test_metric_values(self, name, metric, expected, abs_, rel):
        """各场景指标落在标定范围内（合成图构造确定，跨 OpenCV 小版本留 15% 容差）。"""
        q = iq.analyze_quality(_synth()[name])
        assert q[metric] == pytest.approx(expected, rel=rel, abs=abs_)

    def test_keys_types_and_score_formula(self):
        for name, img in _synth().items():
            q = iq.analyze_quality(img)
            assert set(q) == self.KEYS, f"{name}: 返回键不符"
            for flag in ("is_dark", "is_low_contrast", "is_blurry", "is_noisy"):
                assert isinstance(q[flag], bool)
            assert q["level"] in {"normal", "dark", "low_contrast", "blurry", "noisy", "mixed"}
            assert isinstance(q["issues"], list) and all(isinstance(s, str) for s in q["issues"])
            assert 0.0 <= q["quality_score"] <= 1.0
            assert q["elapsed_ms"] >= 0.0
            # 评分公式与模块文档一致（独立重算）
            assert q["quality_score"] == pytest.approx(_expected_quality_score(q), abs=1e-9)

    @require_quality_defaults
    def test_levels_flags_and_issues(self):
        s = _synth()
        q = iq.analyze_quality(s["normal"])
        assert q["level"] == "normal"
        assert not any(q[f] for f in ("is_dark", "is_low_contrast", "is_blurry", "is_noisy"))
        assert q["issues"] == []

        q = iq.analyze_quality(s["dark"])
        assert q["level"] == "dark"  # 暗为主因，不被伴随的低对比度拉成 mixed
        assert q["is_dark"] and q["is_low_contrast"]
        assert not q["is_blurry"] and not q["is_noisy"]
        assert len(q["issues"]) == 2
        assert "图像偏暗" in q["issues"][0] and "< 70" in q["issues"][0]
        assert "对比度偏低" in q["issues"][1] and "< 40" in q["issues"][1]

        q = iq.analyze_quality(s["low_contrast"])
        assert q["level"] == "low_contrast"
        assert q["is_low_contrast"] and not q["is_dark"]
        assert not q["is_blurry"] and not q["is_noisy"]
        assert len(q["issues"]) == 1 and "对比度偏低" in q["issues"][0]

        q = iq.analyze_quality(s["blur_mild"])
        assert q["level"] == "blurry"
        assert q["is_blurry"] and not q["is_dark"] and not q["is_low_contrast"] and not q["is_noisy"]
        assert len(q["issues"]) == 1 and "图像偏模糊" in q["issues"][0] and "< 100" in q["issues"][0]

        q = iq.analyze_quality(s["blur_heavy"])
        assert q["level"] == "blurry" and q["is_blurry"]
        assert not q["is_low_contrast"]  # 对比度 43.5 ≥ 40

        q = iq.analyze_quality(s["noisy"])
        assert q["level"] == "noisy"
        assert q["is_noisy"] and not q["is_blurry"]
        assert len(q["issues"]) == 1 and "噪声偏大" in q["issues"][0] and "> 12" in q["issues"][0]

        q = iq.analyze_quality(s["dark_noisy"])
        assert q["level"] == "mixed"  # dark + noisy 两个严重度接近的主因
        assert q["is_dark"] and q["is_low_contrast"] and q["is_noisy"]
        assert not q["is_blurry"]
        assert len(q["issues"]) == 3
        assert any("图像偏暗" in s_ for s_ in q["issues"])
        assert any("对比度偏低" in s_ for s_ in q["issues"])
        assert any("噪声偏大" in s_ for s_ in q["issues"])

        # 质量分排序：正常 > 轻度模糊 > 重度模糊；正常 > 低对比度
        scores = {name: iq.analyze_quality(img)["quality_score"] for name, img in s.items()}
        assert scores["normal"] > scores["blur_mild"] > scores["blur_heavy"]
        assert scores["normal"] > scores["low_contrast"]
        assert scores["normal"] > scores["noisy"]

    @require_quality_defaults
    def test_gray_and_bgra_inputs(self):
        # 2D 灰度均匀图：对比度 0、Laplacian 方差 0 → 低对比 + 模糊，两严重度相等 → mixed
        gray = np.full((140, 420), 120, dtype=np.uint8)
        q = iq.analyze_quality(gray)
        assert q["brightness"] == pytest.approx(120.0, abs=0.01)
        assert q["contrast"] == pytest.approx(0.0, abs=1e-6)
        assert q["sharpness"] == pytest.approx(0.0, abs=1e-6)
        assert q["is_low_contrast"] and q["is_blurry"]
        assert not q["is_dark"] and not q["is_noisy"]
        assert q["level"] == "mixed"
        assert q["quality_score"] < 0.55

        # BGRA 与 BGR 指标一致
        bgr = _synth()["normal"]
        bgra = cv2.cvtColor(bgr, cv2.COLOR_BGR2BGRA)
        q_bgr, q_bgra = iq.analyze_quality(bgr), iq.analyze_quality(bgra)
        for key in ("brightness", "contrast", "sharpness", "noise"):
            assert q_bgra[key] == pytest.approx(q_bgr[key], abs=1e-9), key
        assert q_bgra["level"] == q_bgr["level"]

    def test_custom_thresholds(self):
        """关键字阈值覆盖：与 config 默认值无关，只要覆盖值自身满足条件即可。"""
        bgr = _synth()["normal"]
        q = iq.analyze_quality(bgr, dark_threshold=200.0)
        assert q["is_dark"] and q["level"] == "dark"
        q = iq.analyze_quality(bgr, blur_threshold=5000.0)
        assert q["is_blurry"] and q["level"] == "blurry"
        q = iq.analyze_quality(bgr, low_contrast_threshold=70.0)
        assert q["is_low_contrast"] and q["level"] == "low_contrast"
        q = iq.analyze_quality(_synth()["noisy"], noise_threshold=5.0)
        assert q["is_noisy"] and q["level"] == "noisy"
        # 覆盖后 issues 使用覆盖后的阈值（文案形如「噪声偏大（估计 sigma 20.2 > 5）」）
        assert any("> 5" in s_ for s_ in q["issues"]), q["issues"]
        q = iq.analyze_quality(_synth()["normal"], dark_threshold=200.0)
        assert any("< 200" in s_ for s_ in q["issues"]), q["issues"]

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"dark_threshold": 0.0},
            {"dark_threshold": -1.0},
            {"dark_threshold": float("nan")},
            {"low_contrast_threshold": 0.0},
            {"blur_threshold": -5.0},
            {"noise_threshold": float("inf")},
        ],
    )
    def test_invalid_thresholds(self, kwargs):
        with pytest.raises(ValueError):
            iq.analyze_quality(_synth()["normal"], **kwargs)

    @pytest.mark.parametrize(
        "bad",
        [
            None,
            [[1, 2, 3]],
            np.zeros((0, 420, 3), dtype=np.uint8),
            np.zeros((140, 420, 3), dtype=np.float32),
            np.zeros((140, 420, 2), dtype=np.uint8),
            np.zeros((140, 420, 5), dtype=np.uint8),
            np.zeros((2, 420, 3), dtype=np.uint8),
        ],
    )
    def test_invalid_images(self, bad):
        with pytest.raises(ValueError):
            iq.analyze_quality(bad)


# ══════════════════════════════════════════════════════════════
# 2. 自适应增强（合成图）
# ══════════════════════════════════════════════════════════════
@lru_cache(maxsize=1)
def _adaptive_synth() -> dict:
    out = {}
    for name, img in _synth().items():
        enh_img, info = enh.adaptive_enhance(img)
        out[name] = (img, enh_img, info)
    return out


INFO_KEYS = {
    "mode",
    "applied",
    "methods",
    "params",
    "before_quality",
    "after_quality",
    "elapsed_ms",
    "note",
}


@require_quality_defaults
class TestAdaptiveEnhance:
    """质量感知自适应增强：算子选择、顺序、正常图原样返回、增强后质量。"""

    def test_normal_returns_identical_pixels(self):
        img, out, info = _adaptive_synth()["normal"]
        assert isinstance(out, np.ndarray)
        assert out.dtype == np.uint8
        assert out.shape == img.shape
        assert np.array_equal(out, img), "正常图必须逐像素原样返回"
        assert out is not img, "原样返回应为副本，避免调用方误改缓存/输入"
        assert info["applied"] is False
        assert info["methods"] == []
        assert info["params"] == {}
        assert info["mode"] == "adaptive"
        assert "原样" in info["note"]
        assert info["after_quality"] == info["before_quality"]
        assert set(info) == INFO_KEYS
        assert info["elapsed_ms"] >= 0.0

    def test_caller_can_mutate_normal_output_safely(self):
        img, out, _ = _adaptive_synth()["normal"]
        snapshot = img.copy()
        out[0, 0, 0] = (int(out[0, 0, 0]) + 1) % 256
        assert np.array_equal(img, snapshot), "输出被修改不应影响输入图"

    def test_dark_gamma_then_clahe(self):
        img, out, info = _adaptive_synth()["dark"]
        assert info["applied"] is True
        assert info["methods"] == ["gamma", "clahe"]
        assert info["params"]["gamma"] == pytest.approx(2.25, abs=0.02)
        assert info["params"]["target_brightness"] == 110.0
        assert info["params"]["clahe"] == {"clip_limit": 3.0, "tile_grid": [8, 8]}
        assert "Gamma" in info["note"] and "CLAHE" in info["note"]
        after = info["after_quality"]
        assert after["is_dark"] is False, "暗图增强后应不再判暗"
        assert after["brightness"] == pytest.approx(120.48, abs=3.0)
        assert after["contrast"] == pytest.approx(23.1, abs=2.5)
        assert after["sharpness"] == pytest.approx(302.84, rel=0.18)
        # 与独立重新分析一致（elapsed_ms 除外）
        assert _strip_elapsed(after) == _strip_elapsed(iq.analyze_quality(out))
        assert iq.analyze_quality(out)["is_dark"] is False
        assert out.shape == img.shape and out.dtype == np.uint8
        assert not np.array_equal(out, img)

    def test_low_contrast_clahe_only(self):
        img, out, info = _adaptive_synth()["low_contrast"]
        assert info["methods"] == ["clahe"]
        assert info["params"]["clahe"] == {"clip_limit": 3.0, "tile_grid": [8, 8]}
        after = info["after_quality"]
        before = info["before_quality"]
        assert after["brightness"] == pytest.approx(120.48, abs=3.0)
        assert after["contrast"] == pytest.approx(31.06, abs=2.5)
        assert after["contrast"] > before["contrast"] * 1.15, "CLAHE 应提升对比度"
        assert after["sharpness"] > before["sharpness"]
        # 低对比度图单靠 CLAHE 仍可能低于阈值 40，但已明显改善；不强行要求变 normal
        assert after["is_low_contrast"] is True
        assert after["level"] == "low_contrast"
        assert "CLAHE" in info["note"]

    def test_blurry_mild_unsharp_recovers(self):
        img, out, info = _adaptive_synth()["blur_mild"]
        assert info["methods"] == ["unsharp"]
        assert info["params"]["unsharp"] == {"amount": 0.6, "sigma": 1.2}
        before, after = info["before_quality"], info["after_quality"]
        assert after["sharpness"] == pytest.approx(134.82, rel=0.15)
        assert after["sharpness"] > before["sharpness"] * 1.3
        assert after["is_blurry"] is False
        assert after["level"] == "normal"
        assert "非锐化" in info["note"]

    def test_blur_heavy_unsharp_cannot_recover(self):
        img, out, info = _adaptive_synth()["blur_heavy"]
        assert info["methods"] == ["unsharp"]
        assert info["applied"] is True
        after = info["after_quality"]
        assert after["sharpness"] == pytest.approx(12.02, abs=3.0)
        assert after["is_blurry"] is True, "重度模糊仅靠非锐化不可恢复（已知局限，靠可信校验降级）"
        assert after["level"] == "blurry"
        assert not np.array_equal(out, img)

    def test_noisy_denoise_mild(self):
        img, out, info = _adaptive_synth()["noisy"]
        assert info["methods"] == ["denoise"]
        assert info["params"]["denoise"] == {
            "method": "bilateral",
            "d": 7,
            "sigma_color": 45.0,
            "sigma_space": 45.0,
            "strength": "mild",
        }
        before, after = info["before_quality"], info["after_quality"]
        assert after["noise"] == pytest.approx(11.27, abs=1.5)
        assert after["noise"] < before["noise"] * 0.7, "去噪应显著降低噪声估计"
        assert after["sharpness"] < before["sharpness"], "去噪必然损失部分高频"
        assert after["is_noisy"] is False
        assert after["level"] == "normal"
        assert after["quality_score"] > before["quality_score"]
        assert "去噪" in info["note"]

    def test_dark_noisy_order_and_limits(self):
        img, out, info = _adaptive_synth()["dark_noisy"]
        # 顺序固定：去噪 → Gamma → CLAHE
        assert info["methods"] == ["denoise", "gamma", "clahe"]
        assert info["params"]["gamma"] == pytest.approx(2.042, abs=0.03)
        after = info["after_quality"]
        assert after["brightness"] == pytest.approx(123.33, abs=4.0)
        assert after["is_dark"] is False
        # 已知局限：先去噪再放大亮度会把残余噪声一起放大 → 仍判 noisy
        assert after["is_noisy"] is True
        assert after["level"] == "noisy"
        assert info["note"].index("去噪") < info["note"].index("Gamma") < info["note"].index("CLAHE")

    def test_quality_argument(self):
        """传 quality 时直接复用（正常图走快路径）；缺标签时内部重算。"""
        base = _synth()["normal"]
        q = iq.analyze_quality(base)
        out, info = enh.adaptive_enhance(base, quality=q)
        assert info["before_quality"] is q
        assert info["after_quality"] == q
        assert info["methods"] == [] and np.array_equal(out, base)

        # 缺 is_* 标签 → 重算
        out2, info2 = enh.adaptive_enhance(base, quality={"quality_score": 0.9})
        assert info2["before_quality"] is not None
        assert info2["before_quality"]["level"] == "normal"
        assert info2["methods"] == [] and np.array_equal(out2, base)

        # None → 重算
        out3, info3 = enh.adaptive_enhance(base, quality=None)
        assert info3["methods"] == [] and np.array_equal(out3, base)

    def test_all_outputs_carry_contract_info(self):
        for name, (img, out, info) in _adaptive_synth().items():
            assert set(info) == INFO_KEYS, name
            assert info["mode"] == "adaptive"
            assert isinstance(info["methods"], list)
            assert all(m in {"denoise", "gamma", "clahe", "unsharp"} for m in info["methods"])
            assert info["applied"] == bool(info["methods"])
            assert out.shape == img.shape and out.dtype == np.uint8
            assert out is not img
            assert info["elapsed_ms"] >= 0.0


# ══════════════════════════════════════════════════════════════
# 3. 固定增强（逐像素复现原 demo 公式）
# ══════════════════════════════════════════════════════════════
def _legacy_reference(img: np.ndarray) -> np.ndarray:
    """独立参考实现：逐行对照原 demo ``enhance_plate``（demo 路径见模块 docstring）。"""
    denoised = cv2.fastNlMeansDenoisingColored(
        img, None, h=6, hColor=6, templateWindowSize=7, searchWindowSize=21
    )
    lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    l_eq = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(l_ch)
    enhanced = cv2.cvtColor(cv2.merge([l_eq, a_ch, b_ch]), cv2.COLOR_LAB2BGR)
    blur = cv2.GaussianBlur(enhanced, (0, 0), sigmaX=1.5)
    return cv2.addWeighted(enhanced, 1.6, blur, -0.6, 0)


@lru_cache(maxsize=16)
def _legacy_image(image_id: str) -> np.ndarray:
    if image_id == "synth_normal":
        return _synth()["normal"]
    if image_id == "synth_dark":
        return _synth()["dark"]
    if image_id == "synth_noisy":
        return _synth()["noisy"]
    if image_id == "p1_p001":
        return _load("plates/dev/p001_p1_blue.jpg")
    if image_id == "c1_crop_0":
        return _plate_crop(_rows_of("C1")[0]["rel_path"])
    if image_id == "c3_crop_0":
        return _plate_crop(_rows_of("C3")[0]["rel_path"])
    raise KeyError(image_id)


class TestLegacyFixedEnhance:
    """固定增强基线：与 demo ``enhance_plate`` 公式逐像素一致，且对正常图过增强。"""

    @pytest.mark.parametrize(
        "image_id",
        ["synth_normal", "synth_dark", "synth_noisy", "p1_p001", "c1_crop_0", "c3_crop_0"],
    )
    def test_matches_demo_formula_pixel_exact(self, image_id):
        """>= 误差 0：与独立参考实现逐像素相等（array_equal，maxdiff == 0）。"""
        img = _legacy_image(image_id)
        out, info = enh.legacy_fixed_enhance(img)
        ref = _legacy_reference(img)
        assert out.shape == img.shape and out.dtype == np.uint8 and out.shape == ref.shape
        diff = int(np.abs(out.astype(np.int16) - ref.astype(np.int16)).max())
        assert diff == 0, f"{image_id}: 与原 demo 公式最大像素差 {diff} != 0"
        assert np.array_equal(out, ref)
        assert info["mode"] == "legacy_fixed"
        assert info["applied"] is True
        assert info["methods"] == ["denoise", "clahe", "unsharp"]
        assert set(info) == INFO_KEYS
        assert info["params"]["denoise"]["h"] == 6
        assert info["params"]["denoise"]["h_color"] == 6
        assert info["params"]["denoise"]["template_window"] == 7
        assert info["params"]["denoise"]["search_window"] == 21
        assert info["params"]["clahe"] == {"clip_limit": 2.0, "tile_grid": [4, 4]}
        assert info["params"]["unsharp"] == {"weight_src": 1.6, "weight_blur": -0.6, "sigma": 1.5}
        assert "enhance_plate" in info["note"]
        assert info["elapsed_ms"] >= 0.0
        assert _strip_elapsed(info["after_quality"]) == _strip_elapsed(iq.analyze_quality(out))
        assert _strip_elapsed(info["before_quality"]) == _strip_elapsed(iq.analyze_quality(img))

    def test_always_enhances_even_normal_image(self):
        """固定增强不感知质量：正常图也执行，输出必然改变（对照自适应的原样返回）。"""
        img = _synth()["normal"]
        out, info = enh.legacy_fixed_enhance(img)
        assert info["applied"] is True
        assert not np.array_equal(out, img)
        assert info["before_quality"]["level"] == "normal"  # 默认阈值下正常
        assert img.shape == out.shape

    @require_dataset
    def test_overenhances_normal_c1_plates_vs_adaptive(self):
        """C1 正常车牌：自适应原样返回；固定增强把锐度拉高约 3.7×、噪声抬升约 1.65×（过增强）。"""
        n = 10
        rows = _rows_of("C1")[:n]
        in_s, in_n, ad_s, lg_s, lg_n, ad_s_changed = [], [], [], [], [], 0
        for r in rows:
            img = _plate_crop(r["rel_path"])
            q_in = iq.analyze_quality(img)
            ad, info_ad = enh.adaptive_enhance(img, quality=q_in)
            lg, _ = enh.legacy_fixed_enhance(img)
            q_lg = iq.analyze_quality(lg)
            in_s.append(q_in["sharpness"])
            in_n.append(q_in["noise"])
            ad_s.append(info_ad["after_quality"]["sharpness"])
            lg_s.append(q_lg["sharpness"])
            lg_n.append(q_lg["noise"])
            if not np.array_equal(ad, img):
                ad_s_changed += 1
        assert ad_s_changed == 0 or not _QUALITY_DEFAULTS, "C1 裁剪图在默认阈值下应全部为 normal，自适应不改像素"
        assert statistics.median(lg_s) > 2.5 * statistics.median(in_s), (
            f"固定增强锐度中位 {statistics.median(lg_s):.0f} 应 > 2.5× 原图 {statistics.median(in_s):.0f}"
        )
        assert statistics.median(lg_n) > 1.3 * statistics.median(in_n), (
            f"固定增强噪声中位 {statistics.median(lg_n):.2f} 应 > 1.3× 原图 {statistics.median(in_n):.2f}"
        )
        # 自适应对正常图 pixels 不变
        if _QUALITY_DEFAULTS:
            assert statistics.median(ad_s) == pytest.approx(statistics.median(in_s), rel=1e-9)


# ══════════════════════════════════════════════════════════════
# 4. 增强组件函数
# ══════════════════════════════════════════════════════════════
class TestEnhancementComponents:
    def test_gamma_identity_and_formula(self):
        base = _synth()["normal"]
        assert np.array_equal(enh.gamma_correct(base, 1.0), base)
        out = enh.gamma_correct(base, 2.2)
        idx = np.arange(256, dtype=np.float64) / 255.0
        lut = np.clip(np.rint(255.0 * np.power(idx, 1.0 / 2.2)), 0, 255).astype(np.uint8)
        assert np.array_equal(out, cv2.LUT(base, lut))
        # gamma > 1 提亮、gamma < 1 压暗
        assert out.mean() > base.mean()
        assert enh.gamma_correct(base, 0.5).mean() < base.mean()
        # 暗图提亮明显
        dark = _synth()["dark"]
        assert enh.gamma_correct(dark, 2.2).mean() > dark.mean() + 40

    @pytest.mark.parametrize("bad", [0, -1.0, 10.5, float("nan"), float("inf"), True, "x"])
    def test_gamma_invalid(self, bad):
        with pytest.raises(ValueError):
            enh.gamma_correct(_synth()["normal"], bad)

    def test_clahe_formula_and_effect(self):
        lc = _synth()["low_contrast"]
        q_before = iq.analyze_quality(lc)
        out = enh.clahe_enhance(lc, clip_limit=3.0, tile_grid=(8, 8))
        q_after = iq.analyze_quality(out)
        assert out.shape == lc.shape and out.dtype == np.uint8
        assert q_after["contrast"] > q_before["contrast"] * 1.15
        # 与独立参考（LAB 仅 L 通道 CLAHE）逐像素一致
        lab = cv2.cvtColor(lc, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        l_eq = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(l_ch)
        ref = cv2.cvtColor(cv2.merge([l_eq, a_ch, b_ch]), cv2.COLOR_LAB2BGR)
        assert np.array_equal(out, ref)
        # 默认参数不同（clip 2.0）结果也应正常
        out_default = enh.clahe_enhance(lc)
        assert out_default.shape == lc.shape

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"clip_limit": 0.0},
            {"clip_limit": -1.0},
            {"clip_limit": 41.0},
            {"clip_limit": True},
            {"tile_grid": (0, 4)},
            {"tile_grid": (-1, 4)},
            {"tile_grid": (4,)},
            {"tile_grid": (4.5, 4)},
            {"tile_grid": (True, 4)},
            {"tile_grid": "44"},
        ],
    )
    def test_clahe_invalid(self, kwargs):
        with pytest.raises(ValueError):
            enh.clahe_enhance(_synth()["normal"], **kwargs)

    def test_unsharp_formula_and_effect(self):
        base = _synth()["normal"]
        assert np.array_equal(enh.unsharp_mask(base, amount=0.0), base)
        out = enh.unsharp_mask(base, amount=0.6, sigma=1.2)
        ref = cv2.addWeighted(base, 1.6, cv2.GaussianBlur(base, (0, 0), sigmaX=1.2), -0.6, 0)
        assert np.array_equal(out, ref)
        # 轻度模糊图锐度提升
        blur = _synth()["blur_mild"]
        assert iq.analyze_quality(enh.unsharp_mask(blur))["sharpness"] > iq.analyze_quality(blur)["sharpness"] * 1.3

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"amount": -0.1},
            {"amount": 2.1},
            {"amount": 5.0},
            {"amount": True},
            {"amount": "x"},
            {"sigma": 0.0},
            {"sigma": -1.0},
            {"sigma": 10.5},
            {"sigma": float("nan")},
        ],
    )
    def test_unsharp_invalid(self, kwargs):
        with pytest.raises(ValueError):
            enh.unsharp_mask(_synth()["normal"], **kwargs)

    def test_denoise_presets_and_effect(self):
        noisy = _synth()["noisy"]
        q_before = iq.analyze_quality(noisy)
        # mild = 双边滤波精确参数
        mild = enh.denoise_image(noisy, "mild")
        ref = cv2.bilateralFilter(noisy, d=7, sigmaColor=45.0, sigmaSpace=45.0)
        assert np.array_equal(mild, ref)
        q_mild = iq.analyze_quality(mild)
        assert q_mild["noise"] < q_before["noise"] * 0.75
        # medium / strong = fastNlMeans 小/标准参数
        medium = enh.denoise_image(noisy, "medium")
        ref_med = cv2.fastNlMeansDenoisingColored(noisy, None, h=4, hColor=4, templateWindowSize=7, searchWindowSize=15)
        assert np.array_equal(medium, ref_med)
        strong = enh.denoise_image(noisy, "strong")
        ref_strong = cv2.fastNlMeansDenoisingColored(noisy, None, h=6, hColor=6, templateWindowSize=7, searchWindowSize=21)
        assert np.array_equal(strong, ref_strong)
        for out in (medium, strong):
            assert out.shape == noisy.shape and out.dtype == np.uint8
            assert iq.analyze_quality(out)["noise"] < q_before["noise"]

    @pytest.mark.parametrize("strength", ["none", "MILD", "", None, 3])
    def test_denoise_invalid_strength(self, strength):
        with pytest.raises(ValueError):
            enh.denoise_image(_synth()["normal"], strength)

    @pytest.mark.parametrize(
        "call",
        [
            lambda img: enh.adaptive_enhance(img),
            lambda img: enh.legacy_fixed_enhance(img),
            lambda img: enh.gamma_correct(img, 2.0),
            lambda img: enh.clahe_enhance(img),
            lambda img: enh.unsharp_mask(img),
            lambda img: enh.denoise_image(img, "mild"),
        ],
        ids=["adaptive", "legacy", "gamma", "clahe", "unsharp", "denoise"],
    )
    @pytest.mark.parametrize(
        "bad",
        [
            None,
            "not-an-image",
            np.zeros((140, 420), dtype=np.uint8),          # 2D 灰度
            np.zeros((140, 420, 3), dtype=np.float32),     # 非 uint8
            np.zeros((0, 420, 3), dtype=np.uint8),         # 空图
            np.zeros((140, 420, 4), dtype=np.uint8),       # BGRA
        ],
        ids=["none", "str", "gray2d", "float32", "empty", "bgra"],
    )
    def test_bad_image_raises_value_error(self, call, bad):
        with pytest.raises(ValueError):
            call(bad)


# ══════════════════════════════════════════════════════════════
# 5. 耗时（440×140）
# ══════════════════════════════════════════════════════════════
class TestEnhancementTiming:
    """自适应增强耗时：440×140 单张均值（含前后质量分析）。

    断言上限取得较宽松（避免 CI/负载波动误报）；实测均值见 docs/innovation_spec.md。
    """

    @staticmethod
    def _bench(func, img, warmup=3, repeat=30):
        for _ in range(warmup):
            func(img)
        samples = []
        for _ in range(repeat):
            t0 = time.perf_counter()
            func(img)
            samples.append((time.perf_counter() - t0) * 1000.0)
        samples.sort()
        return {
            "mean": statistics.mean(samples),
            "median": statistics.median(samples),
            "p95": samples[int(0.95 * (len(samples) - 1))],
            "max": samples[-1],
        }

    def test_adaptive_fast_path_440x140(self):
        """正常图 440×140：只做一次质量分析后原样返回，应达毫秒级。"""
        img = cv2.resize(_synth()["normal"], (CROP_W, CROP_H), interpolation=cv2.INTER_CUBIC)
        q = iq.analyze_quality(img)
        assert q["level"] == "normal"
        stats = self._bench(lambda x: enh.adaptive_enhance(x), img)
        assert stats["mean"] < 25.0, f"正常图自适应均值 {stats['mean']:.2f} ms 超过 25 ms（{stats}）"

    def test_adaptive_slow_path_c3_night_crop(self):
        """C3 夜间裁剪图（暗+低对比+模糊触发多个算子）：440×140 仍应在几十毫秒内。"""
        rows = _rows_of("C3")
        img = _plate_crop(rows[0]["rel_path"])  # v101 CCPD-DB 极暗光
        q = iq.analyze_quality(img)
        assert q["is_dark"] and q["is_low_contrast"] and q["is_blurry"]
        stats = self._bench(lambda x: enh.adaptive_enhance(x), img, repeat=10)
        assert stats["mean"] < 80.0, f"C3 夜间裁剪图自适应均值 {stats['mean']:.2f} ms 超过 80 ms（{stats}）"

    def test_adaptive_faster_than_legacy(self):
        """同样一张 440×140 正常车牌：自适应（原样返回）比固定增强快一个数量级以上。"""
        img = cv2.resize(_synth()["normal"], (CROP_W, CROP_H), interpolation=cv2.INTER_CUBIC)
        ad = self._bench(lambda x: enh.adaptive_enhance(x), img)["mean"]
        lg = self._bench(lambda x: enh.legacy_fixed_enhance(x), img, warmup=1, repeat=3)["mean"]
        assert lg > 10.0 * ad, f"固定增强 {lg:.1f} ms 应远慢于自适应 {ad:.2f} ms"
        assert lg > 20.0, "固定增强含 fastNlMeans，单张应明显 > 20 ms"


# ══════════════════════════════════════════════════════════════
# 6. 地区规则 / 规范化 / 注册表
# ══════════════════════════════════════════════════════════════
class TestPlateRegionRules:
    def test_mainland_provinces(self):
        # 32 个 = config.CHARS 的 31 个省简称（含原仓库别名「西」）+ 新增「藏」；CHARS 不可改（模型 65 类索引依赖）
        assert len(region.MAINLAND_PROVINCES) == 32
        assert {"粤", "京", "皖", "沪", "新", "藏", "琼", "黑", "西"} <= set(region.MAINLAND_PROVINCES)
        assert set(region.MAINLAND_PROVINCES) == set(config.PROVINCES) | {"藏"}
        assert isinstance(region.MAINLAND_PROVINCES, frozenset)

    def test_region_specs(self):
        specs = region.REGION_SPECS
        assert {"mainland", "hongkong", "macau", "foreign", "unknown"} <= set(specs)
        for key, spec in specs.items():
            assert isinstance(spec, region.RegionSpec)
            assert spec.key == key, f"REGION_SPECS[{key!r}].key 不一致"
            assert isinstance(spec.name_cn, str) and spec.name_cn
            assert isinstance(spec.supported, bool)
        assert specs["mainland"].supported is True
        assert specs["mainland"].patterns, "mainland 必须提供格式正则"
        for key in ("hongkong", "macau", "foreign", "unknown"):
            assert specs[key].supported is False
        assert specs["hongkong"].patterns and specs["macau"].patterns
        # 关键中文名
        assert specs["mainland"].name_cn == "中国大陆"
        assert specs["hongkong"].name_cn == "香港"
        assert specs["macau"].name_cn == "澳门"
        assert specs["foreign"].name_cn == "外国"
        assert specs["unknown"].name_cn == "未知"

    @pytest.mark.parametrize(
        "raw, expected",
        [
            ("皖A12345", "皖A12345"),
            ("MP-26-22", "MP2622"),
            ("mp-26-22", "MP2622"),
            (" 粤b·12345 ", "粤B12345"),
            ("abc123", "ABC123"),
            ("GIBEON", "GIBEON"),
            ("AB1234", "AB1234"),
            ("皖A-12 345", "皖A12345"),
            ("粤Z·1234港", "粤Z1234港"),
            ("a b.c-d", "ABCD"),
            ("", ""),
            ("   ", ""),
            (None, ""),
        ],
    )
    def test_normalize_text(self, raw, expected):
        assert region.normalize_text(raw) == expected

    def test_normalize_text_type_error(self):
        with pytest.raises(TypeError):
            region.normalize_text(123)

    @pytest.mark.parametrize(
        "text, exp_region, exp_type, exp_supported, region_name",
        [
            ("皖A12345", "mainland", "7 位普通车牌", True, "中国大陆"),
            ("京A12345", "mainland", "7 位普通车牌", True, "中国大陆"),
            ("藏A12345", "mainland", "7 位普通车牌", True, "中国大陆"),  # 32 省简称含「藏」
            ("粤AD12345", "mainland", "8 位新能源车牌", True, "中国大陆"),
            ("皖A12345D", "mainland", "8 位新能源车牌", True, "中国大陆"),
            ("粤B123456", "mainland", "8 位新能源车牌", True, "中国大陆"),
            ("皖A12#45", "mainland", "7 位普通车牌", True, "中国大陆"),
            ("MP2622", "macau", "澳门车牌", False, "澳门"),
            ("MP-26-22", "macau", "澳门车牌", False, "澳门"),
            ("AB1234", "hongkong", "香港车牌", False, "香港"),
            ("GIBEON", "foreign", "外国车牌", False, "外国"),
            ("", "unknown", "未知", False, "未知"),
            ("使123456", "mainland", "特殊车牌", False, "中国大陆"),
            ("粤Z1234港", "mainland", "特殊车牌", False, "中国大陆"),
            ("WJ12345", "mainland", "特殊车牌", False, "中国大陆"),
        ],
    )
    def test_classify_region_default(self, text, exp_region, exp_type, exp_supported, region_name):
        r = region.classify_region(text)
        assert set(r) == {
            "region",
            "region_name",
            "plate_type",
            "plate_type_cn",
            "supported",
            "reason",
            "normalized_text",
            "matched_rule",
        }
        assert r["region"] == exp_region, f"{text!r}: {r}"
        assert r["region_name"] == region_name
        assert r["plate_type"] == exp_type
        assert r["plate_type_cn"] == exp_type
        assert r["supported"] is exp_supported
        assert r["reason"], "reason 不应为空"
        assert r["matched_rule"], "matched_rule 不应为空"
        assert r["normalized_text"] == region.normalize_text(text)

    def test_classify_region_matched_rules(self):
        assert region.classify_region("皖A12345")["matched_rule"] == "mainland_normal_7"
        assert region.classify_region("皖AD12345")["matched_rule"] == "mainland_nev_8"
        assert region.classify_region("粤B123456")["matched_rule"] == "mainland_8_invalid_nev_suffix"
        assert region.classify_region("皖A12#45")["matched_rule"] == "mainland_invalid_chars"
        assert region.classify_region("MP2622")["matched_rule"] == "macau_m_prefix"
        assert region.classify_region("AB1234")["matched_rule"] == "hongkong"
        assert region.classify_region("GIBEON")["matched_rule"] == "foreign_unsupported_format"
        assert region.classify_region("")["matched_rule"] == "unknown_empty"
        assert region.classify_region("使123456")["matched_rule"] == "mainland_special"
        # 规范化后判定：MP-26-22 与 MP2622 同规则
        assert region.classify_region("MP-26-22")["matched_rule"] == "macau_m_prefix"

    @pytest.mark.parametrize(
        "text, exp_region, reason_part",
        [
            ("粤B123456", "mainland", "D/F"),
            ("皖A12#45", "mainland", "#"),
            ("皖A12I45", "mainland", "I"),
            ("皖A1234", "mainland", "长度 6 位"),
            ("GIBEON", "foreign", "按外国车牌处理"),
        ],
    )
    def test_region_boundary_reasons(self, text, exp_region, reason_part):
        r = region.classify_region(text)
        assert r["region"] == exp_region
        assert reason_part in r["reason"], f"{text!r}: reason={r['reason']!r} 不含 {reason_part!r}"

    def test_unknown_hint_raises(self):
        with pytest.raises(ValueError, match="不支持的 hint"):
            region.classify_region("皖A12345", hint="mars")
        # auto/None 等价
        assert region.classify_region("皖A12345", hint="auto")["region"] == "mainland"
        assert region.classify_region("皖A12345", hint=None)["region"] == "mainland"

    @pytest.mark.parametrize(
        "text, hint, exp_region",
        [
            ("AB1234", "macau", "macau"),
            ("AB1234", "mainland", "mainland"),
            ("AB1234", "foreign", "foreign"),
            ("AB1234", "hk_macau", "hongkong"),
            ("MP2622", "hongkong", "hongkong"),
            ("MP2622", "mainland", "mainland"),
            ("MP2622", "foreign", "foreign"),
            ("MP2622", "macau", "macau"),
            ("MP2622", "hk_macau", "macau"),
            ("GIBEON", "foreign", "foreign"),
            ("GIBEON", "hongkong", "hongkong"),
            ("GIBEON", "hk_macau", "foreign"),
            ("GIBEON", "mainland", "mainland"),
            ("皖A12345", "foreign", "foreign"),
            ("B1234", "hk_macau", "hongkong"),
            ("1234", "hk_macau", "foreign"),
            ("abcd", "macau", "macau"),
        ],
    )
    def test_region_hint_override(self, text, hint, exp_region):
        r = region.classify_region(text, hint=hint)
        assert r["region"] == exp_region, f"{text!r} hint={hint!r}: {r}"
        assert r["region_name"] == region.REGION_SPECS[exp_region].name_cn
        assert r["supported"] is region.REGION_SPECS[exp_region].supported

    def test_hint_mainland_long_unknown_type(self):
        """hint=mainland 但文本不符大陆规则：region=mainland、supported=True、类型未知。"""
        for text in ("AB1234", "MP2622", "GIBEON"):
            r = region.classify_region(text, hint="mainland")
            assert r["region"] == "mainland"
            assert r["supported"] is True
            assert r["plate_type"] == "未知"
            assert r["matched_rule"] == "hint:mainland/mainland_length_invalid"
            assert "长度" in r["reason"]

    def test_hint_matched_rules(self):
        assert region.classify_region("AB1234", hint="macau")["matched_rule"] == "hint:macau"
        assert region.classify_region("MP2622", hint="hongkong")["matched_rule"] == "hint:hongkong"
        assert region.classify_region("GIBEON", hint="hongkong")["matched_rule"] == "hint:hongkong"
        assert region.classify_region("GIBEON", hint="foreign")["matched_rule"] == "hint:foreign"
        assert region.classify_region("皖A12345", hint="foreign")["matched_rule"] == "hint:foreign"
        assert region.classify_region("GIBEON", hint="hk_macau")["matched_rule"] == "foreign_unsupported_format"
        assert region.classify_region("B1234", hint="hk_macau")["matched_rule"] == "hongkong"
        assert region.classify_region("1234", hint="hk_macau")["matched_rule"] == "foreign_unsupported_format"

    def test_gib_hk_macau_fallback_reason(self):
        r = region.classify_region("GIBEON", hint="hk_macau")
        assert r["region"] == "foreign"
        assert "按外国车牌处理" in r["reason"]

    @pytest.mark.parametrize(
        "text, exp_region, exp_plate_type",
        [
            ("皖A12345", "mainland", "7 位普通车牌"),
            ("皖A12345", "mainland", "蓝牌"),
            ("皖A12345", "mainland", "绿牌"),
            ("皖A12345", "mainland", "黄牌"),
            ("皖A12345", "mainland", "7 位普通车牌"),
            ("皖AD12345", "mainland", "新能源绿牌"),
            ("皖AD12345", "mainland", "8 位新能源车牌"),
            ("粤B123456", "mainland", "新能源绿牌"),
            ("MP2622", "macau", "澳门车牌"),
            ("", "unknown", "未知"),
        ],
    )
    def test_plate_bgr_changes_plate_type_only(self, text, exp_region, exp_plate_type):
        solid = {
            "蓝牌": (200, 60, 30),
            "绿牌": (60, 170, 70),
            "新能源绿牌": (60, 170, 70),  # 8 位新能源 + 绿色底 → 新能源绿牌
            "黄牌": (30, 200, 230),
        }
        # 根据期望类型挑一张纯色图；非颜色类型用 None/灰色
        if exp_plate_type in solid:
            pb = np.full((140, 440, 3), solid[exp_plate_type], dtype=np.uint8)
        elif exp_plate_type == "7 位普通车牌" and text == "皖A12345":
            pb = np.full((140, 440, 3), (128, 128, 128), dtype=np.uint8)
        else:
            pb = None
        r = region.classify_region(text, plate_bgr=pb)
        assert r["region"] == exp_region
        assert r["plate_type"] == exp_plate_type
        assert r["plate_type_cn"] == exp_plate_type
        # 颜色只改类别标签，不改地区/支持性/规则
        base = region.classify_region(text)
        assert r["supported"] == base["supported"]
        assert r["matched_rule"] == base["matched_rule"]
        assert r["normalized_text"] == base["normalized_text"]

    def test_illegal_chars(self):
        assert region.find_illegal_chars("皖A12#45", "mainland") == ["#"]
        assert region.find_illegal_chars("GIBEON", "foreign") == ["I", "O"]
        assert region.find_illegal_chars("粤Z1234港", "mainland") == ["港"]
        assert region.find_illegal_chars("皖A12345", "mainland") == []
        assert region.find_illegal_chars("AB1234", "hongkong") == []
        assert region.find_illegal_chars("MP2622", "macau") == []

    @pytest.mark.parametrize(
        "text, reg, valid, reason_part",
        [
            ("皖A12345", "mainland", True, "7 位普通"),
            ("藏A12345", "mainland", True, "7 位普通号牌"),
            ("皖AD12345", "mainland", True, "8 位新能源"),
            ("皖A12345D", "mainland", True, "8 位新能源"),
            ("粤B123456", "mainland", False, "D/F"),
            ("皖A12#45", "mainland", False, "'#'"),
            ("皖A12I45", "mainland", False, "'I'"),
            ("皖A1234", "mainland", False, "长度 6 位"),
            ("皖A1234567", "mainland", False, "长度 9 位"),
            ("", "mainland", False, "文本为空"),
            ("MP2622", "macau", True, None),
            ("MP2622", "hongkong", True, None),
            ("AB1234", "hongkong", True, None),
            ("AB1234", "macau", False, None),
            ("GIBEON", "hongkong", False, None),
            ("GIBEON", "macau", False, None),
            ("MP-26-22", "macau", True, None),
            ("MP-26-22", "hongkong", True, None),
        ],
    )
    def test_validate_region_format(self, text, reg, valid, reason_part):
        r = region.validate_region_format(text, reg)
        assert set(r) == {"format_valid", "reason", "expected"}
        assert r["format_valid"] is valid, f"{text!r}/{reg}: {r}"
        assert r["reason"]
        if reason_part is not None:
            assert reason_part in r["reason"], f"{text!r}/{reg}: reason={r['reason']!r}"
        if valid:
            assert r["expected"], "合法时应返回期望正则"
            assert "符合" in r["reason"] or "通过" in r["reason"]

    def test_validate_region_format_empty(self):
        r = region.validate_region_format("", "mainland")
        assert r["format_valid"] is False and "文本为空" in r["reason"]

    def test_register_and_get_region(self):
        spec = region.RegionSpec(
            key="testx",
            name_cn="测试地区",
            supported=False,
            charset_description="T/E/S/X+3 位数字",
            patterns=[r"^TEST\d{3}$"],
            note="单测用自定义地区",
        )
        try:
            ret = region.register_region("testx", spec)
            assert ret is spec
            assert region.get_region_spec("testx") is spec
            assert region.REGION_SPECS["testx"] is spec

            r = region.classify_region("TEST123", hint="testx")
            assert r["region"] == "testx"
            assert r["region_name"] == "测试地区"
            assert r["plate_type"] == "测试地区车牌"
            assert r["supported"] is False
            assert r["matched_rule"] == "hint:testx"

            fmt = region.validate_region_format("TEST123", "testx")
            assert fmt == {
                "format_valid": True,
                "reason": "符合测试地区车牌格式（T/E/S/X+3 位数字）",
                "expected": r"^TEST\d{3}$",
            }
            # 不传 hint 时 TEST123 不是港澳/大陆格式 → 外国
            assert region.classify_region("TEST123")["region"] == "foreign"
            # format 不合法
            assert region.validate_region_format("TEST12", "testx")["format_valid"] is False
        finally:
            region.REGION_SPECS.pop("testx", None)

        # 清理后：hint 不再可用
        with pytest.raises(ValueError):
            region.classify_region("TEST123", hint="testx")
        with pytest.raises(KeyError):
            region.get_region_spec("testx")

    def test_register_region_errors(self):
        good = region.RegionSpec(
            key="foreign", name_cn="外国", supported=False, charset_description="x", patterns=[]
        )
        with pytest.raises(ValueError, match="必须与注册 key"):
            region.register_region("abc", good)
        with pytest.raises(TypeError, match="RegionSpec"):
            region.register_region("abc", {"key": "abc"})  # type: ignore[arg-type]

    def test_get_region_spec_unknown(self):
        with pytest.raises(KeyError, match="未注册的地区"):
            region.get_region_spec("nope")
        with pytest.raises(KeyError):
            region.validate_region_format("皖A12345", "nope")


class TestHintFromCategory:
    @pytest.mark.parametrize(
        "cat, sub, expected",
        [
            ("P1", None, "mainland"),
            ("P2", None, "mainland"),
            ("C1", None, "mainland"),
            ("C3", None, "mainland"),
            ("C5", None, "mainland"),
            ("P3", "香港车牌（视频帧裁剪）", "hongkong"),
            ("P3", "澳门车牌（原图裁剪）", "macau"),
            ("P3", None, "hk_macau"),
            ("P3", "未知", "hk_macau"),
            ("P4", None, "foreign"),
            ("P4", "外国车牌（VOC 框裁剪）", "foreign"),
            ("P5", "CCPD-Blur 模糊", None),
            ("P5", None, None),
            ("C7", "外国车辆照片", "foreign"),
            ("C7", "澳门车辆照片", "macau"),
            ("C7", "香港街景视频帧", "hongkong"),
            ("C7", None, "auto"),
            ("C7", "未知", "auto"),
            ("c7", None, "auto"),
            ("", None, None),
            (None, None, None),
            ("X9", None, None),
        ],
    )
    def test_hint_from_category(self, cat, sub, expected):
        assert region.hint_from_category(cat, sub) == expected

    @require_dataset
    def test_hint_from_real_manifest_rows(self):
        """用 dev 清单真实 sub_name 校验提示映射：P3 港澳、P4 外国、C7 三类。"""
        for r in _dev_rows():
            cat, sub = r["cat_code"], r["sub_name"]
            hint = region.hint_from_category(cat, sub)
            if cat == "P3":
                assert hint == ("macau" if "澳门" in sub else "hongkong"), (r["id"], cat, sub, hint)
            elif cat == "P4":
                assert hint == "foreign"
            elif cat == "C7":
                if "外国" in sub:
                    assert hint == "foreign"
                elif "澳门" in sub:
                    assert hint == "macau"
                elif "香港" in sub:
                    assert hint == "hongkong"
                else:
                    assert hint == "auto"
            elif cat in ("P1", "P2", "C1", "C3", "C5"):
                assert hint == "mainland"


# ══════════════════════════════════════════════════════════════
# 7. 颜色分类（合成色块 + P1/P2 真实数据）
# ══════════════════════════════════════════════════════════════
def _solid_plate(bgr) -> np.ndarray:
    return np.full((140, 440, 3), bgr, dtype=np.uint8)


class TestPlateColor:
    def test_solid_colors(self):
        cases = [
            ((200, 60, 30), "blue", "蓝牌"),
            ((60, 170, 70), "green", "新能源绿牌"),
            ((30, 200, 230), "yellow", "黄牌"),
            ((240, 240, 240), "white", "白牌"),
            ((20, 20, 20), "black", "黑牌"),
        ]
        for bgr, color, plate_type in cases:
            r = region.classify_plate_color(_solid_plate(bgr))
            assert set(r) == {"color", "plate_type", "ratios", "method"}
            assert r["color"] == color, f"BGR={bgr}: {r}"
            assert r["plate_type"] == plate_type
            assert r["method"] == "hsv_heuristic"
            assert set(r["ratios"]) == {"blue", "green", "yellow", "white", "black"}
            assert r["ratios"][color] == pytest.approx(1.0, abs=1e-6)

    def test_gray_falls_back_to_unknown(self):
        r = region.classify_plate_color(_solid_plate((128, 128, 128)))
        assert r["color"] == "unknown"
        assert r["plate_type"] == "未知"
        assert r["method"] == "hsv_heuristic"

    def test_blue_green_tie_prefers_blue(self):
        grad = np.zeros((140, 440, 3), dtype=np.uint8)
        grad[:, :220] = (200, 60, 30)
        grad[:, 220:] = (60, 170, 70)
        r = region.classify_plate_color(grad)
        assert r["color"] == "blue", f"蓝绿各半应稳定取蓝：{r}"
        assert r["ratios"]["blue"] == pytest.approx(0.5, abs=0.02)
        assert r["ratios"]["green"] == pytest.approx(0.5, abs=0.02)

    @pytest.mark.parametrize(
        "bad",
        [
            None,
            [[1, 2, 3]],
            "plate",
            np.zeros((140, 440), dtype=np.uint8),
            np.zeros((140, 440, 3), dtype=np.float32),
            np.zeros((0, 0, 3), dtype=np.uint8),
        ],
        ids=["none", "list", "str", "gray2d", "float32", "empty"],
    )
    def test_invalid_inputs_return_unknown_without_raise(self, bad):
        r = region.classify_plate_color(bad)
        assert r["color"] == "unknown"
        assert r["plate_type"] == "未知"
        assert r["method"] == "hsv_heuristic"

    def test_none_exact(self):
        assert region.classify_plate_color(None) == {
            "color": "unknown",
            "plate_type": "未知",
            "ratios": {},
            "method": "hsv_heuristic",
        }

    @require_dataset
    def test_p1_blue_accuracy(self):
        """P1 蓝牌 21 张：颜色分类应全部判蓝。"""
        rows = _rows_of("P1")
        assert len(rows) == 21
        wrong = []
        for r in rows:
            img = _load(r["rel_path"])
            res = region.classify_plate_color(img)
            if res["color"] != "blue" or res["plate_type"] != "蓝牌":
                wrong.append((r["id"], res["color"], res["plate_type"], round(res["ratios"].get("blue", 0.0), 2)))
        assert not wrong, f"P1 蓝牌误判：{wrong}"
        # 与 pipeline 口径一致（缩放到 440×140 后）也全部判蓝
        wrong_rs = []
        for r in rows:
            img = cv2.resize(_load(r["rel_path"]), (CROP_W, CROP_H), interpolation=cv2.INTER_CUBIC)
            res = region.classify_plate_color(img)
            if res["color"] != "blue":
                wrong_rs.append((r["id"], res["color"]))
        assert not wrong_rs, f"P1 缩放后误判：{wrong_rs}"

    @require_dataset
    def test_p2_green_accuracy(self):
        """P2 新能源绿牌 14 张：颜色分类应全部判绿。"""
        rows = _rows_of("P2")
        assert len(rows) == 14
        wrong = []
        for r in rows:
            img = _load(r["rel_path"])
            res = region.classify_plate_color(img)
            if res["color"] != "green" or res["plate_type"] != "新能源绿牌":
                wrong.append((r["id"], res["color"], res["plate_type"], round(res["ratios"].get("green", 0.0), 2)))
        assert not wrong, f"P2 绿牌误判：{wrong}"
        wrong_rs = []
        for r in rows:
            img = cv2.resize(_load(r["rel_path"]), (CROP_W, CROP_H), interpolation=cv2.INTER_CUBIC)
            res = region.classify_plate_color(img)
            if res["color"] != "green":
                wrong_rs.append((r["id"], res["color"]))
        assert not wrong_rs, f"P2 缩放后误判：{wrong_rs}"


# ══════════════════════════════════════════════════════════════
# 8. 真实数据质量分布：P1/P2、C1、C3、C5
# ══════════════════════════════════════════════════════════════
@require_dataset
class TestRealQualityP1P2:
    """P1 蓝牌 21 + P2 绿牌 14：车牌图直接分析。"""

    def test_metric_distributions(self):
        for cat, expected in (
            (
                "P1",
                {
                    "brightness": {"min": 65.5, "median": 98.0, "max": 158.9},
                    "contrast": {"min": 45.1, "median": 60.9, "max": 75.1},
                    "sharpness": {"min": 233.1, "median": 709.6, "max": 2845.4},
                    "noise": {"min": 1.3, "median": 3.0, "max": 5.0},
                },
            ),
            (
                "P2",
                {
                    "brightness": {"min": 65.1, "median": 109.9, "max": 140.9},
                    "contrast": {"min": 41.4, "median": 59.4, "max": 68.0},
                    "sharpness": {"min": 220.8, "median": 697.5, "max": 1984.4},
                    "noise": {"min": 1.7, "median": 3.1, "max": 6.3},
                },
            ),
        ):
            pairs = _plate_qualities(cat)
            qs = [q for _, q in pairs]
            for key, exp in expected.items():
                _assert_stats(_stats(qs, key), exp, label=f"{cat}.{key}", rel=0.12, abs_=1.5)
            for q in qs:
                assert q["quality_score"] == pytest.approx(_expected_quality_score(q), abs=1e-9)
            if _QUALITY_DEFAULTS:
                assert all(q["quality_score"] >= 0.75 for q in qs)

    @require_quality_defaults
    def test_flags_and_levels(self):
        p1 = [q for _, q in _plate_qualities("P1")]
        p2 = [q for _, q in _plate_qualities("P2")]
        for name, qs in (("P1", p1), ("P2", p2)):
            assert _count(qs, "is_low_contrast") == 0, f"{name} 不应有低对比度"
            assert _count(qs, "is_blurry") == 0, f"{name} 不应有模糊"
            assert _count(qs, "is_noisy") == 0, f"{name} 不应有噪声"
        # P1：19 normal + 2 dark（p003 66.0 / p012 65.5）；P2：13 normal + 1 dark（p044 65.1）
        assert _count(p1, "is_dark") == 2 and _level_counts(p1) == {"dark": 2, "normal": 19}
        assert _count(p2, "is_dark") == 1 and _level_counts(p2) == {"dark": 1, "normal": 13}
        dark_ids = {r["id"] for cat in ("P1", "P2") for r, q in _plate_qualities(cat) if q["is_dark"]}
        assert dark_ids == {"p003", "p012", "p044"}, f"实测暗图 id：{dark_ids}"
        for r, q in _plate_qualities("P1") + _plate_qualities("P2"):
            if r["id"] in dark_ids:
                assert q["level"] == "dark"
                # P1/P2 的 3 张暗图对比度仍 ≥45（> 40）：只暗不低对比（与 C3 夜间不同）
                assert q["is_low_contrast"] is False
                assert any("图像偏暗" in s for s in q["issues"])

    @require_quality_defaults
    def test_adaptive_keeps_normal_and_recovers_dark(self):
        """P1/P2 自适应：32 张正常图逐像素不变；3 张暗图被提亮到不再判暗。"""
        records = _plate_adaptive()
        assert len(records) == 35
        dark_ids, unchanged, changed = set(), [], []
        for r, img, out, info, q in records:
            if q["is_dark"]:
                dark_ids.add(r["id"])
                assert info["applied"] is True
                assert not np.array_equal(out, img), f"{r['id']}: 暗图应被处理"
                after = iq.analyze_quality(out)
                assert after["is_dark"] is False, f"{r['id']}: 增强后仍判暗（亮度 {after['brightness']:.1f}）"
                assert 95.0 <= after["brightness"] <= 145.0, f"{r['id']}: 增强后亮度 {after['brightness']:.1f} 偏离 110 目标"
                assert "gamma" in info["methods"]
                changed.append(r["id"])
            else:
                assert info["applied"] is False, f"{r['id']}: 正常图不应增强"
                assert np.array_equal(out, img), f"{r['id']}: 正常图必须逐像素不变"
                unchanged.append(r["id"])
        assert dark_ids == {"p003", "p012", "p044"}
        assert len(unchanged) == 32 and len(changed) == 3


@require_dataset
class TestRealQualityC1:
    """C1 正常光照正面 35 张：整图 vs 裁剪图两套口径。"""

    C1_FULL = {
        "brightness": {"min": 56.6, "median": 121.4, "max": 177.2},
        "contrast": {"min": 40.2, "median": 65.7, "max": 95.0},
        "sharpness": {"min": 65.4, "median": 172.5, "max": 606.4},
        "noise": {"min": 0.0, "median": 0.0, "max": 1.0},
    }
    C1_CROP = {
        "brightness": {"min": 74.0, "median": 114.6, "max": 146.4},
        "contrast": {"min": 42.0, "median": 58.7, "max": 72.0},
        "sharpness": {"min": 167.1, "median": 271.8, "max": 831.9},
        "noise": {"min": 1.3, "median": 2.0, "max": 3.0},
    }

    def test_full_frame_distribution(self):
        rows = _rows_of("C1")
        assert len(rows) == 35
        qs = [q for _, q in _full_qualities("C1")]
        for key, exp in self.C1_FULL.items():
            _assert_stats(_stats(qs, key), exp, label=f"C1.full.{key}", rel=0.12, abs_=1.5)

    def test_crop_distribution(self):
        pairs = _crop_qualities("C1")
        assert len(pairs) == 35, "C1 的 35 行都应带 plate_bbox"
        qs = [q for _, q in pairs]
        for key, exp in self.C1_CROP.items():
            _assert_stats(_stats(qs, key), exp, label=f"C1.crop.{key}", rel=0.12, abs_=1.5)

    @require_quality_defaults
    def test_full_frame_flags(self):
        """整图口径：5 张因整帧运动/背景模糊被标 blurry，1 张偏暗；0 低对比、0 噪声。"""
        qs = [q for _, q in _full_qualities("C1")]
        assert _count(qs, "is_low_contrast") == 0
        assert _count(qs, "is_noisy") == 0
        assert _count(qs, "is_dark") == 1
        assert _count(qs, "is_blurry") == 5
        assert _level_counts(qs) == {"dark": 1, "normal": 29, "blurry": 5}

    @require_quality_defaults
    def test_crop_all_normal_and_adaptive_noop(self):
        """裁剪图口径：35/35 全 normal；自适应全部原样返回（像素不变）。"""
        pairs = _crop_qualities("C1")
        qs = [q for _, q in pairs]
        assert all(q["level"] == "normal" for q in qs), _level_counts(qs)
        assert all(not any(q[f] for f in ("is_dark", "is_low_contrast", "is_blurry", "is_noisy")) for q in qs)
        for r, q in pairs:
            img = _plate_crop(r["rel_path"])
            out, info = enh.adaptive_enhance(img, quality=q)
            assert info["applied"] is False, r["id"]
            assert np.array_equal(out, img), f"{r['id']}: C1 正常裁剪图自适应应原样返回"


@require_dataset
class TestRealQualityC3:
    """C3 夜间/极暗光 28 张：整图 28 行；带 bbox 的 14 张 CCPD-DB 做裁剪口径。

    口径说明：裁剪图 = ``plate_bbox`` 裁剪后缩放到 440×140 的“矫正后车牌图”，
    **直接**对其调用 ``analyze_quality``（before）与 ``adaptive_enhance`` 后再分析（after）；
    整图 = 长边 ≤1280 的整帧图。两者不是同一张图，数值不可直接混比。
    """

    C3_FULL = {
        "brightness": {"min": 12.3, "median": 44.9, "max": 138.7},
        "contrast": {"min": 10.7, "median": 30.0, "max": 85.3},
        "sharpness": {"min": 9.7, "median": 67.8, "max": 464.6},
        "noise": {"min": 0.0, "median": 0.3, "max": 2.0},
    }
    C3_CROP_BEFORE = {
        "brightness": {"min": 9.0, "median": 21.8, "max": 222.6},
        "contrast": {"min": 6.4, "median": 13.9, "max": 31.9},
        "sharpness": {"min": 4.8, "median": 16.3, "max": 63.8},
        "noise": {"min": 0.0, "median": 0.0, "max": 0.7},
    }
    C3_CROP_AFTER = {
        "brightness": {"min": 64.6, "median": 115.2, "max": 196.2},
        "contrast": {"min": 24.8, "median": 41.7, "max": 71.5},
        "sharpness": {"min": 191.4, "median": 563.7, "max": 2576.5},
        "noise": {"min": 1.0, "median": 2.5, "max": 3.6},
    }

    def test_full_frame_distribution(self):
        rows = _rows_of("C3")
        assert len(rows) == 28
        qs = [q for _, q in _full_qualities("C3")]
        for key, exp in self.C3_FULL.items():
            _assert_stats(_stats(qs, key), exp, label=f"C3.full.{key}", rel=0.12, abs_=1.5)

    def test_crop_before_distribution(self):
        pairs = _crop_qualities("C3")
        assert len(pairs) == 14, "仅 CCPD-DB 14 行带 plate_bbox"
        assert all(r["id"] in {row["id"] for row in _rows_of("C3")} for r, _ in pairs)
        assert {r["sub_name"] for r, _ in pairs} == {"CCPD-DB 极暗光"}
        qs = [q for _, q in pairs]
        for key, exp in self.C3_CROP_BEFORE.items():
            _assert_stats(_stats(qs, key), exp, label=f"C3.crop_before.{key}", rel=0.12, abs_=1.5)

    def test_crop_after_adaptive_distribution(self):
        records = _crop_adaptive("C3")
        assert len(records) == 14
        qs = [iq.analyze_quality(out) for _, out, _, _ in records]
        for key, exp in self.C3_CROP_AFTER.items():
            _assert_stats(_stats(qs, key), exp, label=f"C3.crop_after.{key}", rel=0.14, abs_=3.0)
        for r, out, info, q in records:
            assert info["applied"] is True, r["id"]
            assert not np.array_equal(out, _plate_crop(r["rel_path"]))
            # v110 原图过曝（亮度 222.6）：只触发 CLAHE + 非锐化、不做 gamma；其余 13 张均含 gamma
            if r["id"] == "v110":
                assert info["methods"] == ["clahe", "unsharp"]
                assert info["params"].get("gamma") is None
            else:
                assert "gamma" in info["methods"] and "clahe" in info["methods"]
            assert info["after_quality"]["brightness"] == pytest.approx(
                iq.analyze_quality(out)["brightness"], abs=1e-9
            )

    @require_quality_defaults
    def test_full_frame_flags(self):
        qs = [q for _, q in _full_qualities("C3")]
        assert _count(qs, "is_dark") == 22
        assert _count(qs, "is_low_contrast") == 19
        assert _count(qs, "is_blurry") == 18
        assert _count(qs, "is_noisy") == 0
        assert _level_counts(qs) == {"dark": 9, "normal": 4, "mixed": 8, "blurry": 7}

    @require_quality_defaults
    def test_crop_before_flags(self):
        """C3 裁剪图增强前：14/14 低对比 + 14/14 模糊；13 暗（v110 过曝; 亮度 222.6 不判暗）。"""
        qs = [q for _, q in _crop_qualities("C3")]
        assert _count(qs, "is_low_contrast") == 14
        assert _count(qs, "is_blurry") == 14
        assert _count(qs, "is_dark") == 13
        assert _count(qs, "is_noisy") == 0
        assert _level_counts(qs) == {"blurry": 3, "mixed": 11}

    @require_quality_defaults
    def test_crop_after_flags(self):
        """C3 裁剪图增强后：无 blurry；normal 7 / low_contrast 5 / dark 2（v107、v112 近全黑，gamma 上限不可达）。"""
        records = _crop_adaptive("C3")
        after = [iq.analyze_quality(out) for _, out, _, _ in records]
        assert _count(after, "is_blurry") == 0, "C3 夜间裁剪图增强后不应再判模糊"
        assert _count(after, "is_noisy") == 0
        assert _count(after, "is_dark") == 2
        assert _count(after, "is_low_contrast") == 5
        assert _level_counts(after) == {"normal": 7, "low_contrast": 5, "dark": 2}
        dark_after = sorted(r["id"] for r, out, _, _ in records if iq.analyze_quality(out)["is_dark"])
        assert dark_after == ["v107", "v112"], f"增强后仍偏暗的应仅 v107/v112：{dark_after}"
        for r, out, info, q in records:
            a = iq.analyze_quality(out)
            assert a["quality_score"] >= 0.75, f"{r['id']}: 增强后质量分 {a['quality_score']:.2f}"
            assert a["quality_score"] > q["quality_score"], f"{r['id']}: 增强后质量分未提升"


@require_dataset
class TestRealQualityC5:
    """C5 模糊/远距离小牌 28 张：CCPD-Blur 14 + CCPD-FN 14。

    口径说明：整图（长边 ≤1280）上 FN 小牌只占画面很小比例，整图锐度/对比度被背景主导，
    因此整图口径几乎不判 blurry；裁剪到 440×140 后（矫正后车牌图口径）28/28 判 blurry。
    """

    C5_FULL = {
        "brightness": {"min": 12.2, "median": 121.4, "max": 137.8},
        "contrast": {"min": 12.9, "median": 62.3, "max": 82.5},
        "sharpness": {"min": 8.7, "median": 175.9, "max": 1813.1},
        "noise": {"min": 0.0, "median": 0.0, "max": 3.0},
    }
    C5_CROP_BEFORE = {
        "brightness": {"min": 8.4, "median": 88.6, "max": 147.4},
        "contrast": {"min": 7.0, "median": 31.9, "max": 49.3},
        "sharpness": {"min": 4.2, "median": 13.0, "max": 54.4},
        "noise": {"min": 0.0, "median": 0.7, "max": 1.0},
    }
    C5_CROP_AFTER = {
        "brightness": {"min": 72.3, "median": 111.6, "max": 147.4},
        "contrast": {"min": 29.7, "median": 46.1, "max": 64.3},
        "sharpness": {"min": 21.1, "median": 121.2, "max": 2722.6},
        "noise": {"min": 1.0, "median": 2.0, "max": 3.0},
    }

    @staticmethod
    def _is_blur_sub(row: dict) -> bool:
        return "模糊" in row["sub_name"] or "Blur" in row["sub_name"]

    @staticmethod
    def _is_fn_sub(row: dict) -> bool:
        return "FN" in row["sub_name"] or "小牌" in row["sub_name"]

    def test_full_frame_distribution(self):
        rows = _rows_of("C5")
        assert len(rows) == 28
        assert sum(self._is_blur_sub(r) for r in rows) == 14
        assert sum(self._is_fn_sub(r) for r in rows) == 14
        qs = [q for _, q in _full_qualities("C5")]
        for key, exp in self.C5_FULL.items():
            _assert_stats(_stats(qs, key), exp, label=f"C5.full.{key}", rel=0.12, abs_=1.5)

    def test_crop_before_distribution(self):
        pairs = _crop_qualities("C5")
        assert len(pairs) == 28
        qs = [q for _, q in pairs]
        for key, exp in self.C5_CROP_BEFORE.items():
            _assert_stats(_stats(qs, key), exp, label=f"C5.crop_before.{key}", rel=0.12, abs_=1.5)

    def test_crop_after_adaptive_distribution(self):
        records = _crop_adaptive("C5")
        assert len(records) == 28
        qs = [iq.analyze_quality(out) for _, out, _, _ in records]
        for key, exp in self.C5_CROP_AFTER.items():
            _assert_stats(_stats(qs, key), exp, label=f"C5.crop_after.{key}", rel=0.16, abs_=3.0)
        for r, out, info, q in records:
            assert info["applied"] is True, r["id"]
            assert not np.array_equal(out, _plate_crop(r["rel_path"]))

    @require_quality_defaults
    def test_full_frame_flags(self):
        """整图口径：blurry 11 全部来自 CCPD-Blur；FN 小牌整图不判 blurry（背景锐利）。"""
        records = _full_qualities("C5")
        qs = [q for _, q in records]
        assert _count(qs, "is_dark") == 1
        assert _count(qs, "is_low_contrast") == 1
        assert _count(qs, "is_noisy") == 0
        assert _count(qs, "is_blurry") == 11
        blur_sub_blurry = sum(1 for r, q in records if self._is_blur_sub(r) and q["is_blurry"])
        fn_sub_blurry = sum(1 for r, q in records if self._is_fn_sub(r) and q["is_blurry"])
        assert blur_sub_blurry == 11
        assert fn_sub_blurry == 0, "FN 小牌在整图口径不应判模糊（整图锐度被背景主导）"
        assert _level_counts(qs) == {"blurry": 10, "normal": 17, "mixed": 1}

    @require_quality_defaults
    def test_crop_before_flags(self):
        """裁剪图增强前：28/28 blurry；20 低对比、5 暗、0 噪声。"""
        qs = [q for _, q in _crop_qualities("C5")]
        assert _count(qs, "is_blurry") == 28
        assert _count(qs, "is_low_contrast") == 20
        assert _count(qs, "is_dark") == 5
        assert _count(qs, "is_noisy") == 0
        assert _level_counts(qs) == {"blurry": 26, "mixed": 2}

    @require_quality_defaults
    def test_crop_after_flags(self):
        """裁剪图增强后：blurry 26/28 → 9/28（纯模糊 2/14、远距离小牌 7/14）；normal 14。"""
        records = _crop_adaptive("C5")
        after = [(r, iq.analyze_quality(out)) for r, out, _, _ in records]
        qs = [q for _, q in after]
        assert _count(qs, "is_blurry") == 9
        assert _count(qs, "is_low_contrast") == 5
        assert _count(qs, "is_dark") == 0
        assert _count(qs, "is_noisy") == 0
        assert _level_counts(qs) == {"normal": 14, "low_contrast": 5, "blurry": 9}
        # 分来源：CCPD-Blur（可恢复：normal 7 / blurry 2 / lc 5）；CCPD-FN（小牌原图信息不足：normal 7 / blurry 7）
        blur_lv = _level_counts([q for r, q in after if self._is_blur_sub(r)])
        fn_lv = _level_counts([q for r, q in after if self._is_fn_sub(r)])
        assert blur_lv == {"normal": 7, "blurry": 2, "low_contrast": 5}, f"CCPD-Blur after: {blur_lv}"
        assert fn_lv == {"normal": 7, "blurry": 7}, f"CCPD-FN after: {fn_lv}"
        for r, q in after:
            assert q["quality_score"] >= 0.65, f"{r['id']}: 增强后质量分 {q['quality_score']:.2f}"


# ══════════════════════════════════════════════════════════════
# 9. validate_detection
# ══════════════════════════════════════════════════════════════
KPS = [[100, 160], [200, 160], [200, 100], [100, 100]]
SHAPE = (720, 1280)  # (H, W)
BBOX = [100, 100, 200, 160]  # 100×60，面积 0.65%


def _det(conf=0.9, bbox=BBOX, kps=KPS, shape=SHAPE):
    return {"bbox": bbox, "keypoints": kps, "confidence": conf, "image_shape": shape}


class TestValidateDetection:
    def test_valid_passes(self):
        r = validator.validate_detection(BBOX, KPS, SHAPE, 0.9)
        assert set(r) == {"ok", "issues", "warnings"}
        assert r == {"ok": True, "issues": [], "warnings": []}
        # 无检测置信度/无图像尺寸：不因缺失而失败
        assert validator.validate_detection(BBOX, KPS, None, None) == {"ok": True, "issues": [], "warnings": []}

    def test_missing_bbox_fails(self):
        r = validator.validate_detection(None, KPS, SHAPE, 0.9)
        assert r["ok"] is False
        assert r["issues"] == ["检测框缺失（bbox 为空）"]

    def test_small_bbox_and_degenerate_keypoints(self):
        r = validator.validate_detection([100, 100, 104, 104], [[100, 100], [104, 100], [104, 104], [100, 104]], SHAPE, 0.9)
        assert r["ok"] is False
        assert any("检测框面积过小" in s and "< 0.10%" in s for s in r["issues"])
        assert any("四角点多边形面积过小" in s for s in r["issues"])

    def test_huge_bbox_fails(self):
        r = validator.validate_detection([0, 0, 1280, 720], [[0, 720], [1280, 720], [1280, 0], [0, 0]], SHAPE, 0.9)
        assert r["ok"] is False
        assert any("检测框面积过大" in s and "> 85%" in s for s in r["issues"])

    def test_aspect_abnormal_warns_only(self):
        r = validator.validate_detection([100, 100, 900, 160], [[100, 160], [900, 160], [900, 100], [100, 100]], SHAPE, 0.9)
        assert r["ok"] is True and r["issues"] == []
        assert any("检测框长宽比异常" in s and "13.33" in s for s in r["warnings"])

    @require_validator_defaults
    def test_confidence_warnings(self):
        r = validator.validate_detection(BBOX, KPS, SHAPE, 0.3)
        assert r["ok"] is True
        assert r["warnings"] == ["检测置信度偏低（0.30 < 0.35），建议复核"]
        r = validator.validate_detection(BBOX, KPS, SHAPE, 0.2)
        assert r["ok"] is True
        assert r["warnings"] == ["检测置信度低（0.20 < 预警阈值 0.30），检测结果可能不可靠"]
        # 阈值边界：0.35 本身不告警；0.30 本身按“偏低”告警（< 0.35），不按“低”
        assert validator.validate_detection(BBOX, KPS, SHAPE, 0.35)["warnings"] == []
        assert validator.validate_detection(BBOX, KPS, SHAPE, 0.30)["warnings"] == [
            "检测置信度偏低（0.30 < 0.35），建议复核"
        ]

    def test_nan_confidence_ignored_with_warning(self):
        r = validator.validate_detection(BBOX, KPS, SHAPE, float("nan"))
        assert r["ok"] is True
        assert any("检测置信度无效" in s for s in r["warnings"])

    def test_bbox_clearly_outside_and_keypoints_degenerate(self):
        r = validator.validate_detection([-10, -10, 200, 160], KPS, SHAPE, 0.9)
        assert r["ok"] is False
        assert any("明显超出图像边界" in s for s in r["issues"])
        assert any("四角点退化" in s for s in r["issues"])

    def test_missing_keypoints_warns_only(self):
        r = validator.validate_detection(BBOX, None, SHAPE, 0.9)
        assert r["ok"] is True and r["issues"] == []
        assert r["warnings"] == ["未提供四角点（keypoints），将回退为检测框四角"]

    def test_degenerate_keypoints_fail(self):
        kps = [[100, 100], [101, 100], [101, 101], [100, 101]]
        r = validator.validate_detection(BBOX, kps, SHAPE, 0.9)
        assert r["ok"] is False
        assert any("四角点多边形面积过小" in s for s in r["issues"])
        assert any("四角点退化" in s for s in r["issues"])

    def test_malformed_inputs_do_not_raise(self):
        r = validator.validate_detection(BBOX, "x", SHAPE, 0.9)
        assert r["ok"] is False and any("四角点格式无效" in s for s in r["issues"])
        r = validator.validate_detection("bad", None, SHAPE, 0.9)
        assert r["ok"] is False and any("检测框坐标无效" in s for s in r["issues"])
        assert any("未提供四角点" in s for s in r["warnings"])

    def test_invalid_image_shape_raises(self):
        with pytest.raises(ValueError, match="image_shape"):
            validator.validate_detection(BBOX, KPS, (0, 0), 0.9)
        with pytest.raises(ValueError):
            validator.validate_detection(BBOX, KPS, "bad", 0.9)


# ══════════════════════════════════════════════════════════════
# 10. validate_plate 状态机 + trust_score 数值
# ══════════════════════════════════════════════════════════════
RESULT_KEYS = {
    "status",
    "level",
    "is_empty",
    "length_ok",
    "illegal_chars",
    "format_valid",
    "region",
    "region_supported",
    "plate_type",
    "plate_type_cn",
    "trust_score",
    "recognition_score",
    "detection_confidence",
    "issues",
    "warnings",
    "needs_review",
    "suggestion",
}
GOOD_Q = {"quality_score": 0.9, "issues": []}


def _ok_kwargs():
    """标准“正常通过”参数：recog .9 / det .8 / quality .9 / 合法检测框 → trust=0.89。"""
    return {
        "detection_confidence": 0.8,
        "recognition_score": 0.9,
        "quality": GOOD_Q,
        "detection": _det(conf=0.8),
    }


def _run(text, **overrides):
    kwargs = _ok_kwargs()
    kwargs.update(overrides)
    return validator.validate_plate(text, **kwargs)


@require_validator_defaults
class TestValidatePlate:
    """三态状态机：failed(红) / warning(黄) / success(绿) 与中文建议。"""

    # ── 正常成功 ──────────────────────────────────────────
    def test_success_normal(self):
        r = _run("皖A12345")
        assert set(r) == RESULT_KEYS
        assert r["status"] == "success" and r["level"] == "green"
        assert r["needs_review"] is False
        assert r["trust_score"] == pytest.approx(0.89, abs=1e-9)
        assert r["recognition_score"] == pytest.approx(0.9)
        assert r["detection_confidence"] == pytest.approx(0.8)
        assert r["is_empty"] is False and r["length_ok"] is True and r["format_valid"] is True
        assert r["illegal_chars"] == []
        assert r["region"] == "mainland" and r["region_supported"] is True
        assert r["plate_type"] == "7 位普通车牌"
        assert r["issues"] == [] and r["warnings"] == []
        assert "可直接使用" in r["suggestion"] and "启发式" in r["suggestion"]

    def test_success_new_energy(self):
        """绿色新能源牌 + 8 位字符（D/F 规则合法）→ success（8 位须有绿色证据，见下）。"""
        green = _solid_plate((60, 170, 70))
        r = _run("皖AD12345", plate_bgr=green)
        assert r["status"] == "success"
        assert r["region"] == "mainland" and r["region_supported"] is True
        assert r["plate_type"] == "新能源绿牌"
        assert r["format_valid"] is True and r["length_ok"] is True
        assert r["trust_score"] == pytest.approx(0.89, abs=1e-9)
        assert r["issues"] == [] and r["warnings"] == []

    def test_non_green_8_char_rejected(self):
        """8 位新能源必须有绿色证据：无颜色图 / 蓝牌 / 灰牌 8 位一律 warning 且 format_valid=False。"""
        blue = _solid_plate((200, 60, 30))
        gray = _solid_plate((128, 128, 128))
        for text in ("皖AD12345", "皖A12345D"):
            for extra in ({}, {"plate_bgr": blue}, {"plate_bgr": gray}, {"hint": "mainland"}):
                r = _run(text, **extra)
                tag = f"{text} {extra.keys()}"
                assert r["status"] == "warning", tag
                assert r["format_valid"] is False, tag
                assert r["region"] == "mainland" and r["plate_type"] == "8 位新能源车牌", tag
                assert r["trust_score"] == pytest.approx(0.79, abs=1e-9), tag  # .54+.16+0+.09
                assert any("8 位新能源号牌仅接受绿色新能源车牌" in s for s in r["warnings"]), tag
                assert any("车牌格式校验未通过" in s for s in r["warnings"]), tag
                assert "不符合车牌格式" in r["suggestion"], tag
                assert r["needs_review"] is True, tag

    def test_lowercase_and_separators_normalized(self):
        """小写/间隔号规范化后按合法文本处理（不规范字符不罚分）。"""
        r = _run("皖a·12345")
        assert r["status"] == "success"
        assert r["trust_score"] == pytest.approx(0.89, abs=1e-9)
        assert r["format_valid"] is True and r["illegal_chars"] == []
        assert r["issues"] == [] and r["warnings"] == []

    def test_trailing_whitespace_newline_normalized(self):
        for text in ("皖A12345\n", "皖A12345  ", " 皖A12345 "):
            r = _run(text)
            assert r["status"] == "success", text
            assert r["trust_score"] == pytest.approx(0.89, abs=1e-9)

    def test_detection_optional_when_conf_given(self):
        r = _run("皖A12345", detection=None)
        assert r["status"] == "success"
        assert r["trust_score"] == pytest.approx(0.89, abs=1e-9)
        assert r["warnings"] == []

    # ── failed（红） ──────────────────────────────────────
    @pytest.mark.parametrize("text", ["", "   ", "---", None, "!@#"])
    def test_failed_empty_text(self, text):
        r = _run(text, detection_confidence=0.9, detection=_det(conf=0.9))
        assert r["status"] == "failed" and r["level"] == "red"
        assert r["is_empty"] is True and r["needs_review"] is True
        assert any("车牌" in s for s in r["issues"])
        assert r["issues"][0].startswith("车牌识别结果")
        assert r["trust_score"] == pytest.approx(0.85, abs=1e-9)  # .54+.18+.04+.09
        assert "未识别到有效车牌" in r["suggestion"] and "人工录入" in r["suggestion"]

    def test_failed_empty_issues_exact(self):
        r = _run("")
        assert r["issues"] == ["车牌识别结果为空（未识别到有效车牌文本）"]
        r = _run("!@#")
        assert r["issues"] == ["车牌识别结果不含有效字符（规范化后为 '!@#'）"]

    @pytest.mark.parametrize("bbox", [None, [1, 2, 3], [200, 160, 100, 100], "bad", [100, 100, 100, 160]])
    def test_failed_invalid_or_missing_bbox(self, bbox):
        r = _run("皖A12345", detection={"bbox": bbox, "keypoints": KPS, "confidence": 0.9}, detection_confidence=0.9)
        assert r["status"] == "failed" and r["level"] == "red"
        assert r["needs_review"] is True
        assert len(r["issues"]) == 1 and "未检测到" in r["issues"][0]
        assert r["trust_score"] == pytest.approx(0.91, abs=1e-9)  # .54+.18+.1+.09
        assert "未检测到车牌" in r["suggestion"] and "人工录入" in r["suggestion"]

    def test_failed_bbox_omitted_key(self):
        det = {"keypoints": KPS, "confidence": 0.9, "image_shape": SHAPE}  # 没有 bbox 键
        r = _run("皖A12345", detection=det, detection_confidence=0.9)
        assert r["status"] == "failed"
        assert r["issues"] == ["未检测到车牌（检测结果中 bbox 为空）"]

    def test_failed_issue_texts(self):
        r = _run("皖A12345", detection={"bbox": None}, detection_confidence=0.9)
        assert r["issues"] == ["未检测到车牌（检测结果中 bbox 为空）"]
        r = _run("皖A12345", detection={"bbox": [1, 2, 3]}, detection_confidence=0.9)
        assert r["issues"] == ["未检测到有效车牌框（bbox 坐标无效：[1, 2, 3]）"]
        r = _run("皖A12345", detection={"bbox": [200, 160, 100, 100]}, detection_confidence=0.9)
        assert r["issues"] == ["未检测到有效车牌框（bbox 坐标无效：[200, 160, 100, 100]）"]

    # ── warning（黄）：格式/地区/分数 ─────────────────────
    def test_warning_format_invalid_nev_suffix(self):
        r = _run("粤B123456", detection_confidence=0.9, detection=_det(conf=0.9))
        assert r["status"] == "warning" and r["level"] == "yellow"
        assert r["needs_review"] is True
        assert r["region"] == "mainland" and r["region_supported"] is True
        assert r["format_valid"] is False and r["illegal_chars"] == []
        assert r["length_ok"] is True
        assert r["plate_type"] == "8 位新能源车牌"
        assert r["trust_score"] == pytest.approx(0.81, abs=1e-9)  # .54+.18+0+.09
        assert r["issues"] == []
        assert r["warnings"] == [
            "车牌格式校验未通过：8 位新能源号牌第 3 位或末位必须为 D/F（纯电/混动标识），当前均不是"
        ]
        assert "不符合车牌格式" in r["suggestion"] and "人工核对" in r["suggestion"]

    def test_warning_format_invalid_length(self):
        r = _run("皖A1234", detection_confidence=0.9, detection=_det(conf=0.9))
        assert r["status"] == "warning"
        assert r["format_valid"] is False and r["length_ok"] is False
        assert r["trust_score"] == pytest.approx(0.81, abs=1e-9)
        assert r["warnings"] == [
            "车牌格式校验未通过：长度 6 位，不符合中国大陆号牌 7 位（普通）或 8 位（新能源）"
        ]

    def test_warning_illegal_chars(self):
        r = _run("皖A12#45", detection_confidence=0.9, detection=_det(conf=0.9))
        assert r["status"] == "warning"
        assert r["format_valid"] is False
        assert r["illegal_chars"] == ["#"]
        assert r["length_ok"] is True
        assert r["trust_score"] == pytest.approx(0.81, abs=1e-9)  # .54+.18+0+.09
        assert r["warnings"] == [
            "车牌格式校验未通过：格式不符：第 5 位 '#' 应为字母或数字（不含 I、O）"
        ]
        assert "不符合车牌格式" in r["suggestion"]

    def test_warning_illegal_letter_I(self):
        r = _run("皖A12I45", detection_confidence=0.9, detection=_det(conf=0.9))
        assert r["status"] == "warning"
        assert r["illegal_chars"] == ["I"]
        assert r["trust_score"] == pytest.approx(0.81, abs=1e-9)  # .54+.18+0+.09
        assert r["warnings"] == [
            "车牌格式校验未通过：格式不符：第 5 位 'I' 应为字母或数字（不含 I、O）"
        ]

    def test_warning_hk_macau_unsupported(self):
        r = validator.validate_plate(
            "MP2622", recognition_score=0.95, detection_confidence=0.9, quality=GOOD_Q, detection=_det()
        )
        assert r["status"] == "warning" and r["level"] == "yellow"
        assert r["needs_review"] is True
        assert r["region"] == "macau" and r["region_supported"] is False
        assert r["plate_type"] == "澳门车牌"
        assert r["trust_score"] == pytest.approx(0.88, abs=1e-9)  # .57+.18+.04+.09
        assert r["issues"] == ["地区不支持：澳门车牌（当前 LPRNet 字符集/训练域仅覆盖中国大陆车牌，待扩展）"]
        assert r["warnings"] == []
        assert "暂不支持自动识别" in r["suggestion"] and "人工核对" in r["suggestion"]

    def test_warning_hongkong_unsupported(self):
        r = validator.validate_plate(
            "AB1234", recognition_score=0.95, detection_confidence=0.9, quality=GOOD_Q, detection=_det()
        )
        assert r["status"] == "warning"
        assert r["region"] == "hongkong" and r["region_supported"] is False
        assert r["plate_type"] == "香港车牌"
        assert r["trust_score"] == pytest.approx(0.88, abs=1e-9)
        assert len(r["issues"]) == 1
        assert "地区不支持" in r["issues"][0] and "香港" in r["issues"][0] and "待扩展" in r["issues"][0]
        assert r["warnings"] == []
        assert "暂不支持自动识别" in r["suggestion"]

    def test_warning_foreign_unsupported(self):
        r = validator.validate_plate(
            "GIBEON", recognition_score=0.95, detection_confidence=0.9, quality=GOOD_Q, detection=_det()
        )
        assert r["status"] == "warning"
        assert r["region"] == "foreign" and r["region_supported"] is False
        assert r["plate_type"] == "外国车牌"
        assert r["illegal_chars"] == ["I", "O"]
        assert r["format_valid"] is False
        assert r["trust_score"] == pytest.approx(0.88, abs=1e-9)
        assert r["issues"] == ["地区不支持：外国车牌（当前仅支持中国大陆车牌，待扩展）"]
        assert r["warnings"] == ["识别文本含字符集外/非法字符：'I'、'O'"]
        assert "暂不支持自动识别" in r["suggestion"]

    def test_warning_special_plate_unsupported(self):
        r = validator.validate_plate(
            "使123456", recognition_score=0.95, detection_confidence=0.9, quality=GOOD_Q, detection=_det()
        )
        assert r["status"] == "warning"
        assert r["region"] == "mainland" and r["region_supported"] is False
        assert r["plate_type"] == "特殊车牌"
        assert r["trust_score"] == pytest.approx(0.88, abs=1e-9)
        assert len(r["issues"]) == 1
        assert "地区不支持" in r["issues"][0] and "特殊车牌" in r["issues"][0] and "待扩展" in r["issues"][0]
        assert any("字符集外/非法字符" in s for s in r["warnings"])
        assert "暂不支持自动识别" in r["suggestion"]

    def test_region_param_as_hint(self):
        """region 取 hongkong/macau/foreign/hk_macau 时作为地区提示（除非显式给 hint）。"""
        r = validator.validate_plate(
            "AB1234", region="hongkong", recognition_score=0.9, detection_confidence=0.9,
            quality=GOOD_Q, detection=_det(),
        )
        assert r["region"] == "hongkong" and r["status"] == "warning"
        r = validator.validate_plate(
            "MP-26-22", region="macau", recognition_score=0.9, detection_confidence=0.9,
            quality=GOOD_Q, detection=_det(),
        )
        assert r["region"] == "macau" and r["status"] == "warning"
        r = validator.validate_plate(
            "粤B123456", region="hk_macau", recognition_score=0.9, detection_confidence=0.9,
            quality=GOOD_Q, detection=_det(),
        )
        assert r["region"] == "mainland" and r["status"] == "warning"

    def test_geometry_problems_are_soft_warnings(self):
        """检测框/角点异常在整牌校验中降级为软预警（仍可正常识别 → warning 非 failed）。"""
        # 小框
        r = validator.validate_plate(
            "皖A12345", recognition_score=0.95, detection_confidence=0.9, quality=GOOD_Q,
            detection={"bbox": [100, 100, 104, 104], "keypoints": [[100, 100], [104, 100], [104, 104], [100, 104]],
                       "confidence": 0.9, "image_shape": SHAPE},
        )
        assert r["status"] == "warning" and r["issues"] == []
        assert r["trust_score"] == pytest.approx(0.94, abs=1e-9)  # .57+.18+.1+.09
        assert len(r["warnings"]) == 2
        assert any("检测框面积过小" in s for s in r["warnings"])
        assert any("四角点多边形面积过小" in s for s in r["warnings"])
        assert "画质或检测异常" in r["suggestion"]

        # 长宽比异常
        r = validator.validate_plate(
            "皖A12345", recognition_score=0.95, detection_confidence=0.9, quality=GOOD_Q,
            detection={"bbox": [100, 100, 900, 160], "keypoints": [[100, 160], [900, 160], [900, 100], [100, 100]],
                       "confidence": 0.9, "image_shape": SHAPE},
        )
        assert r["status"] == "warning" and r["trust_score"] == pytest.approx(0.94, abs=1e-9)
        assert any("检测框长宽比异常" in s for s in r["warnings"])

    # ── warning（黄）：分数阈值 ──────────────────────────
    def test_warning_detection_confidence_low(self):
        r = _run("皖A12345", recognition_score=0.95, detection_confidence=0.2,
                 detection=_det(conf=0.2), quality=GOOD_Q)
        assert r["status"] == "warning"
        assert r["trust_score"] == pytest.approx(0.80, abs=1e-9)  # 浮点 0.7999999999999999
        assert r["warnings"] == ["检测置信度低（0.20 < 预警阈值 0.30），检测结果可能不可靠"]
        assert "检测置信度偏低" in r["suggestion"]

    def test_warning_detection_confidence_borderline(self):
        """trust 恰好 0.80 且 det=0.20：不因浮点 0.7999999999999999 误报“低于成功阈值”。"""
        r = _run("皖A12345", recognition_score=0.95, detection_confidence=0.2,
                 detection=_det(conf=0.2), quality=GOOD_Q)
        assert not any("低于成功阈值" in s for s in r["warnings"])
        r = _run("皖A12345", recognition_score=0.95, detection_confidence=0.3,
                 detection=_det(conf=0.3), quality=GOOD_Q)
        assert r["status"] == "warning"
        assert r["trust_score"] == pytest.approx(0.82, abs=1e-9)  # .57+.06+.1+.09
        assert r["warnings"] == ["检测置信度偏低（0.30 < 0.35），建议复核"]
        assert "检测置信度偏低" in r["suggestion"]

    def test_warning_recog_low(self):
        r = _run("皖A12345", recognition_score=0.6, detection_confidence=0.9, detection=_det(conf=0.9))
        assert r["status"] == "warning"
        assert r["trust_score"] == pytest.approx(0.73, abs=1e-9)  # .36+.18+.1+.09
        assert r["warnings"] == [
            "识别置信度评分 0.60 低于预警阈值 0.65，识别结果可能不可靠",
            "可信度评分 0.73 低于成功阈值 0.80，建议人工复核",
        ]
        assert "可信度评分未达成功阈值" in r["suggestion"]

    def test_warning_trust_between_review_and_success(self):
        """0.55 ≤ trust < 0.80 且无其他告警：只报“低于成功阈值”。"""
        r = _run("皖A12345", recognition_score=0.7, detection_confidence=0.9, detection=_det(conf=0.9))
        assert r["status"] == "warning"
        assert r["trust_score"] == pytest.approx(0.79, abs=1e-9)  # .42+.18+.1+.09
        assert r["warnings"] == ["可信度评分 0.79 低于成功阈值 0.80，建议人工复核"]
        assert "可信度评分未达成功阈值" in r["suggestion"]

    def test_warning_trust_below_review(self):
        r = _run("皖A12345", recognition_score=0.3, detection_confidence=0.2,
                 detection=_det(conf=0.2), quality={"quality_score": 0.5, "issues": []})
        assert r["status"] == "warning"
        assert r["trust_score"] == pytest.approx(0.37, abs=1e-9)  # .18+.04+.1+.05
        assert r["warnings"] == [
            "检测置信度低（0.20 < 预警阈值 0.30），检测结果可能不可靠",
            "识别置信度评分 0.30 低于预警阈值 0.65，识别结果可能不可靠",
            "可信度评分 0.37 低于复核阈值 0.55，强烈建议人工复核",
        ]
        assert "可信度评分偏低" in r["suggestion"] and "强烈建议人工复核" in r["suggestion"]

    # ── 字符级置信度 / 画质预警 / 缺失分量 ───────────────
    def test_char_scores_low_char_warning(self):
        r = _run(
            "皖A12345",
            recognition_score=None,
            char_scores=[0.95, 0.95, 0.95, 0.95, 0.4, 0.95, 0.95],
            detection_confidence=0.9,
            detection=_det(conf=0.9),
        )
        assert r["status"] == "warning"
        assert r["recognition_score"] == pytest.approx(0.8714285714285716, abs=1e-9)
        assert r["trust_score"] == pytest.approx(0.8928571428571429, abs=1e-9)
        assert r["warnings"] == ["存在低置信度字符：第 5 位 '3'（0.40）（< 0.50），建议人工核对"]
        assert "部分字符置信度偏低" in r["suggestion"]

    def test_char_scores_all_low(self):
        r = _run("皖A12345", recognition_score=None, char_scores=[0.4] * 7,
                 detection_confidence=0.9, detection=_det(conf=0.9))
        assert r["status"] == "warning"
        assert r["recognition_score"] == pytest.approx(0.4, abs=1e-9)
        assert r["trust_score"] == pytest.approx(0.61, abs=1e-9)  # .24+.18+.1+.09
        assert any("识别置信度评分 0.40 低于预警阈值 0.65" in s for s in r["warnings"])
        assert any("存在低置信度字符" in s and "第 1 位 '皖'（0.40）" in s and "等 7 个" in s for s in r["warnings"])
        assert any("可信度评分 0.61 低于成功阈值 0.80" in s for s in r["warnings"])
        assert "可信度评分未达成功阈值" in r["suggestion"]

    def test_char_scores_length_mismatch_only_info(self):
        """字符置信度数量与文本长度不一致：仅追加参考提示，不触发黄灯（当前行为）。"""
        r = _run("皖A12345", recognition_score=None, char_scores=[0.9, 0.9],
                 detection_confidence=0.9, detection=_det(conf=0.9))
        assert r["status"] == "success"
        assert r["trust_score"] == pytest.approx(0.91, abs=1e-9)  # .54+.18+.1+.09
        assert r["warnings"] == ["字符置信度数量（2）与识别文本长度（7）不一致，仅供参考"]

    def test_quality_warnings_do_not_change_trust(self):
        r = _run(
            "皖A12345",
            recognition_score=0.95,
            detection_confidence=0.9,
            detection=_det(conf=0.9),
            quality={"quality_score": 0.6, "issues": ["图像偏暗（平均亮度 40.0 < 70）"]},
            plate_quality={"quality_score": 0.95, "issues": ["图像偏模糊（Laplacian 方差 30.0 < 100）"]},
        )
        assert r["status"] == "warning"
        assert r["trust_score"] == pytest.approx(0.91, abs=1e-9)  # .57+.18+.1+.06；plate_quality 不计分
        assert r["warnings"] == [
            "原车图画质：图像偏暗（平均亮度 40.0 < 70）",
            "矫正车牌画质：图像偏模糊（Laplacian 方差 30.0 < 100）",
        ]
        assert r["issues"] == []
        assert "画质或检测异常" in r["suggestion"]

    def test_missing_scores_and_quality(self):
        """缺检测置信度/识别置信度/质量分：按 0/0/0.7 计入并在 warnings 说明。"""
        r = validator.validate_plate("皖A12345", detection={"bbox": BBOX})
        assert r["status"] == "warning"
        assert r["trust_score"] == pytest.approx(0.17, abs=1e-9)  # 0+0+.1+.07
        assert r["recognition_score"] == 0.0 and r["detection_confidence"] is None
        assert r["warnings"] == [
            "缺少检测置信度（detection_confidence），按 0 计入可信度评分",
            "未提供四角点（keypoints），将回退为检测框四角",
            "缺少识别置信度评分（recognition_score/char_scores），按 0 计入可信度评分",
            "未提供原车图质量分（quality.quality_score），按默认 0.7 计入可信度评分",
            "可信度评分 0.17 低于复核阈值 0.55，强烈建议人工复核",
        ]
        assert "可信度评分偏低" in r["suggestion"]

    def test_missing_quality_only_is_nonblocking(self):
        """仅缺质量分：默认 0.7、追加说明，但本身不触发黄灯（仍可 success）。"""
        r = validator.validate_plate(
            "皖A12345", recognition_score=0.9, detection_confidence=0.8,
            detection=_det(conf=0.8),
        )
        assert r["status"] == "success"
        assert r["trust_score"] == pytest.approx(0.87, abs=1e-9)  # .54+.16+.1+.07
        assert r["warnings"] == ["未提供原车图质量分（quality.quality_score），按默认 0.7 计入可信度评分"]
        assert "可直接使用" in r["suggestion"]

    # ── plate_bgr 类别标签 ────────────────────────────────
    def test_plate_bgr_sets_plate_type_only(self):
        blue = _solid_plate((200, 60, 30))
        green = _solid_plate((60, 170, 70))
        r = _run("皖A12345", plate_bgr=blue)
        assert r["plate_type"] == "蓝牌" and r["plate_type_cn"] == "蓝牌"
        assert r["status"] == "success" and r["trust_score"] == pytest.approx(0.89, abs=1e-9)
        r = _run("皖A12345", plate_bgr=green)
        assert r["plate_type"] == "绿牌"
        r = _run("皖AD12345", plate_bgr=green)
        assert r["plate_type"] == "新能源绿牌"
        r = _run("皖AD12345")  # 无颜色图 → 退回长度/规则类型；无绿色证据 → 格式不符 warning
        assert r["plate_type"] == "8 位新能源车牌"
        assert r["status"] == "warning" and r["format_valid"] is False
        r = _run("皖A12345", plate_bgr=_solid_plate((128, 128, 128)))
        assert r["plate_type"] == "7 位普通车牌"
        # 8 位新能源仅绿色新能源牌接受：蓝牌 + 8 位 → warning / format_valid=False（trust .79）
        r = _run("皖AD12345", plate_bgr=blue)
        assert r["status"] == "warning" and r["plate_type"] == "8 位新能源车牌"
        assert r["format_valid"] is False
        assert r["trust_score"] == pytest.approx(0.79, abs=1e-9)  # .54+.16+0+.09
        # 绿底 + 8 位 D/F 规则非法：第二轮（M1）蓝/绿仅弱正向证据，文本格式非法时
        # 不再仅凭底色强行判大陆 → 地区 unknown（待人工复核），文本/格式仍按大陆规则校验
        r = _run("粤B123456", plate_bgr=green, detection_confidence=0.9, detection=_det(conf=0.9))
        assert r["status"] == "warning" and r["region"] == "unknown"
        assert r["plate_type"] == "未知" and r["format_valid"] is False
        assert any("地区未能确定" in i for i in r["issues"])
        assert r["trust_score"] == pytest.approx(0.85, abs=1e-9)

    def test_unsupported_region_hint_blocks_even_green_8_char(self):
        """港澳/外国 hint 下即使文本本身合法（含绿牌 8 位）也必须 warning（C7 假通过防线）。"""
        green = _solid_plate((60, 170, 70))
        cases = (
            ("foreign", "皖AD12345", "foreign"),
            ("foreign", "皖A12345", "foreign"),
            ("hongkong", "AB1234", "hongkong"),
            ("macau", "MP2622", "macau"),
            ("hk_macau", "MP-26-22", "macau"),
        )
        for hint, text, expect_region in cases:
            r = _run(text, hint=hint, plate_bgr=green, detection_confidence=0.9, detection=_det(conf=0.9))
            assert r["status"] == "warning", (hint, text)
            assert r["region"] == expect_region, (hint, text)
            assert r["region_supported"] is False and r["needs_review"] is True, (hint, text)
            assert any("地区不支持" in s for s in r["issues"]), (hint, text)
            assert "该地区/类型车牌暂不支持" in r["suggestion"], (hint, text)

    # ── 异常输入 ──────────────────────────────────────────
    def test_bad_hint(self):
        with pytest.raises(ValueError, match="不支持的 hint"):
            validator.validate_plate("皖A12345", hint="mars")

    def test_type_errors(self):
        with pytest.raises(TypeError, match="detection 必须为 dict 或 None"):
            validator.validate_plate("皖A12345", detection="oops")
        with pytest.raises(TypeError, match="plate_quality 必须为 dict 或 None"):
            validator.validate_plate("皖A12345", plate_quality="oops")
        with pytest.raises(TypeError, match="quality 必须为 dict 或 None"):
            validator.validate_plate("皖A12345", quality="oops")
        with pytest.raises(TypeError, match="plate_text 必须为 str 或 None"):
            validator.validate_plate(12345)  # type: ignore[arg-type]

    def test_invalid_scores_are_handled(self):
        # 检测置信度非法 → 按 0 计入
        r = _run("皖A12345", detection_confidence="abc", detection=_det(conf="abc"))
        assert r["status"] == "warning"
        assert r["trust_score"] == pytest.approx(0.73, abs=1e-9)  # .54+0+.1+.09
        assert r["warnings"][0] == "检测置信度无效（'abc'），按 0 计入可信度评分"
        assert any("低于成功阈值" in s for s in r["warnings"])
        # 识别置信度越界 → 截断到 [0,1] 并提示
        r = _run("皖A12345", recognition_score=1.5, detection_confidence=0.8, detection=_det(conf=0.8))
        assert r["status"] == "success"
        assert r["trust_score"] == pytest.approx(0.95, abs=1e-9)  # 1.0*.6+.16+.1+.09
        assert r["warnings"] == ["识别置信度评分 1.500 超出 [0,1]，已截断"]


@require_validator_defaults
class TestValidatePlateCropPassthrough:
    """裁剪图直通模式（source_mode="crop_passthrough"）：跳过检测校验、无检测分量。

    trust = 0.75*recog + 0.125*format + 0.125*quality（权重取自 config）。
    """

    DIRECT_WARN = (
        "裁剪图直通模式：跳过 YOLO 检测，检测置信度不计入可信度评分"
        "（权重已重归一为 识别 0.75 + 格式 0.125 + 画质 0.125）"
    )

    def test_weights_match_config(self):
        assert config.CROP_PASSTHROUGH_TRUST_WEIGHTS == {
            "recognition": 0.75,
            "format": 0.125,
            "quality": 0.125,
        }

    def test_normal_success(self):
        r = validator.validate_plate("皖A12345", recognition_score=0.9, quality=GOOD_Q,
                                     source_mode="crop_passthrough")
        assert set(r) == RESULT_KEYS
        assert r["status"] == "success" and r["level"] == "green"
        assert r["trust_score"] == pytest.approx(0.9125, abs=1e-9)  # .75*.9+.125+.125*.9
        assert r["detection_confidence"] is None
        assert r["issues"] == []
        assert r["warnings"] == [self.DIRECT_WARN]
        assert r["needs_review"] is False
        assert "可直接使用" in r["suggestion"]

    def test_no_quality_uses_default_and_stays_success(self):
        r = validator.validate_plate("皖A12345", recognition_score=0.9, source_mode="crop_passthrough")
        assert r["status"] == "success"
        assert r["trust_score"] == pytest.approx(0.8875, abs=1e-9)  # .675+.125+.0875
        assert r["warnings"] == [
            self.DIRECT_WARN,
            "未提供原车图质量分（quality.quality_score），按默认 0.7 计入可信度评分",
        ]

    def test_invalid_format_warning(self):
        r = validator.validate_plate("粤B123456", recognition_score=0.9, quality=GOOD_Q,
                                     source_mode="crop_passthrough")
        assert r["status"] == "warning" and r["region"] == "mainland"
        assert r["trust_score"] == pytest.approx(0.7875, abs=1e-9)  # .675+0+.1125
        assert len(r["warnings"]) == 3
        assert self.DIRECT_WARN in r["warnings"]
        assert any("D/F" in s for s in r["warnings"])
        assert any("可信度评分 0.79 低于成功阈值 0.80" in s for s in r["warnings"])
        assert "不符合车牌格式" in r["suggestion"]

    def test_unsupported_region_still_warning(self):
        r = validator.validate_plate("MP2622", recognition_score=0.9, quality=GOOD_Q,
                                     source_mode="crop_passthrough")
        assert r["status"] == "warning"
        assert r["region"] == "macau" and r["region_supported"] is False
        assert r["issues"] == ["地区不支持：澳门车牌（当前 LPRNet 字符集/训练域仅覆盖中国大陆车牌，待扩展）"]
        # .75*.9 + .125*.4 + .125*.9 = .675+.05+.1125
        assert r["trust_score"] == pytest.approx(0.8375, abs=1e-9)
        assert r["warnings"] == [self.DIRECT_WARN]
        assert "暂不支持自动识别" in r["suggestion"]

    def test_empty_text_failed(self):
        r = validator.validate_plate("", recognition_score=0.9, quality=GOOD_Q,
                                     source_mode="crop_passthrough")
        assert r["status"] == "failed" and r["level"] == "red"
        assert r["issues"] == ["车牌识别结果为空（未识别到有效车牌文本）"]
        assert r["trust_score"] == pytest.approx(0.8375, abs=1e-9)
        assert r["warnings"] == [self.DIRECT_WARN]
        assert "未识别到有效车牌" in r["suggestion"]

    def test_low_recog_warning(self):
        r = validator.validate_plate("皖A12345", recognition_score=0.6, quality=GOOD_Q,
                                     source_mode="crop_passthrough")
        assert r["status"] == "warning"
        assert r["trust_score"] == pytest.approx(0.6875, abs=1e-9)  # .45+.125+.1125
        assert r["warnings"] == [
            self.DIRECT_WARN,
            "识别置信度评分 0.60 低于预警阈值 0.65，识别结果可能不可靠",
            "可信度评分 0.69 低于成功阈值 0.80，建议人工复核",
        ]
        assert "可信度评分未达成功阈值" in r["suggestion"]

    def test_detection_argument_is_ignored(self):
        """直通模式完全跳过检测校验：传了非法 bbox 也不影响（不 failed、不告警）。"""
        r = validator.validate_plate(
            "皖A12345", recognition_score=0.9, quality=GOOD_Q,
            detection={"bbox": [1, 2, 3], "confidence": 0.05},
            detection_confidence=0.05,
            source_mode="crop_passthrough",
        )
        assert r["status"] == "success"
        assert r["trust_score"] == pytest.approx(0.9125, abs=1e-9)
        assert r["detection_confidence"] is None
        assert r["issues"] == []
        assert r["warnings"] == [self.DIRECT_WARN]

    def test_original_quality_issues_do_not_trigger(self):
        """原车图画质仅作非触发提示：高可信直通结果不再因"原车图画质"单独变黄（C1 6 张修复）。"""
        r = validator.validate_plate(
            "皖A12345", recognition_score=0.9,
            quality={"quality_score": 0.95, "issues": ["图像偏暗（平均亮度 40.0 < 70）"]},
            source_mode="crop_passthrough",
        )
        assert r["status"] == "success"
        # .75*.9 + .125*1 + .125*.95 = .675+.125+.11875
        assert r["trust_score"] == pytest.approx(0.91875, abs=1e-9)
        assert r["warnings"] == [self.DIRECT_WARN, "原车图画质：图像偏暗（平均亮度 40.0 < 70）"]
        assert "可直接使用" in r["suggestion"]
        # 矫正车牌画质（plate_quality）issues 仍触发黄灯
        r = validator.validate_plate(
            "皖A12345", recognition_score=0.9, quality=GOOD_Q,
            plate_quality={"quality_score": 0.5, "issues": ["图像偏模糊（拉普拉斯方差 50.0 < 100）"]},
            source_mode="crop_passthrough",
        )
        assert r["status"] == "warning"
        assert any("矫正车牌画质" in w for w in r["warnings"])
        assert "画质或检测异常" in r["suggestion"]

    def test_source_mode_normalization_and_errors(self):
        # 大小写/空白容错
        r = validator.validate_plate("皖A12345", recognition_score=0.9, quality=GOOD_Q,
                                     source_mode=" CROP_PASSTHROUGH ")
        assert r["status"] == "success" and r["trust_score"] == pytest.approx(0.9125, abs=1e-9)
        # 缺省/None → detected；未给检测置信度 → det 按 0 计：.6*.9 + 0 + .1*1 + .1*.9 = 0.73（黄）
        r = validator.validate_plate("皖A12345", recognition_score=0.9, quality=GOOD_Q, source_mode=None)
        assert r["status"] == "warning"
        assert r["trust_score"] == pytest.approx(0.73, abs=1e-9)
        assert any("缺少检测置信度" in s for s in r["warnings"])
        assert any("低于成功阈值 0.80" in s for s in r["warnings"])
        # 非法值
        with pytest.raises(ValueError, match="source_mode"):
            validator.validate_plate("皖A12345", source_mode="crop")
        # 结果中不包含 source_mode 字段（由 pipeline 记录）
        assert "source_mode" not in r


class TestTrustScoreFormula:
    """trust_score 公式独立校验（与 config 阈值无关）：检测模式 4 分量 / 直通模式 3 分量。"""

    def test_detected_mode_formula(self):
        r = _run("皖A12345", recognition_score=0.9, detection_confidence=0.8)
        # 0.60*0.9 + 0.20*0.8 + 0.10*1.0 + 0.10*0.9 = 0.89
        assert r["trust_score"] == pytest.approx(0.60 * 0.9 + 0.20 * 0.8 + 0.10 * 1.0 + 0.10 * 0.9, abs=1e-9)

    @pytest.mark.parametrize(
        "recog, det_conf, q, text, format_score",
        [
            (0.9, 0.8, 0.9, "皖A12345", 1.0),
            (0.7, 0.6, 0.8, "皖AD12345", 1.0),    # 8 位 + 绿色新能源牌 → 1.0
            (0.9, 0.9, 0.9, "皖A12345D", 0.0),    # 8 位但无绿色证据 → 0.0
            (0.95, 0.9, 0.9, "MP2622", 0.4),      # 澳门：地区不支持 → 0.4
            (0.95, 0.9, 0.9, "AB1234", 0.4),      # 香港：0.4
            (0.95, 0.9, 0.9, "GIBEON", 0.4),      # 外国：0.4
            (0.95, 0.9, 0.9, "使123456", 0.4),    # 特殊：0.4
            (0.9, 0.9, 0.9, "粤B123456", 0.0),    # 大陆格式非法：0.0
            (0.9, 0.9, 0.9, "皖A1234", 0.0),
            (0.9, 0.9, 0.9, "皖A12#45", 0.0),
            (0.9, 0.9, 0.9, "", 0.4),             # 空：未知地区 → 0.4
            (0.5, 0.4, 0.6, "皖A12345", 1.0),
            (0.0, 0.0, 0.0, "皖A12345", 1.0),
        ],
    )
    def test_detected_mode_values(self, recog, det_conf, q, text, format_score):
        kw = {}
        if text == "皖AD12345":  # 8 位新能源合法需绿色新能源牌证据 → format_score=1.0
            kw["plate_bgr"] = _solid_plate((60, 170, 70))
        r = validator.validate_plate(
            text, recognition_score=recog, detection_confidence=det_conf,
            quality={"quality_score": q, "issues": []}, detection=_det(conf=det_conf), **kw,
        )
        expected = 0.60 * recog + 0.20 * det_conf + 0.10 * format_score + 0.10 * q
        assert r["trust_score"] == pytest.approx(expected, abs=1e-9), f"{text!r}: {r}"

    def test_trust_boundary_080_is_success(self):
        """0.80 边界：浮点误差级 0.7999997（差 3e-7 < eps=1e-6）视为达到成功阈值 → success。"""
        r = _run("皖A12345", recognition_score=0.8499995, detection_confidence=0.5, detection=_det(conf=0.5))
        # .60*.8499995 + .20*.5 + .10*1 + .10*.9 = 0.7999997
        assert r["trust_score"] == pytest.approx(0.7999997, abs=1e-9)
        assert r["status"] == "success", r
        assert not any("低于成功阈值" in w for w in r["warnings"])
        assert "可直接使用" in r["suggestion"]
        # 真低于阈值（0.799994，差 6e-6 > eps）仍 warning
        r = _run("皖A12345", recognition_score=0.84999, detection_confidence=0.5, detection=_det(conf=0.5))
        # .60*.84999 + .20*.5 + .10*1 + .10*.9 = 0.799994
        assert r["trust_score"] == pytest.approx(0.799994, abs=1e-9)
        assert r["status"] == "warning", r
        assert any("低于成功阈值 0.80" in w for w in r["warnings"])
        assert "未达成功阈值" in r["suggestion"]

    @pytest.mark.parametrize(
        "recog, q, text, format_score",
        [
            (0.9, 0.9, "皖A12345", 1.0),
            (0.6, 0.9, "皖A12345", 1.0),
            (0.9, 0.9, "皖AD12345", 0.0),        # 8 位但无绿色证据 → 0.0
            (0.9, 0.9, "皖A12345D", 0.0),        # 8 位但无绿色证据 → 0.0
            (0.9, 0.9, "粤B123456", 0.0),
            (0.9, 0.9, "MP2622", 0.4),
            (0.95, 0.9, "AB1234", 0.4),
            (0.9, 0.9, "GIBEON", 0.4),
            (0.9, 0.9, "使123456", 0.4),
            (0.9, 0.9, "", 0.4),
            (0.5, 0.6, "皖A12345", 1.0),
            (0.0, 0.0, "皖A12345", 1.0),
        ],
    )
    def test_passthrough_mode_values(self, recog, q, text, format_score):
        r = validator.validate_plate(
            text, recognition_score=recog, quality={"quality_score": q, "issues": []},
            source_mode="crop_passthrough",
        )
        w = config.CROP_PASSTHROUGH_TRUST_WEIGHTS
        expected = w["recognition"] * recog + w["format"] * format_score + w["quality"] * q
        assert r["trust_score"] == pytest.approx(expected, abs=1e-9), f"{text!r}: {r}"
        assert r["detection_confidence"] is None

    def test_default_quality_and_missing_components(self):
        """缺省分量：det/recog 按 0，quality 默认 0.7；format 规则不变。"""
        r = validator.validate_plate("皖A12345", detection={"bbox": BBOX})
        expected = 0.60 * 0.0 + 0.20 * 0.0 + 0.10 * 1.0 + 0.10 * 0.7
        assert r["trust_score"] == pytest.approx(expected, abs=1e-9)
        r = validator.validate_plate("皖A12345", recognition_score=0.9, detection_confidence=0.8,
                                     detection=_det(conf=0.8))
        expected = 0.60 * 0.9 + 0.20 * 0.8 + 0.10 * 1.0 + 0.10 * 0.7
        assert r["trust_score"] == pytest.approx(expected, abs=1e-9)

    def test_weights_are_contract_values(self):
        """契约 §2 固定权重：0.6/0.2/0.1/0.1；直通 0.75/0.125/0.125。"""
        assert validator.TRUST_WEIGHTS == {"recognition": 0.6, "detection": 0.2, "format": 0.1, "quality": 0.1}
        assert config.CROP_PASSTHROUGH_TRUST_WEIGHTS == {"recognition": 0.75, "format": 0.125, "quality": 0.125}
        assert validator.FORMAT_SCORE_VALID == 1.0
        assert validator.FORMAT_SCORE_UNSUPPORTED == 0.4
        assert validator.FORMAT_SCORE_INVALID == 0.0
        assert validator.DEFAULT_QUALITY_SCORE == 0.7


# ══════════════════════════════════════════════════════════════
# 11. compare_correction
# ══════════════════════════════════════════════════════════════
class TestCompareCorrection:
    def test_unchanged(self):
        r = validator.compare_correction("皖A12345", "皖A12345")
        assert r == {
            "corrected": False,
            "before": "皖A12345",
            "after": "皖A12345",
            "changed_chars": 0,
            "note": "人工确认：修正文本与自动识别一致（规范化后无差异）",
        }

    def test_single_char_correction(self):
        r = validator.compare_correction("皖A12345", "皖A12346")
        assert r["corrected"] is True
        assert r["before"] == "皖A12345" and r["after"] == "皖A12346"
        assert r["changed_chars"] == 1
        assert r["note"] == "人工修正：共修改 1 个字符（皖A12345 → 皖A12346）"

    def test_deletion_and_substitution(self):
        assert validator.compare_correction("皖A12345", "皖A1234")["changed_chars"] == 1
        assert validator.compare_correction("皖A12345", "皖A12X45")["changed_chars"] == 1
        r = validator.compare_correction("皖A12345", "京B12345X")
        assert r["corrected"] is True and r["changed_chars"] == 3

    def test_normalized_equivalence_not_a_correction(self):
        # 空格/连字符/大小写差异不算修正
        for auto, corr in [
            ("皖A 12345", "皖A12345"),
            ("皖A-12345", "皖A12345"),
            ("ab-12", "AB12"),
            ("皖A12345", " 皖A12345 "),
            ("MP-26-22", "MP2622"),
        ]:
            r = validator.compare_correction(auto, corr)
            assert r["corrected"] is False, (auto, corr, r)
            assert r["changed_chars"] == 0
            assert r["before"] == r["after"] == region.normalize_text(auto)

    def test_empty_corrected_means_uncorrected(self):
        r = validator.compare_correction("皖A12345", "")
        assert r == {
            "corrected": False,
            "before": "皖A12345",
            "after": "皖A12345",
            "changed_chars": 0,
            "note": "人工修正文本为空，视为未修正",
        }

    def test_none_corrected_means_uncorrected(self):
        r = validator.compare_correction("皖A12345", None)
        assert r == {
            "corrected": False,
            "before": "皖A12345",
            "after": "皖A12345",
            "changed_chars": 0,
            "note": "未提供人工修正文本，视为未修正",
        }

    def test_empty_auto_text_filled_by_manual(self):
        r = validator.compare_correction("", "皖A12345")
        assert r["corrected"] is True
        assert r["before"] == "" and r["after"] == "皖A12345"
        assert r["changed_chars"] == 7
        assert r["note"] == "人工修正：共修改 7 个字符（空 → 皖A12345）"

    def test_auto_none_cases(self):
        r = validator.compare_correction(None, None)
        assert r == {
            "corrected": False,
            "before": "",
            "after": "",
            "changed_chars": 0,
            "note": "未提供人工修正文本，视为未修正",
        }
        r = validator.compare_correction(None, "皖A12345")
        assert r["corrected"] is True and r["before"] == "" and r["changed_chars"] == 7
        r = validator.compare_correction("皖A12345", None)
        assert r["corrected"] is False

    def test_type_errors(self):
        with pytest.raises(TypeError, match="auto_text 必须为 str 或 None"):
            validator.compare_correction(123, "x")  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="corrected_text 必须为 str 或 None"):
            validator.compare_correction("皖A12345", 123)  # type: ignore[arg-type]


# ════════════════════════════════════════════════════════════════════
# 9. TTA（测试时增强，§9.4）：候选择优纯函数 + 接口兼容性
# ════════════════════════════════════════════════════════════════════
class TestTTA:
    """TTA 候选择优规则与接口兼容性（不加载模型，纯函数/签名断言）。"""

    def test_constants(self):
        from src.recognizer import TTA_GAMMA, TTA_MARGIN

        assert TTA_GAMMA == 1.5
        assert TTA_MARGIN == 0.02

    def test_select_adopts_alt_only_when_clearly_higher(self):
        from src.recognizer import select_tta_candidate

        base = {"plate_text": "皖A12345", "confidence": 0.90}
        # 明显更高 → 采用备用候选
        alt = {"plate_text": "皖A12346", "confidence": 0.95}
        assert select_tta_candidate(base, alt) is alt
        # 恰好高出 margin（浮点边界 1e-9 容差）→ 视为未显著更高，保留基础候选
        assert select_tta_candidate(base, {"confidence": 0.92}) is base
        assert select_tta_candidate(base, {"confidence": 0.9199}) is base
        # 仅高出 1e-6 以上 → 采用
        assert select_tta_candidate(base, {"confidence": 0.920001})["confidence"] == 0.920001
        # 更低或相等 → 保留基础候选
        assert select_tta_candidate(base, {"confidence": 0.90}) is base
        assert select_tta_candidate(base, {"confidence": 0.50}) is base

    def test_select_none_and_missing_confidence(self):
        from src.recognizer import select_tta_candidate

        base = {"plate_text": "皖A12345", "confidence": 0.80}
        assert select_tta_candidate(base, None) is base
        # 备用缺 confidence → 按 0 处理，不替换
        assert select_tta_candidate(base, {"plate_text": "x"}) is base
        # 基础缺 confidence → 按 0 处理，备用正常即替换
        alt = {"plate_text": "x", "confidence": 0.5}
        assert select_tta_candidate({}, alt) is alt
        # 自定义 margin
        assert select_tta_candidate(base, {"confidence": 0.85}, margin=0.01)["confidence"] == 0.85

    def test_tta_usable_requires_different_valid_image(self):
        from src.recognizer import _tta_usable

        raw = np.zeros((140, 440, 3), dtype=np.uint8)
        eraw = np.full((140, 440, 3), 200, dtype=np.uint8)
        assert _tta_usable(None, raw) is False
        assert _tta_usable(raw, raw) is False
        assert _tta_usable(raw.copy(), raw) is False           # 同内容（直通/未增强）
        assert _tta_usable(eraw, raw) is True                  # 内容不同（确实增强过）
        assert _tta_usable(np.zeros((140, 440, 3), np.uint8), np.zeros((140, 200, 3), np.uint8)) is False
        assert _tta_usable([], raw) is False                   # type: ignore[arg-type]
        assert _tta_usable(np.zeros((0, 440, 3), np.uint8), np.zeros((0, 440, 3), np.uint8)) is False

    def test_recognize_signature_keeps_old_call_compatible(self):
        import inspect

        from src.recognizer import LPRRecognizer

        params = inspect.signature(LPRRecognizer.recognize).parameters
        assert "plate_bgr" in params
        assert "raw_bgr" in params and params["raw_bgr"].default is None
        # 位置参数顺序不变：旧调用 recognize(crop) / recognize(crop, raw) 均可用
        names = list(params)
        assert names[:2] == ["self", "plate_bgr"]
