"""自动地区判定（底版样式证据）+ 8 位多识修复 的第二轮（H1/H2/H3/M1–M7）单元测试。

说明：本文件为纯单元测试，使用合成纯色/拼色图验证规则边界；真实样本回归见
dev210 与独立测试集 test90 的历史运行记录（阶段五/六汇总见 docs/phase6_final_report.md）。
"""

from __future__ import annotations

import numpy as np

from src import plate_region as region
from src import plate_validator as validator

_STYLE_KEYS = {
    "style", "confidence", "reliable", "mainland_style", "brightness",
    "saturation", "highlight_ratio", "ratios", "conflict", "reason", "method",
}


def _solid(bgr, h=140, w=440) -> np.ndarray:
    return np.full((h, w, 3), bgr, dtype=np.uint8)


def _half(left_bgr, right_bgr, h=140, w=440) -> np.ndarray:
    img = _solid(left_bgr, h, w)
    img[:, w // 2 :] = right_bgr
    return img


def _det(conf=0.8):
    return {
        "bbox": [100, 100, 400, 220],
        "keypoints": [[100, 100], [400, 100], [400, 220], [100, 220]],
        "confidence": conf,
        "image_shape": (720, 1160),
    }


def _run(text, **overrides):
    kwargs = {
        "detection_confidence": 0.8,
        "recognition_score": 0.9,
        "quality": {"quality_score": 0.9, "issues": []},
        "detection": _det(conf=0.8),
    }
    kwargs.update(overrides)
    return validator.validate_plate(text, **kwargs)


BLUE = (200, 60, 30)        # BGR 蓝底
GREEN = (60, 170, 70)       # BGR 绿底
YELLOW = (30, 200, 230)     # BGR 黄底
WHITE = (240, 240, 240)     # BGR 白底（未过曝）
BLACK = (60, 60, 60)        # BGR 黑底（亮度正常）


class TestAssessPlateStyle:
    def test_blue_green_are_reliable_weak_positive(self):
        for bgr in (BLUE, GREEN):
            r = region.assess_plate_style(_solid(bgr))
            assert set(r) == _STYLE_KEYS
            assert r["style"] in ("blue", "green") and r["reliable"] is True
            assert r["mainland_style"] is True and r["conflict"] is False
            assert r["confidence"] >= 0.45 and r["method"] == "hsv_ratio_v2"
            assert r["reason"]

    def test_white_yellow_black_are_reliable_non_mainland(self):
        cases = ((WHITE, "white"), (YELLOW, "yellow"), (BLACK, "black"))
        for bgr, exp in cases:
            r = region.assess_plate_style(_solid(bgr))
            assert r["style"] == exp, (bgr, r)
            assert r["reliable"] is True and r["mainland_style"] is False
            assert r["confidence"] >= 0.45

    def test_overexposed_white_is_unreliable(self):
        r = region.assess_plate_style(_solid((255, 255, 255)))
        assert r["style"] == "overexposed" and r["reliable"] is False
        assert r["mainland_style"] is None and r["highlight_ratio"] >= 0.55

    def test_bright_green_not_mistaken_for_overexposed(self):
        # M2：高亮但饱和的绿色（V≈245 仍保持高饱和）不得判过曝，仍判绿底
        r = region.assess_plate_style(_solid((0, 245, 0)))
        assert r["style"] == "green" and r["reliable"] is True
        assert r["mainland_style"] is True

    def test_low_light_black_protected(self):
        r = region.assess_plate_style(_solid((10, 10, 10)))
        assert r["style"] == "low_light" and r["reliable"] is False
        assert r["mainland_style"] is None

    def test_night_blue_is_low_light_unreliable(self):
        # 夜间蓝底：V=35<40 但蓝色色度占比 >=0.60 → 采信色调但标记不可靠
        r = region.assess_plate_style(_solid((35, 5, 0)))
        assert r["style"] == "blue" and r["reliable"] is False
        assert r["mainland_style"] is None and r["brightness"] < 40

    def test_half_yellow_half_blue_is_conflict(self):
        r = region.assess_plate_style(_half(YELLOW, BLUE))
        assert r["style"] == "conflict" and r["conflict"] is True
        assert r["reliable"] is False and r["mainland_style"] is None

    def test_low_ratio_color_not_reliable(self):
        # 蓝 40% + 灰 60%（其余无色占比不突出）：主色占比 <0.45 → 不可靠、样式未知
        img = _solid((120, 120, 120))
        img[:, : int(img.shape[1] * 0.40)] = BLUE
        r = region.assess_plate_style(img)
        assert r["reliable"] is False and r["style"] == "unknown"

    def test_invalid_input_is_unknown(self):
        for bad in (None, np.zeros((0, 0, 3), np.uint8), np.zeros((4, 4, 3), np.uint8), "x"):
            r = region.assess_plate_style(bad)
            assert set(r) == _STYLE_KEYS
            assert r["style"] == "unknown" and r["reliable"] is False
            assert r["mainland_style"] is None and r["confidence"] == 0.0


class TestAutoRegionStyleOverride:
    def test_mainland_blue_valid_stays_mainland(self):
        r = _run("皖A12345", plate_bgr=_solid(BLUE))
        assert r["region"] == "mainland" and r["region_supported"] is True
        assert r["status"] == "success"

    def test_mainland_green_nev_stays_mainland(self):
        r = _run("皖AD12345", plate_bgr=_solid(GREEN))
        assert r["region"] == "mainland" and r["region_supported"] is True
        assert r["format_valid"] is True

    def test_mainland_yellow_valid_stays_mainland(self):
        r = _run("皖A12345", plate_bgr=_solid(YELLOW))
        assert r["region"] == "mainland" and r["region_supported"] is True

    def test_white_valid_mainland_text_is_conflict_unknown(self):
        """H2：白底 + 合法大陆文本 → 证据冲突 unknown；文本/格式不被破坏，省简称不报非法字符。"""
        r = _run("皖A12345", plate_bgr=_solid(WHITE))
        assert r["region"] == "unknown" and r["region_supported"] is False
        assert r["format_valid"] is True              # 字符识别/格式校验仍按大陆规则
        assert r["illegal_chars"] == []               # 不把合法省简称报为非法字符
        assert any("地区未能确定" in s for s in r["issues"])
        assert any("自动地区判定" in w and "证据冲突" in w for w in r["warnings"])
        assert r["plate_type"] == "未知"

    def test_black_valid_mainland_text_is_conflict_unknown(self):
        r = _run("皖A12345", plate_bgr=_solid(BLACK))
        assert r["region"] == "unknown" and r["format_valid"] is True
        assert r["illegal_chars"] == []

    def test_white_invalid_text_is_foreign(self):
        # 白底 + 非大陆文本（格式非法）→ 视觉与文本共同支持非大陆 → foreign
        r = _run("皖649A49", plate_bgr=_solid(WHITE))
        assert r["region"] == "foreign" and r["region_supported"] is False
        assert any("地区不支持" in s for s in r["issues"])
        # 省份简称本身不应被误报为字符集外字符（报的是位置非法的 '6'）
        assert "皖" not in r["illegal_chars"]

    def test_black_invalid_text_is_foreign(self):
        r = _run("DL49AB", plate_bgr=_solid(BLACK))
        assert r["region"] == "foreign"
        assert "皖" not in r["illegal_chars"]

    def test_blue_plate_with_invalid_mainland_like_text_is_unknown_not_mainland(self):
        # M1：蓝底只是弱证据，文本格式非法时不强行判大陆（境外蓝牌保护）
        r = _run("皖2125", plate_bgr=_solid(BLUE))
        assert r["region"] == "unknown" and r["region_supported"] is False
        # unknown 不修改原始识别文本（文本未变，格式校验仍按大陆规则给出 False）
        assert r["format_valid"] is False
        assert any("弱证据" in w for w in r["warnings"])

    def test_yellow_invalid_is_foreign(self):
        r = _run("皖8R86914E2", plate_bgr=_solid(YELLOW))
        assert r["region"] == "foreign"

    def test_conflict_color_valid_text_keeps_mainland_invalid_text_unknown(self):
        mixed = _solid(_half(YELLOW, BLUE))
        r = _run("皖A12345", plate_bgr=mixed)
        assert r["region"] == "mainland"
        r = _run("皖2125", plate_bgr=mixed)
        assert r["region"] == "unknown"

    def test_unknown_style_invalid_text_normal_brightness_is_foreign(self):
        r = _run("皖A1J", plate_bgr=_solid((120, 120, 120)))
        assert r["region"] == "foreign"

    def test_overexposed_makes_no_region_claim(self):
        r = _run("皖A12345", plate_bgr=_solid((255, 255, 255)))
        assert r["region"] == "mainland"
        r = _run("皖649A49", plate_bgr=_solid((255, 255, 255)))
        assert r["region"] == "mainland"              # 过曝不作证据

    def test_night_blue_plate_not_harmed(self):
        r = _run("皖A12345", plate_bgr=_solid((35, 5, 0)))
        assert r["region"] == "mainland" and r["region_supported"] is True

    def test_special_plates_not_removed_by_color_rule(self):
        for text in ("粤Z12345港", "皖A1234警", "皖A12345使", "使123456"):
            r = _run(text, plate_bgr=_solid(WHITE))
            assert r["region"] == "mainland" and r["plate_type"] == "特殊车牌", (text, r)
            assert r["region_supported"] is False  # 特殊车牌仍为待扩展（不因配色被改判境外/未知）

    def test_explicit_hint_is_never_overridden(self):
        r = _run("皖649A49", hint="mainland", plate_bgr=_solid(WHITE))
        assert r["region"] == "mainland" and r["region_supported"] is True
        r = _run("皖A12345", hint="foreign", plate_bgr=_solid(BLUE))
        assert r["region"] == "foreign"
        r = _run("皖A12345", region="hongkong", plate_bgr=_solid(WHITE))
        assert r["region"] == "hongkong"

    def test_warnings_use_natural_chinese_without_rule_ids(self):
        for text, bgr in (("皖A12345", WHITE), ("皖649A49", WHITE), ("皖2125", BLUE)):
            r = _run(text, plate_bgr=_solid(bgr))
            joined = "\n".join(r["warnings"])
            for token in ("auto_style", "hint:", "style_non_mainland", "format_invalid", "weak_positive"):
                assert token not in joined, (text, token, joined)

    def test_plate_style_passthrough_used_without_recomputing(self, monkeypatch):
        # M4：传入的 plate_style 被直接使用、不重复调用 assess_plate_style；
        # 旧调用不传时仍兼容（由 plate_bgr 现算）
        calls = []
        orig = validator.assess_plate_style
        monkeypatch.setattr(
            validator, "assess_plate_style", lambda img: (calls.append(1), orig(img))[1]
        )
        preset = {
            "style": "unknown", "confidence": 0.3, "reliable": False, "mainland_style": None,
            "brightness": 100.0, "saturation": 10.0, "highlight_ratio": 0.0,
            "ratios": {}, "conflict": False, "reason": "preset", "method": "hsv_ratio_v2",
        }
        r = _run("皖2125", plate_bgr=_solid(BLUE), plate_style=preset)
        assert r["region"] == "foreign"               # 若重算蓝底会得 unknown；说明用了透传样式
        assert calls == []                            # 透传时不再重复计算
        r2 = _run("皖2125", plate_bgr=_solid(BLUE))
        assert r2["region"] == "unknown"              # 旧调用兼容（自行计算）
        assert len(calls) == 1

    def test_return_keys_unchanged(self):
        base = _run("皖A12345")
        r = _run("皖649A49", plate_bgr=_solid(WHITE))
        assert set(r) == set(base)


class TestRegionDecisionTracking:
    """M6 复核修正：region_decision 由 validate_plate 实际判定路径带出，必须与返回 region 一致。"""

    def test_decision_matches_returned_region(self):
        cases = (
            ("皖A12345", BLUE, {}, "auto_text", "mainland", "mainland_normal_7"),
            ("皖A12345", WHITE, {}, "auto_style", "unknown", "auto_style_conflict:white+valid_text"),
            ("皖2125", BLUE, {}, "auto_style", "unknown", "auto_style_weak_positive:blue+invalid_text"),
            ("皖649A49", WHITE, {}, "auto_style", "foreign", "auto_style_non_mainland:white"),
            ("皖A12345", BLUE, {"hint": "foreign"}, "hint", "foreign", "hint:foreign"),
            ("皖A12345", WHITE, {"hint": "mainland"}, "hint", "mainland", "hint:mainland/mainland_normal_7"),
            ("", None, {}, "auto_text", "unknown", "unknown_empty"),
        )
        for text, bgr, ov, source, region, rule in cases:
            out = {}
            r = _run(text, plate_bgr=_solid(bgr) if bgr is not None else None,
                     region_decision_out=out, **ov)
            assert r["region"] == region, (text, r["region"])
            assert out["final_region"] == r["region"], (text, out)
            assert out["source"] == source and out["matched_rule"] == rule, (text, out)
            assert out["reason"]

    def test_decision_not_returned_in_fixed_keys(self):
        out = {}
        r = _run("皖A12345", plate_bgr=_solid(BLUE), region_decision_out=out)
        assert out and set(r) == set(_run("皖A12345"))

    def test_white_conflict_decision_text_region_and_reason(self):
        out = {}
        _run("皖A12345", plate_bgr=_solid(WHITE), region_decision_out=out)
        assert out["source"] == "auto_style" and out["text_region"] == "mainland"
        assert out["final_region"] == "unknown" and out["matched_rule"].startswith("auto_style_conflict:")


class TestPipelineRegionDecisionFallback:
    """失败/异常路径也必须生成完整 region_decision（source=unknown，final_region==region）。"""

    @staticmethod
    def _bare_pipe():
        from src.pipeline import PlateRecognitionPipeline

        return PlateRecognitionPipeline.__new__(PlateRecognitionPipeline)

    def test_finalize_failed_validator_exception_gets_unknown_decision(self, monkeypatch):
        import src.pipeline as pm

        def boom(*a, **k):
            raise RuntimeError("validator down")

        monkeypatch.setattr(pm, "validate_plate", boom)
        res = self._bare_pipe()._finalize_failed(pm._fail_result(), "识别失败测试")
        assert res["status"] == "failed"
        assert any("校验模块异常" in s for s in res["issues"])
        assert res["region_decision"] == {
            "source": "unknown",
            "text_region": None,
            "final_region": res["region"],
            "matched_rule": None,
            "reason": "校验模块未返回判定追踪信息",
        }
        assert res["region_decision"]["final_region"] == res["region"] == "unknown"

    def test_finalize_failed_validator_without_trace_gets_unknown_decision(self, monkeypatch):
        import src.pipeline as pm

        def no_trace_validate(*a, **k):
            # 模拟旧式/异常实现：返回 dict 但未写入 region_decision_out
            return {"region": "mainland", "region_supported": True, "plate_type": "7 位普通车牌",
                    "plate_type_cn": "7 位普通车牌", "format_valid": True, "trust_score": 0.8,
                    "suggestion": "ok", "issues": [], "warnings": []}

        monkeypatch.setattr(pm, "validate_plate", no_trace_validate)
        res = self._bare_pipe()._finalize_failed(pm._fail_result(), "识别失败测试")
        assert res["region"] == "mainland"
        assert res["region_decision"]["source"] == "unknown"
        assert res["region_decision"]["final_region"] == res["region"] == "mainland"
        assert res["region_decision"]["matched_rule"] is None

    def test_finalize_failed_normal_empty_text_has_decision(self):
        import src.pipeline as pm

        res = self._bare_pipe()._finalize_failed(pm._fail_result(), "未检测到车牌")
        rd = res["region_decision"]
        assert isinstance(rd, dict) and rd["final_region"] == res["region"] == "unknown"
        assert rd["matched_rule"] == "unknown_empty" and rd["source"] == "auto_text"

    def test_normal_path_validator_exception_still_has_complete_decision(self, monkeypatch):
        import src.pipeline as pm
        from src.config import RECTIFY_H, RECTIFY_W

        pipe = self._bare_pipe()
        img = np.full((RECTIFY_H, RECTIFY_W, 3), BLUE, dtype=np.uint8)
        pipe._loaded = True
        pipe._load_input = lambda x: (img, None)
        pipe._resolve_mode = lambda *a, **k: "none"

        class _FakeRecognizer:
            def recognize(self, cropped, raw_bgr=None):
                return {"plate_text": "皖A12345", "confidence": 0.9,
                        "char_confidences": [0.9] * 7, "recognition_time_ms": 1.0, "logits": None}

        pipe.recognizer = _FakeRecognizer()

        def boom(*a, **k):
            raise RuntimeError("validator down")

        monkeypatch.setattr(pm, "validate_plate", boom)
        res = pipe._recognize_vehicle_impl(
            img, plate_crop=True, save_prediction=False, return_images=False
        )
        assert res["plate_text"] == "皖A12345"
        assert res["raw_plate_text"] == "皖A12345"
        assert res["raw_char_confidences"] == [0.9] * 7
        assert res["status"] == "warning"
        rd = res["region_decision"]
        assert rd == {
            "source": "unknown",
            "text_region": None,
            "final_region": res["region"],
            "matched_rule": None,
            "reason": "校验模块未返回判定追踪信息",
        }
        assert rd["final_region"] == res["region"] == "unknown"
        assert any("车牌校验模块异常" in w for w in res["warnings"])

    @staticmethod
    def _pipe_with_fake_recognizer():
        from src.config import RECTIFY_H, RECTIFY_W

        pipe = TestPipelineRegionDecisionFallback._bare_pipe()
        img = np.full((RECTIFY_H, RECTIFY_W, 3), BLUE, dtype=np.uint8)
        pipe._loaded = True
        pipe._load_input = lambda x: (img, None)
        pipe._resolve_mode = lambda *a, **k: "none"

        class _FakeRecognizer:
            def recognize(self, cropped, raw_bgr=None):
                return {"plate_text": "皖A12345", "confidence": 0.9,
                        "char_confidences": [0.9] * 7, "recognition_time_ms": 1.0, "logits": None}

        pipe.recognizer = _FakeRecognizer()
        return pipe, img

    @staticmethod
    def _fake_ok_val():
        return {"status": "warning", "region": "mainland", "region_supported": True,
                "plate_type": "蓝牌", "plate_type_cn": "蓝牌", "format_valid": True,
                "trust_score": 0.8, "needs_review": False, "suggestion": "ok",
                "issues": [], "warnings": [], "recognition_score": 0.9}

    def test_normal_path_validator_success_without_trace_gets_unknown_decision(self, monkeypatch):
        import src.pipeline as pm

        pipe, img = self._pipe_with_fake_recognizer()

        def no_trace_validate(*a, **k):
            # 正常返回合法结果字典，但不向 region_decision_out 写入任何内容
            return self._fake_ok_val()

        monkeypatch.setattr(pm, "validate_plate", no_trace_validate)
        res = pipe._recognize_vehicle_impl(
            img, plate_crop=True, save_prediction=False, return_images=False
        )
        assert res["plate_text"] == "皖A12345"
        assert res["status"] == "warning"
        assert res["region"] == "mainland"
        rd = res["region_decision"]
        assert set(rd) == {"source", "text_region", "final_region", "matched_rule", "reason"}
        assert rd == {
            "source": "unknown",
            "text_region": None,
            "final_region": "mainland",
            "matched_rule": None,
            "reason": "校验模块未返回判定追踪信息",
        }
        assert rd["final_region"] == res["region"]

    def test_normal_path_incomplete_trace_falls_back_to_unknown_decision(self, monkeypatch):
        import src.pipeline as pm

        pipe, img = self._pipe_with_fake_recognizer()

        def partial_validate(*a, **k):
            out = k.get("region_decision_out")
            if isinstance(out, dict):
                out.update({"source": "auto_text", "matched_rule": "mainland_normal_7"})
            return self._fake_ok_val()

        monkeypatch.setattr(pm, "validate_plate", partial_validate)
        res = pipe._recognize_vehicle_impl(
            img, plate_crop=True, save_prediction=False, return_images=False
        )
        rd = res["region_decision"]
        assert set(rd) == {"source", "text_region", "final_region", "matched_rule", "reason"}
        assert rd == {
            "source": "unknown",
            "text_region": None,
            "final_region": "mainland",
            "matched_rule": None,
            "reason": "校验模块未返回判定追踪信息",
        }
        assert rd["final_region"] == res["region"] == "mainland"

    def test_finalize_failed_incomplete_trace_falls_back_to_unknown_decision(self, monkeypatch):
        import src.pipeline as pm

        def partial_validate(*a, **k):
            out = k.get("region_decision_out")
            if isinstance(out, dict):
                out.update({"source": "auto_text"})  # 非空但缺少其余必需字段
            val = self._fake_ok_val()
            val["status"] = "failed"
            return val

        monkeypatch.setattr(pm, "validate_plate", partial_validate)
        res = self._bare_pipe()._finalize_failed(pm._fail_result(), "识别失败测试")
        assert res["region"] == "mainland"
        assert res["region_decision"] == {
            "source": "unknown",
            "text_region": None,
            "final_region": "mainland",
            "matched_rule": None,
            "reason": "校验模块未返回判定追踪信息",
        }
        assert res["region_decision"]["final_region"] == res["region"]


class TestRepairOverlongMainlandText:
    def test_drop_lowest_confidence_inserted_char(self):
        r = region.repair_overlong_mainland_text("皖A3TY756", [1.0, 1.0, 0.62, 0.75, 1.0, 1.0, 1.0, 1.0])
        assert r is not None and r["text"] == "皖ATY756" and r["removed_index"] == 2
        assert r["removed_char"] == "3" and r["removed_confidence"] == 0.62
        assert r["original_text"] == "皖A3TY756" and r["reason"]
        r = region.repair_overlong_mainland_text("皖ABP090W", [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.86, 0.65])
        assert r is not None and r["text"] == "皖ABP090" and r["removed_index"] == 7

    def test_special_plates_never_repaired(self):
        # H1：粤Z…港、警/使/领等特殊车牌必须原样保留
        assert region.repair_overlong_mainland_text("粤Z12345港", [1.0] * 7 + [0.4]) is None
        assert region.repair_overlong_mainland_text("皖A12345警", [1.0] * 7 + [0.4]) is None
        assert region.repair_overlong_mainland_text("皖A1234领X", [1.0] * 7 + [0.4]) is None
        assert region.repair_overlong_mainland_text("WJ123456", [1.0] * 7 + [0.4]) is None

    def test_missing_or_bad_confidences_refused(self):
        # 不得回退为「删最右字符」或按最右候选默认
        assert region.repair_overlong_mainland_text("皖A3TY756", None) is None
        assert region.repair_overlong_mainland_text("皖A3TY756", [1.0] * 7) is None
        assert region.repair_overlong_mainland_text("皖A3TY756", [1.0] * 9) is None
        assert region.repair_overlong_mainland_text("皖A3TY756", [1.0] * 7 + ["x"]) is None
        assert region.repair_overlong_mainland_text("皖A3TY756", [1.0] * 7 + [1.5]) is None

    def test_valid_nev_and_normal_lengths_untouched(self):
        assert region.repair_overlong_mainland_text("皖AD12345", [0.1] * 8) is None
        assert region.repair_overlong_mainland_text("皖A12345", [0.1] * 7) is None
        assert region.repair_overlong_mainland_text("皖AY8L", [0.1] * 5) is None

    def test_min_confidence_threshold(self):
        # 最低字符级启发式置信度必须 <=0.85（dev210 校准；0.75 会损失 v240 大陆正确）
        assert region.repair_overlong_mainland_text(
            "皖A3TY756", [1.0, 1.0, 0.86, 0.95, 1.0, 1.0, 1.0, 1.0]) is None
        r = region.repair_overlong_mainland_text(
            "皖A3TY756", [1.0, 1.0, 0.85, 0.95, 1.0, 1.0, 1.0, 1.0])
        assert r is not None and r["text"] == "皖ATY756"

    def test_margin_between_lowest_and_second_candidate(self):
        # 两个合法删除候选：「皖AA12345」删 idx2 或 idx3 均合法
        assert region.repair_overlong_mainland_text(
            "皖AA12345", [1.0, 1.0, 0.60, 0.65, 1.0, 1.0, 1.0, 1.0]) is None   # 差距 0.05 < 0.10
        assert region.repair_overlong_mainland_text(
            "皖AA12345", [1.0, 1.0, 0.60, 0.60, 1.0, 1.0, 1.0, 1.0]) is None   # 并列
        r = region.repair_overlong_mainland_text(
            "皖AA12345", [1.0, 1.0, 0.60, 0.80, 1.0, 1.0, 1.0, 1.0])           # 差距 0.20
        assert r is not None and r["text"] == "皖A12345" and r["removed_index"] == 2

    def test_repaired_text_must_revalidate(self):
        # 修复后必为合法大陆 7 位普通号牌（含特殊字符/无候选时拒绝）
        assert region.repair_overlong_mainland_text("皖12#4567", [0.2] * 8) is None
        r = region.repair_overlong_mainland_text("皖A3TY756", [1.0, 1.0, 0.62, 0.75, 1.0, 1.0, 1.0, 1.0])
        assert r is not None and region.validate_region_format(r["text"], "mainland")["format_valid"] is True