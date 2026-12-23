"""E1 检测框质量校验单测与回归测试。"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.detection_quality import (  # noqa: E402
    bbox_iou,
    evaluate_detection_candidate,
    evaluate_detection_candidates,
    summarize_detection_quality,
)

slow = pytest.mark.slow


def _codes(result: dict) -> set[str]:
    return {r["code"] for r in result.get("reasons", [])}


class TestDetectionQualityRules:
    def test_v298_scan_box_rejected_by_boundary_and_area(self):
        res = evaluate_detection_candidate(
            {"bbox": [0, 391, 775, 617], "confidence": 0.6, "source": "recognition_scan"},
            (1080, 1920),
        )
        assert res["decision"] == "reject"
        assert res["score"] == 0.0
        assert {"scan_touches_border", "scan_area_out_of_range"} <= _codes(res)
        assert res["metrics"]["area_ratio"] == pytest.approx(0.0845, abs=1e-3)
        assert res["metrics"]["touch_left"] is True

    def test_v229_yolo_box_is_review_not_reject(self):
        res = evaluate_detection_candidate(
            {
                "bbox": [337.4448, 505.82, 425.9161, 538.4085],
                "confidence": 0.82,
                "source": "yolo_fast",
                "keypoints": [[337.4, 505.7], [425.4, 505.9], [425.7, 538.2], [337.7, 537.7]],
            },
            (1160, 720),
        )
        assert res["decision"] == "review"
        assert "low_area_margin" in _codes(res)
        assert res["metrics"]["area_ratio"] < 0.004

    def test_v265_highres_box_is_review_not_reject(self):
        res = evaluate_detection_candidate(
            {
                "bbox": [82.715, 219.309, 176.914, 241.359],
                "confidence": 0.789,
                "source": "high_res_960",
                "keypoints": [[83.6, 219.6], [173.7, 219.4], [175.4, 241.2], [85.4, 241.6]],
            },
            (303, 517),
        )
        assert res["decision"] == "review"
        assert "short_side" in _codes(res)
        assert res["metrics"]["min_side"] == pytest.approx(22.0, abs=0.5)

    def test_valid_foreign_scan_boxes_not_rejected(self):
        v272 = evaluate_detection_candidate(
            {"bbox": [167, 134, 269, 153], "confidence": 0.6, "source": "recognition_scan"},
            (225, 400),
        )
        v275 = evaluate_detection_candidate(
            {"bbox": [304, 168, 412, 188], "confidence": 0.6, "source": "recognition_scan"},
            (416, 555),
        )
        assert v272["decision"] != "reject"
        assert v275["decision"] != "reject"

    def test_tilted_plate_uses_quad_aspect_and_is_not_rejected(self):
        # 300x100 矩形旋转 35°：轴对齐框宽高比约 1.19，四边形长宽比 3.0
        import math

        th = math.radians(35)
        c, s = math.cos(th), math.sin(th)
        pts = [[0, 0], [300, 0], [300, 100], [0, 100]]
        rot = [[x * c - y * s, x * s + y * c] for x, y in pts]
        xs = [p[0] for p in rot]
        ys = [p[1] for p in rot]
        bbox = [min(xs) + 200, min(ys) + 200, max(xs) + 200, max(ys) + 200]
        kps = [[x + 200, y + 200] for x, y in rot]
        res = evaluate_detection_candidate(
            {"bbox": bbox, "confidence": 0.85, "source": "yolo_fast", "keypoints": kps},
            (1160, 720),
        )
        assert res["metrics"]["aspect_metric"] == "quad"
        assert res["decision"] != "reject"

    def test_single_edge_touch_yolo_is_not_rejected(self):
        res = evaluate_detection_candidate(
            {"bbox": [0, 385.8, 598.6, 682.1], "confidence": 0.9, "source": "yolo_fast"},
            (1160, 720),
        )
        assert res["decision"] == "review"
        assert "edge_touch_single" in _codes(res)
        assert "edge_clipped_multi" not in _codes(res)

    def test_high_area_yolo_box_is_review_not_reject(self):
        # 被误路由的裁剪图/近景框可能占图 >35%，E1 只提示不拒绝（路由由 E2 处理）
        res = evaluate_detection_candidate(
            {"bbox": [25, 35, 273, 164], "confidence": 0.85, "source": "yolo_fast"},
            (170, 310),
        )
        assert res["decision"] == "review"
        assert "high_area_margin" in _codes(res)
        assert "area_too_large" not in _codes(res)

    def test_hard_rule_cases(self):
        shape = (720, 1280)
        invalid = evaluate_detection_candidate({"bbox": [10, 10, 5, 50]}, shape)
        assert invalid["decision"] == "reject" and "invalid_bbox" in _codes(invalid)

        outside = evaluate_detection_candidate({"bbox": [-40, 100, 300, 180]}, shape)
        assert outside["decision"] == "reject" and "bbox_outside" in _codes(outside)

        multi_edge = evaluate_detection_candidate({"bbox": [0, 0, 300, 150]}, shape)
        assert multi_edge["decision"] == "reject" and "edge_clipped_multi" in _codes(multi_edge)

        tiny = evaluate_detection_candidate({"bbox": [10, 10, 30, 25]}, (1080, 4000))
        assert tiny["decision"] == "reject" and "area_too_small" in _codes(tiny)

        huge = evaluate_detection_candidate({"bbox": [10, 10, 1270, 710]}, shape)
        assert huge["decision"] == "reject" and "area_too_large" in _codes(huge)

        extreme = evaluate_detection_candidate({"bbox": [10, 10, 900, 30]}, shape)
        assert extreme["decision"] == "reject" and "aspect_extreme" in _codes(extreme)

        small_scan = evaluate_detection_candidate(
            {"bbox": [100, 100, 160, 120], "source": "recognition_scan"}, (1080, 1920)
        )
        assert small_scan["decision"] == "reject" and "scan_area_out_of_range" in _codes(small_scan)

        narrow_scan = evaluate_detection_candidate(
            {"bbox": [100, 100, 300, 300], "source": "recognition_scan"}, (1080, 1920)
        )
        assert narrow_scan["decision"] == "reject" and "scan_aspect_out_of_range" in _codes(narrow_scan)

    def test_candidates_keep_rejected_trace_and_prefer_yolo_over_scan_on_overlap(self):
        bbox = [300, 200, 600, 300]
        candidates = [
            {"bbox": bbox, "confidence": 0.6, "source": "recognition_scan", "scan_text": "X123"},
            {"bbox": bbox, "confidence": 0.8, "source": "yolo_fast"},
        ]
        traces, accepted = evaluate_detection_candidates(candidates, (1080, 1920))
        assert len(traces) == 2
        assert len(accepted) == 1
        assert accepted[0]["source"] == "yolo_fast"
        assert traces[0]["kept"] is False and traces[0]["duplicate_of"] == 1
        assert traces[0]["scan_text"] == "X123"
        assert traces[1]["selected"] is True
        summary = summarize_detection_quality(traces)
        assert summary["candidate_count"] == 2
        assert summary["selected_source"] == "yolo_fast"
        assert bbox_iou(bbox, bbox) == 1.0

    def test_scan_overlap_with_rejected_yolo_is_recorded(self):
        scan_box = [0, 10, 200, 90]
        yolo_box = [0, 0, 200, 80]
        traces, accepted = evaluate_detection_candidates(
            [
                {"bbox": scan_box, "confidence": 0.6, "source": "recognition_scan"},
                {"bbox": yolo_box, "confidence": 0.1, "source": "yolo_fast"},
            ],
            (1080, 1920),
        )
        # scan 自身贴边被拒，同时 trace 记录与已拒绝 YOLO 重叠
        assert traces[0]["decision"] == "reject"
        assert traces[1]["decision"] == "reject"
        assert "overlap_rejected_yolo" in _codes(traces[0])
        assert accepted == []


@slow
class TestDetectionQualityPipelineRegression:
    @pytest.fixture(scope="class")
    def pipeline(self):
        pytest.importorskip("ultralytics")
        pytest.importorskip("PIL")
        from src.pipeline import PlateRecognitionPipeline

        pipe = PlateRecognitionPipeline(device="auto", auto_warmup=True)
        yield pipe
        pipe.close()

    @staticmethod
    def _find_pipeline(name_prefix: str):
        for base in (ROOT / "dataset" / "vehicles" / "dev", ROOT / "dataset" / "vehicles"):
            matches = sorted(base.glob(f"{name_prefix}_*.jpg"))
            if matches:
                return matches[0]
        return None

    def test_v298_rejected_without_fake_plate(self, pipeline):
        path = self._find_pipeline("v298")
        if path is None:
            pytest.skip("缺少 v298 样本")
        res = pipeline.recognize_vehicle(str(path), return_images=False)
        assert res["status"] == "failed"
        assert res["plate_text"] == ""
        assert "G626" not in res["plate_text"]
        assert res["bbox"] is None
        assert "候选框几何质量不合格" in (res.get("error") or "")
        dq = res["detection_quality"]
        assert dq["decision"] == "reject" and dq["rejected_count"] == 1
        assert res["detection_candidates"], "被拒绝的原始候选必须保留在追溯记录中"
        cand = res["detection_candidates"][0]
        assert cand["source"] == "recognition_scan"
        assert cand["decision"] == "reject"
        assert {"scan_touches_border", "scan_area_out_of_range"} <= {r["code"] for r in cand["reasons"]}
        # 不再绑定某一次旧实现的固定坐标；关键契约是错误候选被 E1 拒绝、
        # 且没有任何错误候选被接受成自动识别结果。
        box = cand["metrics"]["bbox"]
        assert len(box) == 4 and box[2] > box[0] and box[3] > box[1]
        assert all(c.get("kept") is False and c.get("decision") == "reject" for c in res["detection_candidates"])

    def test_v295_scan_topk_finds_plate(self, pipeline):
        path = self._find_pipeline("v295")
        if path is None:
            pytest.skip("缺少 v295 样本")
        res = pipeline.recognize_vehicle(str(path), return_images=False)
        assert res["status"] != "failed"
        assert res["plate_text"] == "SB4650"
        assert res["bbox"] is not None
        scan = res.get("detection_scan") or {}
        assert scan.get("work_size") == [960, 540]
        assert scan.get("coarse_window_count", 0) > 0
        assert scan.get("fine_window_count", 0) > 0
        assert scan.get("ranked_candidates"), "候选 trace 必须保留原始排名与去重原因"
        cand = res["detection_candidates"][0]
        assert cand["source"] == "recognition_scan"
        assert cand.get("confidence") is None
        assert cand.get("scan_confidence") is not None

    def test_v138_v122_night_scan_candidates_keep_trace_without_fake_confidence(self, pipeline):
        for prefix in ("v138", "v122"):
            path = self._find_pipeline(prefix)
            if path is None:
                pytest.skip(f"缺少 {prefix} 样本")
            res = pipeline.recognize_vehicle(str(path), return_images=False)
            scan = res.get("detection_scan") or {}
            assert scan.get("work_size") == [960, 540]
            assert scan.get("coarse_window_count", 0) > 0
            assert scan.get("fine_window_count", 0) > 0
            assert scan.get("ranked_candidates")
            if prefix == "v122":
                assert res["status"] == "failed"
                assert res["plate_text"] == ""
                assert all(c.get("confidence") is None for c in res.get("detection_candidates", []))
            if prefix == "v138":
                assert res["plate_text"] == "MP2622"
            from PIL import Image

            for cand in res.get("detection_candidates", []):
                assert cand["source"] == "recognition_scan"
                assert cand.get("confidence") is None
                box = cand["metrics"]["bbox"]
                with Image.open(path) as im:
                    iw, ih = im.size
                assert 0 <= box[0] < box[2] <= iw
                assert 0 <= box[1] < box[3] <= ih

    def test_v229_kept_as_review_and_ocr_unchanged(self, pipeline):
        path = self._find_pipeline("v229")
        if path is None:
            pytest.skip("缺少 v229 样本")
        res = pipeline.recognize_vehicle(str(path), return_images=False)
        assert res["status"] != "failed"
        assert res["bbox"] is not None
        assert res["plate_text"] == "皖AFF945"
        assert res["detection_quality"]["decision"] == "review"
        assert res["detection_quality"]["rejected_count"] == 0
        assert any("面积偏小" in w for w in res["warnings"])
        cand = res["detection_candidates"][0]
        assert cand["kept"] is True and cand["decision"] == "review"
        assert "low_area_margin" in {r["code"] for r in cand["reasons"]}

    def test_v265_kept_as_review_and_bbox_preserved(self, pipeline):
        path = self._find_pipeline("v265")
        if path is None:
            pytest.skip("缺少 v265 样本")
        res = pipeline.recognize_vehicle(str(path), return_images=False)
        assert res["status"] != "failed"
        assert res["bbox"] is not None
        assert res["detection_quality"]["decision"] == "review"
        assert res["detection_quality"]["rejected_count"] == 0
        assert res["detection_fallback_mode"] == "high_res_960"
        assert res["detection_candidates"][0]["kept"] is True
        assert "short_side" in {r["code"] for r in res["detection_candidates"][0]["reasons"]}

    def test_normal_scan_and_edge_plates_not_rejected(self, pipeline):
        expected = {
            "v272": "TN21BC6225",
            "v275": "MH12MR0613",
            "v280": "G526JHD",
            "v075": "皖AR552Y",
        }
        for prefix, text in expected.items():
            path = self._find_pipeline(prefix)
            if path is None:
                pytest.skip(f"缺少 {prefix} 样本")
            res = pipeline.recognize_vehicle(str(path), return_images=False)
            assert res["status"] != "failed", f"{prefix} 不应被 E1 拒绝"
            assert res["bbox"] is not None
            assert res["plate_text"] == text, f"{prefix} 期望 {text}，实际 {res['plate_text']}"
            assert res["detection_quality"]["decision"] in ("accept", "review")
            assert res["detection_quality"]["rejected_count"] == 0