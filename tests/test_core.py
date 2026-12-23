"""核心模块测试（lead）：config、透视变换、CTC 解码、识别器、检测器、Pipeline 端到端。

运行：
    .venv\\Scripts\\python.exe -m pytest tests/test_core.py -q
    .venv\\Scripts\\python.exe -m pytest tests/test_core.py -q -m "not slow"   # 跳过模型/端到端
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import BLANK_IDX, CHARS, NUM_CLASSES, RECTIFY_H, RECTIFY_W, YOLO_WEIGHTS, LPR_WEIGHTS  # noqa: E402
from src.perspective import (  # noqa: E402
    bbox_to_corners,
    rectify_plate,
    rectify_with_fallback,
    rectprior_quad,
    sort_corners,
    tilt_rect_trigger,
    validate_corners,
)
from src.recognizer import greedy_decode  # noqa: E402


# ══════════════════════════════════════════════════
# config / 字符映射
# ══════════════════════════════════════════════════
class TestConfig:
    def test_chars_order_and_size(self):
        assert len(CHARS) == 65
        assert NUM_CLASSES == 66
        assert BLANK_IDX == 65
        assert len(set(CHARS)) == 65
        # 前 10 位为数字 0-9
        assert "".join(CHARS[:10]) == "0123456789"
        # 字母 24 个：无 I、O
        letters = "".join(CHARS[10:34])
        assert len(letters) == 24
        assert "I" not in letters and "O" not in letters
        assert "A" in letters and "Z" in letters
        # 省份 31 个
        provinces = CHARS[34:]
        assert len(provinces) == 31
        for p in "云京冀吉宁川新晋桂沪津浙渝湘琼甘皖粤苏蒙西豫贵赣辽鄂闽陕青鲁黑":
            assert p in provinces

    def test_weights_exist(self):
        assert YOLO_WEIGHTS.is_file() and YOLO_WEIGHTS.stat().st_size > 1_000_000
        assert LPR_WEIGHTS.is_file() and LPR_WEIGHTS.stat().st_size > 1_000_000


# ══════════════════════════════════════════════════
# CTC 贪心解码（纯函数）
# ══════════════════════════════════════════════════
def _logits_from_frames(frames: list[list[int]], T: int = 23, C: int = NUM_CLASSES) -> np.ndarray:
    """frames：每帧 (字符下标, 概率)，其余类别均分剩余概率；返回 logits (T, C)。"""
    logits = np.full((T, C), -20.0, dtype=np.float32)
    for t in range(T):
        frame = frames[t] if t < len(frames) else []
        if not frame:
            logits[t, BLANK_IDX] = 20.0
            continue
        for idx, p in frame:
            logits[t, idx] = float(np.log(max(p, 1e-9)))
        rest = max(1e-6, (1.0 - sum(p for _, p in frame)) / (C - len(frame)))
        for j in range(C):
            if all(j != idx for idx, _ in frame):
                logits[t, j] = float(np.log(rest))
    return logits


class TestGreedyDecode:
    def test_basic_plate(self):
        # 构造 "京A12345" 的帧序列：京(34) A(10) 1(1) 2(2) 3(3) 4(4) 5(5)
        idxs = [CHARS.index(ch) for ch in "京A12345"]
        frames = [[(i, 0.9)] for i in idxs]
        out = greedy_decode(_logits_from_frames(frames))
        assert out["plate_text"] == "京A12345"
        assert out["char_confidences"] == pytest.approx([0.9] * 7, abs=1e-3)
        assert out["confidence"] == pytest.approx(0.9, abs=1e-3)
        assert out["frame_indices"] == [0, 1, 2, 3, 4, 5, 6]

    def test_collapse_repeats_and_blank(self):
        # A A blank A 1 1 blank blank 2 → A A 1 2（相邻重复折叠；blank 隔开的重复字符保留）
        A, one, two = CHARS.index("A"), CHARS.index("1"), CHARS.index("2")
        frames = [[(A, 0.9)], [(A, 0.8)], [], [(A, 0.7)], [(one, 0.85)], [(one, 0.8)], [], [], [(two, 0.95)]]
        out = greedy_decode(_logits_from_frames(frames))
        assert out["plate_text"] == "AA12"
        assert out["frame_indices"] == [0, 3, 4, 8]
        assert out["char_confidences"] == pytest.approx([0.9, 0.7, 0.85, 0.95], abs=1e-3)
        assert out["confidence"] == pytest.approx(np.mean([0.9, 0.7, 0.85, 0.95]), abs=1e-3)

    def test_all_blank(self):
        out = greedy_decode(_logits_from_frames([], T=23))
        assert out["plate_text"] == ""
        assert out["confidence"] == 0.0
        assert out["char_confidences"] == []
        assert out["frame_indices"] == []

    def test_accepts_torch_and_batched_shape(self):
        torch = pytest.importorskip("torch")
        idxs = [CHARS.index(ch) for ch in "粤B88888"]
        # 相邻重复字符（88888）在 CTC 中必须由 blank 帧隔开，否则会被折叠成一个 8
        frames = []
        for i in idxs:
            if frames and frames[-1] and frames[-1][0][0] == i:
                frames.append([])
            frames.append([(i, 0.9)])
        arr = _logits_from_frames(frames)
        out = greedy_decode(torch.from_numpy(arr)[None])  # (1, T, C)
        assert out["plate_text"] == "粤B88888"

    def test_invalid_shape_raises(self):
        with pytest.raises(ValueError):
            greedy_decode(np.zeros((23, 10), dtype=np.float32))
        with pytest.raises(ValueError):
            greedy_decode(np.zeros((2, 3, 4), dtype=np.float32))


# ══════════════════════════════════════════════════
# 角点排序 / 校验 / 透视矫正
# ══════════════════════════════════════════════════
class TestPerspective:
    def test_sort_corners_shuffled(self):
        tl, tr, br, bl = [10, 20], [200, 15], [210, 80], [5, 85]
        for perm in ([br, tl, bl, tr], [tr, bl, br, tl], [bl, br, tr, tl]):
            out = sort_corners(perm)
            assert out.shape == (4, 2)
            np.testing.assert_allclose(out, [tl, tr, br, bl], atol=1e-6)

    def test_validate_corners_ok(self):
        pts = [[50, 50], [300, 45], [310, 140], [40, 150]]
        res = validate_corners(pts, (720, 1280, 3))
        assert res["ok"] is True
        assert res["reasons"] == []

    def test_validate_corners_degenerate(self):
        pts = [[50, 50], [100, 50], [150, 50], [200, 50]]  # 共线
        res = validate_corners(pts, (720, 1280, 3))
        assert res["ok"] is False
        assert res["reasons"]

    def test_validate_corners_out_of_bounds(self):
        pts = [[-500, -400], [-10, -400], [-10, -300], [-500, -300]]
        res = validate_corners(pts, (720, 1280, 3))
        assert res["ok"] is False

    def test_rectify_plate_shape_and_content(self):
        # 合成一张倾斜的亮色"车牌"贴在深色背景上，矫正后应恢复 440×140
        canvas = np.full((720, 1280, 3), 30, dtype=np.uint8)
        plate = np.full((140, 440, 3), 200, dtype=np.uint8)
        plate[40:100, 60:380] = 60
        src = np.float32([[0, 0], [440, 0], [440, 140], [0, 140]])
        dst = np.float32([[300, 250], [780, 260], [800, 380], [280, 390]])
        M = cv2.getPerspectiveTransform(src, dst)
        warped = cv2.warpPerspective(plate, M, (1280, 720))
        mask = cv2.warpPerspective(np.full((140, 440), 255, np.uint8), M, (1280, 720))
        canvas[mask > 128] = warped[mask > 128]
        out = rectify_plate(canvas, dst.tolist())
        assert out.shape == (RECTIFY_H, RECTIFY_W, 3)
        assert out.dtype == np.uint8
        assert float(out.mean()) > 100  # 非空白/纯黑

    def test_rectify_plate_degenerate_raises(self):
        img = np.full((720, 1280, 3), 30, dtype=np.uint8)
        with pytest.raises(ValueError):
            rectify_plate(img, [[100, 100], [200, 100], [300, 100], [400, 100]])

    def test_rectify_with_fallback_bbox(self):
        canvas = np.full((720, 1280, 3), 30, dtype=np.uint8)
        plate = np.full((140, 440, 3), 200, dtype=np.uint8)
        plate[40:100, 60:380] = 60
        canvas[250:390, 300:740] = plate
        bbox = [300, 250, 740, 390]
        out, info = rectify_with_fallback(canvas, [[100, 250], [300, 250], [500, 250], [700, 250]], bbox=bbox)
        assert out.shape == (RECTIFY_H, RECTIFY_W, 3)
        assert info["method"] == "bbox_fallback"
        assert info["error"]

    def test_bbox_to_corners(self):
        np.testing.assert_allclose(bbox_to_corners([10, 20, 110, 60]),
                                   [[10, 20], [110, 20], [110, 60], [10, 60]], atol=1e-6)

    def test_sort_corners_rotation_30deg(self):
        """旋转 30°（> atan(h/w)≈18°）时仍应排成 [TL,TR,BR,BL]（旧 y 分组会错序）。"""
        base = np.float32([[0, 0], [300, 0], [300, 100], [0, 100]])
        c = np.float32([150, 50])
        th = np.radians(30.0)
        rot = np.float32([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        expected = (base - c) @ rot.T + c
        shuffled = expected[[2, 0, 3, 1]]
        got = sort_corners(shuffled)
        np.testing.assert_allclose(got, expected, atol=1e-3)

    def test_rectprior_quad_rebuilds_collapsed_height(self):
        """短边塌缩的倾斜关键点：重建后长宽比回到 ~2.5、面积明显增大、顺序为 TL,TR,BR,BL。"""
        kp = [[100, 200], [300, 200], [298, 238], [102, 238]]  # |v|/|u| ≈ 0.19
        assert tilt_rect_trigger(kp) is not None
        q = rectprior_quad(kp, ratio=2.5, sx=1.04)
        assert q is not None and q.shape == (4, 2)
        w = float(np.linalg.norm(q[1] - q[0]))
        h = float(np.linalg.norm(q[3] - q[0]))
        assert 2.3 <= w / h <= 2.8
        assert w * h > 200.0 * 38.0 * 1.5
        assert q[0, 1] < q[3, 1] and q[0, 0] < q[1, 0]

    def test_rectprior_quad_invalid_returns_none(self):
        assert rectprior_quad(None) is None
        assert rectprior_quad([[0, 0], [1, 1]]) is None

    def test_tilt_rect_trigger_normal_vs_tilted(self):
        normal = [[0, 0], [200, 0], [200, 70], [0, 70]]
        assert tilt_rect_trigger(normal) is None
        collapsed = [[100, 200], [300, 200], [298, 238], [102, 238]]
        reason = tilt_rect_trigger(collapsed)
        assert reason is not None and "v/u" in reason
        # 旋转 30°：高度方向角偏离 90°，应触发
        th = np.radians(30.0)
        rot = np.float32([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        tilted = np.float32([[0, 0], [300, 0], [300, 100], [0, 100]]) @ rot.T
        assert tilt_rect_trigger(tilted) is not None


# ══════════════════════════════════════════════════
# 识别器（需要 torch + 权重）
# ══════════════════════════════════════════════════
slow = pytest.mark.slow


@slow
class TestRecognizer:
    @pytest.fixture(scope="class")
    def recognizer(self):
        torch = pytest.importorskip("torch")
        from src.recognizer import LPRRecognizer
        rec = LPRRecognizer(device="auto")
        rec.load()
        yield rec
        del rec

    def test_load_all_weights_matched(self, recognizer):
        info = recognizer.load_info
        assert info["missing_keys"] == []
        # LPRNet state_dict 共 66 个张量键（含 backbone/head 各层），全部匹配
        assert info["matched_keys"] >= 60
        assert info["num_classes"] == 66

    def test_infer_shape_and_range(self, recognizer):
        plate = np.full((140, 440, 3), 128, dtype=np.uint8)
        logits = recognizer.infer(plate)
        assert logits.shape == (23, NUM_CLASSES)
        assert np.isfinite(logits).all()

    def test_intl_ctc_decode_supports_letters_i_and_o(self):
        """非大陆字符集包含 I/O，且 CTC 去重/去 blank 与大陆解码共用同一实现。"""
        import numpy as np
        from src.config import INTL_BLANK_IDX, INTL_CHARS
        from src.recognizer import greedy_decode

        logits = np.zeros((4, len(INTL_CHARS) + 1), dtype=np.float32)
        logits[0, INTL_CHARS.index("I")] = 12.0
        logits[1, INTL_CHARS.index("O")] = 12.0
        logits[2, INTL_BLANK_IDX] = 12.0
        logits[3, INTL_CHARS.index("5")] = 12.0
        out = greedy_decode(logits, chars=INTL_CHARS)
        assert out["plate_text"] == "IO5"
        assert len(out["char_confidences"]) == 3

    def test_recognize_and_decode(self, recognizer):
        plate = np.full((140, 440, 3), 128, dtype=np.uint8)
        out = recognizer.recognize(plate)
        assert isinstance(out["plate_text"], str)
        assert 0.0 <= out["confidence"] <= 1.0
        assert len(out["char_confidences"]) == len(out["plate_text"])
        assert out["recognition_time_ms"] > 0
        dec = recognizer.decode(out["logits"])
        assert dec["plate_text"] == out["plate_text"]

    def test_preprocess_contract(self):
        torch = pytest.importorskip("torch")
        from src.recognizer import preprocess_for_lprnet
        plate = np.zeros((140, 440, 3), dtype=np.uint8)
        plate[..., 0] = 255  # B 通道（OpenCV BGR 约定）
        # 默认 rgb：输入按 BGR 解释并转 RGB，B 落到张量通道 2
        t = preprocess_for_lprnet(plate)
        assert tuple(t.shape) == (1, 3, 24, 94)
        assert float(t.max()) == 1.0 and float(t.min()) == 0.0
        assert float(t[0, 2].mean()) == 1.0  # BGR→RGB 后 B 在通道 2
        # 显式 bgr（消融对照）：不做通道转换，B 留在通道 0
        t_bgr = preprocess_for_lprnet(plate, channel_order="bgr")
        assert float(t_bgr[0, 0].mean()) == 1.0
        with pytest.raises(ValueError):
            preprocess_for_lprnet(None)
        with pytest.raises(ValueError):
            preprocess_for_lprnet(plate, channel_order="xyz")


# ══════════════════════════════════════════════════
# 检测器（需要 ultralytics + 权重）
# ══════════════════════════════════════════════════
@slow
class TestDetector:
    @pytest.fixture(scope="class")
    def detector(self):
        pytest.importorskip("ultralytics")
        from src.detector import PlateDetector
        det = PlateDetector(device="auto")
        det.load()
        yield det

    def test_kpt_shape_is_4x3(self, detector):
        assert detector.load_info["kpt_shape"] == [4, 3]

    def test_detect_on_dataset_sample(self, detector):
        samples = sorted((ROOT / "dataset" / "vehicles" / "dev").glob("*.jpg"))
        if not samples:
            pytest.skip("未找到 dataset/vehicles/dev 样本")
        img = cv2.imdecode(np.fromfile(str(samples[0]), np.uint8), cv2.IMREAD_COLOR)
        res = detector.detect(img)
        assert res["elapsed_ms"] > 0
        assert isinstance(res["detections"], list) and len(res["detections"]) >= 1
        det = res["detections"][0]
        x1, y1, x2, y2 = det["bbox"]
        assert x2 > x1 and y2 > y1
        assert det["confidence"] > 0
        assert det["keypoints"] is not None and len(det["keypoints"]) == 4
        assert det["raw_keypoints"] is not None
        # 角点应在图像范围内
        h, w = img.shape[:2]
        for x, y in det["keypoints"]:
            assert -20 <= x <= w + 20 and -20 <= y <= h + 20

    def test_detect_blank_image_no_crash(self, detector):
        img = np.full((720, 1280, 3), 30, dtype=np.uint8)
        res = detector.detect(img)
        assert isinstance(res["detections"], list)


# ══════════════════════════════════════════════════
# Pipeline 端到端（需要全部模型/创新模块/数据集）
# ══════════════════════════════════════════════════
@slow
class TestPipeline:
    @pytest.fixture(scope="class")
    def pipeline(self):
        pytest.importorskip("ultralytics")
        pytest.importorskip("PIL")
        from src.pipeline import PlateRecognitionPipeline
        pipe = PlateRecognitionPipeline(device="auto", auto_warmup=True)
        yield pipe
        pipe.close()

    def test_result_contract_keys(self, pipeline):
        samples = sorted((ROOT / "dataset" / "vehicles" / "dev").glob("*.jpg"))
        if not samples:
            pytest.skip("未找到 dataset/vehicles/dev 样本")
        res = pipeline.recognize_vehicle(str(samples[0]))
        expected = {
            "image_path", "original_image", "bbox", "keypoints", "rectified_image",
            "cropped_plate", "enhanced_image", "plate_text", "confidence",
            "char_confidences", "detection_confidence", "trust_score", "status",
            "region", "region_supported", "plate_type", "format_valid", "issues",
            "warnings", "needs_review", "quality", "plate_quality", "enhancement",
            "enhancement_mode", "detection_time_ms", "perspective_time_ms",
            "enhancement_time_ms", "recognition_time_ms", "quality_time_ms",
            "total_inference_time_ms", "detections", "region_hint", "error", "saved_paths",
        }
        missing = expected - set(res.keys())
        assert not missing, f"缺少字段：{missing}"
        assert res["original_image"] is not None
        assert res["rectified_image"].shape == (RECTIFY_H, RECTIFY_W, 3)
        assert res["cropped_plate"].shape == (RECTIFY_H, RECTIFY_W, 3)
        assert res["status"] in ("success", "warning", "failed")
        assert res["region"] in ("mainland", "hongkong", "macau", "foreign", "unknown")
        assert 0.0 <= res["trust_score"] <= 1.0
        assert 0.0 <= res["confidence"] <= 1.0
        total = (res["detection_time_ms"] + res["perspective_time_ms"]
                 + res["enhancement_time_ms"] + res["recognition_time_ms"])
        assert res["total_inference_time_ms"] == pytest.approx(total, abs=1e-6)
        assert res["image_path"] == str(samples[0])

    def test_enhancement_modes(self, pipeline):
        samples = sorted((ROOT / "dataset" / "vehicles" / "dev").glob("*.jpg"))
        if not samples:
            pytest.skip("未找到 dataset/vehicles/dev 样本")
        p = str(samples[0])
        r_none = pipeline.recognize_vehicle(p, enable_enhancement=False)
        assert r_none["enhancement_mode"] == "none"
        assert r_none["enhanced_image"] is None
        assert r_none["enhancement_time_ms"] == 0.0
        assert r_none["cropped_plate"] is r_none["rectified_image"] or np.array_equal(
            r_none["cropped_plate"], r_none["rectified_image"])
        r_legacy = pipeline.recognize_vehicle(p, enhancement_mode="legacy_fixed")
        assert r_legacy["enhancement_mode"] == "legacy_fixed"
        assert r_legacy["enhancement"]["mode"] == "legacy_fixed"

    def test_failed_paths(self, pipeline):
        r = pipeline.recognize_vehicle(str(ROOT / "dataset" / "不存在的图片.jpg"))
        assert r["status"] == "failed"
        assert r["error"] and "读取图片失败" in r["error"]
        blank = np.full((720, 1280, 3), 20, dtype=np.uint8)
        r2 = pipeline.recognize_vehicle(blank)
        assert r2["status"] == "failed"
        assert r2["needs_review"] is True
        assert r2["plate_text"] == ""

    def test_save_outputs(self, pipeline, tmp_path):
        samples = sorted((ROOT / "dataset" / "vehicles" / "dev").glob("*.jpg"))
        if not samples:
            pytest.skip("未找到 dataset/vehicles/dev 样本")
        out_dir = tmp_path / "pred"
        res = pipeline.recognize_vehicle(str(samples[0]), save_dir=out_dir)
        assert res["saved_paths"].get("original") and Path(res["saved_paths"]["original"]).is_file()
        assert res["saved_paths"].get("annotated") and Path(res["saved_paths"]["annotated"]).is_file()
        assert res["saved_paths"].get("rectified") and Path(res["saved_paths"]["rectified"]).is_file()
        assert res["saved_paths"].get("cropped") and Path(res["saved_paths"]["cropped"]).is_file()
        assert (out_dir / "result_meta.json").is_file()
        if res["enhancement"]["applied"]:
            assert Path(res["saved_paths"]["enhanced"]).is_file()
            assert Path(res["saved_paths"]["enhanced_compare"]).is_file()

    def test_return_images_false(self, pipeline):
        samples = sorted((ROOT / "dataset" / "vehicles" / "dev").glob("*.jpg"))
        if not samples:
            pytest.skip("未找到 dataset/vehicles/dev 样本")
        res = pipeline.recognize_vehicle(str(samples[0]), return_images=False)
        assert res["original_image"] is None and res["cropped_plate"] is None
        assert res["plate_text"] is not None

    def test_detection_fallback_recovers_tilted_fog_and_night(self, pipeline):
        """无检出重试：高分辨率找回夜间/雾天小目标，旋转找回大倾角车牌。"""
        from src.visualize import imread_bgr

        cases = (
            ("v163_c4_rainfog.jpg", "rotate_+30"),
            ("v179_c4_rainfog.jpg", "rotate_-15"),
            ("v123_c3_night.jpg", "high_res_960"),
        )
        for filename, expected_mode in cases:
            path = ROOT / "dataset" / "vehicles" / "dev" / filename
            if not path.is_file():
                pytest.skip(f"缺少样本 {path}")
            im = imread_bgr(str(path))
            res = pipeline.detector.detect(im)
            assert res["detections"], f"{filename} 应通过失败重试找回车牌"
            assert res["fallback"] is True
            assert res["fallback_mode"] == expected_mode
            bbox = res["detections"][0]["bbox"]
            assert 0 <= bbox[0] < bbox[2] <= im.shape[1]
            assert 0 <= bbox[1] < bbox[3] <= im.shape[0]
            keypoints = res["detections"][0]["keypoints"]
            assert keypoints and len(keypoints) == 4

    def test_intl_recognizer_handles_hk_and_foreign_examples(self, pipeline):
        """港澳/外国分支：识别、边界扫描与自动分派回归（无模型权重时跳过）。"""
        if getattr(pipeline, "intl_recognizer", None) is None:
            pytest.skip("缺少非大陆识别模型权重")
        expected = {
            "v272": "TN21BC6225",
            "v273": "B2228HM",
            "v274": "AB44887",
            "v275": "MH12MR0613",
            "v280": "G526JHD",
        }
        for name, text in expected.items():
            path = next((ROOT / "dataset" / "vehicles" / "dev").glob(f"{name}_*.jpg"), None)
            if path is None:
                continue
            res = pipeline.recognize_vehicle(str(path), return_images=False, region_hint="auto")
            assert res["plate_text"] == text, f"{name} 期望 {text}，实际 {res['plate_text']}"
            assert res["recognizer_branch"] == "intl"
            assert res["region_supported"] is True
            assert res["region"] in ("foreign", "hongkong", "macau")

    def test_small_vehicle_image_not_misclassified_as_crop(self, pipeline):
        """低分辨率整车图 v280（500×232）不能因尺寸命中裁剪图规则而跳过检测。"""
        path = next((ROOT / "dataset" / "vehicles" / "dev").glob("v280_*.jpg"), None)
        if path is None:
            path = next((ROOT / "dataset" / "vehicles").rglob("v280_*.jpg"), None)
        if path is None:
            pytest.skip("缺少 v280 样本")
        res = pipeline.recognize_vehicle(str(path), return_images=False)
        assert res["input_mode"] == "vehicle"
        assert res["plate_crop"] is False
        assert res["detections"], "v280 整车图应由 YOLO 正常检出车牌"
        bbox = res["detections"][0]["bbox"]
        assert bbox is not None and len(bbox) == 4

    def test_map_rotated_detection_back_to_original(self):
        """旋转检测的框和角点应能正确逆变换回原图坐标。"""
        import cv2
        from src.detector import PlateDetector

        w, h = 800, 1200
        angle = 30.0
        matrix = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
        inv = cv2.invertAffineTransform(matrix)
        # 原图上的水平车牌框，先正变换到旋转图，再映射回原图应基本一致
        orig_pts = np.array(
            [[250.0, 500.0], [450.0, 500.0], [450.0, 570.0], [250.0, 570.0]],
            dtype=np.float64,
        )
        rot = orig_pts @ matrix[:, :2].T + matrix[:, 2]
        det = {
            "bbox": [float(rot[:, 0].min()), float(rot[:, 1].min()),
                     float(rot[:, 0].max()), float(rot[:, 1].max())],
            "raw_keypoints": rot.tolist(),
            "keypoint_confidences": [1.0, 1.0, 1.0, 1.0],
            "confidence": 0.8,
        }
        mapped = PlateDetector._map_detection_from_rotated(det, inv, w, h)
        assert mapped is not None
        # 旋转图上的轴对齐框逆映射后是包围原车牌的多边形外接框：应包含原车牌且中心一致
        assert mapped["bbox"][0] <= 250.0 + 1.5
        assert mapped["bbox"][1] <= 500.0 + 1.5
        assert mapped["bbox"][2] >= 450.0 - 1.5
        assert mapped["bbox"][3] >= 570.0 - 1.5
        assert abs((mapped["bbox"][0] + mapped["bbox"][2]) / 2.0 - 350.0) <= 1.5
        assert abs((mapped["bbox"][1] + mapped["bbox"][3]) / 2.0 - 535.0) <= 1.5
        # 四角点映射回来应与原始角点一致
        got = sorted((round(x, 1), round(y, 1)) for x, y in mapped["raw_keypoints"])
        expect = sorted((float(x), float(y)) for x, y in orig_pts)
        assert got == expect

    def test_v240_v279_region_decision_consistency(self, pipeline):
        """第二轮复核修正集成回归：v240/v279 修复后文本、地区与 region_decision 一致。"""
        import csv
        gt_path = ROOT / "dataset" / "annotations" / "ground_truth.csv"
        if not gt_path.is_file():
            pytest.skip("未找到 ground_truth.csv")
        with open(gt_path, encoding="utf-8-sig") as f:
            rows = {r["id"]: r for r in csv.DictReader(f)}
        cases = (
            ("v240", "浙J1NC535", "浙JNC535"),
            ("v279", "皖D11UR14", "皖D11R14"),
        )
        for vid, raw_text, final_text in cases:
            img_path = ROOT / "dataset" / rows[vid]["rel_path"]
            if not img_path.is_file():
                pytest.skip(f"缺少样本 {img_path}")
            res = pipeline.recognize_vehicle(str(img_path), return_images=False)
            assert res["raw_plate_text"] == raw_text
            assert res["plate_text"] == final_text
            assert res["postprocess"]["repair_applied"] is True
            assert res["postprocess"]["corrected_text"] == final_text
            assert len(res["raw_char_confidences"]) == len(raw_text)
            assert len(res["char_confidences"]) == len(final_text)
            rd = res["region_decision"]
            assert rd["final_region"] == res["region"] == "mainland"
            assert rd["source"] == "auto_text" and rd["matched_rule"] == "mainland_normal_7"
