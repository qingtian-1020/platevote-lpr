"""实验评测库与实验产物测试（experiment-dev）。

覆盖：
1) eval_lib 的文本归一化、编辑距离、逐位对齐、整牌/字符指标（failed 计错、micro/macro、7/8 位分开）；
2) 检测指标（IoU≥0.5 贪心匹配、top1/all 两口径、无候选/低分/重复框）；
3) 地区期望与 label_scope 口径（GT CSV 事实：250 mainland_truth、1770 字符、221 检测框、blind 30）；
4) 实验产物结构（results/reports/experiment_results.json 若已生成）：12 实验、分母、盲测单列、
   BGR/RGB 消融、A/B 配对、CPU/GPU 加速比、稳定性与失败清单。

运行：
    .venv\\Scripts\\python.exe -m pytest tests/test_experiments.py -q
未生成实验产物时，产物类测试自动 skip；生成后必须通过。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.experiments import eval_lib as E  # noqa: E402

REPORT = ROOT / "results" / "reports" / "experiment_results.json"
ABL_JSON = ROOT / "results" / "reports" / "channel_order_ablation.json"


def _gt() -> list[dict]:
    return E.load_gt()


# ══════════════════════════════════════════════════════
# 1. 文本与指标
# ══════════════════════════════════════════════════════
class TestTextMetrics:
    def test_norm_text(self):
        assert E.norm_text("皖A·12345") == "皖A12345"
        assert E.norm_text(" 皖a-12345 ") == "皖A12345"
        assert E.norm_text("皖A 12345") == "皖A12345"
        assert E.norm_text(None) == ""
        assert E.norm_text("") == ""

    def test_edit_distance(self):
        assert E.edit_distance("皖A12345", "皖A12345") == 0
        assert E.edit_distance("皖A12345", "皖A12346") == 1
        assert E.edit_distance("皖A12345", "皖A1234") == 1          # 缺一位
        assert E.edit_distance("皖A12345", "皖A123456") == 1        # 多一位
        assert E.edit_distance("皖A12345", "皖B12345") == 1
        assert E.edit_distance("", "皖A12345") == 7                 # failed 预测为空串
        assert E.edit_distance("皖A12345", "皖A123") == 2

    def test_per_position(self):
        # 等长：逐位比较
        assert E.per_position("皖A12345", "皖A12346") == [1, 1, 1, 1, 1, 1, 0]
        # 缺位：后移对齐，缺失位计错
        assert E.per_position("皖A12345", "皖A1234") == [1, 1, 1, 1, 1, 1, 0]
        # 空预测：全错
        assert E.per_position("皖A12345", "") == [0] * 7
        # 8 位新能源
        assert E.per_position("皖AF07376", "皖AF07376") == [1] * 8
        # 逐位长度始终等于 gt 长度
        for gt, pred in [("皖A12345", "皖A123456"), ("皖A12345", "皖12345"), ("皖A12345", "A12345")]:
            assert len(E.per_position(gt, pred)) == len(gt)

    def test_recognition_metrics_failed_counts_as_wrong(self):
        recs = [
            {"gt_norm": "皖A12345", "pred_norm": "皖A12345", "status": "success"},
            {"gt_norm": "皖A12345", "pred_norm": "皖A12346", "status": "warning"},
            {"gt_norm": "皖A12345", "pred_norm": "", "status": "failed"},       # failed 计错、不剔除
            {"gt_norm": "皖AF07376", "pred_norm": "皖AF07376", "status": "success"},  # 8 位
            {"gt_norm": "", "pred_norm": "皖A00000", "status": "success"},      # 无 GT 不计入
        ]
        m = E.recognition_metrics(recs)
        assert m["n"] == 4
        assert m["whole"]["correct"] == 2 and m["whole"]["n"] == 4
        assert m["whole"]["acc"] == pytest.approx(0.5)
        # 字符 micro = 1 - Σedit/Σlen；edit=0+1+7+0=8，len=7+7+7+8=29
        assert m["char"]["total"] == 29 and m["char"]["ed_sum"] == 8
        assert m["char"]["correct"] == 21
        assert m["char"]["acc_micro"] == pytest.approx(1 - 8 / 29, abs=1e-4)
        # macro = mean(1, 6/7, 0, 1)
        assert m["char"]["acc_macro"] == pytest.approx((1 + 6 / 7 + 0 + 1) / 4, abs=1e-4)
        # 7/8 位分开
        assert m["by_len"]["7"]["n"] == 3 and m["by_len"]["7"]["whole_correct"] == 1
        assert m["by_len"]["8"]["n"] == 1 and m["by_len"]["8"]["whole_correct"] == 1
        assert m["by_len"]["8"]["char_acc_micro"] == pytest.approx(1.0)
        # 逐位：第 7 位（7 位样本 3 个中 2 个正确 + 8 位样本 1 个正确）= 3/4
        pp = {p["pos"]: p for p in m["per_position"]}
        assert pp[1]["total"] == 4 and pp[1]["correct"] == 3   # 皖A12345/皖A12346/皖AF07376 第 1 位「皖」均对；空串错
        assert pp[7]["total"] == 4 and pp[7]["correct"] == 2   # 皖A12345 第 7 位 5 对、皖A12346 第 7 位 6 错、空错、8 位第 7 位=7 对
        assert pp[8]["total"] == 1 and pp[8]["correct"] == 1
        assert m["failed"] == 1

    def test_recognition_metrics_empty(self):
        m = E.recognition_metrics([])
        assert m["n"] == 0 and m["whole"]["acc"] is None and m["char"]["total"] == 0


# ══════════════════════════════════════════════════════
# 2. 检测指标
# ══════════════════════════════════════════════════════
class TestDetection:
    GT = [100.0, 100.0, 200.0, 150.0]

    def _row(self, dets):
        return {"bbox": list(self.GT), "dets": dets}

    def test_top1_and_all(self):
        good = {"bbox": [100, 100, 200, 150], "conf": 0.9}     # IoU=1.0
        bad = {"bbox": [0, 0, 50, 50], "conf": 0.8}            # IoU=0
        rows = [
            self._row([good]),                                  # TP
            self._row([bad]),                                   # FP + FN
            self._row([bad, good]),                             # top1: FP+FN；all: 高分布局=bad(FP), good=TP
            self._row([]),                                      # FN
            self._row([{"bbox": [100, 100, 200, 150], "conf": 0.10}]),  # 低于 0.25 → 无候选
        ]
        # top1 取每图置信度最高候选：row3 最高分是 good(0.9) → TP
        top = E.detection_metrics(rows, conf_thr=0.25, iou_thr=0.5, mode="top1")
        assert (top["tp"], top["fp"], top["fn"]) == (2, 1, 3)
        assert top["precision"] == pytest.approx(2 / 3, abs=1e-4)
        assert top["recall"] == pytest.approx(2 / 5, abs=1e-4)
        # all 模式：row1 good=TP；row2 bad=FP+FN；row3 good(0.9)=TP、bad(0.8)=FP；row4 无候选=FN；row5 低于阈值=FN
        allm = E.detection_metrics(rows, conf_thr=0.25, iou_thr=0.5, mode="all")
        assert (allm["tp"], allm["fp"], allm["fn"]) == (2, 2, 3)
        assert allm["precision"] == pytest.approx(2 / 4, abs=1e-4)
        assert allm["recall"] == pytest.approx(2 / 5, abs=1e-4)
        # 低阈值下 row5 的 0.10 候选有效 → 3 TP（row1/row3/row5），1 FP（row2），2 FN（row2/row4）
        low = E.detection_metrics(rows, conf_thr=0.10, iou_thr=0.5, mode="top1")
        assert (low["tp"], low["fp"], low["fn"]) == (3, 1, 2)
        # 高阈值 0.50：bad(0.8) 仍在，good(0.9) 仍在 → 2 TP（row1/row3），1 FP，3 FN
        high = E.detection_metrics(rows, conf_thr=0.50, iou_thr=0.5, mode="top1")
        assert (high["tp"], high["fp"], high["fn"]) == (2, 1, 3)
        # IoU 0.7：完全重合的 good 仍 TP（row1/row3）→ tp=2, fp=1, fn=3
        iou7 = E.detection_metrics(rows, conf_thr=0.25, iou_thr=0.7, mode="top1")
        assert (iou7["tp"], iou7["fp"], iou7["fn"]) == (2, 1, 3)

    def test_failed_row_is_fn(self):
        rows = [{"bbox": list(self.GT), "dets": []}]
        m = E.detection_metrics(rows, conf_thr=0.25, iou_thr=0.5, mode="top1")
        assert (m["tp"], m["fp"], m["fn"]) == (0, 0, 1)
        assert m["precision"] is None and m["recall"] == 0.0

    def test_matrix_shape(self):
        rows = [self._row([{"bbox": [100, 100, 200, 150], "conf": 0.9}])]
        mat = E.detection_matrix(rows)
        for mode in ("top1", "all"):
            for c in ("0.10", "0.25", "0.50"):
                for i in ("0.3", "0.5", "0.7"):
                    m = mat[mode][c][i]
                    assert m["n"] == 1 and m["tp"] == 1 and m["fn"] == 0


# ══════════════════════════════════════════════════════
# 3. GT 数据口径（dataset_analysis.md §4/§6）
# ══════════════════════════════════════════════════════
class TestGTFacts:
    def test_counts(self):
        gt = _gt()
        assert len(gt) == 400
        scopes = {}
        for r in gt:
            scopes[r["label_scope"]] = scopes.get(r["label_scope"], 0) + 1
        assert scopes == {"mainland_truth": 250, "none": 67, "foreign_reference": 51, "hk_macau_truth": 32}
        splits = {}
        for r in gt:
            splits[r["eval_split"]] = splits.get(r["eval_split"], 0) + 1
        assert splits == {"dev": 280, "test": 90, "blind": 30}
        # blind 30：P1 9 / P2 6 / P3 6 / P4 6 / P5 3
        blind = {}
        for r in gt:
            if r["eval_split"] == "blind":
                blind[r["cat_code"]] = blind.get(r["cat_code"], 0) + 1
        assert blind == {"P1": 9, "P2": 6, "P3": 6, "P4": 6, "P5": 3}
        # 检测 GT 集：has_bbox=1 且 bbox_space=image → 221
        det = [r for r in gt if E.bbox_of(r) is not None]
        assert len(det) == 221
        # AMVD 检测组 31 行
        assert sum(1 for r in gt if E.is_amvd(r)) == 31

    def test_mainland_char_total(self):
        gt = _gt()
        mt = [r for r in gt if r["label_scope"] == "mainland_truth"]
        assert len(mt) == 250
        assert sum(len(E.norm_text(r["plate_text_norm"])) for r in mt) == 1770
        n8 = [r for r in mt if len(E.norm_text(r["plate_text_norm"])) == 8]
        assert len(n8) == 20 and all(r["cat_code"] == "P2" for r in n8)
        # 大陆真值行 plate_text 与 plate_text_norm 一致（无连字符/空格）
        for r in mt:
            assert r["plate_text"] == r["plate_text_norm"]
            assert " " not in r["plate_text_norm"] and "-" not in r["plate_text_norm"]

    def test_expected_region(self):
        gt = _gt()
        by_id = {r["id"]: r for r in gt}

        def exp(rid):
            return E.expected_region(by_id[rid])

        # P3：澳门车牌（原图裁剪）→ macau；香港车牌（视频帧裁剪）→ hongkong
        p3 = [r for r in gt if r["cat_code"] == "P3"]
        assert len(p3) == 20
        assert all(E.expected_region(r) == ("macau" if "澳门" in r["sub_name"] else "hongkong") for r in p3)
        assert exp("p061") == "macau"
        # P4：外国 → foreign
        assert exp("p081") == "foreign"
        assert all(E.expected_region(r) == "foreign" for r in gt if r["cat_code"] == "P4")
        # C7：澳门车辆照片 → macau；香港街景视频帧 → hongkong；外国车辆照片 → foreign
        mac = [r for r in gt if r["cat_code"] == "C7" and E.is_c7_hk_macau(r)]
        assert len(mac) == 19
        assert all(E.expected_region(r) == ("hongkong" if "香港" in r["sub_name"] else "macau") for r in mac)
        assert all(E.expected_region(r) == "foreign" for r in gt if E.is_amvd(r))
        # C3 澳门夜间 3 行：仅 hk_macau_truth 的 2 行期望 macau；label_scope=none 的 1 行期望 None
        c3m = [r for r in gt if r["cat_code"] == "C3" and "澳门" in r["sub_name"]]
        assert len(c3m) == 3
        truth_c3m = [r for r in c3m if r["label_scope"] == "hk_macau_truth"]
        assert len(truth_c3m) == 2 and all(E.expected_region(r) == "macau" for r in truth_c3m)
        assert all(E.expected_region(r) is None for r in c3m if r["label_scope"] == "none")
        # 大陆行无期望地区（None）
        assert all(E.expected_region(r) is None for r in gt if r["label_scope"] == "mainland_truth" and r["cat_code"] not in ("C7",))
        # hint 与期望一致
        for r in gt:
            er = E.expected_region(r)
            if er is not None:
                assert E.hint_for(r) == er

    def test_experiment_groups_denominators(self):
        gt = _gt()
        main = [r for r in gt if r["eval_split"] != "blind"]
        dev = [r for r in gt if r["eval_split"] == "dev"]
        # exp01 C1+P1 = 80；C1 50；P1 30
        assert sum(1 for r in gt if r["cat_code"] == "C1") == 50
        assert sum(1 for r in gt if r["cat_code"] == "P1") == 30
        # exp04 Rotate/Tilt 各 25
        assert sum(1 for r in gt if r["cat_code"] == "C2" and "Rotate" in r["sub_name"]) == 25
        assert sum(1 for r in gt if r["cat_code"] == "C2" and "Tilt" in r["sub_name"]) == 25
        # exp05 Blur/FN 各 20
        assert sum(1 for r in gt if r["cat_code"] == "C5" and "Blur" in r["sub_name"]) == 20
        assert sum(1 for r in gt if r["cat_code"] == "C5" and "FN" in r["sub_name"]) == 20
        # exp10 dev 大陆可靠 175（车 133 + 牌 42）
        dev_mt = [r for r in dev if r["label_scope"] == "mainland_truth"]
        assert len(dev_mt) == 175
        assert len([r for r in dev_mt if E.is_crop(r)]) == 42
        assert len([r for r in dev_mt if not E.is_crop(r)]) == 133
        # exp12 全量 400；mainland 250；blind 30（全为 P 类）
        assert len(main) == 370
        assert sum(1 for r in gt if r["label_scope"] == "mainland_truth") == 250
        assert all(r["cat_code"].startswith("P") for r in gt if r["eval_split"] == "blind")
        # 检测 GT 行中 dev 大陆可靠车辆 = 133（exp10 的“检测 133”）
        det_dev_mt = [r for r in dev_mt if E.bbox_of(r) is not None]
        assert len(det_dev_mt) == 133


# ══════════════════════════════════════════════════════
# 4. 记录构建
# ══════════════════════════════════════════════════════
class TestBuildRecord:
    def test_build_record_mainland(self):
        row = {"id": "v001", "cat_code": "C1", "sub_name": "CCPD-Base 正常光照", "eval_split": "dev",
               "label_scope": "mainland_truth", "plate_text_norm": "皖AM195A", "plate_text": "皖AM195A",
               "has_bbox": 1, "bbox_space": "image", "bbox": [1, 2, 3, 4]}
        res = {
            "status": "success", "plate_text": "皖AM195A", "confidence": 0.9, "trust_score": 0.95,
            "region": "mainland", "region_supported": True, "plate_type": "蓝牌", "format_valid": True,
            "needs_review": False, "issues": [], "warnings": [], "detections": [{"bbox": [1, 2, 3, 4], "confidence": 0.9}],
            "detection_confidence": 0.9, "bbox": [1, 2, 3, 4],
            "rectification": {"method": "keypoints_perspective"}, "enhancement": {"applied": True, "methods": ["clahe"]},
            "quality": {"level": "good", "quality_score": 0.8}, "plate_quality": {"level": "good", "quality_score": 0.7},
            "detection_time_ms": 10.0, "perspective_time_ms": 5.0, "enhancement_time_ms": 2.0,
            "recognition_time_ms": 3.0, "quality_time_ms": 4.0, "total_inference_time_ms": 20.0,
            "input_mode": "vehicle", "plate_crop": False, "source_mode": "detected",
        }
        rec = E.build_record(row, res, wall_ms=25.5, channel="rgb", enhancement_mode="adaptive", crop_mode="auto", mode="main")
        assert rec["pred_norm"] == "皖AM195A" and rec["gt_norm"] == "皖AM195A"
        assert rec["whole_match"] == 1 and rec["edit"] == 0 and rec["edit"] is not None
        assert rec["char_correct"] == 7 and rec["pos_total"] == 7 and rec["pos_correct"] == 7
        assert rec["ref_match"] is None
        assert rec["input_mode"] == "vehicle" and rec["plate_crop"] is False and rec["source_mode"] == "detected"
        assert rec["wall_ms"] == 25.5 and rec["total_ms"] == 20.0
        assert rec["det_count"] == 1 and rec["enhancement_applied"] is True

    def test_build_record_no_gt_and_failed(self):
        row = {"id": "v137", "cat_code": "C4", "sub_name": "DAWN 雨天", "eval_split": "dev",
               "label_scope": "none", "plate_text_norm": "", "plate_text": "", "has_bbox": 0}
        rec = E.build_record(row, None, wall_ms=12.0, channel="rgb", enhancement_mode="adaptive")
        assert rec["status"] == "error" and rec["pred_norm"] == ""
        assert rec["whole_match"] is None and rec["edit"] is None
        assert rec["gt_norm"] == ""
        # failed 结果（空预测）计错：由 metrics 层保证
        row2 = dict(row, id="p001", cat_code="P1", label_scope="mainland_truth", plate_text_norm="皖A8J058")
        rec2 = E.build_record(row2, {"status": "failed", "plate_text": "", "detections": []}, wall_ms=3.0)
        assert rec2["whole_match"] == 0 and rec2["edit"] == 7 and rec2["char_correct"] == 0
        assert rec2["pred_norm"] == ""


# ══════════════════════════════════════════════════════
# 5. 实验产物（生成后校验；未生成则 skip）
# ══════════════════════════════════════════════════════
@pytest.mark.skipif(not REPORT.exists(), reason="experiment_results.json 尚未生成")
class TestResultsArtifacts:
    @pytest.fixture(scope="class")
    def R(self):
        return json.loads(REPORT.read_text(encoding="utf-8"))

    def test_top_level(self, R):
        for k in ("generated_at", "protocol", "environment", "sources", "experiments",
                  "ablation_bgr_rgb", "blind_30", "failures", "metric_definitions"):
            assert k in R, k
        for i in range(1, 13):
            assert f"exp{i:02d}" in R["experiments"], f"exp{i:02d}"
            e = R["experiments"][f"exp{i:02d}"]
            assert "error" not in e, (f"exp{i:02d}", e.get("error"))

    def test_protocol_denominators(self, R):
        p = R["protocol"]
        assert "mainland_truth" in p["recognition_scope"]
        assert "1770" in p["char_micro"]
        # 全量 mainland 250 行、字符 1770 的汇总（来自 exp12 或任一全量口径）
        e12 = R["experiments"]["exp12"]
        m = e12["pass1"]["recognition_mainland_250"]
        assert m["n"] == 250 and m["char"]["total"] == 1770
        assert m["whole"]["n"] == 250
        # 断言分子/分母自洽
        for exp_name in ("exp01", "exp04", "exp05", "exp06", "exp07"):
            e = R["experiments"][exp_name]
            for g, b in e["groups"].items():
                rm = b["recognition"]
                if rm["whole"]["n"]:
                    assert 0 <= rm["whole"]["correct"] <= rm["whole"]["n"]
                    assert rm["char"]["total"] > 0
                    assert 0 <= rm["char"]["correct"] <= rm["char"]["total"]
                    assert rm["char"]["acc_micro"] == pytest.approx(rm["char"]["correct"] / rm["char"]["total"], abs=2e-4)

    def test_exp10_paired(self, R):
        e = R["experiments"]["exp10"]
        assert e["n_mainland_truth"] == 175 and e["n_cars_mainland"] == 133 and e["n_crops_mainland"] == 42
        assert e["n_gt"] == 280
        for m in ("none", "adaptive", "legacy_fixed"):
            assert e["modes"][m]["available"] is True
            assert e["modes"][m]["n_mainland"] == 175
            assert e["modes"][m]["recognition_mainland"]["whole"]["n"] == 175
        for pair in ("none_vs_adaptive", "none_vs_legacy_fixed", "adaptive_vs_legacy_fixed"):
            pm = e["paired_mainland_175"][pair]
            assert pm["n"] == 175
            assert pm["both_correct"] + pm["a_only_correct"] + pm["b_only_correct"] + pm["neither_correct"] == 175
        # 检测 133
        assert e["detection_133"]["n"] == 133
        assert e["detection_133"]["primary"]["conf"] == 0.25

    def test_ablation(self, R):
        a = R["ablation_bgr_rgb"]
        assert a["available"] is True
        assert a["n_gt"] == 175 and a["n_cars"] == 133 and a["n_crops"] == 42
        pb = a["paired_bgr_vs_rgb"]
        assert pb["n"] == 175
        assert pb["bgr_correct"] == pb["both_correct"] + pb["bgr_only_correct"]
        assert pb["rgb_correct"] == pb["both_correct"] + pb["rgb_only_correct"]
        assert pb["both_correct"] + pb["bgr_only_correct"] + pb["rgb_only_correct"] + pb["neither_correct"] == 175
        assert pb["bgr_correct"] + pb["rgb_correct"] - pb["both_correct"] == 175 - pb["neither_correct"]
        # 逐类配对覆盖 C1/C2/C3/C5/C6/P1/P2/P5（dev 有样本的类）
        assert {"C1", "C2", "C3", "C5", "C6", "P1", "P2", "P5"} <= set(pb["by_cat"].keys())
        for c, pc in pb["by_cat"].items():
            assert pc["both_correct"] + pc["a_only_correct"] + pc["b_only_correct"] + pc["neither_correct"] == pc["n"]
        # 按输入形态分组：车辆 133 + 车牌裁剪 42 = 175
        assert pb["by_group"]["cars_133"]["n"] == 133
        assert pb["by_group"]["crops_42"]["n"] == 42
        assert pb["both_correct"] + pb["bgr_only_correct"] == pb["bgr_correct"]
        assert pb["both_correct"] + pb["rgb_only_correct"] == pb["rgb_correct"]
        # 独立文件与主 JSON 一致
        assert ABL_JSON.exists()
        aj = json.loads(ABL_JSON.read_text(encoding="utf-8"))
        assert aj["conclusion"]["rgb_whole_correct"] == a["conclusion"]["rgb_whole_correct"]
        assert aj["conclusion"]["bgr_whole_correct"] == a["conclusion"]["bgr_whole_correct"]

    def test_exp11_timing(self, R):
        e = R["experiments"]["exp11"]
        assert e["n_gt"] == 280 and e["n_cars"] == 210 and e["n_crops"] == 70
        for tag in ("gpu", "cpu"):
            d = e["devices"][tag]
            assert d["available"] is True
            assert d["n_unique"] == 280
            assert d["all_280"]["wall_ms"]["n"] == 280
            assert d["cars_210"]["wall_ms"]["n"] == 210
            assert d["crops_70"]["wall_ms"]["n"] == 70
            assert d["all_280"]["wall_ms"]["mean"] > 0
            assert d["repeat_consistency"]["images"] == 280
        sp = e["speedup"]["all"]
        for k in ("wall_ms", "total_ms", "detection_ms", "recognition_ms"):
            assert sp[k]["speedup_mean"] > 0
            assert sp[k]["gpu_mean"] > 0 and sp[k]["cpu_mean"] > 0

    def test_exp12_stability_and_blind(self, R):
        e = R["experiments"]["exp12"]
        assert e["n_gt"] == 400 and e["n_blind"] == 30 and e["n_mainland"] == 250
        assert e["pass1"]["recognition_mainland_250"]["n"] == 250
        assert e["pass1"]["status"]["n"] == 400
        assert e["pass1"]["drift"]["wall_ms"]["n"] == 400
        cons = e["consistency_pass1_pass2"]
        assert cons["n"] == 400
        assert 0 <= cons["pred_identical"] <= 400
        assert cons["pred_diff_ids"] == []
        # blind 30 单列：P1 9 / P2 6 / P3 6 / P4 6 / P5 3，只来自 pass1
        b = R["blind_30"]
        assert b["n"] == 30
        assert {k: v["n"] for k, v in b["by_cat"].items()} == {"P1": 9, "P2": 6, "P3": 6, "P4": 6, "P5": 3}
        assert b["recognition_mainland_18"]["n"] == 18
        # blind 行不进入非盲主批：master 370 行来源
        assert "blind" not in R["sources"].get("master", {}).get("file", "")

    def test_exp08_exp09_no_accuracy_claimed(self, R):
        for name in ("exp08", "exp09"):
            e = R["experiments"][name]
            rb = e["region_supported"]
            assert "accuracy" not in json.dumps(rb).lower() or "不报" in json.dumps(rb)
            assert rb["n"] == e["n_gt"]
            assert 0 <= rb["pending_extension"] <= rb["n"]
            assert rb["region_match"]["match"] <= rb["region_match"]["n"]
            # 探索性参考一致率只给分子/分母，不叫 acc
            rc = e["reference_consistency_exploratory"]
            assert "ref_match_rate" in rc[next(k for k in ("P3", "P4") if k in rc)]
        # exp08: P3 + C7 港澳 = 39；exp09: P4 + C7 外国 = 51
        assert R["experiments"]["exp08"]["n_gt"] == 39
        assert R["experiments"]["exp09"]["n_gt"] == 51

    def test_failures(self, R):
        f = R["failures"]
        assert f["available"] is True
        assert f["failed_count"] == len(f["failed_rows"])
        assert f["mainland_misrecognized_count"] == len(f["mainland_misrecognized"])
        # 失败案例应可定位到具体样本（id/cat/error/status）
        for row in f["failed_rows"]:
            assert {"id", "cat_code", "eval_split", "status"} <= set(row.keys())
        assert isinstance(f["issue_counts"], dict) and isinstance(f["warning_counts"], dict)
        assert isinstance(f["by_cat_failed"], dict) and sum(f["by_cat_failed"].values()) == f["failed_count"]
