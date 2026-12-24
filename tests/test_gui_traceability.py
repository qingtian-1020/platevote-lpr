"""第五阶段工作包 A：GUI / CSV 追踪字段与失败契约回归测试。

覆盖：
1) v240 类 8→7 修复：原始 OCR、修复前后、删除字符、字符置信度、地区决策完整保留；
2) v279 类地区升级风险样本：raw 文本不被修复后文本覆盖，CSV/追踪摘要可还原；
3) worker 失败模板与 pipeline 失败契约对齐（raw / postprocess / region_decision 等）；
4) CSV 追加追踪列且旧 26 列顺序与字段不变；
5) 保存重跑结果与界面记录的一致性核对；
6) offscreen 真实 MainWindow 展示：历史表原始 OCR、失败页元信息与追踪标签。
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from gui.records import (  # noqa: E402
    CSV_FIELDS,
    HistoryRecord,
    compare_record_result,
    compute_accuracy,
    export_records_csv,
    format_trace_summary,
    group_records_by_batch,
    load_ground_truth,
    load_ground_truth_details,
    normalize_plate_for_compare,
    read_records_csv,
    record_from_result,
)
from gui.worker import failed_result  # noqa: E402


TRACKING_COLUMNS = [
    "原始OCR文本",
    "修复前文本",
    "修复后文本",
    "修复操作",
    "修复原因",
    "删除字符位置",
    "删除字符置信度",
    "原始字符置信度",
    "最终字符置信度",
    "地区判定来源",
    "文本预判地区",
    "最终判定地区",
    "地区匹配规则",
    "地区判定原因",
    "置信度来源",
    "车牌样式证据",
    "检测框信息",
    "处理建议",
    "增强信息",
]

LEGACY_CSV_FIELDS = [
    "序号", "文件名", "图片路径", "自动识别号码", "最终号码（人工修正后）", "是否人工修正",
    "车牌类别", "地区", "状态", "可信度评分", "识别置信度评分", "检测置信度",
    "检测耗时ms", "透视耗时ms", "增强耗时ms", "识别耗时ms", "总耗时ms", "端到端耗时ms",
    "原图质量耗时ms", "复核状态", "复核时间", "识别时间", "错误信息", "增强模式",
    "预警信息", "问题信息",
]


def _v240_result() -> dict:
    return {
        "image_path": r"D:\项目\数据结构-车牌识别\dataset\vehicles\dev\v240_c6_challenge.jpg",
        "plate_text": "浙JNC535",
        "raw_plate_text": "浙J1NC535",
        "confidence": 0.9907,
        "confidence_source": "repaired_char_mean",
        "char_confidences": [0.99, 1.0, 1.0, 0.99, 0.98, 0.99, 0.99],
        "raw_char_confidences": [0.99, 1.0, 0.839, 1.0, 0.99, 0.98, 0.99, 0.99],
        "postprocess": {
            "repair_applied": True,
            "repair_reason": "overlong_mainland_8_to_7",
            "original_text": "浙J1NC535",
            "corrected_text": "浙JNC535",
            "removed_char": "1",
            "removed_index": 2,
            "removed_confidence": 0.839,
        },
        "region_decision": {
            "source": "auto_text",
            "text_region": "mainland",
            "final_region": "mainland",
            "matched_rule": "mainland_normal_7",
            "reason": "符合中国大陆 7 位普通号牌格式（省简称+字母+5 位字母数字）",
        },
        "plate_style": {"style": "blue", "confidence": 0.91, "reliable": True, "mainland_style": True},
        "detections": [{"bbox": [1, 2, 3, 4], "confidence": 0.95}],
        "suggestion": "",
        "enhancement": {"mode": "adaptive", "applied": True},
        "status": "warning",
        "region": "mainland",
        "region_supported": True,
        "plate_type": "蓝牌",
        "format_valid": True,
        "trust_score": 0.9643,
        "warnings": ["矫正车牌画质：图像偏模糊"],
        "issues": [],
        "enhancement_mode": "adaptive",
    }


def _v279_result() -> dict:
    return {
        "image_path": "v279.jpg",
        "plate_text": "皖D11R14",
        "raw_plate_text": "皖D11UR14",
        "confidence": 0.75,
        "confidence_source": "repaired_char_mean",
        "char_confidences": [0.99, 0.95, 0.90, 0.88, 0.95, 0.91, 0.93],
        "raw_char_confidences": [0.99, 0.95, 0.90, 0.88, 0.4514, 0.95, 0.91, 0.93],
        "postprocess": {
            "repair_applied": True,
            "repair_reason": "overlong_mainland_8_to_7",
            "original_text": "皖D11UR14",
            "corrected_text": "皖D11R14",
            "removed_char": "U",
            "removed_index": 4,
            "removed_confidence": 0.4514,
        },
        "region_decision": {
            "source": "auto_text",
            "text_region": "mainland",
            "final_region": "mainland",
            "matched_rule": "mainland_normal_7",
            "reason": "符合中国大陆 7 位普通号牌格式（省简称+字母+5 位字母数字）",
        },
        "plate_style": {"style": "blue", "confidence": 0.85, "reliable": True, "mainland_style": True},
        "detections": [{"bbox": [5, 6, 7, 8], "confidence": 0.88}],
        "suggestion": "请人工复核",
        "enhancement": {"mode": "adaptive", "applied": False},
        "status": "warning",
        "region": "mainland",
        "region_supported": True,
        "plate_type": "蓝牌",
        "format_valid": True,
        "trust_score": 0.8276,
        "warnings": ["字符级证据不足"],
        "issues": [],
        "enhancement_mode": "adaptive",
    }


def _failed_result_dict() -> dict:
    return failed_result(r"D:\missing\bad.jpg", "无法读取图片：文件不存在", region_hint="auto")


def test_csv_fields_append_tracking_columns_without_reordering_legacy():
    assert CSV_FIELDS[: len(LEGACY_CSV_FIELDS)] == LEGACY_CSV_FIELDS
    assert CSV_FIELDS[len(LEGACY_CSV_FIELDS) : len(LEGACY_CSV_FIELDS) + len(TRACKING_COLUMNS)] == TRACKING_COLUMNS
    assert CSV_FIELDS[len(LEGACY_CSV_FIELDS) + len(TRACKING_COLUMNS) :] == [
        "处理状态", "复核状态码", "风险评分", "复核优先级", "复核原因", "复核说明",
        "复核人", "修正次数", "复核历史数", "复核耗时ms",
    ]


def test_v240_repair_trace_preserved_in_record_csv_and_summary(tmp_path):
    record = record_from_result(_v240_result(), 1, recognized_at="2026-12-23 15:00:00")
    assert record.raw_plate_text == "浙J1NC535"
    assert record.auto_plate == "浙JNC535"
    assert record.final_plate == "浙JNC535"
    assert record.raw_char_confidences == [0.99, 1.0, 0.839, 1.0, 0.99, 0.98, 0.99, 0.99]
    assert len(record.char_confidences) == 7
    assert record.postprocess["removed_char"] == "1"
    assert record.postprocess["removed_index"] == 2
    assert record.region_decision["matched_rule"] == "mainland_normal_7"
    assert record.confidence_source == "repaired_char_mean"
    assert record.plate_style["style"] == "blue"
    assert len(record.detections) == 1

    row = record.to_csv_row()
    assert row["原始OCR文本"] == "浙J1NC535"
    assert row["自动识别号码"] == "浙JNC535"
    assert row["修复前文本"] == "浙J1NC535"
    assert row["修复后文本"] == "浙JNC535"
    assert row["修复操作"] == "删除 '1' @2"
    assert row["修复原因"] == "overlong_mainland_8_to_7"
    assert row["删除字符位置"] == "2"
    assert row["删除字符置信度"] == "0.8390"
    assert row["地区判定来源"] == "auto_text"
    assert row["文本预判地区"] == "mainland"
    assert row["最终判定地区"] == "mainland"
    assert row["地区匹配规则"] == "mainland_normal_7"
    assert "符合中国大陆" in row["地区判定原因"]
    assert row["置信度来源"] == "repaired_char_mean"
    assert json.loads(row["车牌样式证据"])["style"] == "blue"
    assert json.loads(row["检测框信息"])[0]["confidence"] == 0.95
    assert row["原始字符置信度"].split()[2] == "0.8390"

    out = export_records_csv(tmp_path / "records.csv", [record])
    header, rows = read_records_csv(out)
    assert header == CSV_FIELDS
    assert rows[0]["原始OCR文本"] == "浙J1NC535"
    assert rows[0]["修复操作"] == "删除 '1' @2"

    summary, tip = format_trace_summary(record)
    assert "原始 OCR：浙J1NC535" in summary
    assert "自动识别（规则处理后）：浙JNC535" in summary
    assert "修复：浙J1NC535 → 浙JNC535" in summary
    assert "删除 '1' @2" in summary
    assert "地区决策：auto_text · mainland → mainland · mainland_normal_7" in summary
    assert "0.84" in tip or "0.8390" in tip
    assert "浙J1NC535" in tip and "浙JNC535" in tip


def test_v279_region_upgrade_evidence_is_traceable(tmp_path):
    record = record_from_result(_v279_result(), 1)
    row = record.to_csv_row()
    assert record.raw_plate_text == "皖D11UR14"
    assert record.auto_plate == "皖D11R14"
    assert row["原始OCR文本"] == "皖D11UR14"
    assert row["修复前文本"] == "皖D11UR14"
    assert row["修复后文本"] == "皖D11R14"
    assert row["修复操作"] == "删除 'U' @4"
    assert row["删除字符置信度"] == "0.4514"
    assert row["最终判定地区"] == "mainland"
    assert row["地区判定来源"] == "auto_text"
    summary, _ = format_trace_summary(record)
    assert "皖D11UR14" in summary and "皖D11R14" in summary

    out = export_records_csv(tmp_path / "v279.csv", [record])
    _, rows = read_records_csv(out)
    assert rows[0]["原始OCR文本"] == "皖D11UR14"
    assert rows[0]["删除字符置信度"] == "0.4514"


def test_worker_failed_result_matches_pipeline_failure_contract():
    result = _failed_result_dict()
    for key in (
        "raw_plate_text", "raw_char_confidences", "char_confidences", "postprocess",
        "region_decision", "plate_style", "detections", "suggestion",
        "confidence_source", "enhancement", "plate_type_cn", "needs_review",
    ):
        assert key in result, key
    assert result["plate_text"] == ""
    assert result["raw_plate_text"] == ""
    assert result["raw_char_confidences"] == []
    assert result["char_confidences"] == []
    assert result["postprocess"] is None
    rd = result["region_decision"]
    assert set(rd) == {"source", "text_region", "final_region", "matched_rule", "reason"}
    assert rd["source"] == "unknown"
    assert rd["final_region"] == result["region"] == "unknown"
    assert result["plate_style"] is None
    assert result["detections"] == []
    assert result["confidence_source"] == "none"
    assert result["suggestion"]

    record = record_from_result(result, 2)
    assert record.raw_plate_text == ""
    assert record.raw_char_confidences == []
    assert record.postprocess is None
    assert record.region_decision == rd
    assert record.plate_style is None
    assert record.detections == []
    assert record.suggestion == result["suggestion"]
    row = record.to_csv_row()
    assert row["原始OCR文本"] == ""
    assert row["地区判定来源"] == "unknown"
    assert row["最终判定地区"] == "unknown"
    assert row["地区判定原因"].startswith("未执行识别或校验")
    trace, _ = format_trace_summary(record)
    assert "原始 OCR：—" in trace
    assert "地区决策：unknown · — → unknown" in trace


def test_legacy_record_without_raw_fields_falls_back_to_plate_text():
    record = record_from_result(
        {"plate_text": "皖A12345", "status": "success", "region": "mainland", "plate_type": "蓝牌",
         "format_valid": True, "trust_score": 0.9, "char_confidences": [0.9] * 7},
        1,
    )
    assert record.raw_plate_text == "皖A12345"
    assert record.raw_char_confidences == [0.9] * 7
    assert record.to_csv_row()["原始OCR文本"] == "皖A12345"


def test_compare_record_result_detects_core_mismatches():
    result = _v240_result()
    record = record_from_result(result, 1)
    assert compare_record_result(record, result) == {"consistent": True, "mismatches": []}

    changed = dict(result, plate_text="浙JNC536", region="unknown", format_valid=False)
    report = compare_record_result(record, changed)
    assert report["consistent"] is False
    fields = {item["field"] for item in report["mismatches"]}
    assert {"auto_plate", "region", "format_valid"} <= fields

    human = record_from_result(result, 1)
    human.final_plate = "浙JNC535（人工）"
    assert compare_record_result(human, result)["consistent"] is True


def test_gui_offscreen_raw_column_failure_meta_and_save_consistency(tmp_path):
    PySide6 = pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from gui.main import MainWindow

    app = QApplication.instance() or QApplication([])
    window = MainWindow(auto_warmup=False)
    try:
        rec_repair = record_from_result(_v240_result(), 1)
        window._records.append(rec_repair)
        window._refresh_history()
        assert window.history_table.horizontalHeaderItem(3).text() == "原始OCR"
        assert window.history_table.item(0, 2).text() == "浙JNC535"
        assert window.history_table.item(0, 3).text() == "浙J1NC535"

        window._apply_result_view(rec_repair)
        assert "浙J1NC535" in window.trace_label.text()
        assert "浙JNC535" in window.trace_label.text()
        assert "删除 '1' @2" in window.trace_label.text()
        assert "原始字符置信度" in window.trace_label.toolTip()

        rec_failed = record_from_result(_failed_result_dict(), 2)
        window._records.append(rec_failed)
        window._refresh_history()
        window._apply_result_view(rec_failed)
        assert "类别：未知" in window.meta_label.text()
        assert "地区：未知" in window.meta_label.text()
        assert "格式校验：不合法" in window.meta_label.text()
        assert window.meta_label.text() != "类别：—  ·  地区：—  ·  格式校验：—"
        assert "原始 OCR：—" in window.trace_label.text()
        assert "地区决策：unknown · — → unknown" in window.trace_label.text()

        # 保存重跑结果不一致：状态栏告警 + record.json 记录一致性报告
        saved_file = tmp_path / "original.jpg"
        saved_file.write_bytes(b"x")
        window._busy = True
        window._busy_kind = "save"
        window._save_target_record = rec_repair
        window._save_dir_current = str(tmp_path)
        inconsistent = dict(_v240_result(), region="unknown", plate_text="浙JNC536", saved_paths={"original": str(saved_file)})
        window._on_save_saved(inconsistent)
        assert rec_repair.save_consistency is not None
        assert rec_repair.save_consistency["consistent"] is False
        assert "不一致" in window.status_text
        sidecar = json.loads((tmp_path / "record.json").read_text(encoding="utf-8"))
        assert sidecar["raw_plate_text"] == "浙J1NC535"
        assert sidecar["postprocess"]["removed_char"] == "1"
        assert sidecar["region_decision"]["matched_rule"] == "mainland_normal_7"
        assert sidecar["save_consistency"]["consistent"] is False
    finally:
        window.close()
        window.deleteLater()
        app.processEvents()


def test_group_records_by_batch_preserves_order_and_counts():
    r1 = record_from_result(_v240_result(), 1, batch_id="batch_20261223_153910_01")
    r2 = record_from_result(_v240_result(), 2, batch_id="batch_20261223_153910_01")
    r3 = record_from_result(_failed_result_dict(), 3, batch_id="single_20261223_154102_01")
    r4 = record_from_result(_v279_result(), 4, batch_id="batch_20261223_154500_02")
    groups = group_records_by_batch([r1, r2, r3, r4])
    assert [g.batch_id for g in groups] == [
        "batch_20261223_153910_01",
        "single_20261223_154102_01",
        "batch_20261223_154500_02",
    ]
    assert [len(g.records) for g in groups] == [2, 1, 1]
    assert groups[0].counts["warning"] == 2
    assert groups[1].counts["failed"] == 1
    assert "批量识别" in groups[0].summary_text() and "2 张" in groups[0].summary_text()
    assert "单张识别" in groups[1].summary_text()


def test_gui_history_grouped_by_batch_and_child_selection():
    PySide6 = pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from gui.main import MainWindow

    app = QApplication.instance() or QApplication([])
    window = MainWindow(auto_warmup=False)
    try:
        window._records.extend([
            record_from_result(dict(_v240_result(), image_path="demo/v240_a.jpg"), 1, batch_id="batch_20261223_153910_01"),
            record_from_result(dict(_v240_result(), image_path="demo/v240_b.jpg"), 2, batch_id="batch_20261223_153910_01"),
            record_from_result(dict(_v240_result(), image_path="demo/v240_c.jpg"), 3, batch_id="batch_20261223_153910_02"),
            record_from_result(dict(_v240_result(), image_path="demo/v240_d.jpg"), 4, batch_id="single_20261223_154102_01"),
        ])
        window._refresh_history()
        table = window.history_table
        # 3 个批次标题 + 4 条记录
        assert table.rowCount() == 7
        assert "批量识别" in table.item(0, 0).text() and "batch_20261223_153910_01" in table.item(0, 0).text()
        assert "批量识别" in table.item(3, 0).text() and "batch_20261223_153910_02" in table.item(3, 0).text()
        assert "单张识别" in table.item(5, 0).text() and "single_20261223_154102_01" in table.item(5, 0).text()
        assert window._history_row_to_record == {1: 0, 2: 1, 4: 2, 6: 3}
        table.selectRow(4)
        assert window.current_record is window._records[2]
        assert window.selected_index == 2
    finally:
        window.close()
        window.deleteLater()
        app.processEvents()


def test_confirm_pending_jumps_to_next_pending_and_skips_success(tmp_path, monkeypatch):
    PySide6 = pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    import gui.main as main_module
    from gui.main import MainWindow
    from gui.records import append_review_audit

    app = QApplication.instance() or QApplication([])
    # 隔离审计日志到临时目录，避免依赖真实 results 目录的写入状态
    monkeypatch.setattr(
        main_module,
        "append_review_audit",
        lambda event: append_review_audit(event, tmp_path / "audit.jsonl"),
    )
    window = MainWindow(auto_warmup=False)
    try:
        warn0 = record_from_result(_v240_result(), 1)
        success1 = dict(_v240_result(), status="success", warnings=[])
        rec_success = record_from_result(success1, 2)
        warn2 = record_from_result(_v279_result(), 3)
        window._records.extend([warn0, rec_success, warn2])

        window._present_record(warn0)
        info = window.confirm_correction()
        assert info is not None
        assert warn0.effective_status == "confirmed"
        assert warn0.review_state == "approved"
        assert window.current_record is warn2
        assert window.selected_index == 2
        assert "已跳转到下一条待复核" in window.status_text

        # 最后一条待复核确认后，没有其他待复核则停留在当前记录
        window.confirm_correction()
        assert warn2.effective_status == "confirmed"
        assert warn2.review_state == "approved"
        assert window.current_record is warn2
        assert "当前没有其他待复核记录" in window.status_text
    finally:
        window.close()
        window.deleteLater()
        app.processEvents()


def test_load_ground_truth_and_compute_accuracy():
    gt = load_ground_truth()
    assert len(gt) == 282
    assert gt["v001_c1_normal.jpg"] == "皖AM195A"
    # 香港/澳门可靠真值也纳入（去掉分隔符）
    assert gt["v138_c3_night.jpg"] == "MP2622"
    assert all(gt.values())
    assert normalize_plate_for_compare(" 皖A·123-45 ") == "皖A12345"

    r_ok = HistoryRecord(1, "ok.jpg", "ok.jpg", auto_plate="皖A11111", final_plate="皖A11111")
    r_wrong = HistoryRecord(2, "wrong.jpg", "wrong.jpg", auto_plate="皖A22222", final_plate="皖A22222")
    r_fail = HistoryRecord(3, "fail.jpg", "fail.jpg", raw_status="failed")
    r_fixed = HistoryRecord(
        4, "fixed.jpg", "fixed.jpg", auto_plate="皖A33333", final_plate="皖A44444",
        review_state="reviewed",
    )
    r_foreign = HistoryRecord(5, "not_in_gt.jpg", "not_in_gt.jpg", auto_plate="X99999", final_plate="X99999")
    stats = compute_accuracy(
        [r_ok, r_wrong, r_fail, r_fixed, r_foreign],
        {
            "ok.jpg": "皖A11111",
            "wrong.jpg": "皖A99999",
            "fail.jpg": "皖A88888",
            "fixed.jpg": "皖A44444",
        },
    )
    assert stats.known == 4
    assert stats.auto_correct == 1
    assert stats.final_correct == 2
    assert stats.reviewed == 1
    assert stats.auto_accuracy == pytest.approx(0.25)
    assert stats.final_accuracy == pytest.approx(0.5)


def test_gui_status_filter_buttons_and_accuracy_stats():
    PySide6 = pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from gui.main import MainWindow

    app = QApplication.instance() or QApplication([])
    window = MainWindow(auto_warmup=False)
    try:
        success = record_from_result(dict(_v240_result(), status="success", warnings=[], image_path="demo/ok.jpg"), 1, batch_id="batch_x")
        success.filename = "ok.jpg"
        warning = record_from_result(dict(_v240_result(), image_path="demo/wrong.jpg"), 2, batch_id="batch_x")
        warning.filename = "wrong.jpg"
        failed = record_from_result(dict(_failed_result_dict(), image_path="demo/fail.jpg"), 3, batch_id="batch_x")
        failed.filename = "fail.jpg"
        reviewed = record_from_result(dict(_v240_result(), image_path="demo/fixed.jpg"), 4, batch_id="batch_x")
        reviewed.filename = "fixed.jpg"
        reviewed.apply_correction("皖A12345", record_time=False)
        window._records.extend([success, warning, failed, reviewed])
        window._ground_truth = {
            "ok.jpg": "浙JNC535",
            "wrong.jpg": "皖A00001",
            "fail.jpg": "皖A00002",
            "fixed.jpg": "皖A12345",
        }
        window._refresh_history()

        assert window.history_table.rowCount() == 4
        # 「全部」已改为处理批次下拉框：第一项为全部历史（每图最新版本）
        assert window.batch_combo.itemText(0) == "全部 · 最新 4 张（共 4 条）"
        assert window.batch_combo.currentData() == ""
        assert window.batch_combo.count() == 2  # 全部 + batch_x
        assert "批量识别" in window.batch_combo.itemText(1)
        assert "4 张" in window.batch_combo.itemText(1)
        assert window.count_labels["success"].text() == "成功 1"
        assert window.count_labels["warning"].text() == "待复核 1"
        assert window.count_labels["failed"].text() == "失败 1"
        assert window.count_labels["reviewed"].text() == "已复核 1"
        stats = window._accuracy_stats
        assert stats.total == 4
        assert stats.known == 4
        assert stats.auto_correct == 1
        assert stats.auto_success_total == 1
        assert stats.auto_success_known == 1
        assert stats.auto_success_correct == 1

        # 点击「待复核」→ 只显示对应集合，并选中该集合第一条；统计范围仍是当前批次全部
        window.count_labels["warning"].click()
        assert window._history_filter == "warning"
        assert window.history_table.rowCount() == 1
        assert window.current_record is warning
        assert window.count_labels["warning"].isChecked()
        assert window._accuracy_stats.auto_correct == 1
        assert window._accuracy_stats.char_total > 0

        # 再次点击当前状态 → 取消筛选回到全部
        window.count_labels["warning"].click()
        assert window._history_filter == "all"
        assert window.history_table.rowCount() == 4
        assert window._history_batch == ""
        assert window._accuracy_stats.auto_correct == 1

        # 点击「失败」→ 跳到失败集合
        window.count_labels["failed"].click()
        assert window._history_filter == "failed"
        assert window.history_table.rowCount() == 1
        assert window.current_record is failed
        assert window.history_table.item(0, 4).text() == "失败"

        # 点击「已复核」→ 复核后的记录（自动错、人工改对）
        window.count_labels["reviewed"].click()
        assert window.history_table.rowCount() == 1
        assert window.current_record is reviewed
        assert window._accuracy_stats.auto_correct == 1
        assert window._accuracy_stats.final_correct == 2
        assert window._accuracy_stats.reviewed == 1
        assert window._accuracy_stats.auto_success_total == 1

        # 再次点击「失败」/当前状态可回到全部
        window.count_labels["failed"].click()
        window.count_labels["failed"].click()
        assert window._history_filter == "all"
        assert window.history_table.rowCount() == 4
    finally:
        window.close()
        window.deleteLater()
        app.processEvents()


def test_gui_history_batch_dropdown_filters_history_and_stats():
    PySide6 = pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from gui.main import MainWindow

    app = QApplication.instance() or QApplication([])
    window = MainWindow(auto_warmup=False)
    try:
        batch_a1 = record_from_result(dict(_v240_result(), status="success", warnings=[], image_path="demo/a1.jpg"), 1, batch_id="batch_20261224_000001_01")
        batch_a1.filename = "a1.jpg"
        batch_a2 = record_from_result(dict(_failed_result_dict(), image_path="demo/a2.jpg"), 2, batch_id="batch_20261224_000001_01")
        batch_a2.filename = "a2.jpg"
        batch_b = record_from_result(dict(_v240_result(), status="success", warnings=[], image_path="demo/b1.jpg"), 3, batch_id="single_20261224_000002_01_car.jpg")
        batch_b.filename = "b1.jpg"
        window._records.extend([batch_a1, batch_a2, batch_b])
        window._ground_truth = {"a1.jpg": "浙JNC535", "b1.jpg": "浙JNC535"}
        window._refresh_history()

        # 下拉框条目：全部 + 两个批次（按首次出现顺序）
        assert window.batch_combo.count() == 3
        assert window.batch_combo.itemText(0) == "全部 · 最新 3 张（共 3 条）"
        assert "批量识别" in window.batch_combo.itemText(1)
        assert "2 张" in window.batch_combo.itemText(1)
        assert "单张识别" in window.batch_combo.itemText(2)
        # 多个批次同屏时会插入 2 行批次标题：2 标题 + 3 记录 = 5 行
        assert window.history_table.rowCount() == 5
        assert len(window._history_row_to_record) == 3

        # 选择批量批次 → 只显示该批次 2 条，计数与正确率按该批次范围统计
        window.batch_combo.setCurrentIndex(1)
        assert window._history_batch == "batch_20261224_000001_01"
        assert window.history_table.rowCount() == 2
        assert window.count_labels["success"].text() == "成功 1"
        assert window.count_labels["failed"].text() == "失败 1"
        assert window.count_labels["warning"].text() == "待复核 0"
        assert window._accuracy_stats.known == 1
        assert window._accuracy_stats.auto_correct == 1

        # 批次筛选与状态筛选叠加：批量批次内点「失败」
        window.count_labels["failed"].click()
        assert window._history_filter == "failed"
        assert window.history_table.rowCount() == 1
        assert window.current_record is batch_a2

        # 切换到单张批次（保留状态筛选「失败」→ 该批次没有失败记录）
        window.batch_combo.setCurrentIndex(2)
        assert window._history_batch == "single_20261224_000002_01_car.jpg"
        assert window.history_table.rowCount() == 0
        assert window.count_labels["success"].text() == "成功 1"

        # 取消状态筛选后单张批次 1 条
        window.count_labels["failed"].click()
        assert window._history_filter == "all"
        assert window.history_table.rowCount() == 1
        assert window.current_record is batch_b

        # 只有一个批次命中时不插入批次标题行：2 条记录 = 2 行
        window.batch_combo.setCurrentIndex(0)
        assert window._history_batch == ""
        assert len(window._history_row_to_record) == 3
        assert window.history_table.rowCount() == 5
        assert window.batch_combo.currentText() == "全部 · 最新 3 张（共 3 条）"
    finally:
        window.close()
        window.deleteLater()
        app.processEvents()


def test_review_center_opens_on_selected_history_record():
    PySide6 = pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from gui.main import MainWindow

    app = QApplication.instance() or QApplication([])
    window = MainWindow(auto_warmup=False)
    review_window = None
    try:
        rec1 = record_from_result(_v240_result(), 1, batch_id="batch_x")
        rec1.filename = "first.jpg"
        rec2 = record_from_result(_v279_result(), 2, batch_id="batch_x")
        rec2.filename = "second.jpg"
        window._records.extend([rec1, rec2])
        window._refresh_history()
        # 在主窗口选中第 2 条，再点「人工复核中心」→ 直接显示这条，而不是队列首条
        window.select_record(1)
        assert window.current_record is rec2
        window.open_review_center()
        app.processEvents()
        review_window = window._review_window
        assert review_window is not None
        assert review_window._current is rec2
        assert review_window.plate_edit.text() == rec2.final_plate
        selected = review_window.queue_table.selectionModel().selectedRows()
        assert selected and review_window._queue_records_cache[selected[0].row()] is rec2

        # 复核中心已打开时，主窗口改选第 1 条再点按钮 → 复核中心跟随定位
        window.select_record(0)
        assert window.current_record is rec1
        window.open_review_center()
        app.processEvents()
        assert window._review_window is review_window
        assert review_window._current is rec1
        assert review_window.plate_edit.text() == rec1.final_plate
    finally:
        if review_window is not None:
            review_window.close()
            review_window.deleteLater()
        window.close()
        window.deleteLater()
        app.processEvents()


def test_sigint_handler_gracefully_closes_window():
    import signal

    PySide6 = pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from gui.main import MainWindow, _install_sigint_handler

    app = QApplication.instance() or QApplication([])
    old_handler = signal.getsignal(signal.SIGINT)
    window = MainWindow(auto_warmup=False)
    try:
        window.show()
        timer = _install_sigint_handler(app, window)
        assert timer is not None and timer.isActive()
        handler = signal.getsignal(signal.SIGINT)
        assert callable(handler)
        handler(signal.SIGINT, None)
        app.processEvents()
        assert window._closing is True
        assert not window.isVisible()
    finally:
        signal.signal(signal.SIGINT, old_handler)
        window.close()
        window.deleteLater()
        app.processEvents()


def _batch_90_results(base_index: int = 0) -> list[tuple[dict, int, str]]:
    """构造 90 张（同一组 90 个图片路径）的识别结果，用于重复批量/统计口径回归测试。"""
    gt_map = load_ground_truth()
    gt_names = list(gt_map.keys())[:90]
    out: list[tuple[dict, int, str]] = []
    for i, filename in enumerate(gt_names):
        gt = gt_map[filename]
        image_path = f"demo/regression_batch_{i:03d}.jpg"
        if i < 60:
            plate = gt if i < 50 else "皖A00000"  # 50 正确自动成功 + 10 错误自动成功
            result = dict(
                _v240_result(), image_path=image_path, status="success", warnings=[],
                plate_text=plate, raw_plate_text=plate,
                total_inference_time_ms=100.0 + i, wall_time_ms=150.0 + i,
            )
        elif i < 88:
            plate = gt if i < 72 else "皖A11111"  # 12 待复核正确 + 16 待复核错误
            result = dict(
                _v240_result(), image_path=image_path, status="warning",
                warnings=["低置信度"], plate_text=plate, raw_plate_text=plate,
                total_inference_time_ms=200.0 + i, wall_time_ms=250.0 + i,
            )
        else:
            result = dict(_failed_result_dict(), image_path=image_path, plate_text="", raw_plate_text="")
        # 用真实 GT 文件名参与正确率统计；图片身份仍由 image_path/SHA-256 决定
        out.append((result, base_index + i + 1, filename))
    return out


def test_gui_stats_two_runs_same_90_images_dedup_versions_and_scope():
    PySide6 = pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from gui.main import ALL_VERSIONS_KEY, MainWindow
    from gui.records import latest_versions

    app = QApplication.instance() or QApplication([])
    window = MainWindow(auto_warmup=False)
    try:
        # 第一次批量 90 张
        first = _batch_90_results(0)
        for result, idx, filename in first:
            record = record_from_result(result, idx, batch_id="batch_run1")
            record.filename = filename
            if result.get("status") == "success":
                record.review_state = "not_required"
            window._records.append(record)
        window._refresh_history()
        assert len(window._records) == 90
        assert window.unique_image_count == 90
        assert "成功 60" == window.count_labels["success"].text()
        assert "待复核 28" == window.count_labels["warning"].text()
        assert "失败 2" == window.count_labels["failed"].text()
        assert "已复核 0" == window.count_labels["reviewed"].text()
        stats1 = window._accuracy_stats
        assert stats1.total == 90
        assert stats1.known == 90
        assert stats1.auto_correct == 62  # 50+12
        assert stats1.auto_success_total == 60
        assert stats1.auto_success_known == 60
        assert stats1.auto_success_correct == 50
        assert stats1.pending == 30
        assert stats1.timing_mean_ms is not None
        assert stats1.timing_p95_ms is not None
        assert stats1.timing_p99_ms is not None

        # 第二次对同样 90 张重新识别（新批次）→ 保留历史，不重复计入图片数
        second = _batch_90_results(90)
        for result, idx, filename in second:
            record = record_from_result(result, idx, batch_id="batch_run2")
            record.filename = filename
            if result.get("status") == "success":
                record.review_state = "not_required"
            window._records.append(record)
        window._refresh_history()
        assert len(window._records) == 180
        assert window.unique_image_count == 90
        assert len(latest_versions(window._records)) == 90
        # 默认「全部」= 每张图最新版本（即第二批），统计与单批一致、不翻倍
        assert window.count_labels["success"].text() == "成功 60"
        assert window.count_labels["warning"].text() == "待复核 28"
        assert window.count_labels["failed"].text() == "失败 2"
        assert window._accuracy_stats == stats1
        assert "记录 180 条" in window.footer_info_label.text()
        assert "唯一图片 90 张（历史版本 90 条）" in window.footer_info_label.text()
        assert window.batch_combo.itemText(0) == "全部 · 最新 90 张（共 180 条）"
        assert window.batch_combo.itemText(1) == "全部记录（含历史版本）· 180 条（90 张）"
        assert "run1" in window.batch_combo.itemText(2)
        assert "run2" in window.batch_combo.itemText(3)

        # 追溯视图：显示全部 180 条（含历史版本），但统计仍按最新 90 张
        window.batch_combo.setCurrentIndex(1)
        assert window._history_batch == ALL_VERSIONS_KEY
        assert len(window._history_row_to_record) == 180
        assert window.count_labels["success"].text() == "成功 60"
        assert window._accuracy_stats == stats1
        # 表中存在「历史」与「最新」两种版本标记，且历史行保留可追溯
        version_texts = {
            window.history_table.item(row, 10).text()
            for row in window._history_row_to_record
        }
        assert version_texts == {"最新", "历史"}

        # 切换到第一批：只统计该批次 90 张；第二批记录保留但不在该批次范围
        window.batch_combo.setCurrentIndex(2)
        assert window._history_batch == "batch_run1"
        assert len(window._history_row_to_record) == 90
        assert window._accuracy_stats == stats1
        assert "run1" in window.batch_combo.toolTip() or "run1" in window._batch_filter_labels["batch_run1"]

        # 切到第二批：统计仍是 90 张，不把第一批重复算进去
        window.batch_combo.setCurrentIndex(3)
        assert window._history_batch == "batch_run2"
        assert len(window._history_row_to_record) == 90
        assert window.count_labels["success"].text() == "成功 60"
        assert window._accuracy_stats == stats1
    finally:
        window.close()
        window.deleteLater()
        app.processEvents()


def test_gui_mixed_single_batch_and_rerecognize_after_review():
    PySide6 = pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from gui.main import MainWindow
    from gui.review_center import ReviewCenterWindow

    app = QApplication.instance() or QApplication([])
    window = MainWindow(auto_warmup=False)
    review_window = None
    try:
        # 同一张图：单张识别 → 批量再次识别 → 人工复核后再次单张识别
        r_single = record_from_result(
            dict(_v240_result(), image_path="demo/same_img.jpg"), 1,
            batch_id="single_20261224_000001_01",
        )
        r_single.filename = "v240_c6_challenge.jpg"
        r_batch = record_from_result(
            dict(_v240_result(), image_path="demo/same_img.jpg"), 2, batch_id="batch_x",
        )
        r_batch.filename = "v240_c6_challenge.jpg"
        window._records.extend([r_single, r_batch])
        window._refresh_history()
        assert window.unique_image_count == 1
        assert window.count_labels["warning"].text() == "待复核 1"

        # 复核第一个（历史版本）后再次识别：复核结果保留在旧记录上，不丢失
        r_batch.submit_review("confirm", reviewer_id="alice", reason_note="号码正确")
        r_latest = record_from_result(
            dict(_v240_result(), image_path="demo/same_img.jpg"), 3, batch_id="batch_y",
        )
        r_latest.filename = "v240_c6_challenge.jpg"
        window._records.append(r_latest)
        window._refresh_history()
        assert len(window._records) == 3  # 历史全部保留
        assert window.unique_image_count == 1
        # 最新版本是 r_latest（待复核），旧版本的 approved 不污染最新统计
        assert window.count_labels["warning"].text() == "待复核 1"
        assert window.count_labels["reviewed"].text() == "已复核 0"
        assert r_batch.review_state == "approved"  # 旧版本复核痕迹保留

        # 复核队列只包含最新版本，不重复生成任务
        review_window = ReviewCenterWindow(window._records)
        assert len(review_window._records) == 1
        assert review_window._records[0] is r_latest
        assert len(review_window._queue_records_cache) == 1
        # 即使主窗口当前选中的是历史版本，复核中心也定位到同图片的最新版本
        assert review_window.focus_record(r_single) is True
        assert review_window._current is r_latest
    finally:
        if review_window is not None:
            review_window.close()
            review_window.deleteLater()
        window.close()
        window.deleteLater()
        app.processEvents()


def test_gui_same_content_different_path_hashes_same_image_and_gt_display(tmp_path):
    PySide6 = pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from gui.main import MainWindow
    from gui.records import image_identity_of, load_ground_truth_details

    app = QApplication.instance() or QApplication([])
    # 两个不同路径、内容完全相同的图片文件 → SHA-256 相同 → 同一张图片
    img_a = tmp_path / "copy_a.jpg"
    img_b = tmp_path / "copy_b.jpg"
    img_a.write_bytes(b"identical-image-bytes")
    img_b.write_bytes(b"identical-image-bytes")

    window = MainWindow(auto_warmup=False)
    try:
        rec_a = record_from_result(dict(_v240_result(), image_path=str(img_a)), 1, batch_id="batch_a")
        rec_b = record_from_result(dict(_v240_result(), image_path=str(img_b)), 2, batch_id="batch_b")
        assert rec_a.image_sha256 and rec_a.image_sha256 == rec_b.image_sha256
        assert image_identity_of(rec_a) == image_identity_of(rec_b)
        window._records.extend([rec_a, rec_b])
        window._refresh_history()
        assert window.unique_image_count == 1
        assert window.count_labels["warning"].text() == "待复核 1"
        assert "唯一图片 1 张（历史版本 1 条）" in window.footer_info_label.text()

        # GUI 直接展示真实号码（真值）：可靠 / 无效 / 参考三种标注都能显示
        details = load_ground_truth_details()
        assert details["v247_c6_challenge.jpg"]["text"] == "皖AF076A"
        assert details["v121_c3_night.jpg"]["text"] == "无效"
        assert details["v251_c7_hkmacao_foreign.jpg"]["text"] == "MH01AV8866（参考）"
        rec_ok = record_from_result(dict(_v240_result(), image_path="demo/v247.jpg"), 3, batch_id="batch_a")
        rec_ok.filename = "v247_c6_challenge.jpg"
        rec_invalid = record_from_result(dict(_v240_result(), image_path="demo/v121.jpg"), 4, batch_id="batch_a")
        rec_invalid.filename = "v121_c3_night.jpg"
        window._records.extend([rec_ok, rec_invalid])
        window._refresh_history()
        table = window.history_table
        rows_by_name = {
            table.item(row, 1).text(): table.item(row, 11).text()
            for row in window._history_row_to_record
        }
        assert rows_by_name["v247_c6_challenge.jpg"] == "皖AF076A"
        assert rows_by_name["v121_c3_night.jpg"] == "无效"
        # 自动识别结果不被真值覆盖（不冒充模型输出）
        assert rec_ok.auto_plate == "浙JNC535"
    finally:
        window.close()
        window.deleteLater()
        app.processEvents()


def test_gui_clear_display_vs_clear_history():
    PySide6 = pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from gui.main import MainWindow

    app = QApplication.instance() or QApplication([])
    window = MainWindow(auto_warmup=False)
    try:
        rec = record_from_result(_v240_result(), 1, batch_id="batch_x")
        window._records.append(rec)
        window._present_record(rec)
        window._refresh_history()
        assert len(window._records) == 1
        assert window.history_table.rowCount() == 1

        # 仅清空当前结果显示（不触碰历史数据）
        window._reset_result_widgets()
        window._current_record = None
        window._selected_record_index = None
        window._refresh_footer()
        window._sync_controls()
        assert len(window._records) == 1
        assert window.unique_image_count == 1
        assert window.history_table.rowCount() == 1

        # 显式「清空记录」才清除内存历史（磁盘结果与 GT 不受影响）
        window.clear_history()
        assert window._records == []
        assert window.unique_image_count == 0
        assert len(window._history_row_to_record) == 0
        assert window.batch_combo.currentText() == "全部 · 最新 0 张（共 0 条）"
        assert window.count_labels["success"].text() == "成功 0"
    finally:
        window.close()
        window.deleteLater()
        app.processEvents()


def test_compute_accuracy_metrics_and_duplicate_versions_do_not_pollute_denominator():
    gt = {
        "a.jpg": "皖A12345",
        "b.jpg": "皖A00008",
        "c.jpg": "皖A99999",
    }
    rec_a_v1 = HistoryRecord(1, "a.jpg", "demo/a.jpg", auto_plate="皖A12345", final_plate="皖A12345",
                             raw_status="success", review_state="not_required", total_ms=100.0)
    rec_a_v2 = HistoryRecord(2, "a.jpg", "demo/a.jpg", auto_plate="皖A1234U", final_plate="皖A1234U",
                             raw_status="success", review_state="not_required", total_ms=300.0)
    rec_b = HistoryRecord(3, "b.jpg", "demo/b.jpg", auto_plate="皖A0000B", final_plate="皖A0000B",
                          raw_status="warning", review_state="pending", total_ms=200.0)
    rec_c = HistoryRecord(4, "c.jpg", "demo/c.jpg", auto_plate="皖A99999", final_plate="皖A99999",
                          raw_status="success", review_state="not_required", total_ms=400.0)
    rec_unknown = HistoryRecord(5, "unknown.jpg", "demo/unknown.jpg", auto_plate="皖A12345",
                                final_plate="皖A12345", raw_status="success", review_state="not_required")
    stats = compute_accuracy([rec_a_v1, rec_a_v2, rec_b, rec_c, rec_unknown], gt)
    # 5 条记录但 a 有两个版本 → 唯一图片 4 张，统计只用最新版本 a_v2
    assert stats.total == 4
    assert stats.known == 3
    assert stats.auto_correct == 1  # 仅 c 正确；a_v2/b 错
    assert stats.char_correct == 19  # c 7 + a_v2 6 + b 6
    assert stats.char_total == 21
    assert stats.char_accuracy == pytest.approx(19 / 21)
    assert stats.auto_success_total == 3  # a_v2 / c / unknown
    assert stats.auto_success_known == 2  # a_v2 / c
    assert stats.auto_success_correct == 1
    assert stats.auto_success_accuracy == pytest.approx(0.5)
    assert stats.false_auto_success_rate == pytest.approx(0.5)
    assert stats.auto_coverage == pytest.approx(3 / 4)
    assert stats.pending == 1
    assert stats.pending_rate == pytest.approx(0.25)
    assert stats.timing_mean_ms == pytest.approx((300 + 200 + 400) / 3)
    assert stats.timing_p95_ms is not None and stats.timing_p99_ms is not None
    data = stats.to_dict()
    assert data["plate_accuracy"] == pytest.approx(1 / 3)
    assert data["char_accuracy"] == pytest.approx(19 / 21)