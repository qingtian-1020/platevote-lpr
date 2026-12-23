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
            record_from_result(_v240_result(), 1, batch_id="batch_20261223_153910_01"),
            record_from_result(_v240_result(), 2, batch_id="batch_20261223_153910_01"),
            record_from_result(_v240_result(), 3, batch_id="batch_20261223_153910_02"),
            record_from_result(_v240_result(), 4, batch_id="single_20261223_154102_01"),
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


def test_confirm_pending_jumps_to_next_pending_and_skips_success():
    PySide6 = pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from gui.main import MainWindow

    app = QApplication.instance() or QApplication([])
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


def test_gui_status_filter_buttons_and_accuracy_label():
    PySide6 = pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from gui.main import MainWindow

    app = QApplication.instance() or QApplication([])
    window = MainWindow(auto_warmup=False)
    try:
        success = record_from_result(dict(_v240_result(), status="success", warnings=[]), 1, batch_id="batch_x")
        success.filename = "ok.jpg"
        warning = record_from_result(_v240_result(), 2, batch_id="batch_x")
        warning.filename = "wrong.jpg"
        failed = record_from_result(_failed_result_dict(), 3, batch_id="batch_x")
        failed.filename = "fail.jpg"
        reviewed = record_from_result(_v240_result(), 4, batch_id="batch_x")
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
        assert window.count_labels["all"].text() == "全部 4"
        assert window.count_labels["success"].text() == "成功 1"
        assert window.count_labels["warning"].text() == "待复核 1"
        assert window.count_labels["failed"].text() == "失败 1"
        assert window.count_labels["reviewed"].text() == "已复核 1"
        assert "正确率 25.0%（1/4）" in window.accuracy_label.text()

        # 点击「待复核」→ 只显示对应集合，并选中该集合第一条
        window.count_labels["warning"].click()
        assert window._history_filter == "warning"
        assert window.history_table.rowCount() == 1
        assert window.current_record is warning
        assert window.count_labels["warning"].isChecked()
        assert "正确率 0.0%（0/1）" in window.accuracy_label.text()

        # 再次点击当前状态 → 取消筛选回到全部
        window.count_labels["warning"].click()
        assert window._history_filter == "all"
        assert window.history_table.rowCount() == 4
        assert window.count_labels["all"].isChecked()
        assert "正确率 25.0%（1/4）" in window.accuracy_label.text()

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
        assert "正确率 0.0%（0/1）" in window.accuracy_label.text()
        assert "人工复核后正确率：100.0%（1/1" in window.accuracy_label.toolTip()

        # 点「全部」按钮恢复完整列表
        window.count_labels["all"].click()
        assert window._history_filter == "all"
        assert window.history_table.rowCount() == 4
    finally:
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