"""人工复核中心与复核策略测试。"""
from __future__ import annotations

import json

import pytest

from gui.records import (
    HistoryRecord,
    append_review_audit,
    export_review_json,
    record_from_result,
    review_statistics,
)
from src.review_policy import (
    compute_review_assessment,
    validate_review_plate_input,
)


def _warning_result(**overrides):
    data = {
        "image_path": "demo/v298_c7_hkmacao_foreign.jpg",
        "plate_text": "G626",
        "raw_plate_text": "G626",
        "status": "warning",
        "confidence": 0.814,
        "detection_confidence": 0.60,
        "trust_score": 0.793,
        "format_valid": True,
        "region": "hongkong",
        "region_supported": True,
        "plate_type": "香港车牌",
        "detections": [{"bbox": [10, 10, 600, 420], "confidence": 0.60}],
        "warnings": ["低置信度字符 G:0.47"],
        "issues": [],
    }
    data.update(overrides)
    return data


def _result_with_image(width=1280, height=800, bbox=(400, 300, 520, 380), **overrides):
    import numpy as np

    result = _warning_result(
        detection_confidence=0.92,
        confidence=0.97,
        trust_score=0.96,
        warnings=[],
        status="success",
        image_path="demo/domestic_ok.jpg",
        plate_text="皖A12345",
        raw_plate_text="皖A12345",
        region="mainland",
        plate_type="蓝牌",
        detections=[{"bbox": list(bbox), "confidence": 0.92}],
    )
    result.update(overrides)
    result["original_image"] = np.zeros((height, width, 3), dtype=np.uint8)
    return result


def test_false_detection_is_hard_p0_trigger():
    assessment = compute_review_assessment(
        {
            "raw_status": "warning",
            "plate_text": "G626",
            "confidence": 0.814,
            "detection_confidence": 0.60,
            "trust_score": 0.793,
            "format_valid": True,
            "region_supported": True,
            "detections": [{"bbox": [10, 10, 600, 420]}],
            "image_width": 640,
            "image_height": 420,
        }
    )
    assert assessment["review_priority"] == "P0"
    assert "false_detection" in assessment["review_reasons"]


def test_normal_domestic_success_not_forced_to_review():
    assessment = compute_review_assessment(
        {
            "raw_status": "success",
            "plate_text": "皖A12345",
            "confidence": 0.97,
            "detection_confidence": 0.92,
            "trust_score": 0.96,
            "format_valid": True,
            "region_supported": True,
            "detections": [{"bbox": [400, 300, 520, 380]}],
            "image_width": 1280,
            "image_height": 800,
            "filename": "domestic_ok.jpg",
        }
    )
    if assessment["review_priority"] != "P3":
        assert assessment["review_priority"] in ("", "P3")
    assert "false_detection" not in assessment["review_reasons"]


def test_review_state_machine_confirm_manual_entry_reject_reopen_undo():
    record = record_from_result(_warning_result(), 1)
    assert record.review_state == "pending"
    assert record.effective_status == "pending"
    record.start_review()
    assert record.review_state == "in_progress"

    record.submit_review("confirm", reviewer_id="alice", reason_note="号码正确")
    assert record.raw_status == "warning"
    assert record.review_state == "approved"
    assert record.effective_status == "confirmed"
    assert record.review_history[-1]["action"] == "confirm"
    assert record.review_history[-1]["reviewer_id"] == "alice"
    assert record.review_history[-1]["event_id"]

    record.reopen_review(reason_note="发现新问题")
    assert record.review_state == "in_progress"
    assert record.effective_status == "pending"
    with pytest.raises(ValueError):
        record.reopen_review(reason_note="")

    record.submit_review("correct", "TN21BC6225", reason_code="character_misrecognition")
    assert record.final_plate == "TN21BC6225"
    assert record.corrected is True
    assert record.review_state == "approved"
    assert record.effective_status == "confirmed"
    assert record.review_history[-1]["action"] == "correct"
    assert record.review_history[-1]["changed_chars"]

    record.undo_last_review()
    assert record.review_history[-1]["action"] == "revert"
    assert record.final_plate == "G626"
    assert record.review_state == "in_progress"
    assert record.effective_status == "pending"

    record.submit_review("reject", reason_note="模糊遮挡")
    assert record.review_state == "rejected"
    assert record.effective_status == "unresolved"


def test_failed_record_manual_entry_keeps_raw_failed_and_auto_readonly():
    failed = {
        "image_path": "demo/fail.jpg",
        "plate_text": "",
        "status": "failed",
        "error": "未检测到车牌",
        "confidence": 0.0,
        "detection_confidence": 0.0,
        "detections": [],
        "region": "mainland",
        "region_supported": True,
        "format_valid": False,
        "trust_score": 0.0,
    }
    record = record_from_result(failed, 2)
    assert record.raw_status == "failed"
    assert record.review_priority == "P0"
    assert record.effective_status == "pending"
    with pytest.raises(ValueError):
        record.submit_review("confirm")
    record.submit_review("manual_entry", "皖A12345", reason_code="manual_entry")
    assert record.raw_status == "failed"
    assert record.auto_plate == ""
    assert record.final_plate == "皖A12345"
    assert record.review_state == "approved"
    assert record.effective_status == "manual_entry"


def test_validate_review_input_allows_foreign_without_mainland_rule():
    chk = validate_review_plate_input("tn21 bc-6225", region="foreign")
    assert chk["valid"] is True
    assert chk["normalized"] == "TN21BC6225"
    assert not chk["errors"]
    bad = validate_review_plate_input("皖A12345!", region="mainland")
    assert bad["valid"] is False
    assert validate_review_plate_input("", region="foreign")["valid"] is False


def test_audit_jsonl_and_json_export(tmp_path):
    record = record_from_result(_warning_result(), 1)
    record.submit_review("correct", "TN21BC6225", reason_code="character_misrecognition")
    log_path = tmp_path / "audit.jsonl"
    for event in record.review_history:
        append_review_audit(event, log_path)
    lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    payload = json.loads(lines[0])
    assert payload["action"] == "correct"
    assert payload["before_plate"] == "G626"
    assert payload["after_plate"] == "TN21BC6225"

    out = export_review_json(tmp_path / "review.json", [record])
    data = json.loads(out.read_text(encoding="utf-8"))
    entry = data[record.record_id]
    assert entry["auto_result"]["auto_plate"] == "G626"
    assert entry["final_result"]["final_plate"] == "TN21BC6225"
    assert entry["final_result"]["effective_status"] == "confirmed"
    assert len(entry["review_history"]) == 1

    stats = review_statistics([record])
    assert stats["approved"] == 1
    assert stats["corrected_count"] == 1
    assert stats["correction_rate"] == 1.0


def test_review_center_offscreen_submit_jump_and_filter(tmp_path, monkeypatch):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    import gui.review_center as review_center_module
    from gui.review_center import ReviewCenterWindow

    app = QApplication.instance() or QApplication([])
    audit_path = tmp_path / "audit.jsonl"
    monkeypatch.setattr(
        review_center_module,
        "append_review_audit",
        lambda event: append_review_audit(event, audit_path),
    )

    rec1 = record_from_result(_warning_result(plate_text="G626", image_path="demo/first.jpg"), 1)
    rec1.filename = "first.jpg"
    rec2 = record_from_result(_warning_result(plate_text="G627", image_path="demo/second.jpg"), 2)
    rec2.filename = "second.jpg"
    records = [rec1, rec2]
    window = ReviewCenterWindow(records)
    try:
        assert window._current is not None
        assert window._filter_key == "pending"
        assert len(window._queue_records_cache) == 2
        first = window._current
        window._submit("confirm")
        assert first.review_state == "approved"
        assert first.effective_status == "confirmed"
        assert len(audit_path.read_text(encoding="utf-8").splitlines()) == 1
        # 保存成功后自动跳到下一条待复核
        assert window._current is not first
        second = window._current
        assert second is not None
        window.plate_edit.setText("G627")
        window._submit("confirm")
        assert second.review_state == "approved"
        assert window.summary_labels["pending"].text() == "0"
        assert window.summary_labels["completed"].text() == "2"
        # 已完成筛选可回看，撤销会追加 revert 事件
        window._set_filter("completed")
        assert len(window._queue_records_cache) == 2
        window._current = first
        window._present_current()
        window._undo_last()
        assert first.review_state == "in_progress"
        assert first.review_history[-1]["action"] == "revert"
        assert len(audit_path.read_text(encoding="utf-8").splitlines()) == 3
    finally:
        window.close()
        window.deleteLater()
        app.processEvents()


def test_review_center_persistence_failure_does_not_jump(monkeypatch):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    import gui.review_center as review_center_module
    from gui.review_center import ReviewCenterWindow

    app = QApplication.instance() or QApplication([])

    def boom(_event):
        raise OSError("disk full")

    monkeypatch.setattr(review_center_module, "append_review_audit", boom)
    rec1 = record_from_result(_warning_result(plate_text="G626", image_path="demo/a.jpg"), 1)
    rec2 = record_from_result(_warning_result(plate_text="G627", image_path="demo/b.jpg"), 2)
    records = [rec1, rec2]
    window = ReviewCenterWindow(records)
    try:
        first = window._current
        assert first is rec1
        ok = window._submit("confirm")
        assert ok is False
        assert window._current is first
        assert rec1.review_state == "in_progress"
        assert rec1.effective_status == "pending"
        assert rec1.review_history == []
    finally:
        window.close()
        window.deleteLater()
        app.processEvents()


def test_review_center_initial_record_and_focus_record_switch_filter():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from gui.review_center import ReviewCenterWindow

    app = QApplication.instance() or QApplication([])
    rec1 = record_from_result(_warning_result(plate_text="G626", image_path="demo/r1.jpg"), 1)
    rec1.filename = "first.jpg"
    rec2 = record_from_result(_warning_result(plate_text="G627", image_path="demo/r2.jpg"), 2)
    rec2.filename = "second.jpg"
    rec3 = record_from_result(_warning_result(plate_text="G628", image_path="demo/r3.jpg"), 3)
    rec3.filename = "third.jpg"
    records = [rec1, rec2, rec3]
    window = ReviewCenterWindow(records, initial_record=rec3)
    try:
        # 打开即定位到指定记录（即使它不在队列首条）
        assert window._current is rec3
        selected = window.queue_table.selectionModel().selectedRows()
        assert selected and window._queue_records_cache[selected[0].row()] is rec3
        assert window.plate_edit.text() == "G628"
        # 指定记录不在当前「待复核」筛选里（已复核）时自动切到能看见它的队列
        rec1.submit_review("confirm", reviewer_id="alice", reason_note="号码正确")
        assert window.focus_record(rec1) is True
        assert window._current is rec1
        assert window._filter_key == "completed"
        selected = window.queue_table.selectionModel().selectedRows()
        assert selected and window._queue_records_cache[selected[0].row()] is rec1
        assert window.plate_edit.text() == "G626"
        # 聚焦后仍可切回待复核队列
        window._set_filter("pending")
        assert len(window._queue_records_cache) == 2
    finally:
        window.close()
        window.deleteLater()
        app.processEvents()