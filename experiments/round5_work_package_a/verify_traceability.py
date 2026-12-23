#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""第五阶段工作包 A 真实 GUI / 模型端到端验证（offscreen）。

验证 v240（8→7 修复）、v279（地区升级风险）、v051/v196（历史修复样本）、v141（失败）：
1) 历史表“原始OCR”列显示 raw_plate_text，而非修复后文本；
2) 追踪信息展示 raw→final、删除动作、地区决策与字符置信度；
3) 失败页不再把 unknown/未知/不合法隐藏为“—”；
4) CSV 导出包含全部追踪列；
5) 保存重跑后的界面/落盘一致性核对（含 record.json 追踪字段）。

全部输出只写入 experiments/round5_work_package_a/，不覆盖既有结果。
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QEventLoop, QTimer  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

import gui.main as gui_main  # noqa: E402
from gui.records import CSV_FIELDS, read_records_csv  # noqa: E402
from gui.theme import apply_theme  # noqa: E402

OUT = Path(__file__).resolve().parent
SHOTS = OUT / "gui_screens"
SHOTS.mkdir(parents=True, exist_ok=True)


def wait_until(pred: Callable[[], bool], timeout_s: float = 180.0, poll_ms: int = 50) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        app = QApplication.instance()
        if app is not None:
            app.processEvents()
        if pred():
            return True
        loop = QEventLoop()
        QTimer.singleShot(poll_ms, loop.quit)
        loop.exec()
    return bool(pred())


def main() -> int:
    gui_main.PREDICTIONS_DIR = OUT / "gui_save"
    gui_main.PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)

    app = QApplication.instance() or QApplication([])
    apply_theme(app)

    sample_paths = [
        ROOT / "dataset/vehicles/dev/v240_c6_challenge.jpg",
        ROOT / "dataset/vehicles/test/v279_c7_hkmacao_foreign.jpg",
        ROOT / "dataset/vehicles/dev/v051_c2_tilt.jpg",
        ROOT / "dataset/vehicles/dev/v196_c5_blurfar.jpg",
        ROOT / "dataset/vehicles/dev/v141_c4_rainfog.jpg",
    ]
    specs = [
        ("v240", "8→7 修复与原始OCR追踪"),
        ("v279", "地区升级风险样本追踪"),
        ("v051", "倾斜场景历史修复样本"),
        ("v196", "模糊远距历史修复样本"),
        ("v141", "无检测失败契约"),
    ]
    w = gui_main.MainWindow(preload_images=[str(p) for p in sample_paths])
    w.show()
    app.processEvents()

    evidence: dict[str, Any] = {
        "platform": os.environ.get("QT_QPA_PLATFORM"),
        "window_size": [w.width(), w.height()],
        "table_headers": list(gui_main.TABLE_HEADERS),
        "csv_columns": list(CSV_FIELDS),
        "checks": [],
        "samples": [],
        "screenshots": [],
        "save_consistency": {},
        "csv": {},
    }

    def check(name: str, ok: bool, detail: Any = "") -> bool:
        evidence["checks"].append({"name": name, "ok": bool(ok), "detail": str(detail)})
        print(("PASS " if ok else "FAIL ") + name + (f" :: {detail}" if detail else ""), flush=True)
        return bool(ok)

    def shot(name: str) -> None:
        path = SHOTS / name
        pix = w.grab()
        ok = bool(pix.save(str(path), "PNG"))
        evidence["screenshots"].append({"name": name, "ok": ok, "size": [pix.width(), pix.height()], "path": str(path)})
        app.processEvents()

    ready = wait_until(lambda: w.model_state in ("ready", "error"), 240.0)
    check("gui_warmup_finished", ready and w.model_state == "ready", f"state={w.model_state}, error={w.warmup_error}")
    if w.model_state != "ready":
        (OUT / "traceability_results.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8")
        return 2

    for idx, (label, desc) in enumerate(specs):
        check(f"{label}_show_image", w.show_image_at(idx), f"idx={idx}, path={w.display_path}")
        before = len(w.records)
        started = w.start_recognition()
        finished = wait_until(lambda: (not w.is_busy) and len(w.records) > before, 120.0)
        check(f"{label}_single_finished", bool(started) and finished, f"started={started}, records={len(w.records)}")
        if not (started and finished):
            continue
        rec = w.records[-1]
        res = rec.result or {}
        row_idx = len(w.records) - 1
        table_final = w.history_table.item(row_idx, 2).text()
        table_raw = w.history_table.item(row_idx, 3).text()
        trace_text = w.trace_label.text()
        trace_tip = w.trace_label.toolTip()
        pp = rec.postprocess if isinstance(rec.postprocess, dict) else {}
        rd = rec.region_decision if isinstance(rec.region_decision, dict) else {}

        check(f"{label}_tracking_fields_present", all(k in res for k in (
            "raw_plate_text", "raw_char_confidences", "char_confidences", "postprocess",
            "region_decision", "plate_style", "detections", "suggestion", "confidence_source", "enhancement",
        )), f"keys={[k for k in ('raw_plate_text','postprocess','region_decision','plate_style') if k in res]}")
        check(f"{label}_record_has_tracking", rec.raw_plate_text == str(res.get("raw_plate_text") or "").strip()
              and rec.region_decision == (res.get("region_decision") if isinstance(res.get("region_decision"), dict) else None),
              f"raw={rec.raw_plate_text!r}, region_decision={rec.region_decision}")
        check(f"{label}_history_raw_column", table_raw == (rec.raw_plate_text or "—"), f"table原始OCR={table_raw!r}, raw={rec.raw_plate_text!r}")

        if label in ("v240", "v279", "v051", "v196"):
            check(f"{label}_repair_applied", bool(pp.get("repair_applied")) and rec.raw_plate_text != rec.auto_plate,
                  f"raw={rec.raw_plate_text!r} -> auto={rec.auto_plate!r}, postprocess={pp}")
            check(f"{label}_trace_shows_raw_and_final",
                  rec.raw_plate_text in trace_text and rec.auto_plate in trace_text
                  and "地区决策" in trace_text and "字符置信度" in trace_text,
                  trace_text.replace("\n", " | "))
            check(f"{label}_trace_tooltip_has_confidences",
                  "原始字符置信度" in trace_tip and "最终字符置信度" in trace_tip and "地区判定原因" in trace_tip,
                  f"tooltip_len={len(trace_tip)}")
        if label == "v279":
            check("v279_region_upgrade_visible",
                  rec.raw_plate_text == "皖D11UR14" and rec.auto_plate == "皖D11R14"
                  and pp.get("removed_char") == "U" and pp.get("removed_index") == 4
                  and rec.region == "mainland" and rd.get("final_region") == "mainland",
                  f"raw={rec.raw_plate_text!r}, auto={rec.auto_plate!r}, pp={pp}, region={rec.region}")
        if label == "v141":
            check("v141_failure_meta_not_dashes",
                  "类别：未知" in w.meta_label.text() and "地区：未知" in w.meta_label.text()
                  and "格式校验：不合法" in w.meta_label.text(),
                  w.meta_label.text())
            check("v141_failure_trace_unknown",
                  "原始 OCR：—" in trace_text and "unknown" in trace_text,
                  trace_text.replace("\n", " | "))

        evidence["samples"].append({
            "label": label,
            "description": desc,
            "image": rec.image_path,
            "status": rec.effective_status,
            "raw_plate_text": rec.raw_plate_text,
            "auto_plate": rec.auto_plate,
            "final_plate": rec.final_plate,
            "plate_type": rec.plate_type,
            "region": rec.region,
            "format_valid": rec.format_valid,
            "trust_score": rec.trust_score,
            "postprocess": pp or None,
            "region_decision": rd or None,
            "plate_style": rec.plate_style,
            "confidence_source": rec.confidence_source,
            "char_confidences": rec.char_confidences,
            "raw_char_confidences": rec.raw_char_confidences,
            "table_final": table_final,
            "table_raw": table_raw,
            "trace_text": trace_text,
            "trace_tooltip": trace_tip,
            "meta_label": w.meta_label.text(),
        })

        if label == "v240":
            shot("gui_v240_trace.png")
            # 真实保存重跑：核对界面记录与落盘结果是否一致，并写 record.json
            saved_started = w.save_current_result()
            saved_done = wait_until(lambda: (not w.is_busy) and rec.save_consistency is not None, 120.0)
            consistency = rec.save_consistency or {}
            check("v240_save_rerun_finished", bool(saved_started) and saved_done, f"started={saved_started}, done={saved_done}")
            check("v240_save_consistency_true", bool(consistency.get("consistent")), consistency)
            sidecar_path = None
            for p in rec.saved_paths.values():
                candidate = Path(p).parent / "record.json"
                if candidate.is_file():
                    sidecar_path = candidate
                    break
            if sidecar_path is None:
                found = sorted(gui_main.PREDICTIONS_DIR.glob("**/record.json"))
                if found:
                    sidecar_path = max(found, key=lambda p: p.stat().st_mtime)
            if sidecar_path and sidecar_path.is_file():
                sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
                check("v240_record_json_has_tracking",
                      sidecar.get("raw_plate_text") == "浙J1NC535"
                      and (sidecar.get("postprocess") or {}).get("removed_char") == "1"
                      and (sidecar.get("region_decision") or {}).get("matched_rule") == "mainland_normal_7"
                      and sidecar.get("save_consistency", {}).get("consistent") is True,
                      f"sidecar={sidecar_path}")
                evidence["save_consistency"] = {
                    "result": consistency,
                    "sidecar_path": str(sidecar_path),
                    "sidecar_raw_plate_text": sidecar.get("raw_plate_text"),
                    "sidecar_postprocess": sidecar.get("postprocess"),
                    "sidecar_region_decision": sidecar.get("region_decision"),
                }
            else:
                check("v240_record_json_has_tracking", False, "record.json not found")
        elif label == "v279":
            shot("gui_v279_risk.png")
        elif label == "v051":
            shot("gui_v051_trace.png")
        elif label == "v196":
            shot("gui_v196_trace.png")
        elif label == "v141":
            shot("gui_v141_failed_meta.png")

    # 导出 CSV 并核验追踪列
    csv_path = OUT / "gui_records_traceability.csv"
    exported = w.export_records_csv(csv_path)
    check("csv_exported", Path(str(exported)).is_file(), str(exported))
    if Path(str(exported)).is_file():
        header, rows = read_records_csv(exported)
        check("csv_header_matches_fields", header == CSV_FIELDS, f"cols={len(header)}")
        check("csv_has_tracking_columns", all(c in header for c in (
            "原始OCR文本", "修复前文本", "修复后文本", "修复操作", "修复原因",
            "原始字符置信度", "最终字符置信度", "地区判定来源", "文本预判地区",
            "最终判定地区", "地区匹配规则", "地区判定原因", "置信度来源",
            "车牌样式证据", "检测框信息", "处理建议", "增强信息",
        )), f"cols={len(header)}")
        check("csv_rows_match_records", len(rows) == len(w.records), f"rows={len(rows)}, records={len(w.records)}")
        checks = []
        for r in rows:
            rec = next((x for x in w.records if str(x.index) == r.get("序号")), None)
            if rec is not None:
                checks.append(r.get("原始OCR文本") == rec.raw_plate_text)
        check("csv_raw_column_matches_records", bool(checks) and all(checks), f"n={len(checks)}")
        evidence["csv"] = {"path": str(exported), "columns": len(header), "rows": len(rows)}

    w.close()
    app.processEvents()
    evidence["all_passed"] = all(item["ok"] for item in evidence["checks"])
    (OUT / "traceability_results.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"all_passed={evidence['all_passed']} checks={len(evidence['checks'])}", flush=True)
    return 0 if evidence["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())