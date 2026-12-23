"""Offline CTC top-k sequence feasibility check for round-3 candidate decoder.

Read-only: runs the frozen baseline pipeline with return_images=True to obtain
CTC logits for the eight-character repair-eligible dev cases plus the known
v279 risk case, then performs offline prefix beam search and format-constrained
candidate analysis. Outputs only under experiments/round3_audit/.
"""
from __future__ import annotations

import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.config import BLANK_IDX, CHARS  # noqa: E402
from src.plate_region import validate_region_format  # noqa: E402

OUT = Path(__file__).resolve().parent


def log_softmax_np(x):
    m = np.max(x, axis=1, keepdims=True)
    y = x - m
    return y - np.log(np.sum(np.exp(y), axis=1, keepdims=True))


def ctc_prefix_beam(logits, beam_width=128, topk=5):
    """Exact-sum prefix beam search over a small top-k character set per frame."""
    logp = log_softmax_np(logits)
    beams = {"": (0.0, -math.inf)}  # prefix -> (log p ending blank, log p ending nonblank)
    for t in range(logp.shape[0]):
        lp = logp[t]
        rows = beams.items()
        new = {}

        def add(prefix, blank, val):
            if val == -math.inf:
                return
            pb, pnb = new.get(prefix, (-math.inf, -math.inf))
            if blank:
                pb = np.logaddexp(pb, val)
            else:
                pnb = np.logaddexp(pnb, val)
            new[prefix] = (pb, pnb)

        idx_top = np.argsort(lp)[::-1][:topk]
        for prefix, (pb, pnb) in rows:
            pt = np.logaddexp(pb, pnb)
            add(prefix, True, pt + lp[BLANK_IDX])
            last = prefix[-1] if prefix else None
            for ci in idx_top:
                if ci == BLANK_IDX:
                    continue
                ch = CHARS[int(ci)]
                v = lp[ci]
                if prefix and last == ch:
                    add(prefix, False, pnb + v)       # repeated char collapses
                    add(prefix + ch, False, pb + v)   # new char after blank
                else:
                    add(prefix + ch, False, pt + v)
        beams = dict(sorted(new.items(),
                            key=lambda kv: np.logaddexp(kv[1][0], kv[1][1]),
                            reverse=True)[:beam_width])
    rows = []
    for prefix, (pb, pnb) in beams.items():
        rows.append((prefix, float(np.logaddexp(pb, pnb))))
    rows.sort(key=lambda x: x[1], reverse=True)
    return rows


def greedy_decode(logits):
    # local greedy to verify beam's top path matches baseline raw text
    idx = np.argmax(logits, axis=1)
    out = []
    prev = None
    for i in idx:
        i = int(i)
        if i != prev and i != BLANK_IDX:
            out.append(CHARS[i])
        prev = i
    return "".join(out)


def analyse_case(vid, rel_path, raw_text, gt_ref, baseline_final, pipe):
    res = pipe.recognize_vehicle(str(ROOT / "dataset" / rel_path), return_images=True)
    logits = res.get("logits")
    out = {"id": vid, "raw_saved": raw_text, "raw_inferred": res.get("raw_plate_text"),
           "final_saved": baseline_final, "gt_ref": gt_ref,
           "logits_shape": list(logits.shape) if logits is not None else None}
    if logits is None:
        return out
    greedy = greedy_decode(logits)
    out["greedy_text"] = greedy
    out["greedy_matches_saved_raw"] = (greedy == raw_text)
    t0 = time.perf_counter()
    beams = ctc_prefix_beam(logits, beam_width=256, topk=6)
    out["beam_search_ms_python_offline"] = round((time.perf_counter() - t0) * 1000, 2)
    out["beam_top_raw"] = [{"text": t, "logprob": round(lp, 6)} for t, lp in beams[:15]]
    top_lp = beams[0][1]
    out["beam_top_relative"] = [
        {"text": t, "logprob": round(lp, 6),
         "rel_to_top": round(float(math.exp(lp - top_lp)), 6)}
        for t, lp in beams[:15]
    ]
    # format-constrained valid mainland 7-char candidates from the beam
    valid = []
    seen = set()
    for text, lp in beams:
        if text in seen:
            continue
        seen.add(text)
        if len(text) == 7 and validate_region_format(text, "mainland")["format_valid"]:
            valid.append((text, lp))
    out["valid_mainland_7_in_beam"] = len(valid)
    if valid:
        vtop = valid[0][1]
        out["valid_top"] = [
            {"text": t, "logprob": round(lp, 6),
             "rel_to_valid_top": round(float(math.exp(lp - vtop)), 6),
             "is_baseline_final": bool(baseline_final and t == baseline_final),
             "is_gt_ref": bool(gt_ref and t == gt_ref)}
            for t, lp in valid[:12]
        ]
        out["valid_top1_top2_logprob_margin"] = (
            round(valid[0][1] - valid[1][1], 6) if len(valid) >= 2 else None)
        out["valid_top1_top2_relative_ratio"] = (
            round(float(math.exp(valid[0][1] - valid[1][1])), 6) if len(valid) >= 2 else None)
        # rank of the baseline selected text among valid candidates
        b = [(i + 1, t, lp) for i, (t, lp) in enumerate(valid) if t == baseline_final]
        out["baseline_final_valid_rank"] = b[0][0] if b else None
        out["baseline_final_logprob"] = round(b[0][2], 6) if b else None
        g = [(i + 1, t, lp) for i, (t, lp) in enumerate(valid) if t == gt_ref]
        out["gt_ref_valid_rank"] = g[0][0] if g else None
    return out


def main():
    rows = {r["id"]: r for r in csv.DictReader(open(ROOT / "dataset" / "annotations" / "ground_truth.csv",
                                                    encoding="utf-8-sig"))}
    dev = json.load(open(ROOT / "tools" / "tmp" / "dev210_round2.json", encoding="utf-8"))
    test = json.load(open(ROOT / "tools" / "tmp" / "test90_round2.json", encoding="utf-8"))
    cand = json.load(open(OUT / "candidate_feasibility.json", encoding="utf-8"))
    ids = [c["id"] for c in cand["dev"]["cases"]] + ["v279"]

    # import lazily so the script's beam utilities can be tested without loading torch
    from src.pipeline import get_pipeline
    pipe = get_pipeline(device="auto")
    out = {"ids": ids, "cases": {}}
    for vid in ids:
        p = dev.get(vid) or test[vid]
        raw = p.get("raw_plate_text") if p.get("raw_plate_text") is not None else p.get("plate_text")
        r = rows[vid]
        out["cases"][vid] = analyse_case(vid, r["rel_path"], raw, r["plate_text_norm"],
                                         p.get("plate_text"), pipe)
        print(vid, "done", out["cases"][vid].get("greedy_matches_saved_raw"),
              out["cases"][vid].get("baseline_final_valid_rank"),
              out["cases"][vid].get("valid_top1_top2_logprob_margin"))
    json.dump(out, open(OUT / "ctc_candidate_feasibility.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("wrote", OUT / "ctc_candidate_feasibility.json")


if __name__ == "__main__":
    main()