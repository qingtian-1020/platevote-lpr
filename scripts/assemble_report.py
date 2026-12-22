# -*- coding: utf-8 -*-
"""组装 docs/technical_report.md：p0 摘要 + p1..p5 + p5b（第 10 章）+ p6（第 11 章 + 附录，标题降一级）+ p7 参考文献。

用法：.venv/Scripts/python.exe -X utf8 scripts/assemble_report.py
"""
import io
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PARTS = ROOT / "docs" / "reports" / "parts"
ORDER = [
    "p0_front.md",
    "p1_ch1_ch2.md",
    "p2_ch3.md",
    "p3_ch4_ch6.md",
    "p4_ch7_ch8.md",
    "p5_ch9.md",
    "p5b_ch10_perf.md",
    "p6_ch11_appendices.md",
    "p7_refs.md",
]


def shift_headings(text: str) -> str:
    """p6 使用 #/##/### 三级；统一降一级到 ##/###/####（代码块内不动）。"""
    out = []
    in_fence = False
    for line in text.split("\n"):
        if re.match(r"^\s*```", line):
            in_fence = not in_fence
            out.append(line)
            continue
        if not in_fence:
            if line.startswith("#### "):
                line = "#" + line
            elif line.startswith("### "):
                line = "#" + line
            elif line.startswith("## "):
                line = "#" + line
            elif line.startswith("# "):
                line = "#" + line
        out.append(line)
    return "\n".join(out)


def _strip_fences(text: str) -> str:
    """去掉 ``` 围栏代码块，避免把代码注释当成 Markdown 标题/表格。"""
    out, in_fence = [], False
    for line in text.split("\n"):
        if re.match(r"^\s*```", line):
            in_fence = not in_fence
            out.append("")
            continue
        out.append("" if in_fence else line)
    return "\n".join(out)


def main() -> int:
    chunks = []
    report = {}
    for name in ORDER:
        p = PARTS / name
        t = io.open(p, encoding="utf-8").read().strip("\n")
        if name == "p6_ch11_appendices.md":
            t = shift_headings(t)
        chunks.append(t)
        report[name] = len(t)
    md = "\n\n".join(chunks) + "\n"
    out = ROOT / "docs" / "technical_report.md"
    io.open(out, "w", encoding="utf-8", newline="\n").write(md)

    # ---- 自检 ----
    body = _strip_fences(md)
    h1 = re.findall(r"^# (?!#)(.+)$", body, flags=re.M)
    h2 = re.findall(r"^## (?!#)(.+)$", body, flags=re.M)
    h3 = re.findall(r"^### (?!#)(.+)$", body, flags=re.M)
    h4 = re.findall(r"^#### (?!#)(.+)$", body, flags=re.M)
    chapters = [x for x in h2 if re.match(r"^第\s*\d+\s*章", x)]
    figs = re.findall(r"!\[([^\]]*)\]\(([^)]+)\)", md)
    tables = re.findall(r"^\*\*表\s*([0-9A-E]+)-(\d+)[^*]*\*\*", body, flags=re.M)
    table_seps = len(re.findall(r"^\|\s*---", body, flags=re.M))
    missing = []
    for alt, rel in figs:
        fp = (ROOT / "docs" / rel).resolve()
        if not fp.exists():
            missing.append(rel)
    print("assembled:", out, "chars:", len(md))
    print("h1:", len(h1), h1[:5], "...")
    print("h2:", len(h2), "chapters:", len(chapters), [c[:18] for c in chapters])
    print("h3:", len(h3), "h4:", len(h4))
    print("figures:", len(figs), "missing:", missing)
    print("tables(captions):", len(tables), [f"{a}-{b}" for a, b in tables], "table_rows(sep):", table_seps)
    print("parts:", report)
    ok = (
        len(chapters) == 11
        and len(missing) == 0
        and len(h1) == 0
        and len(figs) >= 20
        and len(tables) >= table_seps >= 20
    )
    print("SELF-CHECK:", "OK" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
