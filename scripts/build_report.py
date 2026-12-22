"""从 docs/technical_report.md 构建 docs/technical_report.docx 并校验。

用法（在项目根目录执行）：
    .venv/Scripts/python.exe scripts/build_report.py
    .venv/Scripts/python.exe scripts/build_report.py --no-word        # 不用本机 Word 更新目录域/导出预览
    .venv/Scripts/python.exe scripts/build_report.py --md docs/technical_report.md --out docs/technical_report.docx

功能：
    - 读取 Markdown（标题/段落/粗体/行内代码/列表/引用/代码块/表格/图片），生成规范排版的 DOCX
    - 封面（docs/reports/report_meta.json）+ 摘要 + 目录域 + 正文十一章 + 参考文献/附录
    - 页眉页脚（页眉：报告标题 + “技术报告”；页脚：第 X 页 / 共 Y 页 域）
    - 中文字体：正文宋体 + Times New Roman，标题微软雅黑，代码 Consolas
    - 三线表（表头浅蓝底、跨页重复表头、固定列宽），图题居中、表题居中
    - 可选调用本机 Microsoft Word（COM）更新目录域并导出预览 PDF（docs/reports/technical_report_preview.pdf）
    - 构建后校验：DOCX 可打开、章节数（须 11 章）、图片数、表格数、字数、目录条目数、页数；
      结果打印为 JSON 并写入 docs/reports/report_build_log.json
    - 校验失败（缺图、章节数不符、DOCX 无法打开、图片/表格数不一致）时退出码为 2
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

try:
    from docx import Document
    from docx.enum.section import WD_SECTION
    from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING, WD_TAB_ALIGNMENT, WD_TAB_LEADER
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Cm, Pt, RGBColor
    from docx.enum.style import WD_STYLE_TYPE
    from PIL import Image
except Exception as exc:  # pragma: no cover
    print(f"[build_report] 缺少依赖：{exc}\n请先安装：.venv/Scripts/python.exe -m pip install python-docx pillow", file=sys.stderr)
    raise SystemExit(3)

# ── 版式常量 ──────────────────────────────────────────────
PAGE_W, PAGE_H = 21.0, 29.7          # A4
MARGIN_LR, MARGIN_TB = 2.4, 2.4      # cm
CONTENT_W = PAGE_W - 2 * MARGIN_LR   # 16.2 cm
BODY_FONT_EA = "宋体"
BODY_FONT_ASCII = "Times New Roman"
HEAD_FONT_EA = "微软雅黑"
HEAD_FONT_ASCII = "Microsoft YaHei"
CODE_FONT = "Consolas"
C_INK = RGBColor(0x1F, 0x29, 0x37)
C_HEAD = RGBColor(0x1F, 0x38, 0x64)
C_SUB = RGBColor(0x0E, 0x74, 0x90)
C_MUTED = RGBColor(0x55, 0x60, 0x70)
C_LINK = RGBColor(0x1D, 0x4E, 0xD8)

IMG_EXT = (".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp")


# ══════════════════════════════════════════════════════════
# 低层 XML / 样式辅助
# ══════════════════════════════════════════════════════════
def set_run_font(run, ascii_font=None, ea_font=None, size=None, bold=None,
                 italic=None, color=None):
    """设置 run 的中西文字体与字号/颜色。"""
    if ascii_font:
        run.font.name = ascii_font
    if ea_font:
        rpr = run._element.get_or_add_rPr()
        rfonts = rpr.find(qn("w:rFonts"))
        if rfonts is None:
            rfonts = OxmlElement("w:rFonts")
            rpr.insert(0, rfonts)
        rfonts.set(qn("w:ascii"), ascii_font or ea_font)
        rfonts.set(qn("w:hAnsi"), ascii_font or ea_font)
        rfonts.set(qn("w:eastAsia"), ea_font)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.font.bold = bold
    if italic is not None:
        run.font.italic = italic
    if color is not None:
        run.font.color.rgb = color


def _clear_theme_color(font_el):
    """移除 w:color 上的主题色属性，避免覆盖显式 RGB。"""
    color = font_el.find(qn("w:color"))
    if color is None:
        return
    for attr in ("w:themeColor", "w:themeShade", "w:themeTint"):
        if color.get(qn(attr)) is not None:
            del color.attrib[qn(attr)]


def style_font(style, ascii_font, ea_font, size=None, bold=None, color=None,
               italic=None):
    style.font.name = ascii_font
    rpr = style.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    rfonts.set(qn("w:ascii"), ascii_font)
    rfonts.set(qn("w:hAnsi"), ascii_font)
    rfonts.set(qn("w:eastAsia"), ea_font)
    if size is not None:
        style.font.size = Pt(size)
    if bold is not None:
        style.font.bold = bold
    if italic is not None:
        style.font.italic = italic
    if color is not None:
        style.font.color.rgb = color
        _clear_theme_color(rpr)


def shade(element_pr, fill):
    """给 pPr / tcPr 增加底纹。"""
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    element_pr.append(shd)


def set_cell_border(cell, **kwargs):
    """设置单元格边框：top/bottom/left/right = dict(sz=..., color=..., val='single')。"""
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    tcBorders = tcPr.find(qn("w:tcBorders"))
    if tcBorders is None:
        tcBorders = OxmlElement("w:tcBorders")
        tcPr.append(tcBorders)
    for edge in ("top", "left", "bottom", "right"):
        if edge in kwargs:
            spec = kwargs[edge]
            el = tcBorders.find(qn(f"w:{edge}"))
            if el is None:
                el = OxmlElement(f"w:{edge}")
                tcBorders.append(el)
            el.set(qn("w:val"), spec.get("val", "single"))
            el.set(qn("w:sz"), str(spec.get("sz", 6)))
            el.set(qn("w:space"), "0")
            el.set(qn("w:color"), spec.get("color", "1F3864"))


def set_table_borders(table, top=None, bottom=None, inside_h=None, inside_v=None,
                      left=None, right=None):
    tbl = table._tbl
    tblPr = tbl.tblPr
    borders = tblPr.find(qn("w:tblBorders"))
    if borders is None:
        borders = OxmlElement("w:tblBorders")
        tblPr.append(borders)
    specs = {"top": top, "bottom": bottom, "insideH": inside_h,
             "insideV": inside_v, "left": left, "right": right}
    for name, spec in specs.items():
        el = borders.find(qn(f"w:{name}"))
        if el is None:
            el = OxmlElement(f"w:{name}")
            borders.append(el)
        if spec is None:
            el.set(qn("w:val"), "nil")
        else:
            el.set(qn("w:val"), spec.get("val", "single"))
            el.set(qn("w:sz"), str(spec.get("sz", 8)))
            el.set(qn("w:space"), "0")
            el.set(qn("w:color"), spec.get("color", "1F3864"))


def set_cell_margins(table, top=40, bottom=40, left=85, right=85):
    """表格单元格内边距（dxa，1/20 pt）。"""
    tblPr = table._tbl.tblPr
    mar = tblPr.find(qn("w:tblCellMar"))
    if mar is None:
        mar = OxmlElement("w:tblCellMar")
        tblPr.append(mar)
    for name, val in (("top", top), ("left", left), ("bottom", bottom), ("right", right)):
        el = mar.find(qn(f"w:{name}"))
        if el is None:
            el = OxmlElement(f"w:{name}")
            mar.append(el)
        el.set(qn("w:w"), str(val))
        el.set(qn("w:type"), "dxa")


def set_col_widths(table, widths_cm):
    """固定表格列宽（tblGrid + 每个单元格）。"""
    table.autofit = False
    tblPr = table._tbl.tblPr
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    tblPr.append(layout)
    tblW = tblPr.find(qn("w:tblW"))
    if tblW is None:
        tblW = OxmlElement("w:tblW")
        tblPr.append(tblW)
    tblW.set(qn("w:w"), str(int(sum(widths_cm) * 567)))
    tblW.set(qn("w:type"), "dxa")
    grid = table._tbl.find(qn("w:tblGrid"))
    if grid is not None:
        for gc, w in zip(grid.findall(qn("w:gridCol")), widths_cm):
            gc.set(qn("w:w"), str(int(w * 567)))
    for row in table.rows:
        for cell, w in zip(row.cells, widths_cm):
            cell.width = Cm(w)


def mark_header_row(row):
    trPr = row._tr.get_or_add_trPr()
    el = OxmlElement("w:tblHeader")
    el.set(qn("w:val"), "true")
    trPr.append(el)
    cant = OxmlElement("w:cantSplit")
    cant.set(qn("w:val"), "true")
    trPr.append(cant)


def add_field(paragraph, instr, placeholder="1", size=9.0, color=C_MUTED, bold=False):
    """在段落中插入 Word 域（PAGE / NUMPAGES 等）。"""
    run = paragraph.add_run()
    set_run_font(run, BODY_FONT_ASCII, BODY_FONT_EA, size, bold=bold, color=color)
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    run._r.append(fld_begin)

    run2 = paragraph.add_run()
    set_run_font(run2, BODY_FONT_ASCII, BODY_FONT_EA, size, bold=bold, color=color)
    it = OxmlElement("w:instrText")
    it.set(qn("xml:space"), "preserve")
    it.text = f" {instr} "
    run2._r.append(it)

    run3 = paragraph.add_run()
    set_run_font(run3, BODY_FONT_ASCII, BODY_FONT_EA, size, bold=bold, color=color)
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    run3._r.append(fld_sep)

    run4 = paragraph.add_run(placeholder)
    set_run_font(run4, BODY_FONT_ASCII, BODY_FONT_EA, size, bold=bold, color=color)

    run5 = paragraph.add_run()
    set_run_font(run5, BODY_FONT_ASCII, BODY_FONT_EA, size, bold=bold, color=color)
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run5._r.append(fld_end)


# ══════════════════════════════════════════════════════════
# Markdown 解析
# ══════════════════════════════════════════════════════════
RE_IMAGE = re.compile(r"^!\[([^\]]*)\]\(([^)]+)\)\s*$")
RE_TABLE_CAPTION = re.compile(r"^\*\*(表\s*[\dA-Z]+[-–—]\d+[^*]*)\*\*\s*$")
RE_BULLET = re.compile(r"^(\s*)[-*+]\s+(.*)$")
RE_NUMBER = re.compile(r"^(\s*)(\d+)[.)]\s+(.*)$")
RE_HEADING = re.compile(r"^(#{1,4})\s+(.*?)\s*#*\s*$")
RE_CAPTION_STRIP = re.compile(r"^\*\*(.+)\*\*$")


def parse_markdown(text):
    """把 Markdown 解析为块列表。"""
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    blocks = []
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        s = line.strip()

        # 空行 / HTML 注释 / 分隔线
        if not s or s.startswith("<!--"):
            i += 1
            continue
        if re.fullmatch(r"[-*_]{3,}", s):
            i += 1
            continue

        # 代码块
        if s.startswith("```"):
            i += 1
            code = []
            while i < n and not lines[i].strip().startswith("```"):
                code.append(lines[i].rstrip())
                i += 1
            i += 1
            blocks.append(("code", "\n".join(code)))
            continue

        # 标题
        m = RE_HEADING.match(s)
        if m:
            level = len(m.group(1))
            blocks.append((f"h{level}", m.group(2).strip()))
            i += 1
            continue

        # 图片
        m = RE_IMAGE.match(s)
        if m:
            blocks.append(("image", m.group(1).strip(), m.group(2).strip()))
            i += 1
            continue

        # 表题（粗体独立行）
        m = RE_TABLE_CAPTION.match(s)
        if m:
            blocks.append(("table_caption", m.group(1).strip()))
            i += 1
            continue

        # 表格
        if s.startswith("|") and i + 1 < n and re.match(r"^\s*\|?[\s:\-|]+\|?\s*$", lines[i + 1]) and "-" in lines[i + 1]:
            rows = []
            header_cells = [c.strip() for c in s.strip("|").split("|")]
            rows.append(header_cells)
            i += 2
            while i < n and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                # 补齐/截断到表头列数
                if len(cells) < len(header_cells):
                    cells += [""] * (len(header_cells) - len(cells))
                elif len(cells) > len(header_cells):
                    cells = cells[: len(header_cells) - 1] + [" | ".join(cells[len(header_cells) - 1:])]
                rows.append(cells)
                i += 1
            blocks.append(("table", rows))
            continue

        # 引用
        if s.startswith(">"):
            quote = []
            while i < n and lines[i].strip().startswith(">"):
                quote.append(lines[i].strip().lstrip(">").strip())
                i += 1
            blocks.append(("quote", " ".join(x for x in quote if x)))
            continue

        # 列表（连续项合并）
        m = RE_BULLET.match(line)
        if m:
            items = []
            while i < n:
                mm = RE_BULLET.match(lines[i])
                if not mm:
                    break
                items.append((len(mm.group(1)), mm.group(2).strip()))
                i += 1
            blocks.append(("bullets", items))
            continue

        m = RE_NUMBER.match(line)
        if m:
            items = []
            while i < n:
                mm = RE_NUMBER.match(lines[i])
                if not mm:
                    break
                items.append((mm.group(2), mm.group(3).strip()))
                i += 1
            blocks.append(("numbers", items))
            continue

        # 普通段落：合并连续非空、非特殊行
        para = [s]
        i += 1
        while i < n:
            nxt = lines[i]
            ns = nxt.strip()
            if not ns:
                break
            if (ns.startswith("|") or ns.startswith("#") or ns.startswith("```")
                    or ns.startswith(">") or ns.startswith("![") or RE_BULLET.match(nxt)
                    or RE_NUMBER.match(nxt) or RE_TABLE_CAPTION.match(ns)
                    or re.fullmatch(r"[-*_]{3,}", ns)):
                break
            para.append(ns)
            i += 1
        blocks.append(("para", " ".join(para)))
    return blocks


# ══════════════════════════════════════════════════════════
# 行内格式解析（**粗体**、`行内代码`、[文本](链接)）
# ══════════════════════════════════════════════════════════
RE_INLINE = re.compile(r"(\*\*.+?\*\*|`[^`]+`|\[[^\]]+\]\([^)]+\))")


def add_inline(paragraph, text, size=None, base_bold=False, color=None,
               ea_font=BODY_FONT_EA, ascii_font=BODY_FONT_ASCII):
    """把含粗体/行内代码/链接的文本写入段落。"""
    parts = RE_INLINE.split(text)
    for part in parts:
        if not part:
            continue
        if part.startswith("**") and part.endswith("**") and len(part) > 4:
            run = paragraph.add_run(part[2:-2])
            set_run_font(run, ascii_font, ea_font, size, bold=True, color=color)
        elif part.startswith("`") and part.endswith("`") and len(part) > 2:
            run = paragraph.add_run(part[1:-1])
            set_run_font(run, CODE_FONT, ea_font, (size - 0.8) if size else 9.3, bold=base_bold,
                         color=RGBColor(0x0F, 0x4C, 0x5C))
        elif part.startswith("[") and "](" in part and part.endswith(")"):
            m = re.match(r"\[([^\]]+)\]\(([^)]+)\)", part)
            label, url = m.group(1), m.group(2)
            run = paragraph.add_run(label)
            set_run_font(run, ascii_font, ea_font, size, bold=base_bold, color=C_LINK)
            if label != url:
                run2 = paragraph.add_run(f"（{url}）")
                set_run_font(run2, ascii_font, ea_font, (size - 1) if size else 9.0,
                             color=C_MUTED)
        else:
            run = paragraph.add_run(part)
            set_run_font(run, ascii_font, ea_font, size, bold=base_bold, color=color)


# ══════════════════════════════════════════════════════════
# 样式设置
# ══════════════════════════════════════════════════════════
def ensure_style(doc, name, base="Normal", style_type=WD_STYLE_TYPE.PARAGRAPH):
    try:
        return doc.styles[name]
    except KeyError:
        st = doc.styles.add_style(name, style_type)
        try:
            st.base_style = doc.styles[base]
        except KeyError:
            pass
        return st


def setup_styles(doc):
    # Normal
    normal = doc.styles["Normal"]
    style_font(normal, BODY_FONT_ASCII, BODY_FONT_EA, 10.5, color=C_INK)
    pf = normal.paragraph_format
    pf.line_spacing = 1.45
    pf.space_before = Pt(0)
    pf.space_after = Pt(2)
    pf.first_line_indent = Pt(21)      # 2 字符（10.5pt × 2）
    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf.widow_control = True

    # 标题
    h1 = doc.styles["Heading 1"]
    style_font(h1, HEAD_FONT_ASCII, HEAD_FONT_EA, 17.0, bold=True, color=C_HEAD)
    pf = h1.paragraph_format
    pf.page_break_before = True
    pf.space_before = Pt(6)
    pf.space_after = Pt(14)
    pf.line_spacing = 1.3
    pf.first_line_indent = Pt(0)
    pf.keep_with_next = True
    pf.alignment = WD_ALIGN_PARAGRAPH.LEFT

    h2 = doc.styles["Heading 2"]
    style_font(h2, HEAD_FONT_ASCII, HEAD_FONT_EA, 13.0, bold=True, color=C_HEAD)
    pf = h2.paragraph_format
    pf.space_before = Pt(12)
    pf.space_after = Pt(5)
    pf.line_spacing = 1.3
    pf.first_line_indent = Pt(0)
    pf.keep_with_next = True

    h3 = doc.styles["Heading 3"]
    style_font(h3, HEAD_FONT_ASCII, HEAD_FONT_EA, 11.5, bold=True, color=C_SUB)
    pf = h3.paragraph_format
    pf.space_before = Pt(9)
    pf.space_after = Pt(4)
    pf.line_spacing = 1.3
    pf.first_line_indent = Pt(0)
    pf.keep_with_next = True

    h4 = doc.styles["Heading 4"]
    style_font(h4, HEAD_FONT_ASCII, HEAD_FONT_EA, 10.5, bold=True, color=C_INK)
    pf = h4.paragraph_format
    pf.space_before = Pt(7)
    pf.space_after = Pt(3)
    pf.first_line_indent = Pt(0)
    pf.keep_with_next = True

    # 列表
    for nm in ("List Bullet", "List Bullet 2"):
        st = ensure_style(doc, nm)
        style_font(st, BODY_FONT_ASCII, BODY_FONT_EA, 10.5, color=C_INK)
        pf = st.paragraph_format
        pf.first_line_indent = Pt(-14)
        pf.left_indent = Cm(0.74 if nm == "List Bullet" else 1.35)
        pf.space_before = Pt(0)
        pf.space_after = Pt(2)
        pf.line_spacing = 1.4

    # 图题
    cap = ensure_style(doc, "FigureCaption")
    style_font(cap, BODY_FONT_ASCII, BODY_FONT_EA, 9.0, bold=False, color=C_MUTED)
    pf = cap.paragraph_format
    pf.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf.first_line_indent = Pt(0)
    pf.space_before = Pt(3)
    pf.space_after = Pt(10)
    pf.line_spacing = 1.2

    # 表题
    tcap = ensure_style(doc, "TableCaption")
    style_font(tcap, BODY_FONT_ASCII, BODY_FONT_EA, 9.5, bold=True, color=C_INK)
    pf = tcap.paragraph_format
    pf.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf.first_line_indent = Pt(0)
    pf.space_before = Pt(9)
    pf.space_after = Pt(4)
    pf.line_spacing = 1.2
    pf.keep_with_next = True

    # 代码块
    code = ensure_style(doc, "CodeBlock")
    style_font(code, CODE_FONT, BODY_FONT_EA, 8.4, color=RGBColor(0x1F, 0x29, 0x37))
    pf = code.paragraph_format
    pf.first_line_indent = Pt(0)
    pf.left_indent = Cm(0.35)
    pf.right_indent = Cm(0.2)
    pf.space_before = Pt(0)
    pf.space_after = Pt(0)
    pf.line_spacing = 1.12
    ppr = code.element.get_or_add_pPr()
    shade(ppr, "F3F5F8")

    # 引用
    quote = ensure_style(doc, "ReportQuote")
    style_font(quote, BODY_FONT_ASCII, BODY_FONT_EA, 9.8, color=C_MUTED)
    pf = quote.paragraph_format
    pf.left_indent = Cm(0.7)
    pf.right_indent = Cm(0.4)
    pf.first_line_indent = Pt(0)
    pf.space_before = Pt(4)
    pf.space_after = Pt(6)
    pf.line_spacing = 1.35

    # 目录样式
    for nm, size, bold, indent in (("TOC 1", 10.5, True, 0.0), ("TOC 2", 9.6, False, 0.75)):
        st = ensure_style(doc, nm)
        style_font(st, HEAD_FONT_ASCII if bold else BODY_FONT_ASCII,
                   HEAD_FONT_EA if bold else BODY_FONT_EA, size, bold=bold,
                   color=C_HEAD if bold else C_INK)
        pf = st.paragraph_format
        pf.first_line_indent = Pt(0)
        pf.left_indent = Cm(indent)
        pf.space_before = Pt(5 if bold else 0)
        pf.space_after = Pt(1)
        pf.line_spacing = 1.22
        pf.tab_stops.add_tab_stop(Cm(CONTENT_W - 0.1), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)


def setup_page(doc):
    sec = doc.sections[0]
    sec.page_width = Cm(PAGE_W)
    sec.page_height = Cm(PAGE_H)
    sec.left_margin = Cm(MARGIN_LR)
    sec.right_margin = Cm(MARGIN_LR)
    sec.top_margin = Cm(MARGIN_TB)
    sec.bottom_margin = Cm(MARGIN_TB)
    sec.header_distance = Cm(1.3)
    sec.footer_distance = Cm(1.3)
    sec.different_first_page_header_footer = True

    # 页码从 0 开始：封面不显示页眉页脚，摘要为第 1 页
    sectPr = sec._sectPr
    pg = OxmlElement("w:pgNumType")
    pg.set(qn("w:start"), "0")
    sectPr.append(pg)

    # 页眉
    hp = sec.header.paragraphs[0]
    hp.paragraph_format.first_line_indent = Pt(0)
    hp.paragraph_format.space_after = Pt(2)
    hp.paragraph_format.tab_stops.add_tab_stop(Cm(CONTENT_W), WD_TAB_ALIGNMENT.RIGHT)
    r = hp.add_run("基于YOLOv11-Pose与LPRNet的多场景智能车牌识别系统设计与实现")
    set_run_font(r, BODY_FONT_ASCII, BODY_FONT_EA, 8.0, color=C_MUTED)
    r = hp.add_run("\t技术报告")
    set_run_font(r, BODY_FONT_ASCII, BODY_FONT_EA, 8.0, color=C_MUTED)
    ppr = hp._p.get_or_add_pPr()
    pbdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), "4")
    bottom.set(qn("w:space"), "3")
    bottom.set(qn("w:color"), "9AA7B8")
    pbdr.append(bottom)
    ppr.append(pbdr)

    # 页脚：第 X 页 / 共 Y 页
    fp = sec.footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fp.paragraph_format.first_line_indent = Pt(0)
    r = fp.add_run("第 ")
    set_run_font(r, BODY_FONT_ASCII, BODY_FONT_EA, 8.5, color=C_MUTED)
    add_field(fp, "PAGE", "1", size=8.5)
    r = fp.add_run(" 页 / 共 ")
    set_run_font(r, BODY_FONT_ASCII, BODY_FONT_EA, 8.5, color=C_MUTED)
    add_field(fp, "NUMPAGES", "1", size=8.5)
    r = fp.add_run(" 页")
    set_run_font(r, BODY_FONT_ASCII, BODY_FONT_EA, 8.5, color=C_MUTED)


# ══════════════════════════════════════════════════════════
# 封面 / 目录 / 正文
# ══════════════════════════════════════════════════════════
def add_cover(doc, meta):
    def para(text="", size=10.5, bold=False, color=C_INK, align=WD_ALIGN_PARAGRAPH.CENTER,
             before=0, after=0, ea=BODY_FONT_EA, ascii_f=BODY_FONT_ASCII, spacing=1.3,
             italic=False):
        p = doc.add_paragraph()
        p.alignment = align
        p.paragraph_format.first_line_indent = Pt(0)
        p.paragraph_format.space_before = Pt(before)
        p.paragraph_format.space_after = Pt(after)
        p.paragraph_format.line_spacing = spacing
        if text:
            r = p.add_run(text)
            set_run_font(r, ascii_f, ea, size, bold=bold, color=color, italic=italic)
        return p

    para("", after=10)
    para(meta.get("tagline", ""), size=11.0, color=C_SUB, ea=HEAD_FONT_EA, ascii_f=HEAD_FONT_ASCII, after=6)

    # 分隔线
    rule = doc.add_paragraph()
    rule.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rule.paragraph_format.first_line_indent = Pt(0)
    rule.paragraph_format.space_before = Pt(2)
    rule.paragraph_format.space_after = Pt(26)
    ppr = rule._p.get_or_add_pPr()
    pbdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), "12")
    bottom.set(qn("w:space"), "1")
    bottom.set(qn("w:color"), "0E7490")
    pbdr.append(bottom)
    ppr.append(pbdr)

    para(meta.get("title", ""), size=24.0, bold=True, color=C_HEAD, ea=HEAD_FONT_EA,
         ascii_f=HEAD_FONT_ASCII, before=6, after=14, spacing=1.45)
    para(meta.get("subtitle", "技术报告"), size=16.0, bold=False, color=C_SUB,
         ea=HEAD_FONT_EA, ascii_f=HEAD_FONT_ASCII, after=10)
    para("", after=64)

    # 封面信息表（无边框）
    meta_rows = meta.get("meta", [])
    if meta_rows:
        table = doc.add_table(rows=len(meta_rows), cols=2)
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        widths = [4.0, 10.6]
        set_col_widths(table, widths)
        set_table_borders(table, top=None, bottom=None, inside_h=None, inside_v=None, left=None, right=None)
        set_cell_margins(table, top=55, bottom=55, left=60, right=60)
        for ri, (k, v) in enumerate(meta_rows):
            row = table.rows[ri]
            for ci, txt in enumerate((k, v)):
                cell = row.cells[ci]
                cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                p = cell.paragraphs[0]
                p.paragraph_format.first_line_indent = Pt(0)
                p.paragraph_format.space_before = Pt(0)
                p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.line_spacing = 1.25
                p.alignment = WD_ALIGN_PARAGRAPH.RIGHT if ci == 0 else WD_ALIGN_PARAGRAPH.LEFT
                r = p.add_run(txt)
                set_run_font(r, BODY_FONT_ASCII, BODY_FONT_EA, 10.5,
                             bold=(ci == 0), color=C_MUTED if ci == 0 else C_INK)

    para("", after=70)
    note = meta.get("note", "")
    if note:
        para(note, size=8.8, color=C_MUTED, italic=False, spacing=1.45)
    para("", after=4)
    para(_dt.date.today().strftime("%Y 年 %m 月 %d 日"), size=10.0, color=C_MUTED,
         ea=HEAD_FONT_EA, ascii_f=HEAD_FONT_ASCII, before=6)

    # 分页
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Pt(0)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    run = p.add_run()
    br = OxmlElement("w:br")
    br.set(qn("w:type"), "page")
    run._r.append(br)


def add_toc(doc, entries):
    """插入“目 录”标题与 TOC 域（缓存条目为章/节标题，页码由 Word 更新域生成）。"""
    h = doc.add_paragraph()
    h.alignment = WD_ALIGN_PARAGRAPH.CENTER
    h.paragraph_format.first_line_indent = Pt(0)
    h.paragraph_format.space_before = Pt(4)
    h.paragraph_format.space_after = Pt(14)
    r = h.add_run("目  录")
    set_run_font(r, HEAD_FONT_ASCII, HEAD_FONT_EA, 16.0, bold=True, color=C_HEAD)

    if not entries:
        return
    n = len(entries)
    for idx, (level, text) in enumerate(entries):
        p = doc.add_paragraph(style="TOC 1" if level == 1 else "TOC 2")
        p.paragraph_format.tab_stops.add_tab_stop(Cm(CONTENT_W - 0.1), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
        if idx == 0:
            r = p.add_run()
            fc = OxmlElement("w:fldChar")
            fc.set(qn("w:fldCharType"), "begin")
            fc.set(qn("w:dirty"), "true")
            r._r.append(fc)
            r2 = p.add_run()
            it = OxmlElement("w:instrText")
            it.set(qn("xml:space"), "preserve")
            it.text = ' TOC \\o "1-2" \\h \\z \\u '
            r2._r.append(it)
            r3 = p.add_run()
            fc2 = OxmlElement("w:fldChar")
            fc2.set(qn("w:fldCharType"), "separate")
            r3._r.append(fc2)
        # 缓存条目：标题 + 制表位 + 页码占位（Word 更新域后替换为真实页码）
        r = p.add_run(text + "\t")
        set_run_font(r, HEAD_FONT_ASCII if level == 1 else BODY_FONT_ASCII,
                     HEAD_FONT_EA if level == 1 else BODY_FONT_EA,
                     10.5 if level == 1 else 9.6,
                     bold=(level == 1), color=C_HEAD if level == 1 else C_INK)
        r = p.add_run("0")
        set_run_font(r, BODY_FONT_ASCII, BODY_FONT_EA, 9.6, color=C_MUTED)
        if idx == n - 1:
            r = p.add_run()
            fc3 = OxmlElement("w:fldChar")
            fc3.set(qn("w:fldCharType"), "end")
            r._r.append(fc3)


def add_picture(doc, alt, rel_path, src_dir, missing):
    path = (src_dir / rel_path).resolve()
    if not path.is_file():
        missing.append(str(rel_path))
        p = doc.add_paragraph(style="FigureCaption")
        r = p.add_run(f"【缺少图片：{rel_path}】{alt}")
        set_run_font(r, BODY_FONT_ASCII, BODY_FONT_EA, 9.0, bold=True, color=RGBColor(0xB9, 0x1C, 0x1C))
        return
    try:
        with Image.open(path) as im:
            w, h = im.size
        aspect = w / max(1, h)
    except Exception:
        aspect = 1.6
    width = 15.6 if aspect >= 1.35 else (15.0 if aspect >= 1.0 else 13.0)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Pt(0)
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    run = p.add_run()
    run.add_picture(str(path), width=Cm(width))
    cap = doc.add_paragraph(style="FigureCaption")
    r = cap.add_run(alt)
    set_run_font(r, BODY_FONT_ASCII, BODY_FONT_EA, 9.0, color=C_MUTED)


def _display_width(text):
    """估算显示宽度：中文/全角 = 2，其余 = 1。"""
    w = 0
    for ch in text:
        w += 2 if ord(ch) > 0x2E7F else 1
    return w


def compute_col_widths(rows, total_cm=CONTENT_W):
    ncols = len(rows[0])
    weights = []
    for c in range(ncols):
        w = 4
        for row in rows:
            cell = row[c] if c < len(row) else ""
            # 去掉行内标记后估宽
            t = re.sub(r"\*\*|`", "", cell)
            w = max(w, min(46, _display_width(t)))
        weights.append(w)
    # 长文本列封顶，保证短列可读
    capped = [min(x, 34) for x in weights]
    s = sum(capped)
    widths = [max(1.5, total_cm * x / s) for x in capped]
    # 归一化回总宽
    k = total_cm / sum(widths)
    widths = [w * k for w in widths]
    # 再次保证最小宽度
    for i, w in enumerate(widths):
        if w < 1.55:
            deficit = 1.55 - w
            widths[i] = 1.55
            others = [j for j in range(ncols) if j != i]
            osum = sum(widths[j] for j in others)
            for j in others:
                widths[j] -= deficit * widths[j] / osum if osum else 0
    return widths


def add_md_table(doc, rows, caption=None):
    if caption:
        p = doc.add_paragraph(style="TableCaption")
        r = p.add_run(caption)
        set_run_font(r, BODY_FONT_ASCII, BODY_FONT_EA, 9.5, bold=True, color=C_INK)

    nrows, ncols = len(rows), len(rows[0])
    table = doc.add_table(rows=nrows, cols=ncols)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    widths = compute_col_widths(rows)
    set_col_widths(table, widths)
    set_cell_margins(table, top=36, bottom=36, left=70, right=70)
    set_table_borders(
        table,
        top={"sz": 12, "color": "1F3864"},
        bottom={"sz": 12, "color": "1F3864"},
        inside_h=None, inside_v=None, left=None, right=None,
    )
    fs = 9.0 if ncols <= 4 else (8.6 if ncols <= 6 else 8.0)
    mark_header_row(table.rows[0])
    for ri, row in enumerate(rows):
        for ci, txt in enumerate(row):
            cell = table.cell(ri, ci)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.paragraph_format.first_line_indent = Pt(0)
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.18
            if ri == 0:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                add_inline(p, txt, size=fs, base_bold=True)
            else:
                # 短数字/短文本列居中；其余左对齐
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                add_inline(p, txt, size=fs, base_bold=(ci == 0 and ncols <= 5 and _display_width(txt) <= 10))
        if ri == 0:
            for ci in range(ncols):
                cell = table.cell(0, ci)
                tcPr = cell._tc.get_or_add_tcPr()
                shade(tcPr, "EAF1FB")
                set_cell_border(cell, bottom={"sz": 8, "color": "1F3864"})
    # 表后留白
    sp = doc.add_paragraph()
    sp.paragraph_format.first_line_indent = Pt(0)
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(0)
    sp.paragraph_format.line_spacing = 0.6
    r = sp.add_run("")
    set_run_font(r, BODY_FONT_ASCII, BODY_FONT_EA, 4.0)


def add_code_block(doc, text):
    lines = text.split("\n") if text else [""]
    for idx, line in enumerate(lines):
        p = doc.add_paragraph(style="CodeBlock")
        if idx == 0:
            p.paragraph_format.space_before = Pt(5)
        if idx == len(lines) - 1:
            p.paragraph_format.space_after = Pt(7)
        run = p.add_run(line if line else " ")
        set_run_font(run, CODE_FONT, BODY_FONT_EA, 8.4, color=RGBColor(0x1F, 0x29, 0x37))


def add_quote(doc, text):
    p = doc.add_paragraph(style="ReportQuote")
    add_inline(p, text, size=9.8, color=C_MUTED)
    ppr = p._p.get_or_add_pPr()
    pbdr = OxmlElement("w:pBdr")
    left = OxmlElement("w:left")
    left.set(qn("w:val"), "single")
    left.set(qn("w:sz"), "18")
    left.set(qn("w:space"), "8")
    left.set(qn("w:color"), "0E7490")
    pbdr.append(left)
    ppr.append(pbdr)


def add_bullets(doc, items):
    for indent, text in items:
        style = "List Bullet 2" if indent >= 2 else "List Bullet"
        try:
            p = doc.add_paragraph(style=style)
        except KeyError:
            p = doc.add_paragraph(style="List Bullet")
        add_inline(p, text, size=10.5)


def add_numbers(doc, items):
    for num, text in items:
        p = doc.add_paragraph()
        pf = p.paragraph_format
        pf.first_line_indent = Cm(-0.55)
        pf.left_indent = Cm(0.75)
        pf.space_before = Pt(1)
        pf.space_after = Pt(2)
        pf.line_spacing = 1.42
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        r = p.add_run(f"{num}. ")
        set_run_font(r, BODY_FONT_ASCII, BODY_FONT_EA, 10.5, bold=True, color=C_HEAD)
        add_inline(p, text, size=10.5)


def add_para(doc, text):
    p = doc.add_paragraph()
    add_inline(p, text, size=10.5)
    # 关键词行：不缩进
    plain = re.sub(r"\*\*|`", "", text)
    if plain.startswith("关键词") or plain.startswith("Key words") or plain.startswith("Keywords"):
        p.paragraph_format.first_line_indent = Pt(0)
        p.paragraph_format.space_before = Pt(6)
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT


# ══════════════════════════════════════════════════════════
# 主构建流程
# ══════════════════════════════════════════════════════════
def build(md_path: Path, out_path: Path, meta_path: Path, use_toc: bool = True):
    text = md_path.read_text(encoding="utf-8")
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    blocks = parse_markdown(text)

    # 预扫描：标题（用于目录）、章节数
    toc_entries = []
    chapter_titles = []
    for b in blocks:
        if b[0] == "h2":
            toc_entries.append((1, b[1]))
            chapter_titles.append(b[1])
        elif b[0] == "h3":
            toc_entries.append((2, b[1]))

    doc = Document()
    setup_page(doc)
    setup_styles(doc)

    # 封面
    add_cover(doc, meta)

    # 摘要特殊处理：摘要标题后紧跟关键词；目录插在关键词之后
    # 先定位摘要块范围（h2 摘要 之后，到下一个 h2 之前）
    abstract_start = None
    for idx, b in enumerate(blocks):
        if b[0] == "h2" and b[1].replace(" ", "").startswith("摘要"):
            abstract_start = idx
            break
    toc_inserted = False
    missing_images = []
    image_count_md = 0
    table_count_md = 0
    code_blocks = 0
    pending_caption = None

    def insert_toc():
        nonlocal toc_inserted
        if toc_inserted or not use_toc:
            return
        # 目录另起一页
        p = doc.add_paragraph()
        p.paragraph_format.first_line_indent = Pt(0)
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        run = p.add_run()
        br = OxmlElement("w:br")
        br.set(qn("w:type"), "page")
        run._r.append(br)
        add_toc(doc, toc_entries)
        toc_inserted = True

    for bi, b in enumerate(blocks):
        kind = b[0]
        if kind == "h1":
            # 文档主标题（不应出现，出现则作为一级标题处理）
            p = doc.add_paragraph(style="Heading 1")
            p.paragraph_format.page_break_before = False
            r = p.add_run(b[1])
            set_run_font(r, HEAD_FONT_ASCII, HEAD_FONT_EA, 17.0, bold=True, color=C_HEAD)
        elif kind == "h2":
            # 摘要：不另起一页；目录：仅当无摘要时在开头插入
            if abstract_start is None or bi < abstract_start:
                insert_toc()
            p = doc.add_paragraph(style="Heading 1")
            if b[1].replace(" ", "").startswith("摘要"):
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.page_break_before = False
                r = p.add_run("摘  要")
                set_run_font(r, HEAD_FONT_ASCII, HEAD_FONT_EA, 17.0, bold=True, color=C_HEAD)
                p.paragraph_format.space_after = Pt(10)
            else:
                r = p.add_run(b[1])
                set_run_font(r, HEAD_FONT_ASCII, HEAD_FONT_EA, 17.0, bold=True, color=C_HEAD)
            # 摘要章节结束后（下一个 h2 之前）插入目录：在循环末尾检查
        elif kind == "h3":
            p = doc.add_paragraph(style="Heading 2")
            r = p.add_run(b[1])
            set_run_font(r, HEAD_FONT_ASCII, HEAD_FONT_EA, 13.0, bold=True, color=C_HEAD)
        elif kind == "h4":
            p = doc.add_paragraph(style="Heading 3")
            r = p.add_run(b[1])
            set_run_font(r, HEAD_FONT_ASCII, HEAD_FONT_EA, 11.5, bold=True, color=C_SUB)
        elif kind == "para":
            add_para(doc, b[1])
        elif kind == "bullets":
            add_bullets(doc, b[1])
        elif kind == "numbers":
            add_numbers(doc, b[1])
        elif kind == "quote":
            add_quote(doc, b[1])
        elif kind == "code":
            add_code_block(doc, b[1])
            code_blocks += 1
        elif kind == "table_caption":
            pending_caption = b[1]
        elif kind == "table":
            add_md_table(doc, b[1], caption=pending_caption)
            pending_caption = None
            table_count_md += 1
        elif kind == "image":
            alt, rel = b[1], b[2]
            add_picture(doc, alt, rel, md_path.parent, missing_images)
            image_count_md += 1

        # 摘要区结束（进入下一个 h2）时插入目录
        if abstract_start is not None and not toc_inserted and kind == "h2" and bi > abstract_start:
            insert_toc()

    if not toc_inserted:
        insert_toc()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))
    return {
        "chapters": chapter_titles,
        "missing_images": missing_images,
        "image_count_md": image_count_md,
        "table_count_md": table_count_md,
        "code_blocks": code_blocks,
        "toc_entries": len(toc_entries),
        "meta": meta,
    }


# ══════════════════════════════════════════════════════════
# Word 更新目录域 + 导出预览 PDF
# ══════════════════════════════════════════════════════════
def word_update(docx_path: Path, pdf_path: Path | None, timeout=180):
    """调用本机 Word 更新目录域并导出 PDF。返回 (ok, info)。"""
    ps1 = ROOT / "scripts" / "word_update_toc.ps1"
    if not ps1.is_file():
        return False, {"error": f"缺少脚本 {ps1}"}
    args = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ps1),
            "-Docx", str(docx_path)]
    if pdf_path is not None:
        args += ["-Pdf", str(pdf_path)]
    try:
        proc = subprocess.run(args, capture_output=True, text=True, timeout=timeout,
                              encoding="utf-8", errors="replace")
    except subprocess.TimeoutExpired:
        return False, {"error": f"Word 更新超时（>{timeout}s）"}
    except Exception as exc:  # noqa: BLE001
        return False, {"error": f"无法调用 Word：{exc}"}
    out = (proc.stdout or "") + "\n" + (proc.stderr or "")
    info = {"returncode": proc.returncode, "stdout": (proc.stdout or "").strip()[-800:],
            "stderr": (proc.stderr or "").strip()[-800:]}
    m = re.search(r"PAGES=(\d+)", out)
    t = re.search(r"TOCS=(\d+)", out)
    if proc.returncode == 0 and m:
        info["pages"] = int(m.group(1))
        info["tocs"] = int(t.group(1)) if t else None
        return True, info
    info["error"] = "Word 更新失败"
    return False, info


# ══════════════════════════════════════════════════════════
# 校验
# ══════════════════════════════════════════════════════════
def validate(docx_path: Path, build_info: dict, pdf_path: Path | None,
             word_info: dict | None) -> dict:
    errors, warnings = [], []
    result = {"ok": False, "errors": errors, "warnings": warnings}

    # 1) zip 完整性
    try:
        with zipfile.ZipFile(docx_path) as zf:
            bad = zf.testzip()
            if bad is not None:
                errors.append(f"DOCX zip 损坏：{bad}")
            n_media = len([n for n in zf.namelist() if n.startswith("word/media/")])
    except Exception as exc:  # noqa: BLE001
        errors.append(f"DOCX 无法作为 zip 打开：{exc}")
        return result

    # 2) python-docx 打开
    try:
        doc = Document(str(docx_path))
    except Exception as exc:  # noqa: BLE001
        errors.append(f"python-docx 无法打开 DOCX：{exc}")
        return result

    # 3) 统计
    h1, h2, h3 = [], [], []
    toc_lines, body_chars, cjk_chars, ascii_words = [], 0, 0, 0
    for p in doc.paragraphs:
        st = (p.style.name or "") if p.style is not None else ""
        txt = p.text.strip()
        if st == "Heading 1":
            h1.append(txt)
        elif st == "Heading 2":
            h2.append(txt)
        elif st == "Heading 3":
            h3.append(txt)
        if st.lower().startswith("toc"):
            toc_lines.append(txt)
            continue
        if txt:
            body_chars += len(re.sub(r"\s", "", txt))
            cjk_chars += len(re.findall(r"[\u4e00-\u9fff]", txt))
            ascii_words += len(re.findall(r"[A-Za-z0-9]+(?:[._\-/][A-Za-z0-9]+)*", txt))
    table_chars = 0
    for t in doc.tables:
        for row in t.rows:
            for cell in row.cells:
                txt = cell.text.strip()
                if txt:
                    table_chars += len(re.sub(r"\s", "", txt))
                    cjk_chars += len(re.findall(r"[\u4e00-\u9fff]", txt))
                    ascii_words += len(re.findall(r"[A-Za-z0-9]+(?:[._\-/][A-Za-z0-9]+)*", txt))

    chapters = [t for t in h1 if re.match(r"^第\s*\d+\s*章", t)]
    others_h1 = [t for t in h1 if t not in chapters]
    images = len(doc.inline_shapes)
    tables = len(doc.tables)
    sections = len(doc.sections)

    result.update({
        "docx": str(docx_path),
        "docx_size_kb": round(docx_path.stat().st_size / 1024, 1),
        "paragraphs": len(doc.paragraphs),
        "headings": {"h1": len(h1), "h2": len(h2), "h3": len(h3)},
        "chapters": chapters,
        "chapter_count": len(chapters),
        "other_h1": others_h1,
        "tables": tables,
        "images": images,
        "media_files_in_zip": n_media,
        "toc_entries": len(toc_lines),
        "body_chars_nonspace": body_chars + table_chars,
        "paragraph_chars": body_chars,
        "table_chars": table_chars,
        "cjk_chars": cjk_chars,
        "ascii_word_tokens": ascii_words,
        "sections": sections,
    })

    # 4) 断言
    if len(chapters) != 11:
        errors.append(f"章节数应为 11 章，实际 {len(chapters)}：{chapters}")
    for i, t in enumerate(chapters, 1):
        if not re.match(rf"^第\s*{i}\s*章", t):
            warnings.append(f"第 {i} 个一级章节标题顺序异常：{t}")

    exp_images = build_info["image_count_md"]
    exp_tables = build_info["table_count_md"]
    # 封面信息表（report_meta.json 的 meta 行）由 add_cover() 额外生成，不属于 Markdown 表格
    cover_tables = 1 if build_info.get("meta", {}).get("meta") else 0
    exp_tables_docx = exp_tables + cover_tables
    if images != exp_images:
        errors.append(f"图片数不一致：DOCX 内嵌 {images}，Markdown 引用 {exp_images}")
    if n_media != images:
        warnings.append(f"word/media 文件数 {n_media} 与内嵌图片数 {images} 不一致（可能含重复/未引用媒体）")
    if tables != exp_tables_docx:
        errors.append(
            f"表格数不一致：DOCX 表格 {tables}（正文 {tables - cover_tables} + 封面信息表 {cover_tables}），"
            f"Markdown 表格 {exp_tables}")
    if build_info["missing_images"]:
        errors.append(f"缺少图片：{build_info['missing_images']}")
    if build_info["toc_entries"] and len(toc_lines) == 0:
        warnings.append("目录条目数为 0（目录域尚未更新）")
    if chapters and len(chapters) == 11 and len(h2) < 30:
        warnings.append(f"二级标题仅 {len(h2)} 个，请确认章节结构")

    # 5) Word 更新信息
    if word_info is not None:
        result["word"] = word_info
        if word_info.get("pages"):
            result["pages"] = word_info["pages"]
        if pdf_path is not None and pdf_path.is_file():
            result["preview_pdf"] = str(pdf_path)
            result["preview_pdf_size_kb"] = round(pdf_path.stat().st_size / 1024, 1)

    result["ok"] = len(errors) == 0
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description="从 Markdown 构建技术报告 DOCX 并校验")
    ap.add_argument("--md", default=str(ROOT / "docs" / "technical_report.md"))
    ap.add_argument("--out", default=str(ROOT / "docs" / "technical_report.docx"))
    ap.add_argument("--meta", default=str(ROOT / "docs" / "reports" / "report_meta.json"))
    ap.add_argument("--log", default=str(ROOT / "docs" / "reports" / "report_build_log.json"))
    ap.add_argument("--pdf", default=str(ROOT / "docs" / "reports" / "technical_report_preview.pdf"))
    ap.add_argument("--no-toc", action="store_true", help="不插入目录域")
    ap.add_argument("--no-word", action="store_true", help="不调用本机 Word 更新目录/导出 PDF")
    ap.add_argument("--no-pdf", action="store_true", help="不导出预览 PDF")
    args = ap.parse_args(argv)

    md_path = Path(args.md).resolve()
    out_path = Path(args.out).resolve()
    meta_path = Path(args.meta).resolve()
    log_path = Path(args.log).resolve()
    pdf_path = None if args.no_pdf else Path(args.pdf).resolve()

    if not md_path.is_file():
        print(f"[build_report] 找不到 Markdown：{md_path}", file=sys.stderr)
        return 3

    t0 = _dt.datetime.now()
    build_info = build(md_path, out_path, meta_path, use_toc=not args.no_toc)
    build_seconds = round((_dt.datetime.now() - t0).total_seconds(), 1)

    word_info = None
    if not args.no_word:
        word_info = {"attempted": True}
        ok, info = word_update(out_path, pdf_path)
        word_info.update(info)
        word_info["ok"] = ok
        if not ok:
            print(f"[build_report] 警告：Word 更新目录/导出 PDF 失败：{info.get('error')}；DOCX 仍已生成。", file=sys.stderr)

    log = validate(out_path, build_info, pdf_path, word_info)
    log["build_seconds"] = build_seconds
    log["timestamp"] = _dt.datetime.now().isoformat(timespec="seconds")
    log["source_md"] = str(md_path)
    log["md_size_kb"] = round(md_path.stat().st_size / 1024, 1)
    log["toc_built"] = not args.no_toc
    log["word_updated"] = bool(word_info and word_info.get("ok"))
    log["missing_images"] = build_info["missing_images"]
    log["image_count_md"] = build_info["image_count_md"]
    log["table_count_md"] = build_info["table_count_md"]
    log["cover_tables"] = 1 if build_info.get("meta", {}).get("meta") else 0
    log["code_blocks"] = build_info["code_blocks"]
    log["toc_field_entries"] = build_info["toc_entries"]

    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(log, ensure_ascii=False, indent=2))
    return 0 if log["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
