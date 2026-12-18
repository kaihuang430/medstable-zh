"""Export the technical report to Word with black headings and Chinese fonts.

Run from the repository root:
    python scripts/09_export_report_docx.py
Needs pandoc on PATH and python-docx. Builds docs/templates/reference.docx (if missing)
from pandoc's default template, then writes docs/MedStable-ZH_技术报告_v1.3.1.docx.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

from docx import Document
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
REF = DOCS / "templates" / "reference.docx"
SRC = DOCS / "04_technical_report_v1.md"
OUT = DOCS / "MedStable-ZH_技术报告_v1.3.1.docx"

BODY_LATIN, BODY_EA = "Times New Roman", "SimSun"      # 正文：宋体
HEAD_LATIN, HEAD_EA = "Arial", "SimHei"                # 标题：黑体


def set_fonts(style, latin: str, east_asian: str) -> None:
    style.font.name = latin
    rpr = style.element.get_or_add_rPr()
    fonts = rpr.find(qn("w:rFonts"))
    if fonts is None:
        fonts = rpr.makeelement(qn("w:rFonts"), {})
        rpr.append(fonts)
    for key in ("w:ascii", "w:hAnsi", "w:cs"):
        fonts.set(qn(key), latin)
    fonts.set(qn("w:eastAsia"), east_asian)
    for theme_key in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        if fonts.get(qn(theme_key)) is not None:
            del fonts.attrib[qn(theme_key)]


def set_black(style) -> None:
    """Black text, with any theme colour (pandoc's default headings use accent blue) removed."""
    rpr = style.element.get_or_add_rPr()
    color = rpr.find(qn("w:color"))
    if color is None:
        color = rpr.makeelement(qn("w:color"), {})
        rpr.append(color)
    for key in list(color.attrib):
        del color.attrib[key]
    color.set(qn("w:val"), "000000")


def build_reference() -> None:
    REF.parent.mkdir(parents=True, exist_ok=True)
    with open(REF, "wb") as fh:
        fh.write(subprocess.run(["pandoc", "--print-default-data-file", "reference.docx"],
                                check=True, capture_output=True).stdout)
    doc = Document(REF)
    for style in doc.styles:
        name = getattr(style, "name", "") or ""
        if not hasattr(style, "font"):
            continue
        if name.startswith("Heading") or name in ("Title", "Subtitle", "Abstract Title", "TOC Heading"):
            set_fonts(style, HEAD_LATIN, HEAD_EA)
            set_black(style)
            style.font.bold = True
        elif name in ("Normal", "Body Text", "First Paragraph", "Compact", "Block Text", "Caption",
                      "Image Caption", "Table Caption", "Abstract", "Author", "Date"):
            set_fonts(style, BODY_LATIN, BODY_EA)
    sizes = {"Title": 18, "Subtitle": 14, "Heading 1": 15, "Heading 2": 13, "Heading 3": 12, "Normal": 10.5}
    for style in doc.styles:
        if getattr(style, "name", None) in sizes and hasattr(style, "font"):
            style.font.size = Pt(sizes[style.name])
    for section in doc.sections:  # A4，四边 2.2 cm：正文区 16.6 × 25.3 cm，图 1 连同标题和图注可放在同一页
        section.page_width, section.page_height = Cm(21.0), Cm(29.7)
        section.left_margin = section.right_margin = Cm(2.2)
        section.top_margin = section.bottom_margin = Cm(2.2)
    doc.save(REF)


def main() -> None:
    build_reference()
    subprocess.run(["pandoc", str(SRC.name), "-f", "markdown-implicit_figures", "-t", "docx",
                    f"--reference-doc={REF}", "--resource-path=.:..", "-o", str(OUT)],
                   cwd=DOCS, check=True)
    print("wrote", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
