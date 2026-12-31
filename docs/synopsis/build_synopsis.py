"""Build Relay_Synopsis.docx. After training, run again to fill the result tables from real metrics."""
from __future__ import annotations

import json
from pathlib import Path

from content import ABSTRACT, CHAPTERS, KEYWORDS, REFERENCES, RUNNING, TITLE
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
FIG = HERE / "figures"
BLACK = RGBColor(0, 0, 0)
FONT = "Times New Roman"


def el(tag: str, **attrs: str):
    e = OxmlElement(tag)
    for k, v in attrs.items():
        e.set(qn(k.replace("_", ":", 1)), v)
    return e


def style(doc, name: str, size: float, bold=False, italic=False, align=None, before=0, after=6, line=1.3, keep=False):
    s = doc.styles[name]
    s.font.name, s.font.size, s.font.bold, s.font.italic, s.font.color.rgb = FONT, Pt(size), bold, italic, BLACK
    rpr = s.element.get_or_add_rPr()
    fonts = rpr.find(qn("w:rFonts"))
    for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        fonts.set(qn(a), FONT)
    for a in ("w:asciiTheme", "w:hAnsiTheme", "w:cstheme", "w:eastAsiaTheme"):
        fonts.attrib.pop(qn(a), None)
    f = s.paragraph_format
    f.space_before, f.space_after, f.line_spacing, f.keep_with_next = Pt(before), Pt(after), line, keep
    if align is not None:
        f.alignment = align


def para(doc, text="", size=None, bold=False, italic=False, align=None, before=0, after=None, line=None):
    p = doc.add_paragraph()
    if text:
        r = p.add_run(text)
        r.bold, r.italic = bold, italic
        if size:
            r.font.size = Pt(size)
    f = p.paragraph_format
    if align is not None:
        f.alignment = align
    f.space_before = Pt(before)
    if after is not None:
        f.space_after = Pt(after)
    if line:
        f.line_spacing = line
    return p


def page_break(doc):
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


def table(doc, header, rows, widths, size=10.5, bold_first_col=False, borders=True, pad=2.0):
    t = doc.add_table(rows=1 if header else 0, cols=len(widths))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    if borders:
        t.style = doc.styles["Table Grid"]
    data = ([header] if header else []) + rows
    for i, row in enumerate(data):
        cells = t.rows[0].cells if header and i == 0 else t.add_row().cells
        for j, value in enumerate(row):
            c = cells[j]
            c.width = Cm(widths[j])
            c.text = ""
            p = c.paragraphs[0]
            p.paragraph_format.space_after, p.paragraph_format.space_before = Pt(pad), Pt(pad)
            p.paragraph_format.line_spacing, p.paragraph_format.alignment = 1.05 if pad else 1.0, WD_ALIGN_PARAGRAPH.LEFT
            r = p.add_run(value)
            r.font.size = Pt(size)
            r.bold = bool(header and i == 0) or (bold_first_col and j == 0)
    # fixed layout: without this Word and LibreOffice give every column the same width
    t.autofit = False
    for grid, width in zip(t._tbl.tblGrid.findall(qn("w:gridCol")), widths, strict=True):
        grid.set(qn("w:w"), str(int(width * 567)))
    for row in t.rows:
        for c, width in zip(row.cells, widths, strict=True):
            c.width = Cm(width)
    for row in t.rows:  # never split a row across pages; repeat the header
        row._tr.get_or_add_trPr().append(el("w:cantSplit"))
    if header:
        t.rows[0]._tr.get_or_add_trPr().append(el("w:tblHeader"))
        if len(data) <= 12:  # keep short tables on one page
            for row in t.rows[:-1]:
                for c in row.cells:
                    c.paragraphs[0].paragraph_format.keep_with_next = True
    return t


def caption(doc, text, above=False):
    p = para(doc, text, size=10.5, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, before=8 if above else 2, after=4 if above else 10)
    p.paragraph_format.keep_with_next = above


def figure(doc, name, text, width):
    p = para(doc, align=WD_ALIGN_PARAGRAPH.CENTER, before=6, after=0, line=1.0)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(FIG / name), width=Cm(width))
    caption(doc, text)


def results_table(doc):
    """Values come only from models/training_summary.json, written by the training run."""
    path = ROOT / "models/training_summary.json"
    summary = json.loads(path.read_text("utf-8")) if path.is_file() else None
    metrics = (summary or {}).get("metrics", {})
    full, demo = metrics.get("full", metrics), metrics.get("demo", {})

    def pct(source, split, key):
        value = source.get(split, {}).get(key)
        return "-" if value is None else f"{100 * value:.1f}%"

    rows = [[name, pct(src, "val", "isolated_top1"), pct(src, "test", "isolated_top1"),
             pct(src, "test", "isolated_top5"), pct(src, "test", "macro_accuracy")]
            for name, src in (("Full model (263 signs)", full), ("Demonstration model", demo))]
    text = (f"Table 11.5 reports the run completed in {summary['minutes']} minutes on {summary['gpu']}." if summary else
            "Table 11.5 is completed from the training summary produced by the evaluation run.")
    para(doc, text)
    caption(doc, "Table 11.5: Recognition accuracy of Relay-Sign", above=True)
    table(doc, ["Model", "Validation top-1", "Test top-1", "Test top-5", "Test macro"], rows, [5.0, 2.9, 2.7, 2.7, 2.7])


def number_field(paragraph):
    run = paragraph.add_run()
    for node in (el("w:fldChar", w_fldCharType="begin"), None, el("w:fldChar", w_fldCharType="end")):
        if node is None:
            node = el("w:instrText")
            node.text = "PAGE"
        run._r.append(node)


def new_section(doc, fmt: str, running: bool):
    s = doc.add_section(WD_SECTION.NEW_PAGE)
    s.header.is_linked_to_previous = s.footer.is_linked_to_previous = False
    s._sectPr.append(el("w:pgNumType", w_fmt=fmt, w_start="1"))
    head = s.header.paragraphs[0]
    if running:
        r = head.add_run(RUNNING)
        r.italic, r.font.size = True, Pt(9)
        head.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        border = el("w:pBdr")
        border.append(el("w:bottom", w_val="single", w_sz="4", w_space="4", w_color="000000"))
        head._p.get_or_add_pPr().append(border)
    foot = s.footer.paragraphs[0]
    foot.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    number_field(foot)


def cover(doc):
    c = WD_ALIGN_PARAGRAPH.CENTER
    p = para(doc, align=c, after=8, line=1.0)
    p.add_run().add_picture(str(FIG / "university_header.png"), width=Cm(16))
    para(doc, "G. H. RAISONI UNIVERSITY, AMRAVATI", 17, True, align=c, after=2)
    para(doc, "School of Science", 13, align=c, after=0)
    para(doc, "Department of Computer Applications", 13, align=c, after=16)
    para(doc, "PROJECT SYNOPSIS", 14, True, align=c, after=4)
    para(doc, "on", 12, italic=True, align=c, after=6)
    para(doc, TITLE, 18, True, align=c, after=14, line=1.15)
    para(doc, "Project Category: Artificial Intelligence and Machine Learning", 12, align=c, after=2)
    para(doc, "Problem Statement 4: AI-Based Sign Language Recognition and Translation System", 12, align=c, after=14)
    para(doc, "Submitted by", 12, True, align=c, after=4)
    table(doc, ["Sr. No.", "Name of Group Member", "Roll No."], [
        ["1", "Anshul Rathod (Group Leader)", ""], ["2", "Anushika Chivhane", ""],
        ["3", "Anshika Ghule", ""], ["4", "Anurag Karakar", ""]], [1.9, 8.6, 3.5], size=11.5)
    para(doc, "Class: BCA TY          Section: ________          Academic Year: 2026-27", 12, align=c, before=14, after=14)
    para(doc, "Under the guidance of", 12, italic=True, align=c, after=2)
    para(doc, "Prof. Nitin Chitale", 13, True, align=c, after=10)
    para(doc, "Head of Department: Dr. Bhavana Kharmore", 12, align=c, after=0)


def signatures(doc, labels, gap=58):
    para(doc, before=gap)
    table(doc, None, [["_______________________"] * len(labels), labels], [16.0 / len(labels)] * len(labels),
          size=11, borders=False)


def title_of(doc, text):
    para(doc, text.upper(), 15, True, align=WD_ALIGN_PARAGRAPH.CENTER, after=16)


def front_matter(doc, pages):
    title_of(doc, "Certificate")
    para(doc, f"This is to certify that the project synopsis entitled \u201c{TITLE}\u201d is submitted by Anshul Rathod, "
              "Anushika Chivhane, Anshika Ghule and Anurag Karakar, students of BCA TY, Department of Computer "
              "Applications, School of Science, G. H. Raisoni University, Amravati, during the academic year 2026-27, "
              "under my guidance, in partial fulfilment of the requirements of the Bachelor of Computer Applications degree.", line=1.6)
    para(doc, "The synopsis presents the problem, objectives, scope, design and methodology of the proposed project and is "
              "recommended for approval.", line=1.6)
    signatures(doc, ["Prof. Nitin Chitale\nProject Guide", "Dr. Bhavana Kharmore\nHead of Department"])
    signatures(doc, ["External Examiner", "Seal of Department"], gap=50)
    para(doc, "Place: Amravati", before=36, after=2)
    para(doc, "Date: ________________")
    page_break(doc)
    title_of(doc, "Declaration")
    para(doc, "We declare that this synopsis describes our own project work. Ideas, data and results taken from other "
              "sources are acknowledged in the references. The INCLUDE dataset is used under the Creative Commons "
              "Attribution 4.0 licence. Third-party software libraries are used under their respective licences.", line=1.6)
    para(doc, "We understand that the system described here is an assistive research prototype and that its output must "
              "not be used in place of a qualified sign language interpreter.", line=1.6, after=14)
    table(doc, ["Sr. No.", "Name", "Roll No.", "Signature"], [
        ["1", "Anshul Rathod (Leader)", "", ""], ["2", "Anushika Chivhane", "", ""],
        ["3", "Anshika Ghule", "", ""], ["4", "Anurag Karakar", "", ""]], [1.8, 6.6, 3.0, 4.6], size=11.5)
    for row in doc.tables[-1].rows[1:]:
        row.height = Cm(1.3)
    para(doc, "Place: Amravati", before=30, after=2)
    para(doc, "Date: ________________")
    page_break(doc)
    title_of(doc, "Abstract")
    for text in ABSTRACT:
        para(doc, text, line=1.4)
    p = para(doc, before=6)
    p.add_run("Keywords: ").bold = True
    p.add_run(KEYWORDS)
    page_break(doc)
    title_of(doc, "Index")
    rows = [["", "Certificate", pages.get("Certificate", "i")], ["", "Declaration", pages.get("Declaration", "ii")],
            ["", "Abstract", pages.get("Abstract", "iii")]]
    sections = [name for name, _ in CHAPTERS] + ["References"]
    for number, name in enumerate(sections, 1):
        rows.append([str(number), name, pages.get(name, "")])
        blocks = dict(CHAPTERS).get(name, [])
        subs = [value for kind, value, *_ in blocks if kind == "h2"]
        if subs:
            rows.append(["", "; ".join(subs), ""])
    table(doc, ["Sr. No.", "Section", "Page"], rows, [1.7, 12.6, 1.7], size=10.5, pad=1.0)
    for row in doc.tables[-1].rows[1:]:
        if not row.cells[0].text and not row.cells[2].text:
            run = row.cells[1].paragraphs[0].runs[0]
            run.font.size, run.italic = Pt(9), True
    page_break(doc)
    title_of(doc, "List of Figures")
    figures = [block[2] for _, blocks in CHAPTERS for block in blocks if block[0] == "fig"]
    table(doc, ["Figure", "Title", "Page"],
          [[*f.replace("Figure ", "").split(": ", 1), pages.get(f, "")] for f in figures], [2.0, 12.3, 1.7], size=10, pad=0.5)
    para(doc, "LIST OF TABLES", 15, True, align=WD_ALIGN_PARAGRAPH.CENTER, before=10, after=8)
    names = []
    for _, blocks in CHAPTERS:
        for block in blocks:
            if block[0] == "table":
                names.append(block[1])
            if block[0] == "RESULTS":
                names.append("Table 11.5: Recognition accuracy of Relay-Sign")
    table(doc, ["Table", "Title", "Page"],
          [[*t.replace("Table ", "").split(": ", 1), pages.get(t, "")] for t in names], [2.0, 12.3, 1.7], size=10, pad=0)


def body(doc):
    for number, (name, blocks) in enumerate([*CHAPTERS, ("References", [])], 1):
        if number > 1:
            page_break(doc)
        doc.add_heading(f"{number}. {name.upper()}", 1)
        h2 = 0
        for block in blocks:
            kind, value = block[0], block[1]
            if kind == "h2":
                h2 += 1
                doc.add_heading(f"{number}.{h2}  {value}", 2)
            elif kind == "h3":
                doc.add_heading(value, 3)
            elif kind == "p":
                para(doc, value)
            elif kind == "quote":
                p = para(doc, value, italic=True)
                p.paragraph_format.left_indent = p.paragraph_format.right_indent = Cm(1.2)
            elif kind in ("bullets", "num"):
                for i, item in enumerate(value, 1):
                    p = para(doc, f"{'\u2022' if kind == 'bullets' else f'{i}.'}\t{item}", after=3)
                    f = p.paragraph_format
                    f.left_indent, f.first_line_indent = Cm(1.25), Cm(-0.6)
                    f.tab_stops.add_tab_stop(Cm(1.25))
            elif kind == "table":
                caption(doc, value, above=True)
                table(doc, block[2], block[3], block[4])
                para(doc, after=0, line=0.6)
            elif kind == "fig":
                figure(doc, value, block[2], block[3])
            elif kind == "RESULTS":
                results_table(doc)
        if name == "References":
            for i, (text, url) in enumerate(REFERENCES, 1):
                p = para(doc, f"[{i}]\t{text} Available: {url}", after=7, align=WD_ALIGN_PARAGRAPH.LEFT)
                f = p.paragraph_format
                f.left_indent, f.first_line_indent = Cm(1.1), Cm(-1.1)
                f.tab_stops.add_tab_stop(Cm(1.1))


def build(out: Path | None = None) -> Path:
    pages_file = HERE / "pages.json"
    pages = json.loads(pages_file.read_text("utf-8")) if pages_file.is_file() else {}
    doc = Document()
    style(doc, "Normal", 12, align=WD_ALIGN_PARAGRAPH.JUSTIFY, line=1.35)
    style(doc, "Heading 1", 16, True, align=WD_ALIGN_PARAGRAPH.CENTER, after=18, keep=True)
    style(doc, "Heading 2", 13, True, align=WD_ALIGN_PARAGRAPH.LEFT, before=10, after=6, keep=True)
    style(doc, "Heading 3", 12, True, True, align=WD_ALIGN_PARAGRAPH.LEFT, before=6, after=3, keep=True)
    s = doc.sections[0]
    s.page_width, s.page_height = Cm(21), Cm(29.7)
    s.left_margin, s.right_margin = Cm(2.75), Cm(2.25)
    s.top_margin, s.bottom_margin = Cm(2.2), Cm(2.0)
    cover(doc)
    new_section(doc, "lowerRoman", False)
    front_matter(doc, pages)
    new_section(doc, "decimal", True)
    body(doc)
    out = out or HERE / "Relay_Synopsis.docx"
    doc.save(out)
    return out


if __name__ == "__main__":
    print("written:", build())
