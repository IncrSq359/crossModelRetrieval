"""把 report/实验报告_跨模态检索.md 转成 Word（.docx）。

只处理报告里实际用到的 Markdown 子集：标题、段落、粗体、行内代码、
无序/有序列表、引用块、代码块（用于公式）、表格、图片，以及分页。

用法（仓库根目录）：
    python tool/build_docx.py
产出：
    report/实验报告_跨模态检索.docx
"""

import json
import re
import sys
from pathlib import Path

import docx
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
MD = ROOT / "report" / "实验报告_跨模态检索.md"
OUT = ROOT / "report" / "实验报告_跨模态检索.docx"

EQ_DIR = ROOT / "report" / "equations"
EQ_MANIFEST = ROOT / "report" / "build" / "equations.json"
EQUATIONS = (json.loads(EQ_MANIFEST.read_text(encoding="utf-8"))
             if EQ_MANIFEST.is_file() else [])
EQ_MAX_WIDTH = 6.2  # 正文可用宽度约 15.8 cm

BODY_FONT_CN = "宋体"
BODY_FONT_EN = "Times New Roman"
HEAD_FONT_CN = "黑体"
CODE_FONT = "Consolas"
ACCENT = RGBColor(0x2F, 0x6F, 0xBA)
GRAY = RGBColor(0x66, 0x66, 0x66)


# ----------------------------------------------------------------- 基础样式
def set_run_font(run, cn=BODY_FONT_CN, en=BODY_FONT_EN, size=None,
                 bold=None, color=None):
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if color is not None:
        run.font.color.rgb = color
    run.font.name = en
    rpr = run._element.get_or_add_rPr()
    fonts = rpr.find(qn("w:rFonts"))
    if fonts is None:
        fonts = OxmlElement("w:rFonts")
        rpr.append(fonts)
    fonts.set(qn("w:eastAsia"), cn)
    fonts.set(qn("w:ascii"), en)
    fonts.set(qn("w:hAnsi"), en)


def shade(cell, hex_color):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_color)
    tc_pr.append(shd)


def add_page_break(doc):
    p = doc.add_paragraph()
    p.add_run().add_break(WD_BREAK.PAGE)


def setup_document():
    doc = docx.Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    sec.top_margin = sec.bottom_margin = Cm(2.5)
    sec.left_margin = sec.right_margin = Cm(2.6)

    normal = doc.styles["Normal"]
    normal.font.name = BODY_FONT_EN
    normal.font.size = Pt(11)
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), BODY_FONT_CN)
    pf = normal.paragraph_format
    pf.line_spacing = 1.45
    pf.space_after = Pt(6)

    for name, size in (("Heading 1", 17), ("Heading 2", 14),
                       ("Heading 3", 12.5), ("Heading 4", 11.5)):
        st = doc.styles[name]
        st.font.size = Pt(size)
        st.font.bold = True
        st.font.color.rgb = RGBColor(0x1A, 0x1A, 0x1A)
        st.font.name = BODY_FONT_EN
        st.element.rPr.rFonts.set(qn("w:eastAsia"), HEAD_FONT_CN)
        st.paragraph_format.space_before = Pt(14 if name != "Heading 4" else 10)
        st.paragraph_format.space_after = Pt(8)
    return doc


def add_toc(doc):
    p = doc.add_paragraph()
    run = p.add_run()
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), r'TOC \o "1-3" \h \z \u')
    inner = OxmlElement("w:r")
    t = OxmlElement("w:t")
    t.text = "（在 Word 中右键此处 → 更新域 → 更新整个目录）"
    inner.append(t)
    fld.append(inner)
    run._element.addnext(fld)


# ----------------------------------------------------------------- 行内解析
INLINE = re.compile(r"(\*\*.+?\*\*|`[^`]+`)")


def add_inline(paragraph, text, size=11, base_bold=False):
    for piece in INLINE.split(text):
        if not piece:
            continue
        if piece.startswith("**") and piece.endswith("**"):
            r = paragraph.add_run(piece[2:-2])
            set_run_font(r, size=size, bold=True)
        elif piece.startswith("`") and piece.endswith("`"):
            r = paragraph.add_run(piece[1:-1])
            set_run_font(r, en=CODE_FONT, size=size - 0.5)
            r.font.color.rgb = RGBColor(0xA3, 0x2C, 0x2C)
        else:
            r = paragraph.add_run(piece)
            set_run_font(r, size=size, bold=base_bold)


# ----------------------------------------------------------------- 主转换
def convert(md_path, out_path):
    lines = md_path.read_text(encoding="utf-8").splitlines()
    doc = setup_document()
    i = 0
    first_h1 = True
    in_toc = False
    eq_idx = 0

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        # 公式块：插入预渲染的 LaTeX 图片
        if stripped == "$$":
            i += 1
            block = []
            while i < len(lines) and lines[i].strip() != "$$":
                block.append(lines[i])
                i += 1
            i += 1
            eq = EQUATIONS[eq_idx] if eq_idx < len(EQUATIONS) else None
            eq_idx += 1
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(8)
            p.paragraph_format.space_after = Pt(8)
            if eq and (EQ_DIR / eq["file"]).is_file():
                p.add_run().add_picture(str(EQ_DIR / eq["file"]),
                                        width=Inches(min(eq["width_in"], EQ_MAX_WIDTH)))
            else:                       # 清单缺失时退回等宽文本，至少不丢公式
                r = p.add_run("\n".join(x.strip() for x in block if x.strip()))
                set_run_font(r, en=CODE_FONT, size=10)
            continue

        # 代码块（本报告已无此类内容，保留兜底）
        if stripped.startswith("```"):
            i += 1
            block = []
            while i < len(lines) and not lines[i].strip().startswith("```"):
                block.append(lines[i].rstrip())
                i += 1
            i += 1
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(8)
            for k, code_line in enumerate(block):
                if k:
                    p.add_run().add_break()
                r = p.add_run(code_line)
                set_run_font(r, en=CODE_FONT, size=10)
                r.font.color.rgb = RGBColor(0x22, 0x22, 0x22)
            continue

        # 表格
        if stripped.startswith("|") and i + 1 < len(lines) and \
                set(lines[i + 1].strip()) <= set("|-: "):
            header = [c.strip() for c in stripped.strip("|").split("|")]
            i += 2
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            table = doc.add_table(rows=1, cols=len(header))
            table.style = "Table Grid"
            table.alignment = WD_TABLE_ALIGNMENT.CENTER
            hdr = table.rows[0].cells
            for k, cell_text in enumerate(header):
                hdr[k].text = ""
                para = hdr[k].paragraphs[0]
                para.alignment = WD_ALIGN_PARAGRAPH.CENTER
                add_inline(para, cell_text, size=9.5, base_bold=True)
                for r in para.runs:
                    r.bold = True
                shade(hdr[k], "E8F0FA")
            for row in rows:
                cells = table.add_row().cells
                for k, cell_text in enumerate(row[:len(header)]):
                    cells[k].text = ""
                    para = cells[k].paragraphs[0]
                    para.paragraph_format.space_after = Pt(2)
                    add_inline(para, cell_text, size=9.5)

            # 跨页时重复表头，且不让单行被拆成两页
            tr_pr = table.rows[0]._tr.get_or_add_trPr()
            tbl_header = OxmlElement("w:tblHeader")
            tbl_header.set(qn("w:val"), "true")
            tr_pr.append(tbl_header)
            for row in table.rows:
                row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))

            doc.add_paragraph().paragraph_format.space_after = Pt(4)
            continue

        # 图片
        m = re.match(r"!\[(.*?)\]\((.+?)\)", stripped)
        if m:
            alt, rel = m.group(1), m.group(2)
            img = (md_path.parent / rel).resolve()
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.keep_with_next = True   # 图与图题不分页
            if img.is_file():
                p.add_run().add_picture(str(img), width=Cm(15.4))
            else:
                r = p.add_run(f"[缺图：{rel}]")
                set_run_font(r, size=9, color=RGBColor(0xC0, 0x50, 0x4D))
            if alt:
                cap = doc.add_paragraph()
                cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                cap.paragraph_format.space_after = Pt(10)
                cr = cap.add_run(alt)
                set_run_font(cr, size=9, color=GRAY)
            i += 1
            continue

        # 标题
        m = re.match(r"^(#{1,4})\s+(.*)$", stripped)
        if m:
            level, text = len(m.group(1)), m.group(2).strip()
            if level == 1 and first_h1:
                first_h1 = False
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_before = Pt(90)
                p.paragraph_format.space_after = Pt(18)
                r = p.add_run(text)
                set_run_font(r, cn=HEAD_FONT_CN, size=26, bold=True, color=ACCENT)
                i += 1
                continue

            needs_break = level == 2 and (
                text.startswith("摘要") or text[:1].isdigit()
                or text.startswith("附录"))
            if needs_break:
                add_page_break(doc)
            doc.add_heading(text, level=level)
            for run in doc.paragraphs[-1].runs:
                set_run_font(run, cn=HEAD_FONT_CN, en=BODY_FONT_EN, bold=True)
            if text.startswith("目录"):
                add_toc(doc)
                in_toc = True
            else:
                in_toc = False
            i += 1
            continue

        # 目录占位区：跳过手写的清单，只保留刚插入的 TOC 域
        if in_toc:
            i += 1
            continue

        # 分隔线
        if set(stripped) == {"-"} and len(stripped) >= 3:
            i += 1
            continue

        # 引用块
        if stripped.startswith(">"):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.8)
            p.paragraph_format.right_indent = Cm(0.4)
            add_inline(p, stripped.lstrip("> ").strip(), size=9.5)
            for r in p.runs:
                r.font.color.rgb = GRAY
            i += 1
            continue

        # 无序列表
        if stripped.startswith("- "):
            p = doc.add_paragraph(style="List Bullet")
            add_inline(p, stripped[2:])
            i += 1
            continue

        # 有序列表：手写序号，避免 Word 的自动编号跨列表累加
        m = re.match(r"^(\d+)\.\s+(.*)$", stripped)
        if m:
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(1.0)
            p.paragraph_format.first_line_indent = Cm(-0.6)
            add_inline(p, f"{m.group(1)}. " + m.group(2))
            i += 1
            continue

        # 空行
        if not stripped:
            i += 1
            continue

        # 普通段落
        p = doc.add_paragraph()
        p.paragraph_format.first_line_indent = Cm(0.74)
        add_inline(p, stripped)
        i += 1

    doc.save(out_path)
    return doc


def main():
    if not MD.is_file():
        sys.exit(f"找不到 {MD}")
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT
    convert(MD, out)
    size = out.stat().st_size / 1024
    print(f"写入 {out}（{size:.0f} KB）")


if __name__ == "__main__":
    main()
