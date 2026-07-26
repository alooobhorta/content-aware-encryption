"""
Convert Chapter 4 Methodology and Design markdown to a formatted DOCX file.
Uses python-docx to create a professional thesis-quality document.
"""

import re
from pathlib import Path
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn

MD_PATH = Path(r"C:\Users\acin\.gemini\antigravity\brain\fa0b12bf-6a82-4c8a-b945-52af7668a538\chapter_4_methodology_and_design.md")
OUT_PATH = Path(r"C:\Users\acin\Documents\Crypto\Chapter_4_Methodology_and_Design.docx")


def set_run_font(run, name="Times New Roman", size=12, bold=False, italic=False):
    run.font.name = name
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    # Force font for East Asian text as well
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn('w:rFonts'))
    if rFonts is None:
        rFonts = run._element.makeelement(qn('w:rFonts'), {})
        rPr.insert(0, rFonts)
    rFonts.set(qn('w:ascii'), name)
    rFonts.set(qn('w:hAnsi'), name)
    rFonts.set(qn('w:cs'), name)


def set_paragraph_spacing(paragraph, before=0, after=6, line_spacing=1.5):
    pf = paragraph.paragraph_format
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    pf.line_spacing = line_spacing


def add_formatted_text(paragraph, text, font_name="Times New Roman", font_size=12, bold=False, italic=False):
    """Add a run of text with formatting."""
    run = paragraph.add_run(text)
    set_run_font(run, font_name, font_size, bold, italic)
    return run


def parse_inline(paragraph, text, font_size=12):
    """Parse inline markdown (bold, italic, code) and add runs to paragraph."""
    # Pattern to match **bold**, *italic*, `code`, and plain text
    pattern = re.compile(r'(\*\*(.+?)\*\*|\*(.+?)\*|`(.+?)`|([^*`]+))')
    for m in pattern.finditer(text):
        if m.group(2):  # **bold**
            add_formatted_text(paragraph, m.group(2), font_size=font_size, bold=True)
        elif m.group(3):  # *italic*
            add_formatted_text(paragraph, m.group(3), font_size=font_size, italic=True)
        elif m.group(4):  # `code`
            run = add_formatted_text(paragraph, m.group(4), font_name="Consolas", font_size=font_size - 1)
        elif m.group(5):  # plain text
            add_formatted_text(paragraph, m.group(5), font_size=font_size)


def add_table(doc, header_row, data_rows):
    """Add a formatted table to the document."""
    num_cols = len(header_row)
    table = doc.add_table(rows=1 + len(data_rows), cols=num_cols)
    table.style = 'Table Grid'
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    # Header row
    for i, cell_text in enumerate(header_row):
        cell = table.rows[0].cells[i]
        cell.text = ""
        p = cell.paragraphs[0]
        add_formatted_text(p, cell_text.strip(), font_size=11, bold=True)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER

    # Data rows
    for row_idx, row_data in enumerate(data_rows):
        for col_idx, cell_text in enumerate(row_data):
            if col_idx >= num_cols:
                break
            cell = table.rows[row_idx + 1].cells[col_idx]
            cell.text = ""
            p = cell.paragraphs[0]
            parse_inline(p, cell_text.strip(), font_size=11)

    doc.add_paragraph()  # spacing after table


def process_markdown(doc, md_text):
    lines = md_text.split('\n')
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        # Skip empty lines
        if not stripped:
            i += 1
            continue

        # Horizontal rule
        if stripped == '---':
            # Add a subtle separator - just extra spacing
            p = doc.add_paragraph()
            set_paragraph_spacing(p, before=12, after=12)
            i += 1
            continue

        # Table detection
        if '|' in stripped and i + 1 < len(lines) and '---' in lines[i + 1]:
            # Parse table header
            header_cells = [c.strip() for c in stripped.split('|')]
            header_cells = [c for c in header_cells if c]  # remove empty from leading/trailing |

            i += 1  # skip separator line (|---|---|...)
            i += 1

            data_rows = []
            while i < len(lines) and '|' in lines[i].strip() and lines[i].strip():
                row_cells = [c.strip() for c in lines[i].strip().split('|')]
                row_cells = [c for c in row_cells if c or len(row_cells) > len(header_cells) + 2]
                # Clean up: remove empty strings from edges
                while row_cells and not row_cells[0]:
                    row_cells.pop(0)
                while row_cells and not row_cells[-1]:
                    row_cells.pop()
                data_rows.append(row_cells)
                i += 1

            add_table(doc, header_cells, data_rows)
            continue

        # Headings
        if stripped.startswith('#'):
            level = len(stripped.split(' ')[0])  # count #'s
            heading_text = stripped.lstrip('#').strip()

            if level == 1:
                p = doc.add_heading(heading_text, level=1)
                for run in p.runs:
                    set_run_font(run, size=16, bold=True)
                set_paragraph_spacing(p, before=24, after=12)
            elif level == 2:
                p = doc.add_heading(heading_text, level=2)
                for run in p.runs:
                    set_run_font(run, size=14, bold=True)
                set_paragraph_spacing(p, before=18, after=8)
            elif level == 3:
                p = doc.add_heading(heading_text, level=3)
                for run in p.runs:
                    set_run_font(run, size=13, bold=True)
                set_paragraph_spacing(p, before=12, after=6)
            elif level >= 4:
                p = doc.add_heading(heading_text, level=4)
                for run in p.runs:
                    set_run_font(run, size=12, bold=True)
                set_paragraph_spacing(p, before=10, after=4)

            i += 1
            continue

        # Numbered list items
        if re.match(r'^\d+\.', stripped):
            text = re.sub(r'^\d+\.\s*', '', stripped)
            p = doc.add_paragraph(style='List Number')
            parse_inline(p, text, font_size=12)
            set_paragraph_spacing(p, before=2, after=2, line_spacing=1.5)
            i += 1
            continue

        # Bullet list items (- or *)
        if stripped.startswith('- ') or stripped.startswith('* '):
            text = stripped[2:]
            p = doc.add_paragraph(style='List Bullet')
            parse_inline(p, text, font_size=12)
            set_paragraph_spacing(p, before=2, after=2, line_spacing=1.5)
            i += 1
            continue

        # Regular paragraph - collect continuation lines
        para_text = stripped
        i += 1
        while i < len(lines):
            next_line = lines[i].strip()
            if not next_line:
                i += 1
                break
            if next_line.startswith('#') or next_line.startswith('|') or next_line.startswith('- ') or next_line.startswith('* ') or re.match(r'^\d+\.', next_line) or next_line == '---':
                break
            para_text += ' ' + next_line
            i += 1

        p = doc.add_paragraph()
        parse_inline(p, para_text, font_size=12)
        set_paragraph_spacing(p, before=0, after=6, line_spacing=1.5)
        p.paragraph_format.first_line_indent = Inches(0.0)
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY


def main():
    md_text = MD_PATH.read_text(encoding='utf-8')

    doc = Document()

    # Set default font for the whole document
    style = doc.styles['Normal']
    font = style.font
    font.name = 'Times New Roman'
    font.size = Pt(12)

    # Set margins
    for section in doc.sections:
        section.top_margin = Inches(1.0)
        section.bottom_margin = Inches(1.0)
        section.left_margin = Inches(1.25)
        section.right_margin = Inches(1.25)

    process_markdown(doc, md_text)

    doc.save(str(OUT_PATH))
    print(f"DOCX saved to: {OUT_PATH}")


if __name__ == "__main__":
    main()
