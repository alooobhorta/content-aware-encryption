"""Extract text and tables from .docx files in Papers folder."""
from docx import Document
import os

papers_dir = r"c:\Users\acin\Documents\Crypto\medical_image_crypto_cpp\Papers"
output_dir = r"c:\Users\acin\Documents\Crypto\medical_image_crypto_cpp\chapter5_test_results\paper_extracts"
os.makedirs(output_dir, exist_ok=True)

for fname in os.listdir(papers_dir):
    if not fname.endswith('.docx'):
        continue
    fpath = os.path.join(papers_dir, fname)
    print(f"Processing: {fname}")
    try:
        doc = Document(fpath)
        text_lines = []
        for para in doc.paragraphs:
            text_lines.append(para.text)
        # Also extract tables
        for i, table in enumerate(doc.tables):
            text_lines.append(f"\n--- TABLE {i+1} ---")
            for row in table.rows:
                cells = [cell.text for cell in row.cells]
                text_lines.append(" | ".join(cells))
        
        out_name = fname.replace('.docx', '.txt')
        out_path = os.path.join(output_dir, out_name)
        with open(out_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(text_lines))
        print(f"  -> {out_name} ({len(text_lines)} lines)")
    except Exception as e:
        print(f"  ERROR: {e}")
