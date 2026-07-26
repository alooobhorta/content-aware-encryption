import sys
sys.stdout.reconfigure(encoding='utf-8')
import docx
doc = docx.Document('FINAL.docx')

# Print the entropy section (around P1020-1030)
for i in range(1010, 1045):
    t = doc.paragraphs[i].text.strip()
    if t:
        print(f'P{i}: {t[:400]}')
        print()

print("========= DISCUSSION SECTION =========")
for i in range(1155, 1200):
    if i < len(doc.paragraphs):
        t = doc.paragraphs[i].text.strip()
        if t:
            print(f'P{i}: {t[:400]}')
            print()
