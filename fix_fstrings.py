"""Fix f-string format specifiers in test script."""
import re

with open("run_chapter5_tests.py", "r", encoding="utf-8") as f:
    content = f.read()

# Fix ternary expressions inside f-strings
# Pattern: {var:.4f if var else 'N/A'} -> {f'{var:.4f}' if var else 'N/A'}
# But really the fix is to use format() or conditional outside

# Simple approach: replace the problematic patterns
fixes = [
    ("enc_entropy:.4f if enc_entropy else 'N/A'", "f'{enc_entropy:.4f}' if enc_entropy else 'N/A'"),
    ("enc_h:.4f if enc_h else 'N/A'", "f'{enc_h:.4f}' if enc_h else 'N/A'"),
    ("enc_v:.4f if enc_v else 'N/A'", "f'{enc_v:.4f}' if enc_v else 'N/A'"),
    ("enc_d:.4f if enc_d else 'N/A'", "f'{enc_d:.4f}' if enc_d else 'N/A'"),
]

for old, new in fixes:
    content = content.replace("{" + old + "}", "{" + new + "}")

with open("run_chapter5_tests.py", "w", encoding="utf-8") as f:
    f.write(content)

print("Fixed all f-string format specifiers")
