"""report.md → report.html → PDF 변환.

실행: python build_report.py [출력.pdf]
"""
import glob
import re
import subprocess
import sys

import markdown
import pandas as pd

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

CSS = """
@page { size: A4; margin: 16mm 14mm; }
body {
  font-family: 'Apple SD Gothic Neo', AppleGothic, sans-serif;
  font-size: 10.5pt; line-height: 1.55;
}
h1 { font-size: 19pt; }
h2 { font-size: 14pt; border-bottom: 1px solid #999; padding-bottom: 3px; margin-top: 22px; }
h3 { font-size: 11.5pt; margin-top: 16px; }
h2, h3 { break-after: avoid; }
table { border-collapse: collapse; font-size: 8.5pt; margin: 8px 0; page-break-inside: avoid; }
th, td { border: 1px solid #aaa; padding: 3px 6px; }
th { background: #eee; }
img {
  max-width: 100%; max-height: 92mm; display: block; margin: 6px auto;
  page-break-inside: avoid;
}
pre {
  background: #f3f3f3; padding: 8px; font-size: 9pt; line-height: 1.35;
  page-break-inside: avoid;
}
code { font-size: 9pt; background: #f3f3f3; padding: 0 2px; }
"""


def check_numbers(text):
    """본문에 쓴 소수 4자리 수치가 results/*.csv 에 실제로 있는지 확인한다."""
    known = {f"{v:.4f}" for f in glob.glob("results/*.csv")
             for v in pd.read_csv(f).select_dtypes("number").to_numpy().ravel() if pd.notna(v)}
    unknown = sorted(set(re.findall(r"(?<![\d.])-?\d\.\d{4}(?!\d)", text)) - known)
    assert not unknown, f"results/ 에 없는 수치가 report.md 에 있음: {unknown}"


def main():
    out_pdf = sys.argv[1] if len(sys.argv) > 1 else "report.pdf"

    # md 뷰어(GitHub)에서 ~ 두 개 사이가 취소선이 되지 않게 \~ 로 써 둔 것을 되돌린다
    text = open("report.md", encoding="utf-8").read().replace("\\~", "~")
    check_numbers(text)

    html_body = markdown.markdown(text, extensions=["tables", "fenced_code"])
    html = (
        "<!doctype html><html lang='ko'><head><meta charset='utf-8'>"
        f"<style>{CSS}</style></head><body>{html_body}</body></html>"
    )
    open("report.html", "w", encoding="utf-8").write(html)

    # Chrome 헤드리스 인쇄로 PDF 생성 (pandoc/LaTeX 없이 가능)
    subprocess.run([CHROME, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={out_pdf}", "report.html"], check=True, capture_output=True)
    print("생성:", out_pdf)


if __name__ == "__main__":
    main()
