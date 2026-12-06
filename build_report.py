"""report.md → report.html → PDF 변환.

실행: python build_report.py [출력.pdf]
report.md 의 {{table:results/x.csv|열1,열2}} 자리에 CSV 를 표로 넣는다
(보고서 수치와 실행 결과가 어긋나지 않게).
"""
import glob
import re
import subprocess
import sys

import markdown
import pandas as pd

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
out_pdf = sys.argv[1] if len(sys.argv) > 1 else "report.pdf"


# 표 머리글에 쓸 이름 (CSV 컬럼명 → 보고서 표기)
HEADERS = {
    "option": "조건", "model": "모델", "experiment": "실험",
    "cv_accuracy": "CV Accuracy", "cv_precision": "CV Precision", "cv_recall": "CV Recall",
    "cv_f1": "CV F1", "cv_roc_auc": "CV ROC-AUC", "cv_accuracy_std": "CV Accuracy 표준편차",
    "train_accuracy": "Train Accuracy", "gap": "gap",
    "test_accuracy": "Test Accuracy", "test_precision": "Test Precision",
    "test_recall": "Test Recall", "test_f1": "Test F1", "test_roc_auc": "Test ROC-AUC",
    "best_params": "최적 하이퍼파라미터", "count": "인원 수", "mean": "생존율",
}


def table(m):
    """{{table:경로|열 목록|소수 자릿수}} 를 마크다운 표로 바꾼다(자릿수 기본 4)."""
    path, cols, digits = (m.group(1).split("|") + ["", ""])[:3]
    t = pd.read_csv(path)
    if cols:
        t = t[cols.split(",")]
    for col in t.select_dtypes("float").columns:
        t[col] = t[col].map(lambda v: f"{v:.{int(digits or 4)}f}")
    t = t.rename(columns=HEADERS)
    lines = ["| " + " | ".join(t.columns) + " |", "|" + "---|" * len(t.columns)]
    lines += ["| " + " | ".join(map(str, row)) + " |" for row in t.itertuples(index=False)]
    return "\n".join(lines)


# md 뷰어(GitHub)에서 ~ 두 개 사이가 취소선이 되지 않게 \~ 로 써 둔 것을 되돌린다
text = open("report.md", encoding="utf-8").read().replace("\\~", "~")

# 자체 점검: 본문에 직접 쓴 소수 4자리 수치가 results/*.csv 에 실제로 있는지 확인
known = {f"{v:.4f}" for f in glob.glob("results/*.csv")
         for v in pd.read_csv(f).select_dtypes("number").to_numpy().ravel() if pd.notna(v)}
unknown = sorted(set(re.findall(r"(?<![\d.])-?\d\.\d{4}(?!\d)", text)) - known)
assert not unknown, f"results/ 에 없는 수치가 report.md 에 있음: {unknown}"

text_with_tables = re.sub(r"\{\{table:(.+?)\}\}", table, text)
html_body = markdown.markdown(text_with_tables, extensions=["tables", "fenced_code"])
css = """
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
html = (
    "<!doctype html><html lang='ko'><head><meta charset='utf-8'>"
    f"<style>{css}</style></head><body>{html_body}</body></html>"
)
open("report.html", "w", encoding="utf-8").write(html)

# Chrome 헤드리스 인쇄로 PDF 생성 (pandoc/LaTeX 없이 가능)
subprocess.run([CHROME, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                f"--print-to-pdf={out_pdf}", "report.html"], check=True, capture_output=True)
print("생성:", out_pdf)
