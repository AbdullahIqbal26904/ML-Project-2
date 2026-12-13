"""Build report/report.pdf from report/report.md (Markdown -> HTML -> PDF via headless Chrome).

Usage:  .venv/bin/python report/build_pdf.py
Needs:  mistune (installed with nbconvert, see requirements-dev.txt) and Google Chrome.
"""
import re
import shutil
import subprocess
import sys
from pathlib import Path

import mistune

HERE = Path(__file__).resolve().parent
SRC, OUT, TMP = HERE / "report.md", HERE / "report.pdf", HERE / "_report_build.html"
CHROME_CANDIDATES = ["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
                     "google-chrome", "chromium", "chromium-browser"]

# Display width of each figure as a share of the text width (default 100%).
FIG_WIDTH = {
    "eda_missing_fraud_rate.png": 72,
    "final_model_gain_importance.png": 40,
    "seed_stability_weights.png": 68,
    "test_pr_roc_curves.png": 92,
}

CSS = """
@page { size: A4; margin: 16mm 15mm 16mm 15mm; }
body { font-family: -apple-system, "Helvetica Neue", Arial, sans-serif; font-size: 9.6pt; line-height: 1.42;
       color: #1a1a1a; }
h1 { font-size: 17pt; margin: 0 0 6pt; line-height: 1.2; }
h2 { font-size: 13pt; margin: 14pt 0 4pt; border-bottom: 1px solid #ccc; padding-bottom: 2pt; }
h3 { font-size: 10.8pt; margin: 10pt 0 3pt; }
h2, h3 { break-after: avoid; }
p { margin: 4pt 0; }
ul, ol { margin: 3pt 0; padding-left: 16pt; }
li { margin: 1.5pt 0; }
hr { border: 0; border-top: 1px solid #ddd; margin: 8pt 0; }
code { font-family: Menlo, Consolas, monospace; font-size: 8.4pt; background: #f3f3f3; padding: 0 2px;
       border-radius: 2px; }
pre { background: #f6f6f6; padding: 5pt; font-size: 6.2pt; line-height: 1.3; overflow: hidden; break-inside: avoid; }
pre code { background: none; padding: 0; font-size: inherit; }
table { border-collapse: collapse; margin: 5pt 0; font-size: 8.6pt; break-inside: avoid; }
th, td { border: 1px solid #ccc; padding: 2.5pt 5pt; text-align: left; vertical-align: top; }
th { background: #f0f0f0; }
figure { margin: 8pt 0 10pt; text-align: center; break-inside: avoid; }
figure img { max-width: 100%; }
figcaption { font-size: 8.4pt; color: #444; text-align: left; margin-top: 3pt; }
"""

# <p><img ...></p> followed by <p><em>Figure N. ...</em></p>  ->  <figure>
FIG_RE = re.compile(r'<p><img src="([^"]+)" alt="([^"]*)"\s*/?></p>\s*<p><em>(Figure \d+\..*?)</em></p>', re.S)


def to_figure(m: re.Match) -> str:
    src, alt, cap = m.groups()
    width = FIG_WIDTH.get(Path(src).name, 100)
    if not (HERE / src).exists():
        sys.exit(f"Missing figure: {src}")
    num, _, rest = cap.partition(". ")
    return (f'<figure><img src="{src}" alt="{alt}" style="width:{width}%">'
            f"<figcaption><b>{num}.</b> {rest}</figcaption></figure>")


def main() -> None:
    body = mistune.create_markdown(plugins=["table"], escape=False)(SRC.read_text())
    body, n = FIG_RE.subn(to_figure, body)
    TMP.write_text(f'<!DOCTYPE html><html><head><meta charset="utf-8"><title>Report</title>'
                   f"<style>{CSS}</style></head><body>{body}</body></html>")
    chrome = next((c for c in CHROME_CANDIDATES if Path(c).exists() or shutil.which(c)), None)
    if chrome is None:
        sys.exit("Google Chrome / Chromium not found")
    try:
        subprocess.run([chrome, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                        "--allow-file-access-from-files", f"--print-to-pdf={OUT}", TMP.as_uri()],
                       check=True, capture_output=True, timeout=120)
    finally:
        TMP.unlink(missing_ok=True)
    print(f"Wrote {OUT} ({n} figures)")


if __name__ == "__main__":
    main()
