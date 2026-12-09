"""Build report.pdf from report/report.md.

Requirements: the `markdown` package (pip install markdown) and Google Chrome
or Microsoft Edge (used headless to print the HTML to PDF).

Usage (from the project root):
    python report/build_report.py
"""
import pathlib
import shutil
import subprocess
import re
import sys

import markdown

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
SRC = HERE / "report.md"
HTML = HERE / "report.html"
PDF = ROOT / "report.pdf"

CSS = """
@page { size: A4; margin: 2.5cm 2.3cm 2.5cm 2.3cm;
        @bottom-center { content: counter(page); } }
html { font-size: 11pt; }
body { font-family: "Cambria", "Georgia", "Times New Roman", serif; font-size: 11pt;
       line-height: 1.4; color: #111; text-align: justify; hyphens: auto; }
h1 { font-size: 15pt; margin: 1.1em 0 0.4em; border-bottom: 1px solid #999; padding-bottom: 2px; }
h2 { font-size: 12.5pt; margin: 0.9em 0 0.3em; }
h1, h2 { break-after: avoid; text-align: left; font-family: "Calibri", "Segoe UI", sans-serif; }
p { margin: 0.35em 0 0.55em; }
ul, ol { margin: 0.3em 0 0.6em; padding-left: 1.4em; }
li { margin: 0.15em 0; }
code { font-family: Consolas, monospace; font-size: 10pt; }
table { border-collapse: collapse; margin: 0.5em auto 0.8em; font-size: 10pt; break-inside: avoid; }
th, td { border-top: 1px solid #bbb; border-bottom: 1px solid #bbb; padding: 2px 7px; text-align: right; }
th { background: #eee; }
td:first-child, th:first-child { text-align: left; }
figure { margin: 0.6em 0 0.8em; text-align: center; break-inside: avoid; }
figure img { max-width: 100%; }
figcaption, .caption { font-size: 10pt; color: #333; text-align: center; margin-top: 0.2em; }
.tcap, caption { font-size: 10pt; text-align: center; margin-bottom: 0.2em; font-weight: bold; }
p:has(> strong:only-child) { break-after: avoid; }
@page :first { @bottom-center { content: none; } }
.title-page { height: 24cm; display: flex; flex-direction: column; justify-content: center;
              text-align: center; break-after: page; }
.title-page h1 { border: none; font-size: 22pt; margin-bottom: 0.3em; text-align: center; }
.title-page .sub { font-size: 14pt; color: #333; margin-bottom: 2.5em; }
.title-page p { text-align: center; font-size: 12pt; margin: 0.25em 0; }
.refs p { text-align: left; padding-left: 1.5em; text-indent: -1.5em; font-size: 10.5pt; }
"""


def find_browser():
    candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        shutil.which("google-chrome"), shutil.which("chromium"), shutil.which("chrome"),
    ]
    for c in candidates:
        if c and pathlib.Path(c).exists():
            return c
    sys.exit("Chrome/Edge not found")


def html_to_pdf(html_path, pdf_path):
    browser = find_browser()
    subprocess.run([
        browser, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
        "--allow-file-access-from-files", f"--print-to-pdf={pdf_path}",
        html_path.as_uri(),
    ], check=True, capture_output=True)


def main():
    body = markdown.markdown(SRC.read_text(encoding="utf-8"),
                             extensions=["tables", "attr_list", "md_in_html"])
    # move "Table n." captions into the table so they never get split from it
    body = re.sub(r'<div class="tcap">(.*?)</div>\s*<table>', r'<table><caption>\1</caption>', body,
                  flags=re.S)
    HTML.write_text(
        "<!DOCTYPE html><html><head><meta charset='utf-8'><title>Report</title>"
        f"<style>{CSS}</style></head><body>{body}</body></html>", encoding="utf-8")
    html_to_pdf(HTML, PDF)
    print("Wrote", PDF)


if __name__ == "__main__":
    main()
