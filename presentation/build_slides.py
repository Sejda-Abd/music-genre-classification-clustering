"""Build presentation.pdf from presentation/slides.html with headless Chrome/Edge.

Usage (from the project root):
    python presentation/build_slides.py
"""
import pathlib
import shutil
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
SRC = HERE / "slides.html"
PDF = HERE.parent / "presentation.pdf"

candidates = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    shutil.which("google-chrome"), shutil.which("chromium"), shutil.which("chrome"),
]
browser = next((c for c in candidates if c and pathlib.Path(c).exists()), None)
if browser is None:
    sys.exit("Chrome/Edge not found")

subprocess.run([
    browser, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
    "--allow-file-access-from-files", f"--print-to-pdf={PDF}", SRC.as_uri(),
], check=True, capture_output=True)
print("Wrote", PDF)
