#!/usr/bin/env python3
"""
Build submission/LSI_Contest_30th_Final_Report.pdf from docs/final_report.html
using headless Chrome, and verify PDF size and page count (<= 6 pages).
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

DOCS_DIR = Path(__file__).resolve().parent
REPO_ROOT = DOCS_DIR.parent
HTML_PATH = DOCS_DIR / "final_report.html"
PDF_PATH = REPO_ROOT / "submission" / "LSI_Contest_30th_Final_Report.pdf"

CHROME_CANDIDATES = [
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
    Path(os.environ.get("LOCALAPPDATA", "")) / r"Google\Chrome\Application\chrome.exe",
]


def find_chrome() -> Path:
    for p in CHROME_CANDIDATES:
        if p and p.is_file():
            return p
    found = shutil.which("chrome.exe") or shutil.which("chrome")
    if found:
        return Path(found)
    raise FileNotFoundError("Google Chrome executable not found.")


def count_pdf_pages(pdf_path: Path) -> int:
    data = pdf_path.read_bytes()
    # Look for /Type /Pages ... /Count N (Chrome emits a single root /Pages object)
    counts = [int(m.group(1)) for m in re.finditer(rb"/Type\s*/Pages\b[^>]*?/Count\s+(\d+)", data, re.S)]
    if counts:
        return max(counts)
    # Fallback: count individual /Type /Page dictionaries (excluding /Type /Pages)
    pages = re.findall(rb"/Type\s*/Page(?!s)\b", data)
    return len(pages)


def main() -> int:
    if not HTML_PATH.is_file():
        print(f"ERROR: Missing HTML source: {HTML_PATH}", file=sys.stderr)
        return 1

    PDF_PATH.parent.mkdir(parents=True, exist_ok=True)
    chrome = find_chrome()
    html_uri = HTML_PATH.resolve().as_uri()

    cmd = [
        str(chrome),
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--no-pdf-header-footer",
        f"--print-to-pdf={PDF_PATH}",
        html_uri,
    ]
    print(f"Rendering {HTML_PATH.name} -> {PDF_PATH} via {chrome.name} ...")
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0 or not PDF_PATH.is_file():
        print(f"ERROR: Chrome failed (rc={res.returncode})\n{res.stderr}", file=sys.stderr)
        return 1

    size_bytes = PDF_PATH.stat().st_size
    page_count = count_pdf_pages(PDF_PATH)
    print(f"Generated: {PDF_PATH} ({size_bytes:,} bytes, {page_count} pages)")

    if page_count == 0 or page_count > 6:
        print(f"FAIL: Page count {page_count} violates <= 6 page limit!", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
