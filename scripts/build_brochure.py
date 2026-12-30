"""Make web/himvara-house-brochure.pdf from data/brochure, using headless Edge or Chrome.

    python scripts/build_brochure.py            the PDF
    python scripts/build_brochure.py --word     himvara-house-brochure.docx, to upload to Google Drive
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.brochure_page import render  # noqa: E402
from app.rag.ingest import parse  # noqa: E402

OUT = ROOT / "web" / "himvara-house-brochure.pdf"
BROWSERS = ["msedge", "google-chrome", "chromium", "chrome",
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Google\Chrome\Application\chrome.exe"]


def word() -> None:
    """Heading styles matter: Google Docs keeps them, and the chatbot splits the text by them."""
    from docx import Document
    doc, chapter = Document(), None
    for c in parse():
        title, heading = c["heading"].split(": ", 1)
        if title != chapter:
            doc.add_heading(title, 1)
            chapter = title
        doc.add_heading(heading, 2)
        doc.add_paragraph(c["content"])
    doc.save(ROOT / "himvara-house-brochure.docx")


def main() -> None:
    if "--word" in sys.argv:
        return word()
    page = render(parse())
    browser = next((b for c in BROWSERS if (b := shutil.which(c))), None)
    if not browser:
        raise SystemExit("Edge or Chrome is needed to make the PDF.")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        source = Path(tmp) / "brochure.html"
        source.write_text(page, encoding="utf-8")
        subprocess.run([browser, "--headless=new", "--disable-gpu", f"--user-data-dir={tmp}/profile", "--no-pdf-header-footer",
                        "--virtual-time-budget=8000", f"--print-to-pdf={OUT}", source.as_uri()],
                       check=True, capture_output=True, timeout=60)
    print(f"{OUT.name}: {OUT.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
