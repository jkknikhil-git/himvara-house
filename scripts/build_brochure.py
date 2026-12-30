"""data/brochure/*.md -> web/himvara-house-brochure.pdf, using headless Edge or Chrome.

    python scripts/build_brochure.py

The PDF is made from the files the chatbot reads, so the two cannot disagree.
Run it again after editing them.
"""
import html
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "web" / "himvara-house-brochure.pdf"
ORDER = ["rooms", "dining", "facilities", "location", "policies"]
BROWSERS = ["msedge", "google-chrome", "chromium", "chrome",
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Google\Chrome\Application\chrome.exe"]

NOTE = ("<p class=note>Live room prices and availability are on the website: himvara-house.onrender.com. "
        "Himvara House is a fictional hotel made for a technical assessment.</p>")
CSS = """
@page{size:A4;margin:17mm 18mm 16mm}
@page cover{margin:0}
*{box-sizing:border-box}
body{margin:0;color:#142b2a;font:400 10.4pt/1.52 Figtree,sans-serif;-webkit-print-color-adjust:exact}
h1,h2{font-family:"Young Serif",serif;font-weight:400;margin:0;line-height:1.15}
.cover{page:cover;position:relative;height:296.5mm;background:linear-gradient(#dfeaec,#f3efe3 62%);overflow:hidden;break-after:page}
.cover svg{position:absolute;left:0;bottom:0;width:100%;height:150mm}
.cover div{position:absolute;top:36mm;left:22mm;right:22mm}
.cover h1{font-size:50pt}
.cover p{font-size:15pt;line-height:1.45;max-width:130mm;margin:7mm 0 0;color:#33504e}
.part{break-before:page}
.part:first-of-type{break-before:auto}
.part>h1{font-size:27pt;padding-bottom:4mm;margin-bottom:6mm;border-bottom:1.2mm solid #f2b33d}
.cols{columns:2;column-gap:10mm}
section{break-inside:avoid;margin-bottom:5.5mm}
h2{font-size:13pt;margin-bottom:1.4mm;color:#173b3a}
section p{margin:0}
/* Shorter chapters get larger type, so every page is well filled. */
.part:not(.policies){font-size:12.6pt}
.part:not(.policies) section{margin-bottom:8mm}
.part:not(.policies) h2{font-size:16pt;margin-bottom:2mm}
.note{margin:5mm 0 0;padding:5mm 6mm;font-size:11pt;background:#e4eeec;border-radius:2mm;break-inside:avoid}
"""


def parts() -> str:
    out = []
    for name in ORDER:
        title, *sections = re.split(r"^## ", (ROOT / "data" / "brochure" / f"{name}.md").read_text(encoding="utf-8"),
                                    flags=re.M)
        body = ""
        for s in sections:
            heading, text = s.split("\n", 1)
            body += f"<section><h2>{html.escape(heading)}</h2><p>{html.escape(' '.join(text.split()))}</p></section>"
        note = NOTE if name == "rooms" else ""
        out.append(f"<div class='part {name}'><h1>{html.escape(title.strip().lstrip('# '))}</h1><div class=cols>{body}</div>{note}</div>")
    return "".join(out)


def main() -> None:
    ridge = re.search(r"<svg class=\"ridge\".*?</svg>", (ROOT / "web" / "index.html").read_text(encoding="utf-8"), re.S)[0]
    page = f"""<!doctype html><html lang=en><meta charset=utf-8><title>Himvara House brochure</title>
<link href="https://fonts.googleapis.com/css2?family=Figtree:wght@400;600&family=Young+Serif&display=block" rel=stylesheet>
<style>{CSS}</style>
<div class=cover>{ridge}<div><h1>Himvara House</h1>
<p>Twelve rooms in an apple orchard, under the snow line. Naggar, Himachal Pradesh.</p></div></div>
{parts()}"""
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
