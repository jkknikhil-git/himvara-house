"""The brochure as a designed web page, always made from the version the chatbot is using."""
import html
import re
from functools import lru_cache

from app.config import ROOT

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
.large{font-size:12.6pt}
.large section{margin-bottom:8mm}
.large h2{font-size:16pt;margin-bottom:2mm}
.note{margin:5mm 0 0;padding:5mm 6mm;font-size:11pt;background:#e4eeec;border-radius:2mm;break-inside:avoid}
/* on screen: a readable column, and one column of text on phones */
@media screen{
body{background:#f7faf9}
.cover{height:min(92vh,760px)}.cover svg{height:52%}.cover div{top:14%;left:max(24px,calc(50% - 440px));right:24px}
.cover h1{font-size:clamp(2.6rem,8vw,4.6rem)}.cover p{font-size:1.2rem}
.part{max-width:930px;margin:0 auto;padding:56px 24px 0;font-size:1.05rem!important}
.part:last-of-type{padding-bottom:90px}
.bar{position:fixed;z-index:2;top:14px;right:16px;display:flex;gap:10px;font:500 .95rem Figtree,sans-serif}
.bar a,.bar button{font:inherit;color:#142b2a;background:#fff;border:0;border-radius:8px;padding:.6rem .95rem;text-decoration:none;cursor:pointer;box-shadow:0 3px 12px #173b3a2b}
.bar button{background:#f2b33d}
}
@media screen and (max-width:680px){.cols{columns:1}}
@media print{.bar{display:none}}
"""


@lru_cache(1)
def _ridge() -> str:
    return re.search(r"<svg class=\"ridge\".*?</svg>", (ROOT / "web" / "index.html").read_text(encoding="utf-8"), re.S)[0]


def render(chunks: list[dict]) -> str:
    chapters: dict[str, list[dict]] = {}
    for c in chunks:
        chapters.setdefault(c["heading"].split(": ", 1)[0], []).append(c)
    parts = []
    for i, (title, sections) in enumerate(chapters.items()):
        body = "".join(f"<section><h2>{html.escape(s['heading'].split(': ', 1)[-1])}</h2><p>{html.escape(s['content'])}</p></section>"
                       for s in sections)
        size = "small" if sum(len(s["content"]) for s in sections) > 2300 else "large"
        parts.append(f"<div class='part {size}'><h1>{html.escape(title)}</h1><div class=cols>{body}</div>{'' if i else NOTE}</div>")
    return f"""<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Himvara House brochure</title>
<link href="https://fonts.googleapis.com/css2?family=Figtree:wght@400;500;600&family=Young+Serif&display=block" rel=stylesheet>
<style>{CSS}</style>
<nav class=bar><a href="/">Website</a><button onclick="print()">Save as PDF</button></nav>
<div class=cover>{_ridge()}<div><h1>Himvara House</h1>
<p>Twelve rooms in an apple orchard, under the snow line. Naggar, Himachal Pradesh.</p></div></div>
{"".join(parts)}"""
