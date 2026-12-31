"""Developer tool (needs LibreOffice): record page numbers for the index, report how full each page is."""
import json
import subprocess
from pathlib import Path

from build_synopsis import build
from content import CHAPTERS
from PIL import Image

HERE = Path(__file__).parent
ROMAN = ["i", "ii", "iii", "iv", "v", "vi", "vii", "viii"]


def render():
    out = build()
    subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", "/tmp/syn", str(out)], check=True,
                   capture_output=True)
    pdf = Path("/tmp/syn/Relay_Synopsis.pdf")
    text = subprocess.run(["pdftotext", "-layout", str(pdf), "-"], capture_output=True, text=True, check=True).stdout
    return pdf, text.split("\f")[:-1]


def find(pages_text):
    flat = [" ".join(t.split()) for t in pages_text]
    start = next(i for i, t in enumerate(flat) if "1. INTRODUCTION" in t)
    found = {"Certificate": "i", "Declaration": "ii", "Abstract": "iii"}
    names = [n for n, _ in CHAPTERS] + ["References"]
    for k, name in enumerate(names, 1):
        head = f"{k}. {name.upper()}"
        found[name] = str(next(i for i in range(start, len(flat)) if head in flat[i]) - start + 1)
    for _, blocks in CHAPTERS:
        for b in blocks:
            key = b[2] if b[0] == "fig" else b[1] if b[0] == "table" else None
            if key:
                label = key.split(":")[0] + ":"
                found[key] = str(next((i for i in range(start, len(flat)) if label in flat[i]), start) - start + 1)
    key = "Table 11.5: Recognition accuracy of Relay-Sign"
    found[key] = str(next(i for i in range(start, len(flat)) if "Table 11.5:" in flat[i]) - start + 1)
    return found


def fill(pdf):
    subprocess.run(["pdftoppm", "-r", "40", "-gray", "-png", str(pdf), "/tmp/syn/pg"], check=True)
    out = []
    for f in sorted(Path("/tmp/syn").glob("pg-*.png")):
        im = Image.open(f).convert("L")
        w, h = im.size
        top, bottom = int(h * 0.07), int(h * 0.915)  # inside margins, excluding header and page number
        rows = [y for y in range(top, bottom) if im.crop((0, y, w, y + 1)).getextrema()[0] < 200]
        out.append(round((max(rows) - top) / (bottom - top), 2) if rows else 0)
    return out


if __name__ == "__main__":
    for f in Path("/tmp/syn").glob("pg-*.png"):
        f.unlink()
    pdf, text = render()
    pages = find(text)
    (HERE / "pages.json").write_text(json.dumps(pages, indent=1))
    pdf, text = render()
    assert find(text) == pages, "page numbers moved between passes"
    print("pages", len(text))
    heads = []
    for i, t in enumerate(text, 1):
        flat = " ".join(t.split())
        first = flat.replace("Relay: Vision-Based Indian Sign Language Recognition and Translation", "").strip()[:46]
        heads.append(first)
    for i, (ratio, head) in enumerate(zip(fill(pdf), heads, strict=True), 1):
        print(f"{i:>2} {ratio:>5} {head}")
