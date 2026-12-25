"""Generate the synthetic demo document set in examples/demo/.

Everything here is written for this repository and released under CC0-1.0
(see examples/README.md), so the demo can be committed and redistributed
without any third-party rights.

Usage:
    python examples/make_demo.py [--out examples/demo]
"""

from __future__ import annotations

import argparse
import textwrap
import zipfile
from pathlib import Path

from docx import Document as DocxDocument
from docx.shared import Pt
from PIL import Image, ImageDraw, ImageFont
from reportlab.lib.pagesizes import A5
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

TITLE = "The Lantern of the North"
AUTHOR = "The BookMiner demo set"

CHAPTER_ONE = [
    "The harbour was quiet when Mira opened the workshop. Fog had folded the "
    "masts into soft grey lines, and the only sound was the slow knock of a "
    "loose rope against the quay.",
    "On the bench lay the lantern her grandfather had carried on every voyage. "
    "Its brass was scratched, its glass cloudy, but the hinge still moved "
    "without a sound. Mira lit the wick and watched the flame settle.",
    "A note was folded beneath the handle. The handwriting was small and "
    "careful: \"If the light turns blue, bring the lantern to the north pier. "
    "Do not wait for the bell.\"",
]

CHAPTER_TWO = [
    "By noon the fog had lifted, and the town looked larger than it had in "
    "weeks. Mira walked along the sea wall with the lantern under her coat. "
    "Fishermen nodded to her; a dog followed for a while, then lost interest.",
    "At the north pier the water was clear enough to see the stones below. She "
    "set the lantern down and waited. The flame burned steadily, then shivered, "
    "then turned the colour of a winter sky.",
    "Far out, a small boat answered with a single flash. Mira raised the "
    "lantern and held it high. The boat turned toward the harbour, and the "
    "bell above the customs house began to ring.",
]

COLOPHON = textwrap.dedent(
    """\
    Colophon

    This demo set was written for BookMiner and is released under CC0-1.0.
    It contains a synthetic page photograph, a typeset PDF, an EPUB, a DOCX
    and this plain-text colophon. None of the files contain third-party text
    or material from a non-public collection.

    The text is intentionally short: it exists to exercise every input format
    and to keep the repository small.
    """
)

DEMO_README = """# Demo set (examples/demo/)

Do not put documentation files inside `examples/demo/`: every supported file in
that folder is treated as part of the input document.

Every file in this folder is synthetic text written for BookMiner and released
under **CC0-1.0** (public domain dedication). No scanned book pages, no
third-party text, no non-public collections.

To the extent possible under law, the BookMiner contributors have waived all
copyright and related or neighboring rights to this demo set. See
<https://creativecommons.org/publicdomain/zero/1.0/>.

| File | Format | What it exercises |
|---|---|---|
| `01_chapter_scan.png` | image | OCR path (use a vision engine or `--engine mock`) |
| `02_typeset_chapter.pdf` | PDF with text layer | text extraction without OCR |
| `03_chapter.epub` | EPUB | spine/chapter parsing |
| `04_notes.docx` | DOCX | headings, lists, tables |
| `05_colophon.txt` | TXT | plain text |

Regenerate the set with:

```bash
python examples/make_demo.py
```

Run BookMiner on it from the repository root:

```bash
bookminer run demo --engine mock --input examples/demo
```
"""


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    names = ("DejaVuSerif-Bold.ttf", "DejaVuSerif.ttf") if bold else ("DejaVuSerif.ttf",)
    for name in names:
        for folder in ("/usr/share/fonts/truetype/dejavu", "/usr/share/fonts/dejavu"):
            path = Path(folder) / name
            if path.exists():
                return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


def _wrap(draw: ImageDraw.ImageDraw, text: str, font, width: int) -> list[str]:
    lines: list[str] = []
    for paragraph in text.split("\n\n"):
        words = paragraph.split()
        line = ""
        for word in words:
            candidate = f"{line} {word}".strip()
            if draw.textlength(candidate, font=font) <= width:
                line = candidate
            else:
                if line:
                    lines.append(line)
                line = word
        if line:
            lines.append(line)
        lines.append("")
    return lines


def build_page_image(path: Path) -> None:
    width, height = 900, 1200
    image = Image.new("RGB", (width, height), "#f4efe4")
    draw = ImageDraw.Draw(image)
    title_font = _font(34, bold=True)
    body_font = _font(22)
    small_font = _font(16)

    margin = 90
    y = 110
    draw.text((margin, y), TITLE, font=title_font, fill="#2a2118")
    y += 60
    draw.text((margin, y), "Chapter One", font=small_font, fill="#5a4a38")
    y += 55
    body = "\n\n".join(CHAPTER_ONE)
    for line in _wrap(draw, body, body_font, width - 2 * margin):
        draw.text((margin, y), line, font=body_font, fill="#2a2118")
        y += 38
    draw.text((width // 2 - 8, height - 70), "1", font=small_font, fill="#5a4a38")
    image.save(path, "PNG", optimize=True)


def build_pdf(path: Path) -> None:
    styles = getSampleStyleSheet()
    body = ParagraphStyle("DemoBody", parent=styles["BodyText"], fontName="Times-Roman",
                          fontSize=11, leading=16, spaceAfter=8)
    heading = ParagraphStyle("DemoHeading", parent=styles["Heading1"], fontName="Times-Bold",
                             fontSize=18, leading=22, spaceAfter=14)
    doc = SimpleDocTemplate(str(path), pagesize=A5, leftMargin=18 * mm, rightMargin=18 * mm,
                            topMargin=18 * mm, bottomMargin=18 * mm, title=TITLE,
                            author=AUTHOR)
    story = [Paragraph(TITLE, heading), Spacer(1, 8)]
    story.append(Paragraph("Chapter Two", heading))
    story += [Paragraph(text, body) for text in CHAPTER_TWO]
    doc.build(story)


def build_epub(path: Path) -> None:
    container = textwrap.dedent(
        """\
        <?xml version="1.0" encoding="UTF-8"?>
        <container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
          <rootfiles>
            <rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>
          </rootfiles>
        </container>
        """
    )
    opf = textwrap.dedent(
        """\
        <?xml version="1.0" encoding="UTF-8"?>
        <package xmlns="http://www.idpf.org/2007/opf" version="2.0" unique-identifier="demo-id">
          <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
            <dc:title>The Lantern of the North</dc:title>
            <dc:language>en</dc:language>
            <dc:creator>The BookMiner demo set</dc:creator>
            <dc:identifier id="demo-id">bookminer-demo</dc:identifier>
          </metadata>
          <manifest>
            <item id="chapter1" href="chapter1.xhtml" media-type="application/xhtml+xml"/>
            <item id="chapter3" href="chapter3.xhtml" media-type="application/xhtml+xml"/>
            <item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>
          </manifest>
          <spine>
            <itemref idref="chapter1"/>
            <itemref idref="chapter3"/>
          </spine>
        </package>
        """
    )

    def chapter(title: str, paragraphs: list[str], number: int) -> str:
        body = "\n".join(f"<p>{text}</p>" for text in paragraphs)
        return textwrap.dedent(
            f"""\
            <?xml version="1.0" encoding="UTF-8"?>
            <!DOCTYPE html>
            <html xmlns="http://www.w3.org/1999/xhtml" lang="en">
              <head><title>{title}</title></head>
              <body>
                <h1>{title}</h1>
                {body}
                <p>Page {number}</p>
              </body>
            </html>
            """
        )

    nav = textwrap.dedent(
        """\
        <?xml version="1.0" encoding="UTF-8"?>
        <!DOCTYPE html>
        <html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">
          <head><title>Contents</title></head>
          <body><nav epub:type="toc"><ol><li>Chapters</li></ol></nav></body>
        </html>
        """
    )

    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
        archive.writestr("META-INF/container.xml", container, compress_type=zipfile.ZIP_DEFLATED)
        archive.writestr("OEBPS/content.opf", opf, compress_type=zipfile.ZIP_DEFLATED)
        archive.writestr("OEBPS/chapter1.xhtml", chapter("Chapter One", CHAPTER_ONE, 1),
                         compress_type=zipfile.ZIP_DEFLATED)
        archive.writestr("OEBPS/chapter3.xhtml", chapter("Chapter Three", CHAPTER_ONE[::-1], 3),
                         compress_type=zipfile.ZIP_DEFLATED)
        archive.writestr("OEBPS/nav.xhtml", nav, compress_type=zipfile.ZIP_DEFLATED)


def build_docx(path: Path) -> None:
    document = DocxDocument()
    document.add_heading("Notes from the workshop on restoring a brass lantern", level=1)
    document.add_paragraph(
        "The demo DOCX exercises headings, a bulleted list, a table and inline styling. "
        "Every paragraph is long enough that the cleanup heuristics keep the page."
    )
    document.add_heading("Checklist for cleaning, oiling and preparing the lantern", level=2)
    for item in (
        "Clean the glass with a soft cloth and a little fresh water.",
        "Oil the hinge with a single drop of fine machine oil.",
        "Replace the cotton wick before the next long voyage.",
    ):
        document.add_paragraph(item, style="List Bullet")
    document.add_paragraph("Spare parts kept in the workshop drawer", style="Heading 2")
    table = document.add_table(rows=1, cols=3)
    header = table.rows[0].cells
    header[0].text = "Part"
    header[1].text = "Count"
    header[2].text = "Note"
    for part, count, note in (
        ("Wick", "2", "cotton"),
        ("Glass", "1", "clear"),
        ("Hinge pin", "1", "brass"),
    ):
        cells = table.add_row().cells
        cells[0].text = part
        cells[1].text = count
        cells[2].text = note
    paragraph = document.add_paragraph(
        "Keep the lantern dry, check the seal before every trip and store it away from salt air. "
    )
    run = paragraph.add_run("Always.")
    run.bold = True
    run.font.size = Pt(11)
    document.save(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "demo")
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    build_page_image(out / "01_chapter_scan.png")
    build_pdf(out / "02_typeset_chapter.pdf")
    build_epub(out / "03_chapter.epub")
    build_docx(out / "04_notes.docx")
    (out / "05_colophon.txt").write_text(COLOPHON, encoding="utf-8")
    (out.parent / "README.md").write_text(DEMO_README, encoding="utf-8")

    for path in sorted(out.iterdir()):
        print(f"{path.name:28} {path.stat().st_size:>8} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
