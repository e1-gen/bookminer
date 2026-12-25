"""Unit tests for the unified source layer.

Every format is built on the fly (no binary fixtures) and must produce the same
Document/Page structure.
"""

import zipfile
from pathlib import Path

import pytest
from bookminer.models import Document, Page
from bookminer.sources import (
    UnsupportedFormatError,
    detect_format,
    discover_input_files,
    input_needs_ocr,
    load_document,
    load_input,
)
from bookminer.sources.pdf import text_to_markdown
from docx import Document as DocxDocument
from PIL import Image
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

FORMATS = ["image", "pdf", "epub", "docx", "txt", "md", "html"]


# ----------------------------------------------------------------------------- builders

def make_image(path: Path, size=(600, 400)) -> Path:
    Image.new("RGB", size, "white").save(path)
    return path


def make_text_pdf(path: Path) -> Path:
    c = canvas.Canvas(str(path), pagesize=letter)
    c.setFont("Helvetica", 12)
    lines = [
        "Hello from a native PDF text layer.",
        "This page has enough characters, so OCR is not needed at all.",
        "A second paragraph line follows after a blank line.",
    ]
    for i, line in enumerate(lines):
        c.drawString(72, 720 - i * 16, line)
    c.save()
    return path


def make_scanned_pdf(path: Path, image_path: Path) -> Path:
    c = canvas.Canvas(str(path), pagesize=letter)
    c.drawImage(str(image_path), 40, 500, width=520, height=280)
    c.save()
    return path


def make_mixed_pdf(path: Path, image_path: Path) -> Path:
    c = canvas.Canvas(str(path), pagesize=letter)
    c.setFont("Helvetica", 12)
    c.drawString(72, 720, "First page with a real text layer: " + "x" * 80)
    c.showPage()
    c.drawImage(str(image_path), 40, 500, width=520, height=280)
    c.save()
    return path


def make_epub(path: Path) -> Path:
    container = """<?xml version="1.0"?>
<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
  <rootfiles>
    <rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>
  </rootfiles>
</container>
"""
    opf = """<?xml version="1.0" encoding="utf-8"?>
<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="id">
  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
    <dc:title>Test Book</dc:title>
    <dc:language>en</dc:language>
    <dc:creator>Test Author</dc:creator>
  </metadata>
  <manifest>
    <item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>
    <item id="ch2" href="text/ch2.xhtml" media-type="application/xhtml+xml"/>
    <item id="ch1" href="text/ch1.xhtml" media-type="application/xhtml+xml"/>
  </manifest>
  <spine>
    <itemref idref="ch1"/>
    <itemref idref="ch2"/>
  </spine>
</package>
"""
    ch1 = """<?xml version="1.0" encoding="utf-8"?>
<html xmlns="http://www.w3.org/1999/xhtml"><head><title>One</title></head>
<body><h1>First chapter</h1><p>Hello from chapter one with a <strong>bold</strong> word.</p>
<ul><li>alpha</li><li>beta</li></ul></body></html>
"""
    ch2 = """<?xml version="1.0" encoding="utf-8"?>
<html xmlns="http://www.w3.org/1999/xhtml"><head><title>Two</title></head>
<body><h2>Second chapter</h2><p>Chapter two body.</p></body></html>
"""
    nav = """<html xmlns="http://www.w3.org/1999/xhtml"><body><nav>Contents</nav></body></html>"""

    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("mimetype", "application/epub+zip")
        zf.writestr("META-INF/container.xml", container)
        zf.writestr("OEBPS/content.opf", opf)
        zf.writestr("OEBPS/nav.xhtml", nav)
        zf.writestr("OEBPS/text/ch1.xhtml", ch1)
        zf.writestr("OEBPS/text/ch2.xhtml", ch2)
    return path


def make_docx(path: Path) -> Path:
    doc = DocxDocument()
    doc.add_heading("Chapter One", level=1)
    doc.add_paragraph("Plain paragraph.")
    paragraph = doc.add_paragraph()
    run = paragraph.add_run("Bold")
    run.bold = True
    paragraph.add_run(" and normal text.")
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Name"
    table.cell(0, 1).text = "Value"
    table.cell(1, 0).text = "alpha"
    table.cell(1, 1).text = "42"
    doc.core_properties.title = "Doc Title"
    doc.core_properties.author = "Doc Author"
    doc.save(path)
    return path


def build(name: str, root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    if name == "image":
        return make_image(root / "page_001.png")
    if name == "pdf":
        return make_text_pdf(root / "book.pdf")
    if name == "epub":
        return make_epub(root / "book.epub")
    if name == "docx":
        return make_docx(root / "book.docx")
    if name == "txt":
        (root / "book.txt").write_text("Plain text book.\n\nSecond paragraph.", encoding="utf-8")
        return root / "book.txt"
    if name == "md":
        (root / "book.md").write_text("# Markdown title\n\nSome *body*.", encoding="utf-8")
        return root / "book.md"
    if name == "html":
        (root / "book.html").write_text(
            "<html><head><title>HTML Title</title></head><body>"
            "<h1>Big heading</h1><p>Hello <strong>strong</strong> world.</p></body></html>",
            encoding="utf-8",
        )
        return root / "book.html"
    raise AssertionError(name)


# ----------------------------------------------------------------------------- common structure

@pytest.mark.parametrize("name", FORMATS)
def test_every_format_has_same_document_structure(tmp_path, name):
    path = build(name, tmp_path / "src")
    document = load_document(path, render_dir=tmp_path / "renders")

    assert isinstance(document, Document)
    assert document.source_format == name or document.source_format in ("image", "md")
    assert document.pages and len(document.pages) == document.meta["page_count"]

    for index, page in enumerate(document.pages, start=1):
        assert isinstance(page, Page)
        assert page.page_no == index
        assert page.source_format == name
        assert isinstance(page.markdown, str)
        assert isinstance(page.meta, dict)
        assert page.meta["filename"]


@pytest.mark.parametrize("name", ["image", "pdf", "epub", "docx", "txt", "md", "html"])
def test_detect_format(tmp_path, name):
    path = build(name, tmp_path / "src")
    assert detect_format(path) == name


# ----------------------------------------------------------------------------- images

def test_heic_image_is_supported(tmp_path):
    pytest.importorskip("pillow_heif")
    path = tmp_path / "page.heic"
    Image.new("RGB", (320, 240), "white").save(path, format="HEIF")

    document = load_document(path)
    assert document.pages[0].source_format == "image"
    assert document.pages[0].needs_ocr


def test_image_requires_ocr_and_natural_order(tmp_path):
    root = tmp_path / "input"
    root.mkdir()
    for name in ("page_10.jpg", "page_2.jpg", "page_1.jpg"):
        make_image(root / name)

    files = discover_input_files(root)
    assert [f.name for f in files] == ["page_1.jpg", "page_2.jpg", "page_10.jpg"]

    document = load_input(root)
    assert document.source_format == "image"
    assert [p.page_no for p in document.pages] == [1, 2, 3]
    assert all(p.needs_ocr for p in document.pages)
    assert all(Path(p.image_path).exists() for p in document.pages)


# ----------------------------------------------------------------------------- PDF

def test_pdf_text_layer_is_not_sent_to_ocr(tmp_path):
    path = make_text_pdf(tmp_path / "book.pdf")
    document = load_document(path)

    assert document.source_format == "pdf"
    assert not any(page.needs_ocr for page in document.pages)
    assert "native PDF text layer" in document.pages[0].markdown
    assert document.pages[0].meta["has_text_layer"] is True
    assert not document.pages[0].meta.get("image_path")


def test_scanned_pdf_is_rendered_for_ocr(tmp_path):
    image = make_image(tmp_path / "scan.png", size=(800, 1000))
    path = make_scanned_pdf(tmp_path / "scan.pdf", image)

    document = load_document(path, render_dir=tmp_path / "renders")

    assert len(document.pages) == 1
    page = document.pages[0]
    assert page.needs_ocr
    assert page.meta["has_text_layer"] is False
    rendered = Path(page.image_path)
    assert rendered.exists() and rendered.stat().st_size > 0
    with Image.open(rendered) as img:
        assert max(img.size) <= 2000


def test_mixed_pdf_only_scan_page_needs_ocr(tmp_path):
    image = make_image(tmp_path / "scan.png", size=(800, 1000))
    path = make_mixed_pdf(tmp_path / "mixed.pdf", image)

    document = load_document(path, render_dir=tmp_path / "renders")

    assert [page.needs_ocr for page in document.pages] == [False, True]
    assert "real text layer" in document.pages[0].markdown
    assert document.pages[1].markdown == ""


def test_pdf_text_to_markdown_joins_lines_and_hyphenation():
    text = "Hello wor-\nld and a normal line.\r\n\r\nNext paragraph\r\ncontinues."
    assert text_to_markdown(text) == "Hello world and a normal line.\n\nNext paragraph continues."


def test_pdf_keeps_hyphen_before_uppercase():
    assert text_to_markdown("Dutch-\nEnglish") == "Dutch-English"


# ----------------------------------------------------------------------------- EPUB

def test_epub_spine_order_and_nav_skipped(tmp_path):
    path = make_epub(tmp_path / "book.epub")
    document = load_document(path)

    assert document.source_format == "epub"
    assert document.meta["title"] == "Test Book"
    assert document.meta["creator"] == "Test Author"
    assert len(document.pages) == 2
    assert "First chapter" in document.pages[0].markdown
    assert "Second chapter" in document.pages[1].markdown
    assert "bold" in document.pages[0].markdown
    assert "Contents" not in " ".join(page.markdown for page in document.pages)


# ----------------------------------------------------------------------------- DOCX

def test_docx_headings_lists_and_tables(tmp_path):
    path = make_docx(tmp_path / "book.docx")
    document = load_document(path)

    assert document.source_format == "docx"
    assert len(document.pages) == 1
    markdown = document.pages[0].markdown
    assert markdown.startswith("# Chapter One")
    assert "**Bold** and normal text." in markdown
    assert "| Name | Value |" in markdown
    assert "| alpha | 42 |" in markdown
    assert document.meta["title"] == "Doc Title"


# ----------------------------------------------------------------------------- TXT / MD / HTML

def test_txt_reads_cp1251(tmp_path):
    path = tmp_path / "book.txt"
    path.write_bytes("Привет, мир".encode("cp1251"))
    document = load_document(path)
    assert document.pages[0].markdown == "Привет, мир"
    assert not document.pages[0].needs_ocr


def test_markdown_passthrough(tmp_path):
    document = load_document(build("md", tmp_path / "src"))
    assert document.pages[0].markdown.startswith("# Markdown title")
    assert document.pages[0].source_format == "md"


def test_html_to_markdown(tmp_path):
    document = load_document(build("html", tmp_path / "src"))
    markdown = document.pages[0].markdown
    assert "# Big heading" in markdown
    assert "**strong**" in markdown
    assert document.pages[0].meta["title"] == "HTML Title"


# ----------------------------------------------------------------------------- folder input

def test_folder_of_text_documents_is_merged(tmp_path):
    root = tmp_path / "input"
    root.mkdir()
    (root / "part_2.md").write_text("Second part", encoding="utf-8")
    (root / "part_1.txt").write_text("First part", encoding="utf-8")

    document = load_input(root)

    assert document.source_format == "mixed"
    assert [p.source_format for p in document.pages] == ["txt", "md"]
    assert [p.markdown for p in document.pages] == ["First part", "Second part"]
    assert [p.page_no for p in document.pages] == [1, 2]


def test_unsupported_input_raises(tmp_path):
    root = tmp_path / "input"
    root.mkdir()
    (root / "data.bin").write_bytes(b"\x00\x01")
    assert discover_input_files(root) == []
    with pytest.raises(UnsupportedFormatError):
        load_document(root / "data.bin")


def test_input_needs_ocr_matrix(tmp_path):
    image = make_image(tmp_path / "scan.png", size=(800, 1000))
    assert input_needs_ocr(build("image", tmp_path / "i"))
    assert not input_needs_ocr(make_text_pdf(tmp_path / "text.pdf"))
    assert input_needs_ocr(make_scanned_pdf(tmp_path / "scan.pdf", image))
    assert not input_needs_ocr(build("docx", tmp_path / "d"))
    assert not input_needs_ocr(build("epub", tmp_path / "e"))
    assert not input_needs_ocr(build("txt", tmp_path / "t"))
