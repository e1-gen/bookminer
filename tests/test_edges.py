"""Edge-case tests for PDF rendering, EPUB paths, page order and CLI overrides."""

import zipfile
from types import SimpleNamespace

import pytest
from bookminer import cli
from bookminer.config import Settings
from bookminer.pipeline import PageOrderAnalyzer
from bookminer.sources import epub
from bookminer.sources.base import SourceError
from bookminer.sources.htmlmd import _fallback_markdown


def test_fallback_markdown_covers_html_shapes():
    html = (
        "<html><head><title>T</title><style>p{}</style></head><body>"
        "<!-- comment --><h1>H1</h1><h3>H3</h3><h6></h6>"
        "<p>Hello <strong>bold</strong> <b></b> <em>em</em> <i></i>"
        " <code>code</code> <code></code></p>"
        "<script>bad()</script><noscript>x</noscript><template>y</template>"
        "<div></div><div>Block</div><section>Sec</section><article>Art</article>"
        "<header>Head</header><footer>Foot</footer><main>Main</main>"
        "<aside>Aside</aside><figure><figcaption>Cap</figcaption></figure>"
        "<ul></ul><ul><li></li><li>One</li></ul>"
        "<ol><li>First</li></ol>"
        "<blockquote></blockquote><blockquote>Q1\nQ2</blockquote>"
        "<pre>line 1\nline 2</pre>"
        "<a>plain</a> <a href=\"u.html\">link</a> <a href=\"v.html\"></a>"
        "<img alt=\"pic\" src=\"a.png\"><img alt=\"no-src\">"
        "<table></table><table><tr><th>A</th><td>B</td></tr></table>"
        "<p><br><hr></p>"
        "<custom>inline custom</custom><custom></custom>"
        "</body></html>"
    )
    result = _fallback_markdown(html)
    assert "# H1" in result and "### H3" in result
    assert "**bold**" in result and "`code`" in result
    assert "bad()" not in result and "p{}" not in result
    assert "Q1 Q2" in result
    assert "> Q1 Q2" in result
    assert "```\nline 1\nline 2\n```" in result
    assert "[plain](u.html)" not in result
    assert "[link](u.html)" in result and "[v.html](v.html)" in result
    assert "![pic](a.png)" in result and "no-src" not in result
    assert "| A | B |" in result and "| --- |" in result
    assert "---" in result
    assert "inline custom" in result
    assert _fallback_markdown("") == ""
    assert _fallback_markdown("<p>&nbsp; </p>") == ""


def test_epub_container_rootfile_branches(tmp_path):
    missing = tmp_path / "missing.epub"
    with zipfile.ZipFile(missing, "w"):
        pass
    with zipfile.ZipFile(missing) as zf:
        with pytest.raises(SourceError, match="missing META-INF/container.xml"):
            epub._read_container_rootfile(zf)

    invalid = tmp_path / "invalid.epub"
    with zipfile.ZipFile(invalid, "w") as zf:
        zf.writestr(epub._CONTAINER, "<not-xml")
    with zipfile.ZipFile(invalid) as zf:
        with pytest.raises(SourceError, match="Invalid EPUB container.xml"):
            epub._read_container_rootfile(zf)

    no_path = tmp_path / "no-path.epub"
    with zipfile.ZipFile(no_path, "w") as zf:
        zf.writestr(epub._CONTAINER, "<container><rootfiles><rootfile/></rootfiles></container>")
    with zipfile.ZipFile(no_path) as zf:
        with pytest.raises(SourceError, match="no rootfile full-path"):
            epub._read_container_rootfile(zf)

    unsafe = tmp_path / "unsafe.epub"
    with zipfile.ZipFile(unsafe, "w") as zf:
        zf.writestr(
            epub._CONTAINER,
            '<container><rootfiles><rootfile full-path="../../etc/passwd"/></rootfiles></container>',
        )
    with zipfile.ZipFile(unsafe) as zf:
        with pytest.raises(SourceError, match="unsafe OPF path"):
            epub._read_container_rootfile(zf)

    good = tmp_path / "good.epub"
    with zipfile.ZipFile(good, "w") as zf:
        zf.writestr(
            epub._CONTAINER,
            '<container><rootfiles><rootfile full-path="OEBPS/content.opf"/></rootfiles></container>',
        )
    with zipfile.ZipFile(good) as zf:
        assert epub._read_container_rootfile(zf) == "OEBPS/content.opf"


def test_page_order_resolution_gaps_and_empty_cases():
    analyzer = PageOrderAnalyzer([], SimpleNamespace(warning=lambda *a, **k: None))
    assert analyzer.analyze()["detected"] == []
    assert analyzer._find_gaps([]) == []
    assert analyzer._find_gaps([(1, 5, "high")]) == []

    results = [
        {"page_number": 1, "status": "success", "detected_page_num": 10,
         "page_num_confidence": "high", "filename": "1.jpg"},
        {"page_number": 2, "status": "success", "detected_page_num": 10,
         "page_num_confidence": "low", "filename": "2.jpg"},
        {"page_number": 3, "status": "success", "detected_page_num": 12,
         "page_num_confidence": "high", "filename": "3.jpg"},
        {"page_number": 4, "status": "error", "detected_page_num": 5,
         "filename": "4.jpg"},
        {"page_number": 5, "status": "success", "detected_page_num": None,
         "filename": "5.jpg"},
        {"page_number": 6, "status": "success", "detected_page_num": 10,
         "page_num_confidence": "low", "filename": "6.jpg"},
    ]
    analyzer = PageOrderAnalyzer(results, SimpleNamespace(warning=lambda *a, **k: None))
    first = analyzer.analyze()
    assert [d[0] for d in first["detected"]] == [1, 2, 3, 6]
    assert first["conflicts"][0]["page_num"] == 10
    assert first["gaps"] == [11]

    analyzer.resolutions = {10: 1}
    resolved = analyzer.analyze()
    assert [d[0] for d in resolved["detected"]] == [1, 3]
    assert resolved["conflicts"] == []
    assert resolved["gaps"] == [11]


def test_cli_apply_run_overrides_branches(tmp_path):
    settings = Settings(base_dir=tmp_path)
    args = SimpleNamespace(engine=None, timeout=None, model=None, base_url=None,
                           mode=None, reorder=False)
    assert cli._apply_run_overrides(args, settings) is None
    assert settings.engine == "gemini"
    assert not hasattr(args, "detect_pages")

    args = SimpleNamespace(engine="mock", timeout=7.5, model="m",
                           base_url="http://local/v1", mode="spread", reorder=True)
    assert cli._apply_run_overrides(args, settings) is None
    assert settings.engine == "mock"
    assert settings.timeout == 7.5
    assert settings.model == "m" and settings.base_url == "http://local/v1"
    assert settings.mode == "spread" and args.detect_pages is True

    bad_engine = SimpleNamespace(engine="nope", timeout=1, model=None,
                                 base_url=None, mode=None, reorder=False)
    assert cli._apply_run_overrides(bad_engine, settings) == 2
    bad_timeout = SimpleNamespace(engine=None, timeout=0, model=None,
                                  base_url=None, mode=None, reorder=False)
    assert cli._apply_run_overrides(bad_timeout, settings) == 2


def test_pdf_markdown_edges_and_checkpoint_skip(tmp_path):
    pytest.importorskip("reportlab")
    from bookminer.export import PDFExporter

    exporter = PDFExporter(tmp_path / "out")
    md = tmp_path / "my_book_en.md"
    md.write_text(
        "---\ntitle: x\n---\n"
        "<!-- PAGE 001 -->\n# Chapter <1> & stuff\n\n"
        "Paragraph one\ncontinues here\n\n"
        "> Quote A\n> Quote B\n![alt](img.png)\n\n"
        "## Sub & <tag>\n### Sub three\n"
        "<!-- PAGE 002 -->\n\n"
        "<!-- PAGE 003 -->\n###### Deep & level\nText line\n",
        encoding="utf-8",
    )
    out = exporter.export_from_markdown(md, tmp_path / "nested" / "my_book_en.pdf")
    assert out.exists() and out.read_bytes().startswith(b"%PDF")
    assert "output/out" not in str(out)

    plain = tmp_path / "plain.md"
    plain.write_text("<!-- PAGE 001 -->\nBody only\n", encoding="utf-8")
    custom = exporter.export_from_markdown(
        plain, tmp_path / "custom" / "plain.pdf", title="Title <&>", subtitle="Sub")
    assert custom.exists() and custom.read_bytes().startswith(b"%PDF")

    checkpoint = tmp_path / "sample_checkpoint.json"
    checkpoint.write_text(
        __import__("json").dumps({"results": [
            {"status": "success", "detected_page_num": 2, "page_number": 9,
             "text": "Page next"},
            {"status": "success", "page_number": 1, "text": "Page first"},
            {"status": "error", "page_number": 3, "text": "ignored"},
            {"status": "success", "page_number": 4, "text": ""},
        ]}),
        encoding="utf-8",
    )
    pdf = exporter.export_from_checkpoint(checkpoint, tmp_path / "nested" / "sample.pdf")
    assert pdf.exists() and pdf.read_bytes().startswith(b"%PDF")
    empty = tmp_path / "empty_checkpoint.json"
    empty.write_text('{"results": []}', encoding="utf-8")
    page_inputs = PDFExporter._checkpoint_page_inputs(empty)
    assert page_inputs == []
    assert exporter._checkpoint_flowables(empty, page_inputs, None) == []
