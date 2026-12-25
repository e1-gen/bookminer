"""Экспорт markdown/checkpoint в PDF с книжной версткой (ReportLab).

Перенесено из scanner.py без изменения логики.
"""

import json
import os
import re
from pathlib import Path
from typing import Optional
from xml.sax.saxutils import escape as _xml_escape

from ..cleanup.content import ContentCleaner, PageInput
from ..cleanup.flags import CleanupPolicy

_MARKDOWN_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
_PAGE_RE = re.compile(
    r"<!--\s*PAGE\s+(\d+).*?-->\s*\n(.*?)(?=<!--\s*PAGE|---\s*\n<!--\s*FAILED|$)",
    re.DOTALL,
)

# PDF export (optional, imported on demand)
try:
    from reportlab.lib.enums import TA_JUSTIFY
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import CondPageBreak, PageBreak, Paragraph, SimpleDocTemplate, Spacer
    PDF_AVAILABLE = True

    # Register DejaVu Serif fonts with Cyrillic support
    DEJAVU_FONTS = {
        'DejaVu': '/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf',
        'DejaVu-Bold': '/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf',
        'DejaVu-Italic': '/usr/share/fonts/truetype/dejavu/DejaVuSerif-Italic.ttf',
        'DejaVu-BoldItalic': '/usr/share/fonts/truetype/dejavu/DejaVuSerif-BoldItalic.ttf',
    }
    FONTS_REGISTERED = False
    REGISTERED_FONTS = set()
    for font_name, font_path in DEJAVU_FONTS.items():
        if os.path.exists(font_path):
            try:
                pdfmetrics.registerFont(TTFont(font_name, font_path))
                REGISTERED_FONTS.add(font_name)
                FONTS_REGISTERED = True
            except Exception:
                pass

    # Register font family only when every DejaVu face is available.
    if set(DEJAVU_FONTS) <= REGISTERED_FONTS:
        try:
            from reportlab.pdfbase.pdfmetrics import registerFontFamily
            registerFontFamily('DejaVu', normal='DejaVu', bold='DejaVu-Bold',
                              italic='DejaVu-Italic', boldItalic='DejaVu-BoldItalic')
        except Exception:
            pass
except ImportError:
    PDF_AVAILABLE = False
    FONTS_REGISTERED = False
    REGISTERED_FONTS = set()


class PDFExporter:
    """Exports processed book to PDF with professional book formatting"""

    def __init__(self, output_dir: Path, title: str = "Historical Document",
                 cleanup_policy: Optional[CleanupPolicy] = None):
        if not PDF_AVAILABLE:
            raise ImportError("reportlab is required for PDF export. Run: pip install reportlab")
        self.output_dir = output_dir
        self.title = title
        self.cleanup_policy = cleanup_policy or CleanupPolicy()
        self.styles = self._create_styles()

    def _create_styles(self) -> dict:
        """Create professional book styles"""
        from reportlab.lib.colors import HexColor
        styles = getSampleStyleSheet()

        # Use an actually registered DejaVu face for Cyrillic support;
        # fall back to the Times faces for any missing style.
        font_name = 'DejaVu' if 'DejaVu' in REGISTERED_FONTS else 'Times-Roman'
        font_bold = 'DejaVu-Bold' if 'DejaVu-Bold' in REGISTERED_FONTS else font_name
        font_italic = 'DejaVu-Italic' if 'DejaVu-Italic' in REGISTERED_FONTS else font_name

        # Title page - main title
        styles.add(ParagraphStyle(
            name='BookTitle',
            parent=styles['Title'],
            fontName=font_bold,
            fontSize=28,
            leading=34,
            alignment=1,  # center
            spaceAfter=30,
            textColor=HexColor('#1a1a1a'),
        ))

        # Title page - subtitle
        styles.add(ParagraphStyle(
            name='BookSubtitle',
            parent=styles['Normal'],
            fontName=font_name,
            fontSize=14,
            leading=18,
            alignment=1,  # center
            spaceAfter=50,
            textColor=HexColor('#444444'),
        ))

        # Main body text - justified, readable, book-like
        styles.add(ParagraphStyle(
            name='BookBody',
            parent=styles['Normal'],
            fontName=font_name,
            fontSize=11,
            leading=16,  # 1.45 line height for readability
            alignment=TA_JUSTIFY,
            spaceAfter=10,
            firstLineIndent=25,
            textColor=HexColor('#1a1a1a'),
        ))

        # First paragraph after header (no indent)
        styles.add(ParagraphStyle(
            name='BookBodyFirst',
            parent=styles['Normal'],
            fontName=font_name,
            fontSize=11,
            leading=16,
            alignment=TA_JUSTIFY,
            spaceAfter=10,
            firstLineIndent=0,
            textColor=HexColor('#1a1a1a'),
        ))

        # Chapter headers
        styles.add(ParagraphStyle(
            name='BookChapter',
            parent=styles['Heading1'],
            fontName=font_bold,
            fontSize=20,
            leading=26,
            spaceAfter=25,
            spaceBefore=40,
            textColor=HexColor('#1a1a1a'),
        ))

        # Subheaders
        styles.add(ParagraphStyle(
            name='BookSubheader',
            parent=styles['Heading2'],
            fontName=font_bold,
            fontSize=14,
            leading=18,
            spaceAfter=15,
            spaceBefore=25,
            textColor=HexColor('#333333'),
        ))

        # Source page indicator (checkpoint export)
        styles.add(ParagraphStyle(
            name='PageIndicator',
            parent=styles['Normal'],
            fontName=font_name,
            fontSize=10,
            leading=12,
            alignment=1,  # center
            spaceAfter=6,
            textColor=HexColor('#555555'),
        ))

        # Block quotes (for > text)
        styles.add(ParagraphStyle(
            name='BookQuote',
            parent=styles['Normal'],
            fontName=font_italic,
            fontSize=10,
            leading=14,
            leftIndent=30,
            rightIndent=30,
            spaceAfter=12,
            spaceBefore=12,
            textColor=HexColor('#333333'),
        ))

        return styles

    def _add_page_number(self, canvas, doc):
        """Add page number to bottom center"""
        canvas.saveState()
        font_name = 'DejaVu' if 'DejaVu' in REGISTERED_FONTS else 'Times-Roman'
        canvas.setFont(font_name, 10)
        page_num = canvas.getPageNumber()
        # Skip page number on title page
        if page_num > 1:
            canvas.drawCentredString(
                doc.pagesize[0] / 2,
                1.5 * cm,
                str(page_num - 1)  # Start from 1 after title
            )
        canvas.restoreState()

    def _create_title_page(self, title: str, subtitle: str = "") -> list:
        """Create a professional title page"""
        flowables = []

        # Vertical space to center content
        flowables.append(Spacer(1, 6*cm))

        # Main title
        flowables.append(Paragraph(_xml_escape(title), self.styles['BookTitle']))

        # Subtitle if provided
        if subtitle:
            flowables.append(Paragraph(_xml_escape(subtitle), self.styles['BookSubtitle']))

        # More space
        flowables.append(Spacer(1, 8*cm))

        # Page break after title
        flowables.append(PageBreak())

        return flowables

    @staticmethod
    def _escape_html(text: str) -> str:
        return text.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')

    def _append_paragraph(self, flowables: list, lines: list, after_header: bool) -> bool:
        if not lines:
            return after_header
        para_text = self._escape_html(' '.join(lines))
        style = self.styles['BookBodyFirst'] if after_header else self.styles['BookBody']
        flowables.append(Paragraph(para_text, style))
        return False

    def _append_quote(self, flowables: list, lines: list) -> None:
        if lines:
            quote_text = self._escape_html(' '.join(lines))
            flowables.append(Paragraph(f'"{quote_text}"', self.styles['BookQuote']))

    def _add_heading(self, flowables: list, match) -> None:
        level = len(match.group(1))
        title = self._escape_html(match.group(2))
        flowables.append(CondPageBreak(5*cm if level == 1 else 3*cm))
        style = 'BookChapter' if level == 1 else 'BookSubheader'
        flowables.append(Paragraph(title, self.styles[style]))

    def _markdown_to_paragraphs(self, text: str, is_first: bool = True) -> list:
        """Convert markdown text to reportlab flowables with proper book formatting"""
        flowables = []
        current_paragraph = []
        current_quote = []
        after_header = is_first

        for line in text.split('\n'):
            stripped = line.strip()
            heading = _MARKDOWN_HEADING_RE.match(stripped)
            if heading:
                after_header = self._append_paragraph(
                    flowables, current_paragraph, after_header)
                current_paragraph = []
                self._append_quote(flowables, current_quote)
                current_quote = []
                self._add_heading(flowables, heading)
                after_header = True
                continue

            if not stripped:
                after_header = self._append_paragraph(
                    flowables, current_paragraph, after_header)
                current_paragraph = []
                self._append_quote(flowables, current_quote)
                current_quote = []
                continue

            if stripped.startswith('>'):
                after_header = self._append_paragraph(
                    flowables, current_paragraph, after_header)
                current_paragraph = []
                current_quote.append(stripped[1:].strip())
                continue

            if stripped.startswith('!['):
                continue

            self._append_quote(flowables, current_quote)
            current_quote = []
            current_paragraph.append(stripped)

        self._append_paragraph(flowables, current_paragraph, after_header)
        self._append_quote(flowables, current_quote)
        return flowables

    def _resolve_markdown_title(self, md_file: Path, title, subtitle):
        if title is not None:
            return title, subtitle
        stem = md_file.stem
        if stem.endswith('_en'):
            title = stem[:-3].replace('_', ' ').strip() or 'Book'
            return title, subtitle or 'English translation'
        return stem.replace('_', ' ').strip() or 'Book', subtitle

    @staticmethod
    def _strip_frontmatter(content: str) -> str:
        if not content.startswith('---'):
            return content
        _, _, rest = content.partition('---')
        _, _, content = rest.partition('---')
        return content

    def _flowables_for_pages(self, pages: list, title: str, subtitle: str) -> list:
        flowables = self._create_title_page(title, subtitle)
        is_first = True
        for index, (_page_num, page_content) in enumerate(pages):
            page_content = page_content.strip()
            if not page_content:
                continue
            flowables.extend(self._markdown_to_paragraphs(page_content, is_first=is_first))
            is_first = False
            if index < len(pages) - 1:
                flowables.append(Spacer(1, 6))
        return flowables

    def export_from_markdown(self, md_file: Path, pdf_file: Optional[Path] = None,
                             title: str = None, subtitle: str = "",
                             cleanup_policy: Optional[CleanupPolicy] = None) -> Path:
        """
        Export markdown file to professional book-style PDF.

        Args:
            md_file: Source markdown file
            pdf_file: Output PDF path (default: same name with .pdf)
            title: Book title for title page (default: derived from filename)
            subtitle: Optional subtitle
            cleanup_policy: Page keep/drop policy (default: exporter policy)

        Returns:
            Path to created PDF file
        """
        if pdf_file is None:
            pdf_file = self.output_dir / f"{md_file.stem}.pdf"
        pdf_file = Path(pdf_file)
        pdf_file.parent.mkdir(parents=True, exist_ok=True)
        title, subtitle = self._resolve_markdown_title(md_file, title, subtitle)

        print(f"Exporting to PDF: {pdf_file}", flush=True)
        with open(md_file, 'r', encoding='utf-8') as f:
            content = f.read()

        print("Cleaning pages...", flush=True)
        cleaner = ContentCleaner(cleanup_policy or self.cleanup_policy)
        cleanup = cleaner.clean_markdown_detailed(content)
        print(cleanup.format_report(md_file.stem), flush=True)

        content = self._strip_frontmatter(cleanup.text)
        pages = _PAGE_RE.findall(content)
        doc = SimpleDocTemplate(
            str(pdf_file),
            pagesize=A4,
            rightMargin=2.5*cm,
            leftMargin=2.5*cm,
            topMargin=2.5*cm,
            bottomMargin=2.5*cm
        )
        flowables = self._flowables_for_pages(pages, title, subtitle)
        doc.build(flowables, onFirstPage=self._add_page_number, onLaterPages=self._add_page_number)
        print(f"PDF created: {pdf_file} ({len(pages)} source pages)", flush=True)
        return pdf_file

    @staticmethod
    def _checkpoint_page_inputs(checkpoint_file: Path) -> list:
        data = json.loads(checkpoint_file.read_text(encoding='utf-8'))
        results = sorted(
            data.get('results', []),
            key=lambda r: r.get('detected_page_num') or r.get('page_number', 0),
        )
        page_inputs = []
        for result in results:
            if result.get('status') != 'success' or not result.get('text'):
                continue
            page_inputs.append(PageInput(
                page_number=result.get('detected_page_num') or result.get('page_number', 0),
                text=result['text'],
            ))
        return page_inputs

    def _checkpoint_flowables(self, checkpoint_file: Path, page_inputs: list,
                              cleanup_policy: Optional[CleanupPolicy]) -> list:
        cleaner = ContentCleaner(cleanup_policy or self.cleanup_policy)
        cleanup = cleaner.clean_pages(page_inputs)
        print(cleanup.format_report(checkpoint_file.stem), flush=True)
        flowables = []
        for page, text in cleanup.outputs:
            flowables.append(Paragraph(
                f"— {page.page_number} —",
                self.styles['PageIndicator']
            ))
            flowables.extend(self._markdown_to_paragraphs(text))
            flowables.append(PageBreak())
        if flowables and isinstance(flowables[-1], PageBreak):
            flowables.pop()
        return flowables

    def export_from_checkpoint(self, checkpoint_file: Path, pdf_file: Optional[Path] = None,
                               cleanup_policy: Optional[CleanupPolicy] = None) -> Path:
        """
        Export directly from checkpoint JSON to PDF.

        Args:
            checkpoint_file: Checkpoint JSON file
            pdf_file: Output PDF path
            cleanup_policy: Page keep/drop policy (default: exporter policy)

        Returns:
            Path to created PDF file
        """
        if pdf_file is None:
            pdf_file = self.output_dir / f"{checkpoint_file.stem.replace('_checkpoint', '')}.pdf"
        pdf_file = Path(pdf_file)
        pdf_file.parent.mkdir(parents=True, exist_ok=True)
        print(f"Exporting checkpoint to PDF: {pdf_file}")

        page_inputs = self._checkpoint_page_inputs(checkpoint_file)
        doc = SimpleDocTemplate(
            str(pdf_file),
            pagesize=A4,
            rightMargin=2*cm,
            leftMargin=2*cm,
            topMargin=2*cm,
            bottomMargin=2*cm
        )
        flowables = self._checkpoint_flowables(checkpoint_file, page_inputs, cleanup_policy)
        doc.build(flowables)
        print(f"PDF created: {pdf_file}")
        return pdf_file
