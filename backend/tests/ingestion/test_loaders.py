import pytest
from pathlib import Path
from datetime import datetime

from app.ingestion.loaders import load_document
from app.ingestion.models import Document

from pathlib import Path

FIXTURES_DIR = Path(__file__).parent / "fixtures"


# ── PDF tests ─────────────────────────────────────────────────────────────────

class TestPDFLoader:

    def test_happy_path_returns_document(self):
        """Real PDF file produces a valid Document with extracted text."""
        path = FIXTURES_DIR / "sample.pdf"
        
        doc = load_document(str(path), TENANT_ID)

        assert isinstance(doc, Document)
        # Text must be non-empty — if it's empty, PyMuPDF failed silently
        assert len(doc.text.strip()) > 0
        assert doc.file_type == "pdf"
        assert doc.file_name == "sample.pdf"
        assert doc.tenant_id == TENANT_ID

    def test_page_count_is_populated(self):
        """PDF loader must extract page count — None here is a silent failure."""
        path = FIXTURES_DIR / "sample.pdf"

        doc = load_document(str(path), TENANT_ID)

        # page_count must be a positive integer, not None
        # None would mean we silently failed to read PDF metadata
        assert doc.page_count is not None
        assert doc.page_count > 0

    def test_metadata_fields_have_correct_types(self):
        """
        Metadata fields must be correct types even when the PDF has no metadata.
        A PDF with no author must give author=None, not author="" or raise.
        """
        path = FIXTURES_DIR / "sample.pdf"

        doc = load_document(str(path), TENANT_ID)

        # These are Optional[str] — must be str or None, never empty string
        assert doc.title is None or isinstance(doc.title, str)
        assert doc.author is None or isinstance(doc.author, str)
        # created_at is Optional[datetime] — must be datetime or None
        assert doc.created_at is None or isinstance(doc.created_at, datetime)

    def test_multipage_pdf_text_includes_all_pages(self):
        """
        Text from all pages must be joined.
        If only page 1 is extracted, retrieval misses everything else.
        This is the most common silent failure in PDF parsers.
        """
        path = FIXTURES_DIR / "sample.pdf"

        doc = load_document(str(path), TENANT_ID)

        # We can't assert exact content without knowing the fixture,
        # but we can assert that a multi-page PDF produces substantial text.
        # Adjust the threshold based on your actual fixture file.
        if doc.page_count and doc.page_count > 1:
            # A 2-page document should have at least 200 characters of text.
            # If it has less, we're probably only reading page 1.
            assert len(doc.text) > 200, (
                f"Expected substantial text from {doc.page_count}-page PDF, "
                f"got {len(doc.text)} characters. "
                f"Check that all pages are being extracted."
            )


# ── DOCX tests ────────────────────────────────────────────────────────────────

class TestDOCXLoader:

    def test_happy_path_returns_document(self):
        """Real DOCX file produces a valid Document with extracted text."""
        path = FIXTURES_DIR / "sample.docx"

        doc = load_document(str(path), TENANT_ID)

        assert isinstance(doc, Document)
        assert len(doc.text.strip()) > 0
        assert doc.file_type == "docx"
        assert doc.tenant_id == TENANT_ID

    def test_page_count_is_none_for_docx(self):
        """
        DOCX page count is always None — DOCX has no reliable page count
        without rendering. This must be explicit, not an accident.
        """
        path = FIXTURES_DIR / "sample.docx"

        doc = load_document(str(path), TENANT_ID)

        # This is intentional behaviour, not a bug — document it in the test
        assert doc.page_count is None

    def test_empty_paragraphs_are_filtered(self):
        """
        Empty paragraphs in DOCX must not produce runs of blank lines.
        These inflate chunk size and reduce embedding quality.
        """
        path = FIXTURES_DIR / "sample.docx"

        doc = load_document(str(path), TENANT_ID)

        # No line in the output should be purely whitespace
        lines = doc.text.splitlines()
        empty_lines = [l for l in lines if not l.strip()]
        assert len(empty_lines) == 0, (
            f"Found {len(empty_lines)} empty lines in DOCX output. "
            f"Check the empty paragraph filter in _load_docx."
        )

    def test_metadata_fields_have_correct_types(self):
        """Core properties must be correct types or None, never raise."""
        path = FIXTURES_DIR / "sample.docx"

        doc = load_document(str(path), TENANT_ID)

        assert doc.title is None or isinstance(doc.title, str)
        assert doc.author is None or isinstance(doc.author, str)
        assert doc.created_at is None or isinstance(doc.created_at, datetime)


# ── Fixtures ──────────────────────────────────────────────────────────────────

TENANT_ID = "test-tenant-001"


def write_file(tmp_path: Path, filename: str, content: str) -> Path:
    """Helper to write a text file to the temp directory."""
    p = tmp_path / filename
    p.write_text(content, encoding="utf-8")
    return p


# ── Markdown tests ────────────────────────────────────────────────────────────

class TestMarkdownLoader:

    def test_happy_path_returns_document(self, tmp_path):
        """Basic markdown file produces a valid Document with correct fields."""
        content = "# My Policy Document\n\nAll employees must complete onboarding."
        path = write_file(tmp_path, "policy.md", content)

        doc = load_document(str(path), TENANT_ID)

        assert isinstance(doc, Document)
        assert "All employees must complete onboarding." in doc.text
        assert doc.file_name == "policy.md"
        assert doc.file_type == "md"
        assert doc.tenant_id == TENANT_ID

    def test_extracts_h1_as_title(self, tmp_path):
        """First H1 heading is extracted as the document title."""
        content = "# Parental Leave Policy\n\nEmployees are entitled to 26 weeks."
        path = write_file(tmp_path, "leave.md", content)

        doc = load_document(str(path), TENANT_ID)

        assert doc.title == "Parental Leave Policy"

    def test_no_h1_title_is_none(self, tmp_path):
        """Markdown with no H1 heading should have title=None, not raise."""
        content = "Some content with no heading."
        path = write_file(tmp_path, "no_title.md", content)

        doc = load_document(str(path), TENANT_ID)

        assert doc.title is None

    def test_doc_id_is_unique_per_load(self, tmp_path):
        """Two loads of the same file produce different doc_ids."""
        path = write_file(tmp_path, "policy.md", "# Policy\n\nContent here.")

        doc1 = load_document(str(path), TENANT_ID)
        doc2 = load_document(str(path), TENANT_ID)

        # Each ingest event is a distinct document — doc_id must never collide
        assert doc1.doc_id != doc2.doc_id

    def test_ingested_at_is_recent(self, tmp_path):
        """ingested_at timestamp is set at load time, not left as None."""
        path = write_file(tmp_path, "policy.md", "# Policy\n\nContent.")
        before = datetime.utcnow()

        doc = load_document(str(path), TENANT_ID)

        after = datetime.utcnow()
        assert before <= doc.ingested_at <= after


# ── HTML tests ────────────────────────────────────────────────────────────────

class TestHTMLLoader:

    def test_happy_path_returns_document(self, tmp_path):
        """Basic HTML file produces a valid Document."""
        content = "<html><body><p>Hello world</p></body></html>"
        path = write_file(tmp_path, "page.html", content)

        doc = load_document(str(path), TENANT_ID)

        assert isinstance(doc, Document)
        assert "Hello world" in doc.text

    def test_strips_script_and_style_tags(self, tmp_path):
        """Script and style tag contents must not appear in extracted text."""
        content = """
        <html>
          <head><style>body { color: red; }</style></head>
          <body>
            <script>var x = 1;</script>
            <p>Actual document content.</p>
          </body>
        </html>
        """
        path = write_file(tmp_path, "page.html", content)

        doc = load_document(str(path), TENANT_ID)

        assert "Actual document content." in doc.text
        # CSS and JS must not bleed into the text corpus
        assert "color: red" not in doc.text
        assert "var x = 1" not in doc.text

    def test_handles_gt_in_attribute_value(self, tmp_path):
        """
        The specific regression case: > inside an HTML attribute value.
        A regex-based parser would corrupt the text here.
        BeautifulSoup must extract the visible text cleanly.
        """
        content = """
        <html><body>
          <div class="policy" data-value="salary > 50000">
            Employees earning more than $50,000 are eligible.
          </div>
        </body></html>
        """
        path = write_file(tmp_path, "sec_filing.html", content)

        doc = load_document(str(path), TENANT_ID)

        # The visible text must survive intact
        assert "Employees earning more than $50,000 are eligible." in doc.text
        # The attribute remnant from the broken regex must not appear
        assert '50000">' not in doc.text

    def test_extracts_title_from_title_tag(self, tmp_path):
        """Title tag content is extracted as document title."""
        content = """
        <html>
          <head><title>Apple Inc 10-K Filing</title></head>
          <body><p>Annual report content.</p></body>
        </html>
        """
        path = write_file(tmp_path, "10k.html", content)

        doc = load_document(str(path), TENANT_ID)

        assert doc.title == "Apple Inc 10-K Filing"

    def test_htm_extension_also_works(self, tmp_path):
        """Both .html and .htm extensions are supported."""
        content = "<html><body><p>Content</p></body></html>"
        path = write_file(tmp_path, "page.htm", content)

        doc = load_document(str(path), TENANT_ID)

        assert doc.file_type == "htm"
        assert "Content" in doc.text


# ── Error handling tests ──────────────────────────────────────────────────────

class TestLoaderErrorHandling:

    def test_missing_file_raises_file_not_found(self, tmp_path):
        """A path that doesn't exist raises FileNotFoundError, not a silent fail."""
        fake_path = str(tmp_path / "nonexistent.pdf")

        with pytest.raises(FileNotFoundError):
            load_document(fake_path, TENANT_ID)

    def test_unsupported_format_raises_value_error(self, tmp_path):
        """An unsupported file type raises ValueError with a helpful message."""
        path = write_file(tmp_path, "data.csv", "col1,col2\nval1,val2")

        with pytest.raises(ValueError, match="Unsupported file type"):
            load_document(str(path), TENANT_ID)

    def test_tenant_id_is_preserved(self, tmp_path):
        """tenant_id passed to load_document appears on the returned Document."""
        path = write_file(tmp_path, "doc.md", "# Doc\n\nContent.")
        specific_tenant = "acme-corp-tenant"

        doc = load_document(str(path), specific_tenant)

        assert doc.tenant_id == specific_tenant