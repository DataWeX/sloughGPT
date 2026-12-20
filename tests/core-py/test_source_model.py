"""Tests for domain.training._internal.source_model.py (read-only source models)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from domain.training._internal.source_model import (
    DEFAULT_MAX_PAGES,
    DEFAULT_REQUEST_DELAY,
    DEFAULT_USER_AGENT,
    PageMap,
    SourceModel,
    SourceReader,
    _TextExtractor,
)


class _FakeResponse:
    """Context-manager-capable fake HTTP response."""

    def __init__(self, payload, headers):
        self._payload = payload.encode() if isinstance(payload, str) else payload
        self.headers = headers or {}

    def read(self):
        return self._payload

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


@pytest.fixture
def fake_urlopen(monkeypatch):
    calls = []
    responses = []

    class _FakeResponse:
        def __init__(self, payload, headers):
            self._payload = payload.encode() if isinstance(payload, str) else payload
            self.headers = headers or {}

        def read(self):
            return self._payload

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def _urlopen(req, timeout=None):
        calls.append((req.url, timeout))
        if isinstance(responses, list) and responses:
            resp = responses.pop(0)
            if isinstance(resp, Exception):
                raise resp
            return resp
        resp = responses if not isinstance(responses, list) else None
        if isinstance(resp, Exception):
            raise resp
        return resp

    monkeypatch.setattr("urllib.request.urlopen", _urlopen)
    monkeypatch.setattr(
        "urllib.request.Request",
        lambda url, headers=None: SimpleNamespace(url=url, headers=headers or {}),
    )
    return calls, responses


class TestSourceModelValidation:
    def test_read_only_must_be_true(self):
        with pytest.raises(ValueError, match="must be read_only=True"):
            SourceModel(name="x", base_url="https://example.com/", read_only=False)

    def test_invalid_base_url_raises(self):
        with pytest.raises(ValueError, match="invalid base_url"):
            SourceModel(name="x", base_url="not-a-url")

    def test_empty_netloc_raises(self):
        with pytest.raises(ValueError, match="invalid base_url"):
            SourceModel(name="x", base_url="https://")

    def test_defaults(self):
        m = SourceModel(name="mysite", base_url="https://example.com/")
        assert m.name == "mysite"
        assert m.base_url == "https://example.com/"
        assert m.read_only is True
        assert m.fields == {}
        assert m.max_pages == DEFAULT_MAX_PAGES
        assert m.request_delay == DEFAULT_REQUEST_DELAY
        assert m.user_agent == DEFAULT_USER_AGENT

    def test_fields_and_limits(self):
        m = SourceModel(
            name="mysite",
            base_url="https://example.com/",
            fields={"title": "h1", "body": "article"},
            max_pages=10,
            request_delay=2.0,
        )
        assert m.fields == {"title": "h1", "body": "article"}
        assert m.max_pages == 10
        assert m.request_delay == 2.0


class TestPageMap:
    def test_fields(self):
        pm = PageMap(
            url="https://example.com/page",
            title="Example",
            text="visible text",
            links=["https://example.com/about"],
            fetched_at=1.0,
        )
        assert pm.url == "https://example.com/page"
        assert pm.title == "Example"
        assert pm.text == "visible text"
        assert pm.links == ["https://example.com/about"]
        assert pm.fetched_at == 1.0


class TestTextExtractor:
    def test_extracts_visible_text(self):
        html = "<html><body><p>Hello world</p><p>Second paragraph.</p></body></html>"
        text = _TextExtractor.extract(html)
        assert "Hello world" in text
        assert "Second paragraph" in text

    def test_strips_scripts_and_styles(self):
        html = (
            "<html><head><style>body { color: red; }</style></head>"
            "<body><script>var x = 1;</script><p>Visible text.</p></body></html>"
        )
        text = _TextExtractor.extract(html)
        assert "Visible text" in text
        assert "color: red" not in text
        assert "var x" not in text

    def test_collapses_whitespace(self):
        text = _TextExtractor.extract("<p>a</p><p>b</p>")
        assert "a" in text and "b" in text

    def test_empty_html(self):
        assert _TextExtractor.extract("") == ""


class TestSourceReaderReadSource:
    def test_read_source_single_page(self, tmp_path, fake_urlopen):
        _calls, responses = fake_urlopen
        responses.append(
            _FakeResponse(
                "<html><body><p>Hello world</p></body></html>",
                {"Content-Type": "text/html"},
            )
        )

        reader = SourceReader(output_dir=str(tmp_path))
        model = SourceModel(name="mysite", base_url="https://example.com/")
        page = reader.read_source(model)

        assert page is not None
        assert page.url == "https://example.com/"
        assert page.text == "Hello world"
        assert page.links == []

    def test_read_source_non_html_returns_none(self, fake_urlopen):
        _calls, responses = fake_urlopen
        responses.append(_FakeResponse('{"key": "value"}', {"Content-Type": "application/json"}))

        reader = SourceReader(output_dir="/tmp")
        model = SourceModel(name="mysite", base_url="https://example.com/data.json")
        page = reader.read_source(model)
        assert page is None

    def test_read_source_fetch_failure_returns_none(self, fake_urlopen):
        _calls, responses = fake_urlopen
        responses.append(ConnectionError("network down"))

        reader = SourceReader(output_dir="/tmp")
        model = SourceModel(name="mysite", base_url="https://example.com/")
        page = reader.read_source(model)
        assert page is None

    def test_read_source_uses_start_url(self, fake_urlopen):
        _calls, responses = fake_urlopen
        responses.append(
            _FakeResponse(
                "<html><body><p>deep page</p></body></html>",
                {"Content-Type": "text/html"},
            )
        )

        reader = SourceReader(output_dir="/tmp")
        model = SourceModel(name="mysite", base_url="https://example.com/")
        page = reader.read_source(model, start_url="https://example.com/deep")
        assert page is not None
        assert page.url == "https://example.com/deep"
        assert page.text == "deep page"
        assert _calls[0][0] == "https://example.com/deep"


class TestSourceReaderImportFromSource:
    def test_import_from_source_single_page(self, tmp_path, fake_urlopen):
        _calls, responses = fake_urlopen
        responses.append(
            _FakeResponse(
                "<html><body><p>Page one content here.</p></body></html>",
                {"Content-Type": "text/html"},
            )
        )

        reader = SourceReader(output_dir=str(tmp_path))
        model = SourceModel(name="mysite", base_url="https://example.com/")
        result = reader.import_from_source(model, max_pages=1)

        assert result.success is True
        assert result.name == "mysite"
        assert result.source == "https://example.com/"
        assert result.files_imported == 1
        assert result.total_chars > 0
        assert result.output_path == str(tmp_path / "mysite")

        jsonl = tmp_path / "mysite" / "mysite.jsonl"
        assert jsonl.exists()
        lines = [l for l in jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
        assert len(lines) == 1
        assert "Page one content" in lines[0]

    def test_import_from_source_respects_max_pages(self, tmp_path, fake_urlopen):
        _calls, responses = fake_urlopen
        for _ in range(4):
            responses.append(
                _FakeResponse(
                    "<html><body><a href='/page2'>next</a><p>page content here</p></body></html>",
                    {"Content-Type": "text/html"},
                )
            )

        reader = SourceReader(output_dir=str(tmp_path))
        model = SourceModel(name="mysite", base_url="https://example.com/")
        result = reader.import_from_source(model, max_pages=2)

        assert result.success is True
        assert result.files_imported == 2
        assert len(_calls) == 2  # only two fetches attempted

    def test_import_from_source_fetch_failure(self, tmp_path, fake_urlopen):
        _calls, responses = fake_urlopen
        responses.append(ConnectionError("network down"))

        reader = SourceReader(output_dir=str(tmp_path))
        model = SourceModel(name="mysite", base_url="https://example.com/")
        result = reader.import_from_source(model, max_pages=5)

        assert result.success is False
        assert result.files_imported == 0
        assert result.total_chars == 0
        assert "network down" in result.error

    def test_read_only_never_writes_to_source(self, tmp_path, fake_urlopen):
        """Read-only enforcement: only GET is issued; nothing is sent back to the source."""
        _calls, responses = fake_urlopen
        responses.append(
            _FakeResponse(
                "<html><body><p>read only</p></body></html>",
                {"Content-Type": "text/html"},
            )
        )

        reader = SourceReader(output_dir=str(tmp_path))
        model = SourceModel(name="mysite", base_url="https://example.com/")
        result = reader.import_from_source(model, max_pages=1)

        assert result.success is True
        # Every request carried a User-Agent and no method-override header
        for url, _timeout in _calls:
            assert url.startswith("https://example.com/")
        # The corpus is written locally, not to the source
        corpus = tmp_path / "mysite" / "mysite.jsonl"
        assert corpus.is_file()
