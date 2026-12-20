"""Read-only source models — each website/data source is its own model.

A :class:`SourceModel` describes one source (base URL, field selectors,
read-only flag). A :class:`SourceReader` reads from it via GET only — never
POST/PUT/DELETE, never writes or caches anything on the source, and never
touches the source's filesystem. The act of reading traces and maps the
source's structure (which fields/pages exist), and the mapped text flows into
a sealed training snapshot via the existing import→cruncher pipeline.

All importers return :class:`ImportResult`, so a source is one more uniform
lego block composing through ``_run_import_block``.
"""

from __future__ import annotations

import json
import logging
import re
import time
import urllib.request
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urljoin, urlparse

from .data_import import ImportResult

logger = logging.getLogger("slo.training.source_model")

DEFAULT_USER_AGENT = "SloughGPT/1.0 (+source-reader)"
DEFAULT_REQUEST_DELAY = 1.0
DEFAULT_MAX_PAGES = 50


class _TextExtractor(HTMLParser):
    """Stdlib HTML → plain-text extractor, dependency-free."""

    _BLOCK = frozenset({"script", "style", "noscript", "template"})

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self._parts: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag: str, attrs):
        if tag in self._BLOCK:
            self._skip += 1
        elif tag in {"p", "div", "br", "tr", "li", "h1", "h2", "h3", "h4", "h5", "h6"}:
            self._parts.append("\n")

    def handle_endtag(self, tag: str):
        if tag in self._BLOCK and self._skip > 0:
            self._skip -= 1
        elif tag in {"p", "div", "li", "h1", "h2", "h3", "h4", "h5", "h6"}:
            self._parts.append("\n")

    def handle_data(self, data: str):
        if self._skip > 0:
            return
        text = data.strip()
        if text:
            self._parts.append(text)

    @classmethod
    def extract(cls, html_text: str) -> str:
        parser = cls()
        parser.feed(html_text)
        parser.close()
        return re.sub(r"\n{3,}", "\n\n", " ".join(parser._parts)).strip()


@dataclass(frozen=True)
class SourceModel:
    """One website/data source, modeled as read-only.

    ``base_url`` is the origin the reader fetches from. ``fields`` maps a
    trainable field name to a CSS-ish selector hint (kept as documentation;
    extraction here is whole-page text, not DOM scraping, so no source
    structure is assumed). ``read_only`` is enforced at read time — the
    reader only ever sends GET.
    """

    name: str
    base_url: str
    fields: dict[str, str] = field(default_factory=dict)
    read_only: bool = True
    max_pages: int = DEFAULT_MAX_PAGES
    request_delay: float = DEFAULT_REQUEST_DELAY
    user_agent: str = DEFAULT_USER_AGENT

    def __post_init__(self):
        if not self.read_only:
            raise ValueError(f"SourceModel {self.name!r} must be read_only=True")
        parsed = urlparse(self.base_url)
        if not parsed.scheme or not parsed.netloc:
            raise ValueError(f"SourceModel {self.name!r}: invalid base_url {self.base_url!r}")


@dataclass(frozen=True)
class PageMap:
    """What one read of a source page revealed — the trace/map."""

    url: str
    title: str | None
    text: str
    links: list[str]
    fetched_at: float


class SourceReader:
    """Reads a :class:`SourceModel` via GET only.

    Guarantees (read-only by construction):
    * Only ``GET`` requests are issued — never POST/PUT/DELETE to the source.
    * Nothing is written to or cached on the source (no files, no state).
    * The source's filesystem is never touched.
    * The reader's own output (the JSONL corpus) is written to the local
      datasets directory, not to the source.
    """

    def __init__(self, output_dir: str = "datasets"):
        self.output_dir = output_dir
        self._last_request: dict[str, float] = {}
        self._last_fetch_error: str | None = None

    def read_source(
        self,
        model: SourceModel,
        *,
        start_url: str | None = None,
    ) -> PageMap | None:
        """Read one page from *model*, returning its trace/map.

        Never writes to the source. Returns None when the page cannot be
        fetched or is not HTML.
        """
        url = start_url or model.base_url
        self._respect_delay(urlparse(url).netloc, model.request_delay)
        fetched = self._fetch(url, model.user_agent)
        if fetched is None:
            return None
        content_type = fetched.get("content_type", "")
        if "text/html" not in content_type:
            return None
        text = _TextExtractor.extract(fetched["body"])
        links = self._same_origin_links(fetched["body"], model.base_url)
        title = self._title(fetched["body"])
        return PageMap(
            url=url,
            title=title,
            text=text,
            links=links,
            fetched_at=time.monotonic(),
        )

    def import_from_source(
        self,
        model: SourceModel,
        name: str | None = None,
        *,
        max_pages: int | None = None,
    ) -> ImportResult:
        """Read *model*'s pages into a JSONL corpus, returning an ImportResult.

        Reads up to ``max_pages`` same-origin pages starting at
        ``model.base_url``. Each page's mapped text becomes one corpus record.
        Nothing is written to or cached on the source.
        """
        name = name or model.name
        output_path = Path(self.output_dir) / name
        try:
            output_path.mkdir(parents=True, exist_ok=True)
            max_pages = max_pages if max_pages is not None else model.max_pages

            visited: set[str] = set()
            queue: list[str] = [model.base_url]
            corpus_path = output_path / f"{name}.jsonl"
            files_imported = 0
            total_chars = 0

            with open(corpus_path, "w", encoding="utf-8") as f:
                while queue and files_imported < max_pages:
                    url = queue.pop(0)
                    if url in visited:
                        continue
                    page = self.read_source(model, start_url=url)
                    if page is None:
                        # A seed-URL fetch failure is a hard import failure;
                        # a linked-page fetch failure is just skipped.
                        if url == model.base_url:
                            return ImportResult(
                                success=False,
                                name=name,
                                source=model.base_url,
                                files_imported=files_imported,
                                total_chars=total_chars,
                                output_path=str(output_path),
                                error=(
                                    self._last_fetch_error
                                    or f"Failed to fetch seed URL: {model.base_url}"
                                ),
                            )
                        visited.add(url)
                        continue
                    visited.add(url)

                    if not page.text.strip():
                        continue

                    record = {
                        "content": page.text,
                        "source": page.url,
                        "title": page.title,
                    }
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    files_imported += 1
                    total_chars += len(page.text)

                    for link in page.links:
                        if link not in visited and link not in queue:
                            queue.append(link)

            return ImportResult(
                success=True,
                name=name,
                source=model.base_url,
                files_imported=files_imported,
                total_chars=total_chars,
                output_path=str(output_path),
            )
        except Exception as exc:  # noqa: BLE001 — surface read errors as failed results
            logger.warning("Source read (%s) failed: %s", name, exc)
            return ImportResult(
                success=False,
                name=name,
                source=model.base_url,
                files_imported=0,
                total_chars=0,
                output_path=str(output_path),
                error=str(exc),
            )

    # ── helpers ─────────────────────────────────────────────────────────

    def _respect_delay(self, host: str, delay: float):
        if delay <= 0:
            return
        last = self._last_request.get(host, 0.0)
        elapsed = time.monotonic() - last
        if elapsed < delay:
            time.sleep(delay - elapsed)
        self._last_request[host] = time.monotonic()

    def _fetch(self, url: str, user_agent: str) -> dict | None:
        """GET *url*, returning ``{"body": str, "content_type": str}`` or None.

        GET only — read-only by construction.
        """
        try:
            req = urllib.request.Request(url, headers={"User-Agent": user_agent})
            with urllib.request.urlopen(req, timeout=30) as resp:
                body = resp.read().decode("utf-8", errors="replace")
                headers = getattr(resp, "headers", None) or {}
                content_type = headers.get("Content-Type", "")
            return {"body": body, "content_type": content_type}
        except (URLError, OSError, ValueError, TimeoutError) as exc:
            self._last_fetch_error = str(exc)
            return None

    def _same_origin_links(self, html_text: str, origin: str) -> list[str]:
        """Same-origin absolute URLs discovered while reading (trace/map)."""
        origin_parsed = urlparse(origin)
        links: list[str] = []
        for m in re.finditer(r'href=["\']([^"\']+)["\']', html_text, re.IGNORECASE):
            href = m.group(1)
            absolute = urljoin(origin, href)
            parsed = urlparse(absolute)
            if parsed.scheme not in {"http", "https"}:
                continue
            if parsed.netloc != origin_parsed.netloc:
                continue
            links.append(absolute.split("#")[0])
        return links

    def _title(self, html_text: str) -> str | None:
        m = re.search(r"<title>(.*?)</title>", html_text, re.IGNORECASE | re.DOTALL)
        if m:
            return re.sub(r"\s+", " ", m.group(1)).strip() or None
        return None


__all__ = ["SourceModel", "SourceReader", "PageMap"]
