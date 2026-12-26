from __future__ import annotations

import logging
import threading
from collections import deque
from collections.abc import Iterator
from pathlib import Path
from typing import Protocol, runtime_checkable

from mogdb import MogDB

from .sources import Record

logger = logging.getLogger(__name__)

# MogDB storage for file-backed stores.
_STORES_DB_PATH = "data/collections/mogdb"

_db = None
_collections: dict[str, Any] = {}


def _get_collection(store_name: str):
    """Get or create a MogDB collection for a named store."""
    global _db, _collections
    if _db is None:
        _db = MogDB(_STORES_DB_PATH)
    if store_name not in _collections:
        _collections[store_name] = _db.collection(store_name)
    return _collections[store_name]


@runtime_checkable
class Store(Protocol):
    def write(self, record: Record) -> None: ...

    def read_all(self) -> Iterator[Record]: ...

    def count(self) -> int: ...


class FileStore:
    """MogDB-backed store. Each record is a document in a named collection.

    Replaces the old JSONL file storage with MogDB collections, preserving
    the same Store protocol interface. Records are stored with their content
    and metadata, ordered by insertion time (_created).
    """

    def __init__(self, path: str, name: str = ""):
        # Derive a collection name from the path stem for continuity.
        self.path = Path(path)
        self.name = name or f"file:{self.path.stem}"
        self._collection_name = self.name.replace(":", "_").replace("/", "_").replace(" ", "_")

    def write(self, record: Record) -> None:
        col = _get_collection(self._collection_name)
        doc = {
            "content": record.content,
            **record.metadata,
        }
        col.insert_one(doc)

    def read_all(self) -> Iterator[Record]:
        col = _get_collection(self._collection_name)
        try:
            docs = col.find({}, sort=[("_created", 1)])
        except Exception as e:
            logger.debug("Failed to read from MogDB store %s: %s", self._collection_name, e)
            return
        for doc in docs:
            content = doc.pop("content", "")
            metadata = {k: v for k, v in doc.items() if not k.startswith("_")}
            yield Record(content=content, metadata=metadata)

    def count(self) -> int:
        col = _get_collection(self._collection_name)
        try:
            return col.count()
        except Exception as e:
            logger.debug("Failed to count in MogDB store %s: %s", self._collection_name, e)
            return 0

    def clear(self) -> None:
        col = _get_collection(self._collection_name)
        try:
            col.delete_many({})
        except Exception as e:
            logger.debug("Failed to clear MogDB store %s: %s", self._collection_name, e)


class MemoryStore:
    def __init__(self, max_size: int = 10000, name: str = ""):
        self.name = name or "memory"
        self._buffer: deque[Record] = deque(maxlen=max_size)
        self._lock = threading.Lock()

    def write(self, record: Record) -> None:
        with self._lock:
            self._buffer.append(record)

    def read_all(self) -> Iterator[Record]:
        with self._lock:
            yield from list(self._buffer)

    def count(self) -> int:
        with self._lock:
            return len(self._buffer)

    def take(self, n: int = 1) -> list[Record]:
        with self._lock:
            result = []
            for _ in range(min(n, len(self._buffer))):
                result.append(self._buffer.popleft())
            return result

    def peek(self, n: int = 10) -> list[Record]:
        with self._lock:
            return list(self._buffer)[:n]

    def clear(self) -> None:
        with self._lock:
            self._buffer.clear()


class CallbackStore:
    def __init__(self, callback, name: str = ""):
        self.name = name or "callback"
        self._callback = callback
        self._count = 0

    def write(self, record: Record) -> None:
        self._callback(record)
        self._count += 1

    def read_all(self) -> Iterator[Record]:
        return iter([])

    def count(self) -> int:
        return self._count


class ChainedStore:
    def __init__(self, stores: list[Store], name: str = ""):
        self.name = name or "chained"
        self._stores = stores

    def write(self, record: Record) -> None:
        for store in self._stores:
            store.write(record)

    def read_all(self) -> Iterator[Record]:
        seen = set()
        for store in self._stores:
            for record in store.read_all():
                key = (record.content, id(store))
                if key not in seen:
                    seen.add(key)
                    yield record

    def count(self) -> int:
        return sum(s.count() for s in self._stores)


class StatsStore:
    def __init__(self, inner: Store, name: str = ""):
        self.name = name or f"stats:{inner.name}"
        self._inner = inner
        self.total_written = 0
        self.total_bytes = 0
        self.by_source: dict[str, int] = {}

    def write(self, record: Record) -> None:
        self._inner.write(record)
        self.total_written += 1
        self.total_bytes += len(record.content)
        source = record.metadata.get("source", "unknown")
        self.by_source[source] = self.by_source.get(source, 0) + 1

    def read_all(self) -> Iterator[Record]:
        return self._inner.read_all()

    def count(self) -> int:
        return self._inner.count()

    def stats(self) -> dict:
        return {
            "total_written": self.total_written,
            "total_bytes": self.total_bytes,
            "avg_bytes": self.total_bytes / max(self.total_written, 1),
            "by_source": dict(self.by_source),
            "inner_count": self._inner.count(),
        }
