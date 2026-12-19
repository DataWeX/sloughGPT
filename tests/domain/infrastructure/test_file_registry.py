"""Unit tests for FileRegistry — per-user/workspace file catalog."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from domain.infrastructure._internal.file_registry import (
    FILE_KINDS,
    SOURCE_KINDS,
    FileRecord,
    FileRegistry,
    reset_file_registry,
)


def _make_tmp_file(suffix: str = ".txt", content: bytes = b"test data") -> Path:
    tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    tmp.write(content)
    tmp.close()
    return Path(tmp.name)


def test_file_record_roundtrip() -> None:
    rec = FileRecord(
        file_id="upload:foo:abc123",
        kind="upload",
        name="foo.txt",
        path="/tmp/foo.txt",
        size_bytes=9,
        user_id="u1",
        workspace_id="ws1",
        source="upload",
        tags=["tag1"],
        meta={"key": "val"},
        fingerprint="deadbeef",
    )
    d = rec.to_dict()
    assert d["file_id"] == "upload:foo:abc123"
    assert d["kind"] == "upload"
    assert d["tags"] == ["tag1"]
    assert d["meta"] == {"key": "val"}
    assert d["fingerprint"] == "deadbeef"

    rec2 = FileRecord.from_dict(d)
    assert rec2 == rec


def test_file_kinds_and_sources() -> None:
    assert "model" in FILE_KINDS
    assert "external" in FILE_KINDS
    assert "upload" in FILE_KINDS
    assert "output" in FILE_KINDS
    assert "shared" in FILE_KINDS
    assert "data" in FILE_KINDS

    assert "upload" in SOURCE_KINDS
    assert "external" in SOURCE_KINDS
    assert "stack" in SOURCE_KINDS
    assert "output" in SOURCE_KINDS
    assert "shared" in SOURCE_KINDS
    assert "local" in SOURCE_KINDS
    assert "catalog" in SOURCE_KINDS


def test_register_and_get() -> None:
    reset_file_registry()
    fr = FileRegistry()
    path = _make_tmp_file()

    rec = fr.register(
        kind="upload",
        path=path,
        user_id="u1",
        workspace_id="ws1",
        name="myfile.txt",
        source="upload",
    )
    assert rec.kind == "upload"
    assert rec.name == "myfile.txt"
    assert rec.user_id == "u1"
    assert rec.workspace_id == "ws1"
    assert rec.size_bytes > 0
    assert rec.file_id.startswith("upload:")

    got = fr.get(rec.file_id, workspace_id="ws1")
    assert got is not None
    assert got.file_id == rec.file_id
    assert got.name == "myfile.txt"

    path.unlink(missing_ok=True)


def test_register_unknown_kind_raises() -> None:
    reset_file_registry()
    fr = FileRegistry()
    path = _make_tmp_file()
    try:
        with pytest.raises(ValueError):
            fr.register(kind="bogus", path=path, user_id="u1", workspace_id="ws1")
    finally:
        path.unlink(missing_ok=True)


def test_register_unknown_source_raises() -> None:
    reset_file_registry()
    fr = FileRegistry()
    path = _make_tmp_file()
    try:
        with pytest.raises(ValueError):
            fr.register(kind="upload", path=path, user_id="u1", workspace_id="ws1", source="bogus")
    finally:
        path.unlink(missing_ok=True)


def test_register_missing_path_raises() -> None:
    reset_file_registry()
    fr = FileRegistry()

    with pytest.raises(FileNotFoundError):
        fr.register(kind="upload", path="/nonexistent/path.txt", user_id="u1", workspace_id="ws1")


def test_try_register_never_raises() -> None:
    reset_file_registry()
    fr = FileRegistry()
    path = _make_tmp_file()

    # Invalid kind -> None, not exception
    result = fr.try_register(kind="bogus", path=path, user_id="u1", workspace_id="ws1")
    assert result is None

    # Missing path -> None, not exception
    result = fr.try_register(kind="upload", path="/nonexistent.txt", user_id="u1", workspace_id="ws1")
    assert result is None

    # Valid -> record
    result = fr.try_register(kind="upload", path=path, user_id="u1", workspace_id="ws1")
    assert result is not None
    assert result.file_id.startswith("upload:")

    path.unlink(missing_ok=True)


def test_list_filters() -> None:
    reset_file_registry()
    fr = FileRegistry()
    path = _make_tmp_file()

    fr.register(kind="upload", path=path, user_id="u1", workspace_id="ws1", name="a.txt", source="upload")
    fr.register(kind="output", path=path, user_id="u1", workspace_id="ws1", name="b.soul", source="output")
    fr.register(kind="upload", path=path, user_id="u2", workspace_id="ws1", name="c.txt", source="upload")

    all_recs = fr.list("ws1")
    assert len(all_recs) == 3

    uploads = fr.list("ws1", kind="upload")
    assert len(uploads) == 2

    outputs = fr.list("ws1", kind="output")
    assert len(outputs) == 1

    u1_only = fr.list("ws1", user_id="u1")
    assert len(u1_only) == 2

    path.unlink(missing_ok=True)


def test_visibility_shared_with() -> None:
    reset_file_registry()
    fr = FileRegistry()
    path = _make_tmp_file()

    # Owned in ws1
    rec = fr.register(
        kind="upload", path=path, user_id="u1", workspace_id="ws1", name="shared.txt", source="upload",
    )
    # Shared to ws2
    ok = fr.share(rec.file_id, "ws1", "ws2", user_id="u1")
    assert ok is True

    ws1_recs = fr.list("ws1")
    assert len(ws1_recs) == 1

    ws2_recs = fr.list("ws2")
    assert len(ws2_recs) == 1
    assert ws2_recs[0].file_id == rec.file_id

    path.unlink(missing_ok=True)


def test_remove_owned_only() -> None:
    reset_file_registry()
    fr = FileRegistry()
    path = _make_tmp_file()

    rec = fr.register(
        kind="upload", path=path, user_id="u1", workspace_id="ws1", name="remove.txt", source="upload",
    )

    # Non-owner cannot remove
    ok = fr.remove(rec.file_id, "ws1", user_id="u2")
    assert ok is False

    # Owner can remove
    ok = fr.remove(rec.file_id, "ws1", user_id="u1")
    assert ok is True

    got = fr.get(rec.file_id, workspace_id="ws1")
    assert got is None

    path.unlink(missing_ok=True)


def test_verify_and_stats() -> None:
    reset_file_registry()
    fr = FileRegistry()
    path = _make_tmp_file()

    fr.register(
        kind="upload", path=path, user_id="u1", workspace_id="ws1", name="verify.txt", source="upload",
    )

    v = fr.verify("ws1")
    assert v["workspace_id"] == "ws1"
    assert v["total"] == 1
    assert v["ok"] == 1
    assert v["missing"] == 0
    assert v["mismatch"] == 0
    assert len(v["results"]) == 1
    assert v["results"][0]["exists"] is True

    s = fr.stats("ws1")
    assert s["workspace_id"] == "ws1"
    assert s["total"] == 1
    assert s["by_kind"]["upload"]["count"] == 1
    assert s["by_kind"]["upload"]["bytes"] > 0

    path.unlink(missing_ok=True)


def test_persistence_loads_on_restart() -> None:
    reset_file_registry()
    fr1 = FileRegistry()
    path = _make_tmp_file()

    rec = fr1.register(
        kind="upload", path=path, user_id="u1", workspace_id="ws1", name="persist.txt", source="upload",
    )

    # New instance loads from disk
    fr2 = FileRegistry()
    got = fr2.get(rec.file_id, workspace_id="ws1")
    assert got is not None
    assert got.name == "persist.txt"

    path.unlink(missing_ok=True)
