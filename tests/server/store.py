"""The audit record."""

from __future__ import annotations

import stat
import sys
import time
from pathlib import Path

import pytest

from openskydive.server.store import EventKind, Store


async def test_purge_spares_sessions_still_in_use(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = Store(tmp_path / "record.sqlite3")
    try:
        await store.add_session("old", "windows")
        await store.add_session("live", "windows")
        monkeypatch.setattr(time, "time", lambda: 1e12)
        assert await store.purge(1, keep={"live"}) == 1
        # A live session can still be written to.
        await store.add_event("live", EventKind.REQUEST, "go")
        assert [event.body for event in store.events("live")] == ["go"]
    finally:
        store.close()


@pytest.mark.skipif(sys.platform == "win32", reason="Windows keeps no Unix permission bits")
def test_only_the_owner_can_read_the_record(tmp_path: Path) -> None:
    path = tmp_path / "private" / "record.sqlite3"
    store = Store(path)
    store.close()
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
