"""MRU reads should need only the selected sessions' prompt snapshots."""

import sqlite3

from persistence.conversation.sessions import SessionRecencyEntry, SessionWindow
from persistence_assembly import open_persistence, open_persistence_reader, profile_scope
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_seed import seed_admission, seed_messages, seed_session


def test_reader_can_skip_a_prompt_larger_than_its_row_limit(tmp_path):
    with open_persistence(profile_scope(home=tmp_path)) as store:
        seed_session(store, "first", "cli", system_prompt="x" * 65536)
        seed_session(store, "second", "cli", system_prompt="small")
        raw_holder(store)._execute_write(lambda conn: conn.executemany(
            "UPDATE sessions SET started_at=? WHERE id=?", [(20, "first"), (10, "second")],
        ))

    with open_persistence_reader(tmp_path) as reader:
        # Limit the reader, not the writer. The skipped snapshot would exceed
        # the budget, but both the ordering keys and the requested page fit.
        with raw_holder(reader)._read_ctx() as conn:
            previous = conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 16384)
        try:
            page = reader.sessions.search_sessions(window=SessionWindow(limit=1, offset=1))
        finally:
            conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, previous)
        assert [(e.session.session_id, e.session.system_prompt) for e in page] == [("second", "small")]


def test_scoped_mru_pages_keep_ties_admissions_and_resolved_prompts(backend, scope_a):
    store = backend.open(scope_a)
    root = "/repo_20%"
    prompt = "  snapshot\r\nλ\x00after NUL\n"
    stamp = 400.0000004
    for sid in ("a", "b", "z", "invalid"):
        seed_session(store, sid, "cli", cwd=root + "/sub", system_prompt=prompt if sid == "b" else None)
        seed_messages(store, sid, {"role": "user", "content": "hi"})
    seed_session(store, "queued", "local", git_repo_root=root)
    seed_admission(store, "queued", "pending")
    seed_session(store, "stub", "cli", cwd=root)
    seed_session(store, "elsewhere", "cli", cwd="/repoX20other/sub")
    seed_session(store, "desktop", "local", cwd=root)
    for sid in ("elsewhere", "desktop"):
        seed_messages(store, sid, {"role": "user", "content": "newer"})

    def set_history(conn):
        conn.executemany("UPDATE sessions SET started_at=?, last_activity_at=? WHERE id=?", [
            (100, stamp, "a"), (100, 1e99, "b"), (90, stamp, "z"), (1e99, None, "invalid"),
            (500, None, "queued"),
        ])
        conn.executemany("UPDATE messages SET timestamp=? WHERE session_id=?", [
            (200, "a"), (stamp, "b"), (200, "z"), (1e99, "invalid"),
        ])
        conn.execute("UPDATE sessions SET created_source='cli' WHERE id='queued'")
        conn.execute("UPDATE sessions SET created_source='desktop' WHERE id='desktop'")
        conn.execute("UPDATE sessions SET system_prompt='inline' WHERE id IN ('a','b')")

    raw_holder(store)._execute_write(set_history)
    filters = dict(sources=("cli", "local"), local_created_sources=("cli",), workspace_key=root, skip_launch_stubs=True)
    page = store.sessions.search_sessions(window=SessionWindow(limit=2, offset=1), **filters)
    assert page == (SessionRecencyEntry(store.sessions.get("b"), stamp), SessionRecencyEntry(store.sessions.get("a"), stamp))
    assert [e.session.system_prompt for e in page] == [prompt, "inline"]
    rows = store.sessions.search_sessions(window=SessionWindow(limit=None), **filters)
    assert [(e.session.session_id, e.last_active) for e in rows] == [
        ("queued", 500.0), ("b", stamp), ("a", stamp), ("z", stamp), ("invalid", None),
    ]
    assert rows[0].session.system_prompt is None
