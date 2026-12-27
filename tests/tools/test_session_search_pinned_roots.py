"""Many search hits in one lineage must not reload its parents per hit."""

import json
from collections import Counter
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agent.inline_tool_executors import INLINE_TOOL_EXECUTORS, InlineToolContext
from persistence.conversation.sessions import NewSession, SessionLineageKind
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_seed import seed_messages, seed_session


@pytest.mark.parametrize("focused", [False, True])
def test_repeated_hits_bound_parent_reads_and_still_hide_live_context(tmp_path, focused):
    with open_persistence(profile_scope(home=tmp_path), eager=True) as db:
        seed_session(db, "parent", "cli")
        seed_session(db, "leaf", "cli", parent_session_id="parent")
        db.sessions.end("parent", "compression")
        seed_messages(db, "leaf", *({"role": "user", "content": f"pinnacle row {i}"} for i in range(48)))
        db.sessions.create(NewSession("branch", "cli", parent_session_id="leaf", lineage_kind=SessionLineageKind.BRANCH))
        seed_session(db, "other", "cli")
        caller = "branch" if focused else "other"
        agent = SimpleNamespace(session_id=caller, persistence=db, _get_session_db_for_recall=lambda: db)
        args = {"query": "pinnacle"}
        if focused:
            args["session_id"] = "leaf"

        def search():
            return json.loads(INLINE_TOOL_EXECUTORS["session_search"](agent, args.copy(), InlineToolContext("scan")))

        # Falling back to individual reads when no connection is available must give the same answer.
        with patch.object(raw_holder(db), "_checkout_read_conn", return_value=None):
            expected = search()
        assert expected["success"] and expected["count"] == (0 if focused else 1)
        if focused:
            assert "active context" in expected["message"]
        else:
            assert expected["results"][0]["session_id"] == "leaf"

        reads = Counter()
        real_get = type(db.sessions).get

        def counting(self, sid, *a, **kw):
            reads[sid] += 1
            return real_get(self, sid, *a, **kw)

        with patch.object(type(db.sessions), "get", counting):
            assert search() == expected
        assert reads["parent"] < 10
