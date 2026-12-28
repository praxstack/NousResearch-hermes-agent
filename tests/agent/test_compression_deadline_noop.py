"""A cooperative deadline exit can reach the host before its wait expires."""

import threading
import time

import pytest

from agent.conversation_compression import (
    CompressionCommitFence,
    run_compress_context_with_progress_timeout,
)


@pytest.mark.parametrize(
    "expired, same_history, prompt, expected",
    [
        (True, True, "", "prior"),
        (True, True, "worker", "worker"),
        (True, False, "", ""),
        (False, True, "", ""),
    ],
)
def test_cooperative_exit_preserves_prior_prompt_only_on_deadline_noop(
    expired, same_history, prompt, expected
):
    waiting = threading.Event()
    history = [{"role": "user", "content": "before"}]
    snapshot = history if same_history else list(history)
    prompt_reads = []

    class WaitFence(CompressionCommitFence):
        def seconds_since_progress(self):
            # Let the worker settle after the host samples its budget, without a sleep.
            waiting.set()
            return super().seconds_since_progress()

    def worker(fence):
        assert waiting.wait(timeout=5)
        if expired:
            fence.cap_deadline_monotonic(time.monotonic())
        return snapshot, prompt

    def prior_prompt():
        prompt_reads.append(True)
        return "prior"

    result, returned_prompt = run_compress_context_with_progress_timeout(
        worker=worker, fence=WaitFence(), messages=history, system_prompt_fallback=prior_prompt,
        idle_timeout_seconds=30.0, total_ceiling_seconds=30.0, stall_fallback=False,
    )
    assert result is snapshot
    assert returned_prompt == expected
    assert len(prompt_reads) == (1 if expected == "prior" else 0)


def test_discarded_stall_retry_does_not_build_the_fallback_prompt(monkeypatch):
    monkeypatch.setattr(
        "agent.conversation_compression.resolve_compression_fallback_route",
        lambda: {"label": "backup", "model": "stub"},
    )
    events = []
    history = [{"role": "user", "content": "before"}]

    def timeout(fence):
        events.append("attempt")
        raise TimeoutError

    def prior_prompt():
        events.append("resolve")
        return "prior"

    result, prompt = run_compress_context_with_progress_timeout(
        worker=timeout, new_fence=CompressionCommitFence, messages=history,
        system_prompt_fallback=prior_prompt, idle_timeout_seconds=30.0, total_ceiling_seconds=30.0,
        on_timeout=lambda *_: events.append("timeout"),
    )
    assert result is history
    assert prompt == "prior"
    assert events == ["attempt", "attempt", "timeout", "resolve"]
