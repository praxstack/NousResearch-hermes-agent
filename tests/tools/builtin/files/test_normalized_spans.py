"""Original patch boundaries after whitespace collapse or Unicode expansion."""

import tracemalloc

import pytest

from tools.builtin.files.fuzzy import (
    _strategy_unicode_normalized,
    _strategy_whitespace_normalized,
    fuzzy_find_and_replace,
)


@pytest.mark.parametrize("strategy, original, pattern, spans", [
    # A space-ending match consumes the rest of an internal run, but the
    # adjacent start still belongs just after the run's first literal space.
    (_strategy_whitespace_normalized, "a  b  a  b  !", "a b ", [(0, 6), (5, 12)]),
    (_strategy_whitespace_normalized, "x\t \talpha\tbeta\t   ", "alpha beta ", [(3, 16)]),
    (_strategy_whitespace_normalized, "x\t\talpha\tbeta\t\t", "alpha beta ", [(3, 15)]),
    # An end inside an expansion rounds up; a start inside one is discarded.
    (_strategy_unicode_normalized, "……", "..", [(0, 1)]),
    (_strategy_unicode_normalized, "…—…", ".", [(0, 1), (2, 3)]),
    # The line-trimmed fallback can return overlapping windows.
    (_strategy_unicode_normalized, "  …\n …\n  …", "...\n...", [(0, 6), (4, 10)]),
])
def test_normalized_matches_keep_original_boundaries(strategy, original, pattern, spans):
    assert strategy(original, pattern) == spans


@pytest.mark.parametrize("target, pattern, strategy", [
    ("target\t  = 12", "target = 12", "whitespace_normalized"),
    ("target = ‘old’…", "target = 'old'...", "unicode_normalized"),
])
def test_single_normalized_edit_uses_bounded_scratch_space(target, pattern, strategy):
    prefix = "x" * 65536 + "\r\n"
    content = prefix + target
    fuzzy_find_and_replace(target, pattern, "changed")  # Warm lazy imports before measuring.
    tracemalloc.start()
    try:
        result = fuzzy_find_and_replace(content, pattern, "changed", keep_line_endings=True)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert result == (prefix + "changed", 1, strategy, None)
    # Generous room for normalized text and replacement copies, not a table
    # of Python objects per character in the untouched 64 KiB prefix.
    assert peak < 2 * 1024 * 1024
