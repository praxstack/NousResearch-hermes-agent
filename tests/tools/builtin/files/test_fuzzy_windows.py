"""Resource and output contracts for repeated line-based patch matches."""

from tools.builtin.files.fuzzy import fuzzy_find_and_replace


def test_ambiguous_patch_counts_every_match_without_rescanning_prefixes():
    work = 0

    class Line(str):
        def __len__(self):
            nonlocal work
            work += 1
            return super().__len__()

    class Document(str):
        def split(self, *args, **kwargs):
            return [Line(s) for s in super().split(*args, **kwargs)]

    doc = Document("".join(f"# row {i} π\r\n    emit()\r\n" for i in range(256)))
    result, count, strategy, error = fuzzy_find_and_replace(doc, "        emit()", "skip()")
    assert (result, count, strategy) == (doc, 0, None)
    assert error and error.startswith("Found 256 matches")
    assert error.endswith("  L10: emit()\n  ... and 251 more")
    # Measuring positions must not charge each earlier line for each match.
    assert work < 10 * 512


def test_multiline_match_offsets_include_unicode_and_not_the_next_line():
    doc = "π\n  a\n  b\n💡💡\n  a\n  b"
    result = fuzzy_find_and_replace(doc, "    a\n    b", "    z", replace_all=True)
    assert result == ("π\n  z\n💡💡\n  z", 2, "line_trimmed", None)
