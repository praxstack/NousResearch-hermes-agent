"""An exact bulk patch must not copy the whole document once per match."""

import pytest

from tools.builtin.files.fuzzy import fuzzy_find_and_replace


@pytest.mark.parametrize("write", [False, True])
def test_bulk_patch_bounds_sliced_text_and_preserves_mixed_endings(write):
    copied = 0

    class Document(str):
        def __getitem__(self, index):
            nonlocal copied
            result = super().__getitem__(index)
            if isinstance(index, slice):
                copied += len(result)
                return Document(result)
            return result

        def __add__(self, other):
            return Document(super().__add__(other))

    source = "π(): ticktick\r\nnext: tick\n" * 256
    result = fuzzy_find_and_replace(
        Document(source), "tick", "go", replace_all=True, keep_line_endings=write
    )
    assert result == ("π(): gogo\r\nnext: go\n" * 256, 768, "exact", None)
    assert copied < 10 * len(source)


def test_exact_bulk_multiline_replacement_keeps_each_local_ending():
    result = fuzzy_find_and_replace(
        "first\r\nfirst\n", "first", "one\ntwo", replace_all=True, keep_line_endings=True
    )
    assert result == ("one\r\ntwo\r\none\ntwo\n", 2, "exact", None)
