"""Bound the work of deep reads even inside the first native buffer."""

import hashlib

import pytest

from terminal_backends.local import LocalEnvironment
from tools.builtin.files import operations


@pytest.mark.platforms("posix")
def test_middle_page_does_not_scan_every_earlier_line(tmp_path, monkeypatch):
    body = b"skip\n" * 120_000 + b"page\nnext\nend"
    path = tmp_path / "rows.txt"
    path.write_bytes(body)
    probes = 0

    class MeasuredBytes(bytes):
        def find(self, *args):
            nonlocal probes
            probes += 1
            return super().find(*args)

    chunks = operations.page_chunks

    def measured_chunks(*args):
        for prefix, data in chunks(*args):
            yield prefix, MeasuredBytes(data)

    monkeypatch.setattr(operations, "page_chunks", measured_chunks)
    env = LocalEnvironment(cwd=str(tmp_path))
    try:
        result = operations.ShellFileOperations(env, cwd=str(tmp_path)).read_file(str(path), 120_001, 2)
    finally:
        env.cleanup()
    assert result.content == "120001|page\n120002|next"
    assert result.total_lines == 120_003 and result.truncated
    assert result._snapshot[-1] == hashlib.sha256(body).digest()
    assert probes < 10_000
