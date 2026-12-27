"""Local macOS directory ordering must not spawn stat per search hit."""

import json
import os

import pytest

from terminal_backends.local import LocalEnvironment
from tools.builtin.files import tool
from tools.builtin.files.operations import ShellFileOperations


@pytest.mark.platforms("macos")
def test_directory_page_batches_metadata_without_losing_file_ties(tmp_path, monkeypatch):
    # Count real stat invocations rather than timing the search on a busy CI host.
    shim = tmp_path / "stat"
    shim.write_text('#!/bin/sh\necho call >> "$0.log"\nexec /usr/bin/stat "$@"\n')
    shim.chmod(0o700)
    ops = ShellFileOperations(LocalEnvironment(cwd=str(tmp_path)))
    if not ops.shell.has_command("rg"):
        pytest.skip("the directory supplement requires rg")
    assert ops.shell.run('export PATH="$PWD:$PATH"').exit_code == 0
    monkeypatch.setattr(tool, "_get_file_ops", lambda task_id: ops)
    for i in range(32):
        directory = tmp_path / f"pkg-{i}"
        directory.mkdir()
        os.utime(directory, (1_700_000_000 + i,) * 2)
    file = tmp_path / "pkg-a 'quoted' file"
    file.touch()
    os.utime(file, (1_700_000_031,) * 2)

    query = {"path": str(tmp_path), "pattern": "pkg-*", "target": "files", "limit": 3}
    page = json.loads(tool.registry.dispatch("search_files", query, task_id="directory-page"))
    assert page["files"] == [str(file), str(tmp_path / "pkg-31"), str(tmp_path / "pkg-30")]
    assert page["truncated"]
    assert len((tmp_path / "stat.log").read_text().splitlines()) < 8


@pytest.mark.platforms("macos")
def test_missing_path_does_not_shift_mtimes_or_split_names(tmp_path):
    ops = ShellFileOperations(LocalEnvironment(cwd=str(tmp_path)))
    newer = "new\nline"
    older = "odd ' \\ $name"
    for name, seconds in [(older, 1_700_000_001), (newer, 1_700_000_002)]:
        (tmp_path / name).mkdir()
        os.utime(tmp_path / name, (seconds,) * 2)
    paths = [older, "gone", newer, "also gone"]
    assert ops.searcher._sort_paths_by_mtime(paths) == [newer, older, "gone", "also gone"]
