"""A CI job plans the whole suite, even when it runs only one slice."""

import json
from pathlib import Path

import pytest

from scripts import run_tests_parallel as runner


def test_slice_uses_one_path_snapshot_for_weights_and_estimates(tmp_path, capsys, monkeypatch):
    files = [tmp_path / f"test_{n}.py" for n in range(8)]
    for path in files:
        path.touch()
    weights = tmp_path / "scripts/run_tests_slice_weights.json"
    weights.parent.mkdir()
    weights.write_text(json.dumps({files[-1].name: 64}), encoding="utf-8")
    seen = []
    original = Path.resolve

    def resolve(path, *args, **kwargs):
        if path == tmp_path or path in files:
            seen.append(path)
        return original(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "resolve", resolve)
        first = runner._slice_files(files, 1, 2, {files[0].name: 100}, tmp_path)
    # The local estimate affects only the message, never which tests run.
    assert first == files[-1:]
    assert capsys.readouterr().out == "Slice 1/2: 1 files (~2s estimated of 114s total)\n"
    assert len(seen) <= len(files) + 1


def test_slice_keeps_original_paths_and_refreshes_symlinks(tmp_path, capsys):
    root = tmp_path / "repo"
    root.mkdir()
    local, outside = root / "actual.py", tmp_path / "outside.py"
    local.touch()
    outside.touch()
    alias = root / "test_alias.py"
    try:
        alias.symlink_to(local)
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1314:
            pytest.skip("Missing Windows symlink creation privilege")
        raise
    sibling = root / "test_b.py"
    sibling.touch()
    estimates = {local.name: 7, str(alias): 11, sibling.name: 3}
    for expected in (7, 11):
        selected = runner._slice_files([sibling, alias], 1, 2, estimates, root)
        assert selected == [alias]
        assert capsys.readouterr().out == f"Slice 1/2: 1 files (~{expected}s estimated of {expected + 3}s total)\n"
        if expected == 7:
            alias.unlink()
            alias.symlink_to(outside)
