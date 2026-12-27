"""A missing per-file report does not turn batch totals into per-file totals."""

from types import SimpleNamespace

import pytest

from scripts import run_tests_parallel as runner
from scripts import run_tests_pooled as pooled


@pytest.mark.parametrize("rc,retries,strict", [(1, 0, False), (2, 2, True), (124, 2, False)])
def test_failed_pool_preserves_every_suspect_but_counts_tests_once(tmp_path, monkeypatch, rc, retries, strict):
    files = [tmp_path / "tests" / f"test_{i}.py" for i in range(6)]
    output = "traceback\n3 failed, 5 passed, 2 skipped, 1 error in 0.3s\n"
    args = SimpleNamespace(batch_size=3, jobs=1, file_timeout=60, file_retries=retries, strict_pooled=strict)
    monkeypatch.setattr(pooled, "plan_pooled_batches", lambda *a, **kw: ([], [files[:3], files[3:]]))
    monkeypatch.setattr(pooled, "_run_one_batch", lambda _, batch, *a: (batch, rc, output, {}, 0.3))
    rows = []
    pooled.execute_pooled_work(runner, files, args, [], tmp_path, lambda *row: rows.append(row))

    # Two separate invocations can have byte-identical tracebacks.
    assert sorted(row[0] for row in rows) == files
    assert all(row[1:3] == (rc, output) for row in rows)
    for field, expected in {"failed": 6, "passed": 10, "skipped": 4, "errors": 2}.items():
        assert sum(row[3].get(field, 0) for row in rows) == expected
    assert sum(row[3].get("crashed", 0) for row in rows) == (6 if rc == 124 else 0)


def test_no_report_does_not_blame_an_individual_file(tmp_path, capsys):
    files = [tmp_path / "test_one.py", tmp_path / "test_two.py"]
    rows = pooled._handle_failed_batch_files(
        runner, files, 1, "1 failed in 0.5s", {}, 0.5, [], tmp_path,
        SimpleNamespace(file_retries=0), {}, False,
    )
    runner._print_failure_report([(r.file, r.output, r.summary) for r in rows], tmp_path)
    report = capsys.readouterr().out
    assert all(path.name in report for path in files)
    assert "(1 test failed)" not in report
    assert "batch" in report.lower()
