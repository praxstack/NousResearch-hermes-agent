"""One failed pooled process can supply the same transcript for many files."""

from scripts import run_tests_parallel as runner


def test_shared_output_is_printed_once_but_every_file_keeps_its_diagnosis(tmp_path, capsys):
    first = tmp_path / "test_first.py"
    other = tmp_path / "test_other.py"
    last = tmp_path / "test_last.py"
    transcript = "worker timed out\n" + "partial result\n" * 20
    # Workers can finish out of order. The reference must name the first file
    # with this transcript, not the most recent failure.
    runner._print_failure_report(
        [
            (first, transcript, {"crashed": 1}),
            (other, "separate failure", {"failed": 2}),
            (last, transcript, {"crashed": 1}),
        ],
        tmp_path,
    )
    report = capsys.readouterr().out
    assert report.count(transcript) == 1
    assert f"--- {first.name} ---\n{transcript}" in report
    assert f"--- {last.name} ---\n(same output as {first.name})" in report
    assert f"--- {other.name} ---\nseparate failure" in report
    for path in (first, last):
        assert f"{path.name}  worker timed out" in report
    assert f"{other.name}  (2 tests failed)" in report


def test_separate_outputs_that_end_the_same_keep_both_traces(tmp_path, capsys):
    tail = "shared detail\n" * 40
    runner._print_failure_report(
        [(tmp_path / f"test_{i}.py", f"origin {i}\n{tail}", {"errors": 1}) for i in (1, 2)],
        tmp_path,
    )
    report = capsys.readouterr().out
    for i in (1, 2):
        assert f"--- test_{i}.py ---\norigin {i}\n{tail}" in report
        assert f"test_{i}.py  (0 passed, 1 error)" in report
