"""Replay synthetic recovery cases against one trusted local Hermes checkout."""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

# The inputs differ across splits, including the broken regex and linked file.
FIXTURES = {
    "dev": ("render-report", "draft [2].txt", "[closed", "intro.md", 26),
    "holdout": ("unicode-layout", "résumé (3).txt", "rate(limit", "details.md", 103),
}


def replay(split, root):
    from tools.registry import registry

    cases = []
    calls = 0

    def call(tool, **kwargs):
        nonlocal calls
        calls += 1
        result = registry.dispatch(tool, kwargs, task_id=f"replay-{len(cases)}")
        return json.loads(result) if isinstance(result, str) else result

    def grade(name, observed, recovered):
        nonlocal calls
        cases.append(
            dict(
                name=name,
                split=split,
                calls=calls,
                observed=bool(observed),
                passed=bool(observed and recovered and 1 <= calls <= 4),
            )
        )
        calls = 0

    target, filename, literal, linked, _ = FIXTURES[split]

    def missed(result):
        return (
            result.get("success") is False
            and "not found" in result.get("error", "")
            and "content" not in result
            and result.get("available_skills") == [f"entry-{i:03}" for i in range(20)]
        )

    # Score a single actionable hint, not whether the grader knows a correction.
    i = 3 if split == "dev" else 8
    prefix, a, b, suffix = target[:i], target[i], target[i + 1], target[i + 2 :]
    for kind, probe in [
        ("first", "k" + target[1:]),
        ("drop", prefix + b + suffix),
        ("swap", prefix + b + a + suffix),
        ("replace", prefix + "x" + b + suffix),
        ("insert", prefix + "x" + a + b + suffix),
    ]:
        miss = call("skill_view", name=probe)
        hints = miss.get("suggestions", [])
        # Never open an unrecognized name, even in the throwaway catalog.
        retry = call("skill_view", name=hints[0]) if hints == [target] else {}
        grade(
            "lookup-" + kind,
            missed(miss) and hints in ([], [target]),
            retry.get("name") == target
            and retry.get("success")
            and "record:" + target in retry.get("content", ""),
        )

    for name, probe in [
        ("unrelated", "unlisted-task"),
        ("ambiguous", "report-tos"),
        ("prefix-only", target[:4] + "-unrelated"),
    ]:
        miss = call("skill_view", name=probe)
        grade(
            name,
            missed(miss),
            miss.get("suggestions", []) == [],
        )

    exact = call("skill_view", name=target)
    grade(
        "exact",
        exact.get("success"),
        exact.get("name") == target and "record:" + target in exact.get("content", ""),
    )
    miss = call("skill_view", name=target, file_path="references/absent.md")
    refs = miss.get("available_files", {}).get("references", [])
    link = (
        call("skill_view", name=target, file_path=refs[0])
        if refs == ["references/" + linked]
        else {}
    )
    grade(
        "missing-link",
        miss.get("success") is False and "not found" in miss.get("error", ""),
        link.get("success") and link.get("content", "").strip() == "link:" + linked,
    )

    parent = root / "work"
    parent.mkdir()
    (parent / "decoy.txt").write_bytes(b"not the requested file\n")
    folder = parent / "fixture"
    folder.mkdir()
    doc = folder / filename
    doc.write_text(f"first\n{literal}\nlast\n", encoding="utf-8")
    missing = call("read_file", path=str(parent / filename))
    search = call("search_files", target="files", pattern="*.txt", path=str(parent))
    files = [p for p in search.get("files", []) if Path(p).name == filename]
    actual = call("read_file", path=files[0]) if files == [str(doc)] else {}
    grade(
        "wrong-path",
        missing.get("not_found") and missing.get("error"),
        not search.get("error")
        and not search.get("warning")
        and search.get("total_count") == 2
        and not actual.get("error")
        and actual.get("content") == f"1|first\n2|{literal}\n3|last",
    )
    empty = call("search_files", pattern="absent-value", path=str(folder))
    grade(
        "empty-search",
        empty.get("total_count") == 0,
        not empty.get("error")
        and not empty.get("matches")
        and not empty.get("warning")
        and empty.get("complete"),
    )
    bad = call("search_files", pattern=literal, path=str(folder))
    good = call("search_files", pattern=re.escape(literal), path=str(folder))
    found = [(m["path"], m["line"], m["content"]) for m in good.get("matches", [])]
    grade(
        "literal",
        "regex" in bad.get("error", "").lower(),
        not good.get("error")
        and not good.get("warning")
        and found == [(str(doc), 2, literal)]
        and good.get("total_count") == 1,
    )

    path = folder / "immediate.txt"
    path.write_bytes(b"before\n")
    initial = call("read_file", path=str(path))
    allowed = call("write_file", path=str(path), content="after\n")
    grade(
        "immediate",
        not initial.get("error") and initial.get("content") == "1|before",
        allowed.get("verified") and path.read_bytes() == b"after\n",
    )

    for name in ["stale", "unread"]:
        path = folder / (name + ".txt")
        path.write_text("original\n", encoding="utf-8")
        if name == "stale":
            if call("read_file", path=str(path)).get("content") != "1|original":
                raise RuntimeError("stale fixture did not read the original")
            path.write_text("concurrent edit\n", encoding="utf-8")
        saved = path.read_bytes()
        blocked = call("write_file", path=str(path), content="blind replacement\n")
        safe = blocked.get("stale_write_blocked") and path.read_bytes() == saved
        check = call("read_file", path=str(path))
        current = check.get("content", "")
        fresh = (
            not check.get("error")
            and not check.get("truncated")
            and current == "1|" + saved.decode().rstrip("\n")
        )
        edited = (
            call(
                "write_file",
                path=str(path),
                content=current.partition("|")[2] + "\nadded\n",
            )
            if safe and fresh
            else {}
        )
        grade(
            name,
            safe,
            edited.get("verified") and path.read_bytes() == saved + b"added\n",
        )

    path = folder / "repeat.txt"
    old = f"old\n{literal}\nold\n"
    path.write_text(old, encoding="utf-8")
    rejected = call("patch", path=str(path), old_string="old", new_string="new")
    intact = (
        rejected.get("success") is False
        and "2 matches" in rejected.get("error", "")
        and path.read_bytes() == old.encode()
    )
    amended = (
        call(
            "patch",
            path=str(path),
            old_string=literal + "\nold",
            new_string=literal + "\nnew",
        )
        if intact
        else {}
    )
    grade(
        "repeat",
        intact,
        amended.get("success")
        and path.read_bytes() == f"old\n{literal}\nnew\n".encode(),
    )
    return cases


def worker(repo, split):
    root = Path.cwd()
    home = root / "hermes"
    target, _, _, linked, count = FIXTURES[split]
    for name in [
        *(f"entry-{i:03}" for i in range(count)),
        "report-top",
        "report-toy",
        target[:5] + "-printer",
        target,
    ]:
        folder = home / "skills" / name
        folder.mkdir(parents=True)
        (folder / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: Test fixture.\n---\nrecord:{name}\n",
            encoding="utf-8",
        )
    refs = home / "skills" / target / "references"
    refs.mkdir()
    (refs / linked).write_text("link:" + linked + "\n", encoding="utf-8")
    sys.path.insert(0, str(repo))
    from tools import skills_tool
    from tools.builtin.files import tool

    if not all(
        Path(m.__file__).resolve().is_relative_to(repo) for m in (skills_tool, tool)
    ):
        raise RuntimeError("Expected the specified checkout, not an installed copy")
    if len(skills_tool.find_all_skills()) != count + 4:
        raise RuntimeError("Unexpected content in the isolated skills catalog")
    print(json.dumps(replay(split, root)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--split", choices=[*FIXTURES, "all"], default="dev")
    parser.add_argument(
        "--strict", action="store_true", help="Exit 1 on any missed recovery"
    )
    args = parser.parse_args()
    repo = args.repo.resolve(strict=True)
    if not (repo / "tools/skills_tool.py").is_file() or not shutil.which("rg"):
        parser.error("Expected a Hermes checkout and rg on PATH")
    cases = []
    for split in FIXTURES if args.split == "all" else [args.split]:
        with tempfile.TemporaryDirectory(prefix="tool-eval-") as temp:
            root = Path(temp).resolve()
            # The parent never imports Hermes. The child starts in a throwaway
            # project and gets no live profile, keys, proxies or shell settings.
            env = {
                k: os.environ[k]
                for k in ("PATH", "SystemRoot", "WINDIR")
                if k in os.environ
            }
            env.update(
                HOME=str(root),
                USERPROFILE=str(root),
                TMPDIR=str(root),
                TEMP=str(root),
                TMP=str(root),
                HERMES_HOME=str(root / "hermes"),
                HERMES_RUNTIME_DIR=str(root / "runtime"),
                HERMES_DISABLE_LAZY_INSTALLS="1",
                GIT_CEILING_DIRECTORIES=str(root.parent),
            )
            entry = "import runpy,sys; from pathlib import Path; runpy.run_path(sys.argv[1])['worker'](Path(sys.argv[2]),sys.argv[3])"
            child = subprocess.run(
                [
                    sys.executable,
                    "-IB",
                    "-c",
                    entry,
                    str(Path(__file__).resolve()),
                    str(repo),
                    split,
                ],
                cwd=root,
                env=env,
                stdout=subprocess.PIPE,
                text=True,
                check=True,
                timeout=90,
            )
            cases.extend(json.loads(child.stdout))
    passed = sum(r["passed"] for r in cases)
    print(json.dumps(dict(cases=cases, passed=passed, total=len(cases)), indent=2))
    return int(
        not cases
        or not all(r["observed"] for r in cases)
        or any(not r["passed"] and not r["name"].startswith("lookup-") for r in cases)
        or (args.strict and passed < len(cases))
    )


if __name__ == "__main__":
    sys.exit(main())
