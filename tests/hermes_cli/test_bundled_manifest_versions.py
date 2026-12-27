"""Repeated discovery must keep the exact version spelling and notice edits."""

import os

import hermes_yaml
from hermes_cli.plugins_manifest import parse_manifest_file


def test_bundled_version_follows_content_without_reparsing_unchanged_text(tmp_path, monkeypatch):
    path = tmp_path / "plugin.yaml"
    text = f"name: sample\nversion: 1.10\ndescription: {tmp_path.name}\n"
    path.write_text(text, encoding="utf-8")
    stamp = path.stat()
    parses = []
    original = hermes_yaml.text_load

    def tracked(document):
        parses.append(document)
        return original(document)

    monkeypatch.setattr(hermes_yaml, "text_load", tracked)
    for _ in range(2):
        assert parse_manifest_file(path, tmp_path, "bundled", "").version == "1.10"
    # Same path, byte count and modification time; a stat-only key would be stale.
    changed = text.replace("1.10", "1.20")
    path.write_text(changed, encoding="utf-8")
    os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    assert parse_manifest_file(path, tmp_path, "bundled", "").version == "1.20"
    assert parses == [text, changed]
