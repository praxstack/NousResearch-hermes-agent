"""A CLI status lookup only needs to search for a competing key when its name matters."""

import pytest

from hermes_cli import plugins_cmd


def test_unreferenced_manifest_name_does_not_require_discovery(monkeypatch):
    def unexpected():
        pytest.fail("an unrelated activation should not scan every plugin")

    monkeypatch.setattr(plugins_cmd, "_discover_all_plugins", unexpected)
    status = plugins_cmd._plugin_status
    assert status("alias", {"team/tool"}, {"other"}, key="team/tool") == "enabled"
    assert status("alias", set(), {"team/tool"}, key="team/tool") == "disabled"
    assert status("alias", {"other"}, set(), key="team/tool") == "not enabled"


def test_nested_name_loses_to_an_exact_key_in_each_activation_list(monkeypatch):
    entries = []
    monkeypatch.setattr(plugins_cmd, "_discover_all_plugins", lambda: entries)
    status = plugins_cmd._plugin_status
    assert status("alias", {"alias"}, set(), key="team/tool") == "enabled"
    assert status("alias", {"team/tool"}, {"alias"}, key="team/tool") == "disabled"
    assert status("alias", set(), set(), key="team/tool", active={"alias"}) == "enabled"
    entries.append(("alias", "1", "", "user", None, "alias"))
    assert status("alias", {"alias"}, set(), key="team/tool") == "not enabled"
    assert status("alias", {"team/tool"}, {"alias"}, key="team/tool") == "enabled"
    assert status("alias", set(), set(), key="team/tool", active={"alias"}) == "not enabled"
