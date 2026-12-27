"""Work bounds for the integration filter used by the native OS lanes."""

import ast

from scripts.ci.list_os_marked_tests import module_marked_integration


def test_only_possible_exclusions_require_a_whole_tree_walk(monkeypatch):
    """Looking for rebindings is unnecessary until a module might be dropped."""
    visited = []
    walk = ast.walk

    def record(tree):
        visited.append(tree)
        return walk(tree)

    with monkeypatch.context() as patch:
        patch.setattr(ast, "walk", record)
        plain = module_marked_integration("def test_example(): pass")
        other = module_marked_integration("pytestmark = pytest.mark.slow")
    assert not plain and not other
    assert not visited


def test_rebinding_inside_function_still_prevents_exclusion():
    assignment = "pytestmark = pytest.mark.integration\n"
    assert module_marked_integration(assignment)
    assert not module_marked_integration(assignment + "def change():\n    pytestmark.clear()\n")
