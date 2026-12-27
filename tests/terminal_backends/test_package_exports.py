"""Exercise cold imports without pytest's preloaded backends or strict move finder."""

import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    "first_import",
    [
        pytest.param(
            """
from terminal_backends.config import _tenv
import terminal_backends as package
assert {'BaseEnvironment', 'environment'} <= set(dir(package))
assert not hasattr(package, 'unknown_backend')
assert 'terminal_backends.environment' not in sys.modules, 'config loaded the backend ABC'
from terminal_backends import *
first = BaseEnvironment
""",
            id="config-then-star",
        ),
        pytest.param("import terminal_backends as tb; first = tb.environment.BaseEnvironment", id="attribute"),
        pytest.param("from terminal_backends.environment import BaseEnvironment as first", id="module"),
        pytest.param("from tools.environments import BaseEnvironment as first", id="legacy-package"),
        pytest.param("from tools.environments.base import BaseEnvironment as first", id="legacy-module"),
    ],
)
def test_backend_class_identity_in_fresh_interpreter(first_import, tmp_path):
    code = f"""
import sys
from hermes_agent.compat import install
install()
{first_import}
import terminal_backends as current
import tools.environments as legacy
from terminal_backends import BaseEnvironment, environment
from terminal_backends.local import LocalEnvironment
from tools.environments import base
from tools.environments.base import BaseEnvironment as old_base

assert current is legacy and environment is base
assert current.__all__ == ['BaseEnvironment']
assert first is BaseEnvironment is current.BaseEnvironment is environment.BaseEnvironment
assert first is old_base is legacy.BaseEnvironment
assert issubclass(LocalEnvironment, first)
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", code],
        cwd=Path(__file__).resolve().parents[2],
        env={
            **os.environ,
            "HOME": str(tmp_path),
            "HERMES_HOME": str(tmp_path / ".hermes"),
            "HERMES_RUNTIME_DIR": str(tmp_path / "runtime"),
            "HERMES_DISABLE_LAZY_INSTALLS": "1",
        },
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr