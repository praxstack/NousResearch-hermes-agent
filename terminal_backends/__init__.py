"""Hermes execution environment backends: one BaseEnvironment ABC for running shell commands
in a specific context (local, Docker, SSH, Modal direct/Nous-managed, Daytona, Vercel Sandbox;
plugin backends register through ``agent.terminal_env_registry``). ``terminal_tool._create_environment``
selects the backend from TERMINAL_ENV."""

from importlib import import_module as _import_module
from typing import TYPE_CHECKING as _TYPE_CHECKING

from hermes_agent.compat.loaded_modules import rebind_loaded_modules

rebind_loaded_modules(__name__)

__all__ = ["BaseEnvironment"]

# CLI parser construction needs only config. Importing the ABC also loads the
# terminal SDK and triggers model-provider discovery via output formatting.
if _TYPE_CHECKING:
    from . import environment as environment
    from .environment import BaseEnvironment as BaseEnvironment
else:
    def __getattr__(name: str) -> object:
        if name not in ("BaseEnvironment", "environment"):
            raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
        # A from-list lookup on this package would re-enter __getattr__.
        module = _import_module("terminal_backends.environment")
        if name == "environment":
            return module
        globals()[name] = module.BaseEnvironment
        return module.BaseEnvironment


def __dir__() -> list[str]:
    return sorted(globals().keys() | {"BaseEnvironment", "environment"})
