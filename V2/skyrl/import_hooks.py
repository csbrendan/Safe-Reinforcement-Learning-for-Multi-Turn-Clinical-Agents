"""Run a function on a module right after it is first imported, or immediately if it already is. Lets V2 patches
reach SkyRL's Ray worker processes via V2/skyrl/site/sitecustomize.py without forking SkyRL."""
from __future__ import annotations

import importlib.abc
import importlib.util
import sys
from typing import Callable

_PENDING: dict[str, list[Callable]] = {}


class _V2PostImportFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        fns = _PENDING.pop(name, None)
        if not fns:
            return None
        spec = importlib.util.find_spec(name)  # this finder no longer matches `name`, so no recursion
        if spec is None or spec.loader is None:
            return spec
        orig_exec = spec.loader.exec_module

        def exec_module(module):
            orig_exec(module)
            for fn in fns:
                fn(module)
        spec.loader.exec_module = exec_module
        return spec


_FINDER = _V2PostImportFinder()


def on_import(name: str, fn: Callable) -> None:
    if name in sys.modules:
        fn(sys.modules[name])
        return
    _PENDING.setdefault(name, []).append(fn)
    if _FINDER not in sys.meta_path:
        sys.meta_path.insert(0, _FINDER)
