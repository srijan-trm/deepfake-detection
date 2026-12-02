"""Re-export v2 model classes and builders from src/models.py."""

from __future__ import annotations

import importlib.util as _iu
import sys as _sys
from pathlib import Path as _Path

_impl_path = _Path(__file__).resolve().parent.parent / "models.py"
_spec = _iu.spec_from_file_location("src._models_impl", _impl_path)
assert _spec is not None and _spec.loader is not None
_mod = _iu.module_from_spec(_spec)
_sys.modules["src._models_impl"] = _mod
_spec.loader.exec_module(_mod)

for _k, _v in vars(_mod).items():
    if not _k.startswith("__"):
        globals()[_k] = _v
