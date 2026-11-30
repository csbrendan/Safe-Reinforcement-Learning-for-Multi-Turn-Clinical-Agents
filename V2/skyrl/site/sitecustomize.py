"""Loaded automatically by every Python process whose PYTHONPATH includes V2/skyrl/site (run_skyrl.sh adds it only
when ADAPTER_ONLY_CKPT=1, MISMATCH_METRICS=1 or SYNC_CHECK=1). Installs the opt-in V2 patches (adapter_ckpt.py,
mismatch_metrics.py, sync_check.py) in Ray workers, then
chains to any other sitecustomize further down sys.path so we never shadow one."""
import importlib.machinery
import importlib.util
import os
import sys

_here = os.path.dirname(os.path.abspath(__file__))
if os.environ.get("V2_ADAPTER_ONLY_CKPT") == "1":
    try:
        from V2.skyrl.adapter_ckpt import install_import_hook
        install_import_hook()
    except Exception as e:  # never break interpreter start-up
        print(f"[v2-adapter-ckpt] hook NOT installed: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
if os.environ.get("V2_MISMATCH_METRICS") == "1":
    try:
        from V2.skyrl.mismatch_metrics import install_import_hooks
        install_import_hooks()
    except Exception as e:
        print(f"[v2-mismatch-metrics] hook NOT installed: {type(e).__name__}: {e}", file=sys.stderr, flush=True)

if os.environ.get("V2_SYNC_CHECK") == "1":
    try:
        from V2.skyrl.sync_check import install_import_hooks as _sync_hooks
        _sync_hooks()
    except Exception as e:
        print(f"[v2-sync-check] hook NOT installed: {type(e).__name__}: {e}", file=sys.stderr, flush=True)

_rest = [p for p in sys.path if os.path.abspath(p or ".") != _here]
_spec = importlib.machinery.PathFinder.find_spec("sitecustomize", _rest)
if _spec is not None and _spec.origin and os.path.dirname(os.path.abspath(_spec.origin)) != _here:
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
