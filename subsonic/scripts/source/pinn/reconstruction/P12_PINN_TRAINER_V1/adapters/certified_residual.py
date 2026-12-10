"""Hash-pinned loader for the certified P1/P2 residual module."""
from __future__ import annotations
import hashlib, importlib.util
from pathlib import Path

EXPECTED="fe2de0e535fe47a4b122c23694b202f627eb3f51ed87732decf426906073b588"
PUB=Path(__file__).resolve().parents[5]
SOURCE=PUB/'src/pinn/p1_p2_partial_snapshot/src/physics/kh_subsonic_residual.py'
if not SOURCE.is_file(): raise ImportError(f"certified residual missing: {SOURCE}")
got=hashlib.sha256(SOURCE.read_bytes()).hexdigest()
if got!=EXPECTED: raise ImportError(f"certified residual SHA mismatch: {got}")
spec=importlib.util.spec_from_file_location('_p12_certified_residual',SOURCE)
if spec is None or spec.loader is None: raise ImportError(f"cannot load {SOURCE}")
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
for name in dir(module):
    if not name.startswith('_'): globals()[name]=getattr(module,name)
CERTIFIED_SOURCE_SHA256=got
