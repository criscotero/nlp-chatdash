from __future__ import annotations
from pathlib import Path
import json, time
from typing import Dict, Any
REGISTRY_NAME = "ingest_registry.json"
def load_registry(artifacts_dir: Path) -> Dict[str, Any]:
    p = artifacts_dir / REGISTRY_NAME
    if p.exists():
        try: return json.loads(p.read_text(encoding="utf-8"))
        except Exception: return {"docs": {}}
    return {"docs": {}}
def save_registry(artifacts_dir: Path, reg: Dict[str, Any]) -> None:
    p = artifacts_dir / REGISTRY_NAME
    reg.setdefault("updated_at", int(time.time()))
    p.write_text(json.dumps(reg, indent=2), encoding="utf-8")
def is_known(reg: Dict[str, Any], sha256: str) -> bool:
    return sha256 in reg.get("docs", {})
def register_doc(reg: Dict[str, Any], sha256: str, meta: Dict[str, Any]) -> None:
    reg.setdefault("docs", {})[sha256] = meta
