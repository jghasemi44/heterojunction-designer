"""Persistent store for fetched materials, so online databases are queried once, not every time.

Location: ``$HJD_DATA_DIR`` if set, else ``%LOCALAPPDATA%\\heterojunction-designer`` on Windows,
``~/.local/share/heterojunction-designer`` elsewhere. Each fetch is saved as
``fetched/<source>_<hash>.csv`` plus an entry in ``index.json`` (source, parameters, timestamp,
number of materials). The hash covers the *query parameters* only - **API keys are never stored**.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

COLUMNS = ["formula", "cb_ev", "vb_ev", "fermi_ev", "family", "source", "cost", "toxicity", "stability"]


def data_dir() -> Path:
    env = os.environ.get("HJD_DATA_DIR")
    if env:
        base = Path(env)
    elif os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local"))) / "heterojunction-designer"
    else:
        base = Path.home() / ".local" / "share" / "heterojunction-designer"
    (base / "fetched").mkdir(parents=True, exist_ok=True)
    return base


def _index_path() -> Path:
    return data_dir() / "index.json"


def load_index() -> Dict[str, dict]:
    try:
        return json.loads(_index_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _save_index(idx: Dict[str, dict]) -> None:
    _index_path().write_text(json.dumps(idx, indent=1), encoding="utf-8")


def cache_key(source: str, params: dict) -> str:
    clean = {k: v for k, v in sorted(params.items()) if k not in ("key", "api_key", "timeout")}
    return f"{source}_{hashlib.sha1(json.dumps(clean, sort_keys=True, default=str).encode()).hexdigest()[:10]}"


def save_fetch(source: str, params: dict, frame: pd.DataFrame) -> str:
    key = cache_key(source, params)
    rel = f"fetched/{key}.csv"
    frame.reindex(columns=COLUMNS).to_csv(data_dir() / rel, index=False)
    idx = load_index()
    idx[key] = {"source": source, "file": rel, "n": int(len(frame)), "fetched_at": time.time(),
                "params": {k: v for k, v in params.items() if k not in ("key", "api_key", "timeout")}}
    _save_index(idx)
    return key


def load_fetch(source: str, params: dict, max_age_days: float = 30.0) -> Optional[Tuple[pd.DataFrame, dict]]:
    key = cache_key(source, params)
    meta = load_index().get(key)
    if not meta:
        return None
    if max_age_days is not None and (time.time() - meta["fetched_at"]) > max_age_days * 86400:
        return None
    try:
        return pd.read_csv(data_dir() / meta["file"]), meta
    except (OSError, ValueError):
        return None


def load_all_saved() -> pd.DataFrame:
    """Every saved fetch, concatenated (first occurrence of a formula wins)."""
    frames: List[pd.DataFrame] = []
    for meta in load_index().values():
        try:
            frames.append(pd.read_csv(data_dir() / meta["file"]))
        except (OSError, ValueError):
            continue
    if not frames:
        return pd.DataFrame(columns=COLUMNS)
    return pd.concat(frames, ignore_index=True).drop_duplicates("formula")


def list_saved() -> pd.DataFrame:
    rows = [{"key": k, "source": m["source"], "materials": m["n"],
             "fetched": time.strftime("%Y-%m-%d %H:%M", time.localtime(m["fetched_at"])),
             "parameters": ", ".join(f"{a}={b}" for a, b in m.get("params", {}).items())}
            for k, m in load_index().items()]
    return pd.DataFrame(rows, columns=["key", "source", "materials", "fetched", "parameters"])


def clear_saved(source: Optional[str] = None) -> int:
    idx = load_index()
    drop = [k for k, m in idx.items() if source in (None, m["source"])]
    for k in drop:
        try:
            (data_dir() / idx[k]["file"]).unlink()
        except OSError:
            pass
        idx.pop(k)
    _save_index(idx)
    return len(drop)
