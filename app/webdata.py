"""Cached data shared by the web pages."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st

from heterojunction_designer import MaterialDatabase
from heterojunction_designer import benchmark as B
from heterojunction_designer import partners as P

IN_BROWSER = sys.platform == "emscripten"            # the stlite build: Python runs inside the visitor's browser
BENCHMARK_FILE = Path(__file__).with_name("benchmark_web.json")      # written by build.py
MIN_PAPERS = [1, 2, 3, 5, 10]


@st.cache_resource
def database() -> MaterialDatabase:
    return MaterialDatabase()                        # built-in materials only: nothing a visitor does changes it


def material_names():
    return sorted((m.formula for m in database().materials.values()), key=str.lower)


@st.cache_data(max_entries=24, show_spinner=False)
def search(base: str, partners: tuple, triples: bool, target: Optional[str]):
    return P.find_partners(database(), base, list(partners) or None, target or "all", triples=triples)


def benchmark_key(min_papers: int, photocat: bool) -> str:
    return f"{min_papers}|{int(photocat)}"


def compute_benchmark(min_papers: int, photocat: bool) -> dict:
    """Summary text and judged pairs, as plain JSON types."""
    tab, summ = B.evaluate(B.load_benchmark(), database(), min_papers=min_papers, photocatalysis_only=photocat)
    rows = [] if tab.empty else [
        {"Pair": r["Pair"], "Reported": r["Reported"], "Papers": int(r["Papers"]), "Alignment": r["Alignment"],
         "dEf (eV)": float(r["dEf (H-L) eV"]), "Fermi call": r["Fermi call"], "Rules agree?": B.agreement(r),
         "DOIs": r["DOIs"]} for _, r in tab.iterrows()]
    return {"summary": B.report(tab, summ), "rows": rows}


@st.cache_data(show_spinner=False)
def _stored_benchmark() -> dict:
    try:
        return json.loads(BENCHMARK_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


@st.cache_data(show_spinner=False)
def benchmark_results(min_papers: int, photocat: bool):
    """(summary text, table). The static site ships the results; a local run without them computes (about 10 s)."""
    data = _stored_benchmark().get(benchmark_key(min_papers, photocat)) or compute_benchmark(min_papers, photocat)
    cols = ["Pair", "Reported", "Papers", "Alignment", "dEf (eV)", "Fermi call", "Rules agree?", "DOIs"]
    return data["summary"], pd.DataFrame(data["rows"], columns=cols)
