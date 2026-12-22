"""Which predicted heterojunctions have already been reported? A 'Literature' column for the result tables.

The status of a design comes from, in this order:

1. **curated** entries (``data/known_heterojunctions.csv`` shipped with the program, plus your own
   ``known_heterojunctions.csv`` in the data folder): pairs you or the maintainers know, with a DOI;
2. the **literature check**: a search of OpenAlex + Crossref (optionally Google Scholar) for the design; the result is
   saved in a cache (``reported_cache.json`` in the data folder) so it is never repeated and works offline later.

Statuses: ``experimental (n)`` (at least one paper that mentions every material also uses synthesis / characterisation
words), ``theory only (n)`` (every such paper is computational), ``reported (n)`` (papers found but the title / abstract
gives no cue), ``no paper found`` (searched, none mentions all
materials: a *predicted* design, possibly unexplored) and ``not checked``. This is a text heuristic on titles and
abstracts of the top search results: it can miss papers (synonyms, missing abstracts) and can count a paper that only
mentions the materials. Read the papers (the popup lists the best one) before relying on it.
"""
from __future__ import annotations

import json
import re
import time
from datetime import date
from importlib import resources
from io import StringIO
from typing import Callable, Dict, Iterable, List, Optional, Sequence

import pandas as pd

from . import literature as L
from .store import data_dir

NOT_CHECKED = "not checked"
NONE_FOUND = "no paper found"
EXPERIMENT_WORDS = re.compile(r"synthes|prepar|hydrothermal|solvothermal|fabricat|calcin|deposit|sol-gel|co-?precipitat|grown|"
                              r"xrd|tem\b|sem\b|xps|uv-vis|photocurrent|photocatalytic (activity|performance|degradation)|"
                              r"experiment|as-prepared|nanocomposite", re.I)
THEORY_WORDS = re.compile(r"\bdft\b|density functional|first[- ]principles|theoretical|ab initio|simulation|computational|"
                          r"vasp|hse06|molecular dynamics", re.I)


def pair_key(names: Iterable[str]) -> str:
    """Order- and variant-independent key: 'TiO2 (rutile)' and 'TiO2' are the same material, g-C3N4 = C3N4."""
    return "|".join(sorted(L.search_name(n) for n in names))


# ----------------------------------------------------------------------------------------------- cache
def _cache_path():
    return data_dir() / "reported_cache.json"


def load_cache() -> Dict[str, dict]:
    p = _cache_path()
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    except (OSError, ValueError):
        return {}


def save_cache(c: Dict[str, dict]) -> None:
    _cache_path().write_text(json.dumps(c, indent=1, ensure_ascii=False), encoding="utf-8")


def clear_cache() -> int:
    c = load_cache()
    if _cache_path().exists():
        _cache_path().unlink()
    return len(c)


# --------------------------------------------------------------------------------------------- curated
def load_curated() -> Dict[str, dict]:
    """Curated pairs: columns members (formulas separated by '|' or '+'), kind (experimental / theory), doi, note."""
    out: Dict[str, dict] = {}
    srcs = []
    try:
        srcs.append(resources.files("heterojunction_designer").joinpath("data/known_heterojunctions.csv").read_text(encoding="utf-8"))
    except (OSError, FileNotFoundError):
        pass
    user = data_dir() / "known_heterojunctions.csv"
    if user.exists():
        srcs.append(user.read_text(encoding="utf-8"))
    for txt in srcs:
        lines = [ln for ln in txt.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
        if len(lines) < 2:
            continue
        df = pd.read_csv(StringIO("\n".join(lines)), keep_default_na=False)
        for _, r in df.iterrows():
            names = [x.strip() for x in re.split(r"[|+]", str(r["members"])) if x.strip()]
            if names:
                out[pair_key(names)] = {"kind": str(r.get("kind", "experimental") or "experimental").lower(), "doi": str(r.get("doi", "")),
                                        "note": str(r.get("note", ""))}
    return out


# ---------------------------------------------------------------------------------------- classification
def classify(res: "L.LitResult") -> dict:
    """Reduce a LitResult to the cached record."""
    ex = res.exact
    n_exp = n_th = n_unc = 0
    for p in ex:
        t = p.title + " " + p.abstract
        e, th = bool(EXPERIMENT_WORDS.search(t)), bool(THEORY_WORDS.search(t))
        if e:
            n_exp += 1
        elif th:
            n_th += 1
        else:
            n_unc += 1                                     # no cue in the title / abstract (often no abstract)
    best = max(ex, key=lambda p: p.cited_by) if ex else None
    return {"n_exact": len(ex), "n_experimental": n_exp, "n_theory": n_th, "n_unclear": n_unc, "n_examined": len(res.papers),
            "best_title": best.title if best else "", "best_doi": best.doi if best else "", "best_year": best.year if best else None,
            "best_cited": best.cited_by if best else 0, "date": date.today().isoformat(), "sources": sorted({s for p in res.papers for s in p.sources})}


def status_of(rec: Optional[dict], cur: Optional[dict] = None) -> str:
    if cur:
        return f"curated: {cur['kind']}"
    if not rec:
        return NOT_CHECKED
    if rec["n_exact"] == 0:
        return NONE_FOUND
    if rec["n_experimental"] > 0:
        return f"experimental ({rec['n_exact']})"
    if rec.get("n_unclear", 0) == 0:
        return f"theory only ({rec['n_theory']})"
    return f"reported ({rec['n_exact']})"


def status(names: Sequence[str], cache: Optional[dict] = None, curated: Optional[dict] = None) -> str:
    k = pair_key(names)
    return status_of((cache if cache is not None else load_cache()).get(k), (curated if curated is not None else load_curated()).get(k))


def record(names: Sequence[str], res: "L.LitResult", cache: Optional[dict] = None, save: bool = True) -> dict:
    """Store the result of a literature search for ``names`` (also used by the popup's research-gap search)."""
    c = cache if cache is not None else load_cache()
    rec = classify(res)
    if res.notes and not res.exact:                          # a source failed and nothing was found: unreliable, never cache it
        return rec                                           # (OpenAlex alone often misses papers that only Crossref finds)
    c[pair_key(names)] = rec
    if save:
        save_cache(c)
    return rec


def check_designs(designs: Sequence[Sequence[str]], *, sources=("openalex", "crossref"), rows: int = 30, pause: float = 0.4,
                  refresh: bool = False, max_age_days: float = 365.0, progress: Optional[Callable[[int, int], None]] = None,
                  serpapi_key: Optional[str] = None, mailto: Optional[str] = None, stop: Optional[Callable[[], bool]] = None) -> Dict[str, dict]:
    """Search the literature for each design that is not in the cache yet (or is older than ``max_age_days``)."""
    cache = load_cache()
    todo = []
    seen = set()
    for d in designs:
        k = pair_key(d)
        if k in seen:
            continue
        seen.add(k)
        rec = cache.get(k)
        old = rec is None or refresh or (date.today() - date.fromisoformat(rec.get("date", "2000-01-01"))).days > max_age_days
        if old:
            todo.append(d)
    for i, d in enumerate(todo):
        if stop and stop():
            break
        res = L.search_literature(list(d), None, sources=sources, rows=rows, serpapi_key=serpapi_key, mailto=mailto)
        if res.notes and not res.exact:                      # a source failed and nothing was found: do not cache a false 'none found'
            continue
        record(d, res, cache, save=False)
        if progress:
            progress(i + 1, len(todo))
        if i < len(todo) - 1:
            time.sleep(pause)
        if (i + 1) % 10 == 0:
            save_cache(cache)
    save_cache(cache)
    return cache


# ----------------------------------------------------------------------------------------------- tables
NAME_COLS = ("RP", "BP", "BP1", "BP2", "OP")


def _name_columns(df: pd.DataFrame) -> List[str]:
    cols = [c for c in NAME_COLS if c in df.columns]
    return cols or [c for c in ("Reducing side (H)", "Oxidising side (L)") if c in df.columns]


def annotate(df: Optional[pd.DataFrame], cache: Optional[dict] = None, curated: Optional[dict] = None) -> Optional[pd.DataFrame]:
    """Add the 'Literature' column (status) and 'Papers' (number of papers that mention every material, NaN = not checked),
    right after the name columns. No network access."""
    if df is None or df.empty:
        return df
    cols = _name_columns(df)
    if not cols:
        return df
    cache = cache if cache is not None else load_cache()
    curated = curated if curated is not None else load_curated()
    out = df.drop(columns=[c for c in ("Literature", "Papers") if c in df.columns]).copy()
    lit, pap = [], []
    memo: Dict[tuple, tuple] = {}
    for names in zip(*(out[c].astype(str) for c in cols)):
        v = memo.get(names)
        if v is None:
            k = pair_key(names)
            rec, cur = cache.get(k), curated.get(k)
            v = (status_of(rec, cur), (rec["n_exact"] if rec else float("nan")))
            memo[names] = v
        lit.append(v[0])
        pap.append(v[1])
    pos = out.columns.get_loc(cols[-1]) + 1
    out.insert(pos, "Literature", lit)
    out.insert(pos + 1, "Papers", pap)
    return out


def filter_status(df: pd.DataFrame, wanted: Iterable[str]) -> pd.DataFrame:
    """Keep rows whose 'Literature' status starts with one of ``wanted`` (experimental, theory, no paper, not checked, curated)."""
    w = [x.lower() for x in wanted if x]
    if not w or "Literature" not in df.columns:
        return df
    lit = df["Literature"].astype(str).str.lower()
    mask = pd.Series(False, index=df.index)
    for x in w:
        mask |= lit.str.startswith(x)
    return df[mask]
