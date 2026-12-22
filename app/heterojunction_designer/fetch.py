"""Import candidate photocatalysts from free online databases (and from files).

Why band edges are *estimated*
------------------------------
Free databases publish band **gaps** (and DFT band edges on the crystal's own energy scale), not
band edges on the vacuum scale that this package needs. The edges are therefore estimated from
composition and gap with the Mulliken / Butler-Ginley rule (Xu & Schoonen, Am. Mineral. 2000):

    chi   = geometric mean of the atomic Mulliken electronegativities (eV)
    E_CB  = -(chi - Eg/2)   [eV vs vacuum, using E(NHE) = -4.44 eV]
    E_VB  = E_CB - Eg

Typical error is +/-0.3-0.6 eV (worse for strongly covalent, layered or halide-rich compounds), no
Fermi level is available (mid-gap guess, flagged), and PBE gaps from Materials Project / OQMD
underestimate experiment by ~30-50 % (use ``gap_scale`` or the JARVIS MBJ gaps). **Fetched
materials are exploration leads, never results - verify them against UPS / Mott-Schottky data.**
Existing (curated) entries are never overwritten.

Sources
-------
* ``materials_project`` - official ``mp-api`` client, free API key (https://next-gen.materialsproject.org/api)
* ``oqmd``              - open REST API, no key (http://oqmd.org/oqmdapi), PBE gaps
* ``jarvis``            - JARVIS-DFT through ``jarvis-tools`` (pip install jarvis-tools), TBmBJ gaps (closest to experiment)
* ``file``              - any CSV/JSON table with a formula column and a band-gap column (AFLOW, NOMAD, C2DB, ...)
"""
from __future__ import annotations

import json
import math
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from dataclasses import dataclass, field
from functools import reduce
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import pandas as pd

from .materials import Material, MaterialDatabase, is_gas
from .targets import E_VACUUM_NHE

# Absolute (Mulliken-Pearson) electronegativities chi = (IE + EA)/2 in eV. Approximate literature values.
MULLIKEN: Dict[str, float] = {
    "H": 7.18, "Li": 3.01, "Be": 4.90, "B": 4.29, "C": 6.27, "N": 7.30, "O": 7.54, "F": 10.41, "Na": 2.85,
    "Mg": 3.75, "Al": 3.21, "Si": 4.77, "P": 5.62, "S": 6.22, "Cl": 8.30, "K": 2.42, "Ca": 2.20, "Sc": 3.34,
    "Ti": 3.45, "V": 3.60, "Cr": 3.72, "Mn": 3.72, "Fe": 4.06, "Co": 4.30, "Ni": 4.40, "Cu": 4.48, "Zn": 4.45,
    "Ga": 3.20, "Ge": 4.60, "As": 5.30, "Se": 5.89, "Br": 7.59, "Rb": 2.34, "Sr": 2.00, "Y": 3.19, "Zr": 3.64,
    "Nb": 4.00, "Mo": 3.90, "Ru": 4.50, "Rh": 4.30, "Pd": 4.45, "Ag": 4.44, "Cd": 4.33, "In": 3.10, "Sn": 4.30,
    "Sb": 4.85, "Te": 5.49, "I": 6.76, "Cs": 2.18, "Ba": 2.40, "La": 3.10, "Ce": 3.00, "Hf": 3.80, "Ta": 4.11,
    "W": 4.40, "Re": 4.02, "Os": 4.90, "Ir": 5.40, "Pt": 5.60, "Au": 5.77, "Hg": 4.91, "Tl": 3.20, "Pb": 3.90,
    "Bi": 4.69,
}
_TOX = {"Cd": 5, "Pb": 5, "Hg": 5, "As": 5, "Tl": 5, "Be": 5, "V": 4, "Se": 3, "Sb": 3, "Co": 3, "Ni": 3,
        "Cr": 3, "Te": 3, "Ba": 3, "Cu": 2, "Ag": 2, "Mn": 2, "Mo": 1, "W": 1, "Ge": 1}
_COST = {"Au": 5, "Pt": 5, "Pd": 5, "Rh": 5, "Ir": 5, "Ru": 5, "Os": 5, "Re": 5, "Ag": 4, "In": 4, "Ga": 4,
         "Ge": 4, "Ta": 4, "Hf": 4, "Sc": 4, "Te": 3, "Nb": 3, "Y": 3, "La": 3, "Ce": 3, "Co": 3, "Li": 3,
         "Rb": 3, "Cs": 3}
_CHEAP = {"O", "S", "C", "N", "H", "Ti", "Zn", "Fe", "Al", "Si", "Ca", "Mg", "Na", "K", "Mn", "Cu", "P", "Cl"}
_ANIONS = ("H", "C", "N", "P", "As", "S", "Se", "Te", "O", "F", "Cl", "Br", "I")   # written last in formulas


# ------------------------------------------------------------------------------------ formulas
_TOKEN = re.compile(r"([A-Z][a-z]?)(\d*\.?\d*)|(\()|(\))(\d*\.?\d*)")


def parse_formula(formula: str) -> Dict[str, float]:
    """'Cu2ZnSnS4' -> {'Cu': 2, 'Zn': 1, ...}; supports parentheses, e.g. 'Ca3(PO4)2'."""
    stack: List[Dict[str, float]] = [{}]
    for m in _TOKEN.finditer(formula.replace(" ", "")):
        el, num, op, cl, cnum = m.groups()
        if el:
            stack[-1][el] = stack[-1].get(el, 0.0) + (float(num) if num else 1.0)
        elif op:
            stack.append({})
        elif cl:
            inner = stack.pop()
            k = float(cnum) if cnum else 1.0
            for e, n in inner.items():
                stack[-1][e] = stack[-1].get(e, 0.0) + n * k
    return stack[0]


def reduced_formula(comp: Dict[str, float]) -> str:
    ints = [int(round(v)) for v in comp.values()]
    g = reduce(math.gcd, ints) if all(i > 0 for i in ints) else 1
    parts = sorted(comp, key=lambda e: (e in _ANIONS, _ANIONS.index(e) if e in _ANIONS else 0, e))
    return "".join(e + (str(int(round(comp[e] / g))) if round(comp[e] / g) != 1 else "") for e in parts)


def estimate_edges(comp: Dict[str, float], gap: float) -> Optional[Tuple[float, float]]:
    """(cb_ev, vb_ev) vs vacuum from composition and gap, or None if an element has no chi."""
    if not comp or any(e not in MULLIKEN for e in comp):
        return None
    n = sum(comp.values())
    chi = math.exp(sum(c * math.log(MULLIKEN[e]) for e, c in comp.items()) / n)
    cb = -(chi - gap / 2.0 - 4.5 - E_VACUUM_NHE)          # = -(chi - Eg/2 - 0.06)
    return round(cb, 3), round(cb - gap, 3)


def element_scores(comp: Dict[str, float]) -> Tuple[float, float]:
    """(cost, toxicity) 1-5 from the constituent elements (worst element decides)."""
    cost = max([_COST.get(e, 1 if e in _CHEAP else 2) for e in comp] or [3])
    tox = max([_TOX.get(e, 1) for e in comp] or [3])
    return float(cost), float(tox)


# ------------------------------------------------------------------------------------ results
@dataclass
class FetchResult:
    source: str
    materials: List[Material] = field(default_factory=list)
    message: str = ""
    seen: int = 0
    skipped: int = 0
    from_cache: bool = False
    fetched_at: Optional[float] = None

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame([{
            "formula": m.formula, "cb_ev": m.cb_ev, "vb_ev": m.vb_ev, "fermi_ev": m.fermi_ev, "family": m.family,
            "source": m.source, "cost": m.cost, "toxicity": m.toxicity, "stability": m.stability}
            for m in self.materials])


def _make(formula: str, gap: float, source: str, *, gap_scale: float, min_gap: float, max_gap: float,
          max_elements: int, skip_toxic: bool, tag: str) -> Optional[Material]:
    gap = gap * gap_scale
    if not (min_gap <= gap <= max_gap) or is_gas(formula):
        return None
    comp = parse_formula(formula)
    if not comp or len(comp) > max_elements or len(comp) < 2:
        return None
    edges = estimate_edges(comp, gap)
    if edges is None:
        return None
    cost, tox = element_scores(comp)
    if skip_toxic and tox >= 5:
        return None
    return Material(reduced_formula(comp), edges[0], edges[1], None, family="fetched", cost=cost, toxicity=tox,
                    source=f"{source} {tag}; gap {gap:.2f} eV (x{gap_scale:g}); edges ESTIMATED (Mulliken/Butler-Ginley), E_F unknown")


MP_MAX_PER_QUERY = 1000      # hard limit of the Materials Project summary endpoint


def _opts(kw):
    return dict(gap_scale=kw.get("gap_scale", 1.0), min_gap=kw.get("min_gap", 0.5), max_gap=kw.get("max_gap", 4.5),
                max_elements=kw.get("max_elements", 3), skip_toxic=kw.get("skip_toxic", False))


# ------------------------------------------------------------------------------------ sources
def fetch_materials_project(api_key: str, *, max_entries: int = 300, ehull: float = 0.05, **kw) -> FetchResult:
    """Materials Project (free key). Gaps are PBE -> consider gap_scale ~1.3-1.5."""
    res = FetchResult("Materials Project")
    o = _opts(kw)
    try:
        from mp_api.client import MPRester
    except ImportError:
        return _mp_rest(res, api_key, max_entries, ehull, o, kw.get("timeout", 60))   # no install needed
    try:
        with MPRester(api_key) as mpr:
            docs = mpr.materials.summary.search(
                band_gap=(o["min_gap"] / o["gap_scale"], o["max_gap"] / o["gap_scale"]), energy_above_hull=(0, ehull),
                num_elements=(2, o["max_elements"]), is_metal=False,
                fields=["material_id", "formula_pretty", "band_gap", "energy_above_hull"],
                # the server refuses more than 1000 entries per query ("The max limit is 1000 entries"),
                # which mp-api reports only as "The server does not support the request" -> page in chunks
                num_chunks=-(-max_entries // MP_MAX_PER_QUERY), chunk_size=min(max_entries, MP_MAX_PER_QUERY))
    except Exception as e:  # noqa: BLE001 - network / key problems must not crash the GUI
        res.message = f"Materials Project error: {type(e).__name__}: {e}"
        return res
    _collect(res, ((d.formula_pretty, d.band_gap, f"mp:{d.material_id}") for d in docs), "Materials Project", o)
    return res


def _mp_rest(res: FetchResult, api_key: str, max_entries: int, ehull: float, o: dict, timeout: int) -> FetchResult:
    """Materials Project REST API used directly (key sent only in the X-API-KEY header)."""
    rows: List[Tuple[str, float, str]] = []
    skip = 0
    try:
        while len(rows) < max_entries:
            q = urllib.parse.urlencode({
                "band_gap_min": o["min_gap"] / o["gap_scale"], "band_gap_max": o["max_gap"] / o["gap_scale"],
                "energy_above_hull_max": ehull, "nelements_min": 2, "nelements_max": o["max_elements"], "is_metal": "false",
                "_fields": "material_id,formula_pretty,band_gap,energy_above_hull", "_limit": min(100, max_entries - len(rows)),
                "_skip": skip})
            req = urllib.request.Request("https://api.materialsproject.org/materials/summary/?" + q,
                                         headers={"X-API-KEY": api_key, "Accept": "application/json",
                                                  "User-Agent": "heterojunction-designer"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                data = json.loads(r.read()).get("data", [])
            rows += [(d["formula_pretty"], float(d["band_gap"]), f"mp:{d.get('material_id', '?')}") for d in data
                     if d.get("band_gap") is not None and d.get("formula_pretty")]
            if len(data) < 1:
                break
            skip += len(data)
    except urllib.error.HTTPError as e:
        res.message = ("Materials Project rejected the request (HTTP %s). %s" % (
            e.code, "Check that the API key is correct (https://next-gen.materialsproject.org/api)." if e.code in (401, 403) else ""))
        return res
    except (urllib.error.URLError, TimeoutError, ValueError, KeyError) as e:
        res.message = f"Materials Project request failed ({type(e).__name__}: {e})."
        return res
    _collect(res, rows, "Materials Project", o)
    return res


def fetch_oqmd(*, max_entries: int = 300, ehull: float = 0.05, timeout: int = 60, **kw) -> FetchResult:
    """OQMD open REST API (PBE gaps, no key)."""
    res = FetchResult("OQMD")
    o = _opts(kw)
    flt = (f"band_gap>{o['min_gap'] / o['gap_scale']:.3f} AND band_gap<{o['max_gap'] / o['gap_scale']:.3f} "
           f"AND stability<{ehull} AND ntypes<={o['max_elements']} AND ntypes>=2")
    rows: List[Tuple[str, float, str]] = []
    offset = 0
    base_scheme = ["https"]
    try:
        while len(rows) < max_entries:
            q = urllib.parse.urlencode({"fields": "name,entry_id,band_gap,stability", "filter": flt,
                                        "limit": min(100, max_entries - len(rows)), "offset": offset, "format": "json"})
            page = None
            last_err: Exception = ValueError("no response")
            for scheme in (base_scheme[0], "http" if base_scheme[0] == "https" else "https"):
                req = urllib.request.Request(f"{scheme}://oqmd.org/oqmdapi/formationenergy?" + q,
                                             headers={"User-Agent": "heterojunction-designer"})
                try:
                    with urllib.request.urlopen(req, timeout=timeout) as r:
                        page = json.loads(r.read())
                    base_scheme[0] = scheme          # remember the scheme that worked
                    break
                except (urllib.error.URLError, TimeoutError, ValueError) as e:
                    last_err = e
            if page is None:
                raise last_err
            data = page.get("data", [])
            rows += [(d["name"], float(d["band_gap"]), f"oqmd:{d.get('entry_id', '?')}") for d in data
                     if d.get("band_gap") is not None]
            if not data or not (page.get("links") or {}).get("next"):
                break
            offset += len(data)
    except (urllib.error.URLError, TimeoutError, ValueError, KeyError) as e:
        down = isinstance(e, urllib.error.HTTPError) and e.code >= 500
        refused = isinstance(e, urllib.error.HTTPError) and e.code in (401, 403)
        res.message = (f"OQMD's server is down or overloaded (HTTP {e.code}) - this is on their side, not a program error. "
                       "Try again later, or use Materials Project / JARVIS / a gap-table file instead."
                       if down else
                       f"OQMD refused the request (HTTP {e.code} Forbidden): the server or a firewall in front of it blocks "
                       "this client or network - it is not a problem with the query. Use Materials Project / JARVIS / "
                       "a gap-table file instead, or try from another network."
                       if refused else
                       f"OQMD request failed ({type(e).__name__}: {e}). The server may be slow or blocked - try again later.")
        return res
    _collect(res, rows, "OQMD", o)
    return res


def _drop_corrupt_jarvis_zip(dataset: str) -> bool:
    """Delete jarvis-tools' cached dataset zip when it is not a readable zip; True if one was removed."""
    try:
        from jarvis.db import figshare
        path = os.path.join(figshare.get_cache_dir("jarvis_data"), figshare.get_db_info()[dataset][1] + ".zip")
        if os.path.isfile(path) and not zipfile.is_zipfile(path):
            os.remove(path)
            return True
    except Exception:  # noqa: BLE001 - recovery is best effort
        pass
    return False


def fetch_jarvis(*, max_entries: int = 300, ehull: float = 0.05, dataset: str = "dft_3d", **kw) -> FetchResult:
    """JARVIS-DFT through jarvis-tools (downloads the ~40 MB dataset once). Prefers TBmBJ gaps."""
    res = FetchResult("JARVIS-DFT")
    try:
        from jarvis.db.figshare import data as jdata
    except ImportError:
        res.message = "Install the client first:  pip install jarvis-tools"
        return res
    o = _opts(kw)
    try:
        try:
            entries = jdata(dataset)
        except zipfile.BadZipFile:
            # jarvis-tools keeps whatever the server sent (a cut-off download, an HTML error page) as its cache
            # file and never re-checks it, so every later run fails the same way: remove it and download once more
            if not _drop_corrupt_jarvis_zip(dataset):
                raise
            entries = jdata(dataset)
    except Exception as e:  # noqa: BLE001
        res.message = f"JARVIS download failed: {type(e).__name__}: {e}"
        if isinstance(e, zipfile.BadZipFile):
            res.message += " (the downloaded file is damaged again - check the connection and try later)"
        return res

    def num(v):
        try:
            return float(v)
        except (TypeError, ValueError):
            return None

    rows = []
    for d in entries:
        eh = num(d.get("ehull"))
        gap = num(d.get("mbj_bandgap"))
        if gap is None or gap <= 0:
            gap = num(d.get("optb88vdw_bandgap"))
        if gap is None or (eh is not None and eh > ehull):
            continue
        rows.append((d.get("formula", ""), gap, f"jarvis:{d.get('jid', '?')}"))
        if len(rows) >= max_entries * 20:
            break
    _collect(res, rows, "JARVIS-DFT", o, limit=max_entries)
    return res


def import_gap_table(path: str, *, formula_col: Optional[str] = None, gap_col: Optional[str] = None,
                     max_entries: int = 100000, **kw) -> FetchResult:
    """CSV / JSON (list of records) with a formula column and a band-gap column, e.g. an AFLOW,
    NOMAD or C2DB export. Column names are auto-detected (formula|name|compound, *gap*)."""
    res = FetchResult(f"file {path}")
    try:
        df = pd.read_json(path) if str(path).lower().endswith(".json") else pd.read_csv(path)
    except Exception as e:  # noqa: BLE001
        res.message = f"cannot read {path}: {e}"
        return res
    cols = {c.lower(): c for c in df.columns}
    fc = formula_col or next((cols[k] for k in cols if k in ("formula", "formula_pretty", "reduced_formula", "name", "compound")), None)
    gc = gap_col or next((cols[k] for k in cols if "gap" in k), None)
    if fc is None or gc is None:
        res.message = f"need a formula column and a band-gap column (found {list(df.columns)})"
        return res
    rows = [(str(r[fc]), float(r[gc]), f"{path}#{i}") for i, r in df.iterrows() if pd.notna(r[gc])]
    _collect(res, rows, "file", _opts(kw), limit=max_entries)
    return res


def _collect(res: FetchResult, rows: Iterable[Tuple[str, float, str]], source: str, o: dict, limit: Optional[int] = None):
    seen_f = set()
    for formula, gap, tag in rows:
        res.seen += 1
        try:
            m = _make(str(formula), float(gap), source, tag=tag, **o)
        except (ValueError, TypeError):
            m = None
        if m is None or m.formula in seen_f:
            res.skipped += 1
            continue
        seen_f.add(m.formula)
        res.materials.append(m)
        if limit and len(res.materials) >= limit:
            break
    res.message = f"{source}: {len(res.materials)} candidates from {res.seen} records ({res.skipped} filtered)"


SOURCES: Dict[str, Callable[..., FetchResult]] = {
    "materials_project": lambda key=None, **kw: fetch_materials_project(key or "", **kw),
    "oqmd": lambda key=None, **kw: fetch_oqmd(**kw),
    "jarvis": lambda key=None, **kw: fetch_jarvis(**kw),
}


def _cache_params(source: str, path: Optional[str], kw: dict) -> dict:
    p = {k: v for k, v in kw.items() if k not in ("key", "timeout")}
    p["source"] = source
    if source == "file" and path:
        try:
            st = os.stat(path)
            p["file"] = [os.path.abspath(path), st.st_size, int(st.st_mtime)]
        except OSError:
            p["file"] = [path]
    return p


def fetch_cached(source: str, *, key: Optional[str] = None, path: Optional[str] = None, refresh: bool = False,
                 max_age_days: float = 30.0, use_cache: bool = True, **kw) -> FetchResult:
    """Fetch from ``source`` - or return the saved copy of the same query (no network request).

    Successful fetches are saved under the data directory (see ``store``); failures are never
    cached. ``refresh=True`` ignores and overwrites the saved copy. API keys are not stored."""
    from . import store
    params = _cache_params(source, path, kw)
    if use_cache and not refresh:
        hit = store.load_fetch(source, params, max_age_days)
        if hit is not None:
            frame, meta = hit
            res = FetchResult(source, from_cache=True, fetched_at=meta["fetched_at"])
            for r in frame.to_dict("records"):
                fe = r.get("fermi_ev")
                res.materials.append(Material(
                    r["formula"], float(r["cb_ev"]), float(r["vb_ev"]), None if fe is None or pd.isna(fe) else float(fe),
                    family=str(r.get("family", "") if pd.notna(r.get("family", "")) else ""), source=str(r.get("source", "")),
                    cost=float(r.get("cost", 3)), toxicity=float(r.get("toxicity", 3)), stability=float(r.get("stability", 3))))
            when = time.strftime("%Y-%m-%d", time.localtime(meta["fetched_at"]))
            res.message = f"{source}: {len(res.materials)} materials loaded from the saved copy of {when} (no network request)"
            return res
    if source == "file":
        res = import_gap_table(path or "", **kw)
    elif source == "materials_project":
        res = fetch_materials_project(key or "", **kw)
    elif source in SOURCES:
        res = SOURCES[source](**kw)
    else:
        return FetchResult(source, message=f"unknown source {source!r}; choose from {', '.join(list(SOURCES) + ['file'])}")
    if use_cache and res.materials:
        store.save_fetch(source, params, res.to_frame())
        res.message += "; saved for next time"
    return res


def fetch_into(db: MaterialDatabase, source: str, *, key: Optional[str] = None, path: Optional[str] = None,
               **kw) -> Tuple[str, int]:
    """Fetch from ``source`` (saved copy used when available) and add the NEW materials to ``db``
    (curated entries are never replaced). Returns (message, number_added)."""
    if source == "materials_project" and not key and not _has_saved("materials_project", kw):
        return "A free Materials Project API key is required (https://next-gen.materialsproject.org/api).", 0
    res = fetch_cached(source, key=key, path=path, **kw)
    added = 0
    for m in res.materials:
        if m.formula not in db and db.add(m):
            added += 1
    return f"{res.message}; {added} new added to the database", added


def _has_saved(source: str, kw: dict) -> bool:
    from . import store
    clean = {k: v for k, v in kw.items() if k not in ("refresh", "max_age_days", "use_cache")}
    return store.load_fetch(source, _cache_params(source, None, clean), kw.get("max_age_days", 30.0)) is not None
