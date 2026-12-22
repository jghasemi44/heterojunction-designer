"""Benchmark: does the package agree with the heterojunctions that papers report?

What is measured
----------------
Papers about S-scheme, Z-scheme and type-II photocatalysts are collected from OpenAlex (title + abstract). For every
abstract that names **exactly two materials of the curated database** (fetched materials are ignored) and states **one**
charge-transfer mechanism, the pair and the mechanism are recorded with the DOI. The package then judges each pair from
its stored band edges and Fermi levels - the same rules as the screening, but without a target reaction:

* **Alignment**: is the junction staggered (type II band alignment, CB and VB of one member both above the other's by at
  least 0.10 eV)? S-, Z- and type-II mechanisms all need it, so a pair reported with any of them should be staggered.
* **Fermi rule**: E_F(higher-CB member) above E_F(lower-CB member) by at least 0.10 eV -> *S-scheme*; below by 0.10 eV ->
  *Type-II*; closer than that -> *undecided*. A pair reported as S- or Z-scheme should be called S-scheme, a pair reported
  as type-II should be called Type-II.
* **Baseline**: the same two numbers for *all other* pairs of the same materials. The package is only informative where the
  reported pairs score differently from the unreported ones (enrichment).

What it can and cannot say
--------------------------
It measures agreement with what papers *claim*, not with the truth: many papers assign S- or Z-scheme from band positions
alone, a pair can be named in an abstract without being the junction under study, and an unreported pair may simply not have been
made yet. The mechanism word is read from the abstract by pattern matching. A hit rate far above the baseline means the
stored data and the rules carry information; a hit rate near the baseline means they do not.
"""
from __future__ import annotations

import html
import http.client
import itertools
import json
import math
import os
import random
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
from io import StringIO
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd

from . import __version__
from .literature import ALIASES, _SUB, _abstract_from_index, _doi, _norm, search_name
from .materials import Material, MaterialDatabase
from .physics import AMBIGUOUS_EF_EV as EF_TOL, EPS_EV, MIN_OFFSET_EV as MIN_OFFSET

MECHANISMS = ("S-scheme", "Z-scheme", "Type-II")

_S = re.compile(r"(?<!\w)(?<!\w['’])s[\s-]?scheme|(?<!one[\s-])(?<!two[\s-])(?<!three[\s-])(?<!multi[\s-])\bstep[\s-]?scheme|"
                r"(?<![\w-])s-type hetero")                                  # 'S-scheme' in quotes counts, "material's scheme" not
_Z = re.compile(r"(?<!\w)(?<!\w['’])z[\s-]?scheme")
_T2 = re.compile(r"\btype[\s-]?(?:ii|2)\b"                                   # not the type II of isotherms, ROS, Weyl ...
                 r"(?!(?:[\s-]+(?!hetero|junction|scheme|band|charge)\w+){0,4}?[\s-]+(?:isotherm|hysteresis|weyl|dirac|photosensiti|collagen|diabet))")
# 'rather than the conventional type-II' names a mechanism the paper rejects
_REJECTED = re.compile(r"(?:rather than|instead of|unlike|as opposed to|in contrast to|different from|compared (?:with|to)|"
                       r"(?:drawbacks?|limitations?|shortcomings?) of)\s+(?:(?:a|an|the|those|conventional|traditional|typical)\s+){0,3}"
                       r"(?:[sz][\s-]?scheme|type[\s-]?(?:ii|2)\b)"
                       r"(?:\s*(?:or|and|/)\s*(?:(?:a|an|the)\s+)?(?:[sz][\s-]?scheme|type[\s-]?(?:ii|2)\b))*")
_DASHES = str.maketrans({**{c: "-" for c in "‐‑‒–—―−－"}, "Ⅱ": "II", "ⅱ": "ii"})
# conductive glass is a substrate, not a tin oxide photocatalyst
_SUBSTRATE = re.compile(r"(?:fluorine|indium|antimony|\bf)(?:[\s-]doped)?[\s-]+tin[\s-]oxide|tin[\s-]doped[\s-]indium[\s-]oxide")
_SUBSTRATE_FORMULA = re.compile(r"(?:[Ff]luorine|\bF)[\s-]doped SnO\s?2|SnO\s?2\s?:\s?F\b")
# a common name right after an element name belongs to a longer compound ('zinc indium sulfide' is not indium sulfide)
_ELEMENT_BEFORE = re.compile(r"(?:zinc|cadmium|indium|gallium|copper|silver|bismuth|iron|cobalt|nickel|manganese|magnesium|calcium|"
                             r"strontium|barium|tin|lead|titanium|zirconium|tungsten|molybdenum|vanadium|cerium|lanthanum|niobium|"
                             r"tantalum|antimony|alumin(?:i)?um|chromium)[\s-]+$")


def claimed_mechanism(text: str) -> Optional[str]:
    """The charge-transfer mechanism an abstract claims, or None when it is absent or ambiguous.

    Rejected alternatives ('rather than type-II') are ignored. S-scheme (or step-scheme) then wins over a mention of
    type-II; an abstract that names S- and Z-scheme, or Z-scheme and type-II, is ambiguous."""
    t = _REJECTED.sub(" ", _norm((text or "").translate(_DASHES)))
    s, z, t2 = bool(_S.search(t)), bool(_Z.search(t)), bool(_T2.search(t))
    if s and z or z and t2 and not s:
        return None
    if s:
        return "S-scheme"
    if z:
        return "Z-scheme"
    if t2:
        return "Type-II"
    return None


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", text or "")).translate(_SUB).translate(_DASHES))


@lru_cache(maxsize=None)
def _formula_regex(base: str) -> re.Pattern:
    """Case-sensitive pattern of a formula that also reads 'Fe 2 O 3' (the spacing OpenAlex puts around subscripts), never
    reads 'GaP' in the word 'gap', and does not read 'SnS' in 'SnS 2'."""
    body = re.sub(r"(?<=[A-Za-z])(?=[0-9])|(?<=[0-9])(?=[A-Z])", r"\\s?", re.escape(base))     # only around subscripts
    tail = r"(?!\s?[2-9](?![\dA-Za-z.]|\s?(?:wt|mol|%|nm)))" if base[-1].isalpha() else ""
    return re.compile(r"(?<![A-Za-z0-9])" + body + r"(?![A-Za-z0-9])" + tail)


@lru_cache(maxsize=None)
def _alias_regex(name: str) -> re.Pattern:
    return re.compile(r"(?<![a-z0-9])" + re.escape(name.lower()).replace(r"\ ", r"[\s-]?") + r"(?![a-z0-9])")


def mentioned(db: MaterialDatabase, text: str, formulas: Optional[Sequence[str]] = None) -> List[str]:
    """Curated materials named in ``text`` (one entry per chemical identity: polymorph tags collapse to the first variant).

    The formula is matched case-sensitively; common names (titania, carbon nitride ...) are matched in lower case."""
    raw = _SUBSTRATE_FORMULA.sub(" ", _clean(text))
    low = _SUBSTRATE.sub(" ", raw.lower())
    seen: Dict[str, str] = {}
    for f in formulas if formulas is not None else [m.formula for m in db.materials.values() if m.family != "fetched"]:
        g = db[f].group
        if g in seen:
            continue
        base = search_name(f)
        if _formula_regex(base).search(raw) or any(not _ELEMENT_BEFORE.search(low[:m.start()])
                                                    for n in ALIASES.get(base, []) for m in _alias_regex(n).finditer(low)):
            seen[g] = f
    return list(seen.values())


# ------------------------------------------------------------------------------------------ mining
class BudgetExhausted(RuntimeError):
    """OpenAlex's free daily budget is used up (HTTP 429 with a long Retry-After); waiting a few seconds will not help."""


def _fetch(url: str, mailto: Optional[str], timeout: int) -> dict:
    """GET an OpenAlex URL. A free key in OPENALEX_API_KEY (its own, larger daily budget) is sent as a header, never in the URL."""
    ua = f"heterojunction-designer/{__version__}" + (f" (mailto:{mailto})" if mailto else "")
    headers = {"User-Agent": ua, "Accept": "application/json"}
    key = os.environ.get("OPENALEX_API_KEY", "").strip()
    if key:
        headers["Authorization"] = f"Bearer {key}"
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=timeout) as r:
        return json.loads(r.read())


def _page(query: str, page: int, mailto: Optional[str], timeout: int, retries: int = 4) -> List[dict]:
    """One page of OpenAlex results; HTTP 429 (rate limit) and 5xx are retried with a growing pause."""
    p = {"search": query, "per-page": 100, "page": page, "filter": "type:article,has_abstract:true",
         "select": "doi,title,publication_year,abstract_inverted_index"}
    if mailto:
        p["mailto"] = mailto
    url = "https://api.openalex.org/works?" + urllib.parse.urlencode(p)
    for k in range(retries + 1):
        try:
            return _fetch(url, mailto, timeout).get("results", [])
        except urllib.error.HTTPError as e:
            wait = int(e.headers.get("Retry-After") or 0) if e.headers else 0
            if e.code == 429 and wait > 120:
                raise BudgetExhausted(f"OpenAlex daily budget used up; it resets in about {wait // 60} min. Set OPENALEX_API_KEY "
                                      "(a free key from openalex.org) or try again later.") from e
            if e.code not in (429, 500, 502, 503, 504) or k == retries:
                raise
            time.sleep(3.0 * 2 ** k)
        except (urllib.error.URLError, http.client.HTTPException, ConnectionError, TimeoutError):      # dropped connection
            if k == retries:
                raise
            time.sleep(3.0 * 2 ** k)
    return []


def collect_papers(queries: Iterable[str], *, pages: int = 3, mailto: Optional[str] = None, timeout: int = 40, pause: float = 0.35,
                   progress: Optional[Callable[[int, int, str], None]] = None,
                   stop: Optional[Callable[[], bool]] = None, checkpoint: Optional[str] = None) -> Tuple[pd.DataFrame, List[str]]:
    """Papers (doi, year, title, text) whose title or abstract claims one mechanism; materials are matched later by
    :func:`pairs_from_papers` so the matching can be improved without searching again."""
    mailto = mailto or os.environ.get("HJD_MAILTO") or None
    qs = list(queries)
    rows: Dict[str, dict] = {}
    errs: List[str] = []
    for i, q in enumerate(qs):
        if progress:
            progress(i, len(qs), q)
        for pg in range(1, pages + 1):
            if stop and stop():
                break
            try:
                res = _page(q, pg, mailto, timeout)
            except BudgetExhausted as e:
                errs.append(str(e))
                if checkpoint:
                    pd.DataFrame(list(rows.values()), columns=["doi", "year", "title", "claim", "text"]).to_csv(checkpoint, index=False)
                return pd.DataFrame(list(rows.values()), columns=["doi", "year", "title", "claim", "text"]), errs
            except (OSError, http.client.HTTPException, ValueError, KeyError) as e:
                errs.append(f"{q} p{pg}: {type(e).__name__}: {e}")
                break
            for w in res:
                doi = _doi(w.get("doi"))
                if not doi or doi in rows:
                    continue
                text = (w.get("title") or "") + ". " + _abstract_from_index(w.get("abstract_inverted_index"))
                claim = claimed_mechanism(text)
                if claim:
                    rows[doi] = {"doi": doi, "year": w.get("publication_year"), "title": (w.get("title") or "")[:140],
                                 "claim": claim, "text": text}
            if len(res) < 100:
                break
            time.sleep(pause)
        time.sleep(pause)
        if checkpoint and i % 10 == 9:                                  # a dropped network must not lose an hour of work
            pd.DataFrame(list(rows.values()), columns=["doi", "year", "title", "claim", "text"]).to_csv(checkpoint, index=False)
    if progress:
        progress(len(qs), len(qs), "")
    return pd.DataFrame(list(rows.values()), columns=["doi", "year", "title", "claim", "text"]), errs


def pairs_from_papers(db: MaterialDatabase, papers: pd.DataFrame) -> pd.DataFrame:
    """One row per paper that names exactly two curated materials: (doi, year, title, a, b, claim, photocat).

    The claim is read again from the text, so improved patterns apply to papers collected earlier."""
    names = [m.formula for m in db.materials.values() if m.family != "fetched"]
    rows = []
    for _, r in papers.iterrows():
        claim = claimed_mechanism(str(r["text"]))
        if not claim:
            continue
        pair = mentioned(db, str(r["text"]), names)
        if len(pair) == 2:
            rows.append({"doi": r["doi"], "year": r["year"], "title": r["title"], "a": pair[0], "b": pair[1], "claim": claim,
                         "photocat": "photocataly" in str(r["text"]).lower()})
    return pd.DataFrame(rows, columns=["doi", "year", "title", "a", "b", "claim", "photocat"])


def mine_claims(db: MaterialDatabase, queries: Iterable[str], **kw) -> Tuple[pd.DataFrame, List[str]]:
    """Search, then keep the papers that name exactly two curated materials and claim one mechanism."""
    papers, errs = collect_papers(queries, **{k: v for k, v in kw.items() if k in
                                              ("pages", "mailto", "timeout", "pause", "progress", "stop", "checkpoint")})
    return pairs_from_papers(db, papers), errs


def default_queries(db: MaterialDatabase, per_material: bool = True) -> List[str]:
    qs = [f'"{m}" photocatalyst heterojunction' for m in ("S-scheme", "step-scheme", "Z-scheme", "type-II")]
    if per_material:
        from .literature import ALIASES, search_name
        for m in db.materials.values():
            if m.family == "fetched":
                continue
            base = search_name(m.formula)
            nm = f'"{base}"'
            for mech in ("S-scheme", "Z-scheme", "type-II"):
                qs.append(f'{nm} heterojunction "{mech}"')
    return list(dict.fromkeys(qs))


PAIR_COLUMNS = ["a", "b", "claim", "n_papers", "n_agree", "claim_photocat", "n_photocat", "dois", "dois_photocat"]


def _vote(claims: pd.Series) -> Tuple[str, int]:
    """S- or Z-scheme against type-II (that is what the benchmark tests); S or Z is then chosen inside the winning side."""
    n_s, n_z, n_t = (int((claims == m).sum()) for m in MECHANISMS)
    if n_s + n_z > n_t:
        return ("S-scheme" if n_s >= n_z else "Z-scheme"), n_s + n_z
    if n_t > n_s + n_z:
        return "Type-II", n_t
    return ("mixed" if n_t else ""), n_t


def aggregate(claims: pd.DataFrame) -> pd.DataFrame:
    """One row per unordered pair: the majority claim of its papers (all of them, and those about photocatalysis)."""
    if claims.empty:
        return pd.DataFrame(columns=PAIR_COLUMNS)
    c = claims.copy()
    c["key"] = c.apply(lambda r: tuple(sorted((r["a"], r["b"]))), axis=1)
    if "photocat" not in c:
        c["photocat"] = True
    rows = []
    for key, g in c.groupby("key"):
        top, agree = _vote(g["claim"])
        ph = g[g["photocat"].astype(bool)]
        rows.append({"a": key[0], "b": key[1], "claim": top, "n_papers": len(g), "n_agree": agree,
                     "claim_photocat": _vote(ph["claim"])[0], "n_photocat": len(ph), "dois": " ".join(g["doi"].head(4)),
                     "dois_photocat": " ".join(ph["doi"].head(4))})
    return pd.DataFrame(rows, columns=PAIR_COLUMNS).sort_values(["n_papers", "a"], ascending=[False, True]).reset_index(drop=True)


# ------------------------------------------------------------------------------------------ the package's judgement
@dataclass
class PairCall:
    high: str                 # member with the higher CB (reducing side)
    low: str
    alignment: str            # 'II' staggered | 'I' straddling | 'III' broken gap
    d_ef: float               # E_F(high) - E_F(low), eV
    fermi_call: str           # 'S-scheme' | 'Type-II' | 'undecided'
    ef_estimated: bool        # at least one E_F is only a mid-gap guess


def judge_pair(a: Material, b: Material) -> PairCall:
    """The screening's rules (:func:`screening.check_chain`) without a target reaction."""
    h, l = (a, b) if a.cb_ev >= b.cb_ev else (b, a)
    stag = h.cb_ev - l.cb_ev >= MIN_OFFSET - EPS_EV and h.vb_ev - l.vb_ev >= MIN_OFFSET - EPS_EV
    align = "III" if stag and h.vb_ev > l.cb_ev else "II" if stag else "I"
    d = h.ef_ev - l.ef_ev
    call = "S-scheme" if d >= EF_TOL - EPS_EV else "Type-II" if d <= -EF_TOL + EPS_EV else "undecided"
    return PairCall(h.formula, l.formula, align, round(d, 3), call, h.fermi_estimated or l.fermi_estimated)


def types_only_call(high: Material, low: Material) -> str:
    """A rule that ignores every Fermi level: type-II only when the higher-CB member is p-type and the other is not."""
    return "Type-II" if high.carrier_type == "p" and low.carrier_type != "p" else "S-scheme"


def expected_call(claim: str) -> Optional[str]:
    return {"S-scheme": "S-scheme", "Z-scheme": "S-scheme", "Type-II": "Type-II"}.get(claim)


def load_benchmark() -> pd.DataFrame:
    """The packaged pair list (``data/benchmark_pairs.csv``): mined once, frozen so that the benchmark is reproducible offline."""
    try:
        txt = resources.files("heterojunction_designer").joinpath("data/benchmark_pairs.csv").read_text(encoding="utf-8")
    except (OSError, FileNotFoundError):
        return pd.DataFrame(columns=PAIR_COLUMNS)
    return pd.read_csv(StringIO(txt), keep_default_na=False)


def _wilson(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(max(0.0, c - h), 3), round(min(1.0, c + h), 3))


def _fisher_p(a: int, b: int, c: int, d: int) -> float:
    """One-sided Fisher exact p for [[a, b], [c, d]] (a = hits among reported, c = hits among others): P(X >= a)."""
    n1, n2, k = a + b, c + d, a + c
    tot = n1 + n2
    if tot == 0:
        return float("nan")
    lc = lambda n, r: math.lgamma(n + 1) - math.lgamma(r + 1) - math.lgamma(n - r + 1)       # noqa: E731
    return round(min(1.0, sum(math.exp(lc(n1, x) + lc(n2, k - x) - lc(tot, k)) for x in range(a, min(n1, k) + 1))), 5)


def _popularity_null(edges: Sequence[Tuple[str, str]], db: MaterialDatabase, observed: float, n: int = 2000,
                     seed: int = 1) -> Tuple[float, float]:
    """Staggered share when the partners are shuffled so every material keeps its number of reported pairs.

    Popular materials (TiO2, g-C3N4 ...) appear in many pairs; a baseline of all pairs ignores that. Double-edge swaps keep
    each material's degree and forbid self-pairs and duplicates. Returns (mean null share, one-sided p)."""
    if len(edges) < 4:
        return float("nan"), float("nan")
    rng = random.Random(seed)
    E = [tuple(e) for e in edges]
    have = {frozenset(e) for e in E}
    cache: Dict[frozenset, bool] = {}

    def stag(e) -> bool:
        k = frozenset(e)
        if k not in cache:
            cache[k] = judge_pair(db[e[0]], db[e[1]]).alignment == "II"
        return cache[k]

    def swap(times: int) -> None:
        for _ in range(times):
            i, j = rng.randrange(len(E)), rng.randrange(len(E))
            (a, b), (c, d) = E[i], E[j]
            if rng.random() < 0.5:
                c, d = d, c
            new1, new2 = frozenset((a, d)), frozenset((c, b))
            if i == j or len(new1) < 2 or len(new2) < 2 or new1 == new2 or new1 in have or new2 in have or \
                    db[a].group == db[d].group or db[c].group == db[b].group:
                continue
            have.difference_update((frozenset(E[i]), frozenset(E[j])))
            have.update((new1, new2))
            E[i], E[j] = (a, d), (c, b)

    swap(20 * len(E))                                        # burn-in
    shares = []
    for _ in range(n):
        swap(3 * len(E))                                     # thinned until samples are nearly independent
        shares.append(sum(stag(e) for e in E) / len(E))
    return sum(shares) / n, (1 + sum(x >= observed for x in shares)) / (n + 1)


def _balanced(calls: Sequence[str], claims: Sequence[str]) -> float:
    """Mean of the two recalls (S/Z-reported called S-scheme, type-II-reported called Type-II); 0.5 is no information."""
    rec = []
    for want, names in (("S-scheme", ("S-scheme", "Z-scheme")), ("Type-II", ("Type-II",))):
        hit = [c == want for c, cl in zip(calls, claims) if cl in names]
        if not hit:
            return float("nan")
        rec.append(sum(hit) / len(hit))
    return sum(rec) / 2


def evaluate(pairs: pd.DataFrame, db: Optional[MaterialDatabase] = None, *, min_papers: int = 1,
             photocatalysis_only: bool = False) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Judge every benchmark pair and compare with the baseline of all other pairs of the same materials.

    ``photocatalysis_only`` uses the claims and paper counts of the abstracts that mention photocatalysis.
    Returns (per-pair table, summary dict)."""
    db = db or MaterialDatabase()
    usable = [m for m in db.materials.values() if m.family != "fetched"]
    q = pairs
    if photocatalysis_only and "n_photocat" in pairs:
        q = pairs[pairs["n_photocat"] > 0].assign(claim=lambda d: d["claim_photocat"], n_papers=lambda d: d["n_photocat"])
        if "dois_photocat" in q:
            q = q.assign(dois=q["dois_photocat"])
    p = q[(q["n_papers"] >= min_papers) & (q["claim"].isin(MECHANISMS))]
    rows, edges = [], []
    for _, r in p.iterrows():
        if r["a"] not in db or r["b"] not in db:
            continue
        pc = judge_pair(db[r["a"]], db[r["b"]])
        edges.append((r["a"], r["b"]))
        rows.append({"Pair": f"{pc.high} | {pc.low}", "Reported": r["claim"], "Papers": int(r["n_papers"]), "Alignment": pc.alignment,
                     "Staggered": pc.alignment == "II", "dEf (H-L) eV": pc.d_ef, "Fermi call": pc.fermi_call,
                     "Fermi call matches": (pc.fermi_call == expected_call(r["claim"])), "Fermi undecided": pc.fermi_call == "undecided",
                     "Types-only call": types_only_call(db[pc.high], db[pc.low]), "E_F estimated": pc.ef_estimated, "DOIs": r["dois"]})
    tab = pd.DataFrame(rows)
    reported = {tuple(sorted((r["a"], r["b"]))) for _, r in pairs.iterrows()}      # never count a reported pair as baseline
    mats = {m.formula for m in usable if any(m.formula in k for k in reported)}
    base_rows = []
    for a, b in itertools.combinations(sorted(mats), 2):
        if db[a].group == db[b].group or tuple(sorted((a, b))) in reported:
            continue
        pc = judge_pair(db[a], db[b])
        base_rows.append((pc.alignment == "II", pc.fermi_call))
    summ: Dict[str, object] = {"n_pairs": len(tab), "n_materials": len(mats), "n_baseline": len(base_rows)}
    if tab.empty or not base_rows:
        return tab, summ
    k_st, n = int(tab["Staggered"].sum()), len(tab)
    b_st = sum(1 for s, _ in base_rows if s)
    summ.update({"staggered_reported": k_st / n, "staggered_ci": _wilson(k_st, n), "staggered_baseline": b_st / len(base_rows),
                 "staggered_p": _fisher_p(k_st, n - k_st, b_st, len(base_rows) - b_st)})
    summ["popularity_null"], summ["popularity_p"] = _popularity_null(edges, db, k_st / n)
    st = tab[tab["Staggered"]]
    dec = st[~st["Fermi undecided"]]
    summ["fermi_decided_share"] = (len(dec) / len(st)) if len(st) else float("nan")
    for claim in MECHANISMS:
        g = dec[dec["Reported"] == claim]
        summ[f"fermi_hit_{claim}"] = (int(g["Fermi call matches"].sum()), len(g))
    s_like = dec[dec["Reported"].isin(["S-scheme", "Z-scheme"])]
    t_like = dec[dec["Reported"] == "Type-II"]
    summ["fermi_s_called_s"] = (int((s_like["Fermi call"] == "S-scheme").sum()), len(s_like))
    summ["fermi_t_called_t"] = (int((t_like["Fermi call"] == "Type-II").sum()), len(t_like))
    base_s = [c for s, c in base_rows if s and c != "undecided"]
    summ["baseline_s_share_among_decided_staggered"] = (sum(1 for c in base_s if c == "S-scheme") / len(base_s)) if base_s else float("nan")
    claims = list(dec["Reported"])
    summ["balanced_accuracy"] = _balanced(list(dec["Fermi call"]), claims)
    summ["balanced_accuracy_types_only"] = _balanced(list(dec["Types-only call"]), claims)
    summ["types_only_agreement"] = float((dec["Fermi call"] == dec["Types-only call"]).mean()) if len(dec) else float("nan")
    summ["estimated_ef_share"] = float(tab["E_F estimated"].mean())
    return tab, summ


def agreement(row) -> str:
    """The verdict of one pair, counted the same way as the summary (only staggered, decided pairs are scored)."""
    if row["Alignment"] != "II":
        return "not staggered"
    if row["Fermi call"] == "undecided":
        return "undecided"
    return "yes" if row["Fermi call matches"] else "no"


def report(tab: pd.DataFrame, summ: Dict[str, object]) -> str:
    if tab.empty:
        return "no benchmark pairs (mine them with `hjd benchmark --mine` or check the packaged data/benchmark_pairs.csv)"
    if "staggered_ci" not in summ:
        return f"{summ['n_pairs']} reported pairs, but no unreported pair of the same materials to compare them with."
    f = lambda x: "n/a" if x != x else f"{100 * x:.0f} %"                                     # noqa: E731
    lo, hi = summ["staggered_ci"]
    out = [f"{summ['n_pairs']} reported pairs; baseline = {summ['n_baseline']} pairs not found in the mined list, among the "
           f"{summ['n_materials']} materials of the whole list.",
           f"Band alignment: {f(summ['staggered_reported'])} of the reported pairs are staggered (95 % CI {f(lo)}-{f(hi)}), "
           f"{f(summ['staggered_baseline'])} of all other pairs (one-sided Fisher p = {summ['staggered_p']:.3f})."]
    if summ["popularity_null"] == summ["popularity_null"]:
        out.append(f"  Expected for the same materials in the same numbers (partners shuffled): {f(summ['popularity_null'])} "
                   f"(permutation p = {summ['popularity_p']:.2f}).")
    out.append(f"Fermi rule: {f(summ['fermi_decided_share'])} of the staggered reported pairs get a decision (|dEf| >= {EF_TOL:.2f} eV).")
    k, n = summ["fermi_s_called_s"]
    out.append(f"  reported S- or Z-scheme -> called S-scheme: {k}/{n}" + (f" ({f(k / n)})" if n else ""))
    k, n = summ["fermi_t_called_t"]
    out.append(f"  reported type-II        -> called Type-II: {k}/{n}" + (f" ({f(k / n)})" if n else ""))
    out.append(f"  unreported pairs called S-scheme: {f(summ['baseline_s_share_among_decided_staggered'])}.")
    out.append(f"  balanced accuracy {f(summ['balanced_accuracy'])} (50 % = no information); a rule that uses only the n/p types scores "
               f"{f(summ['balanced_accuracy_types_only'])} and gives the same call for {f(summ['types_only_agreement'])} of the pairs.")
    return "\n".join(out)
