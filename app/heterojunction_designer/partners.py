"""Partner finder: every heterojunction a chosen base material can form, judged aspect by aspect and ranked.

For each partner (and optionally each pair of partners) and each target reaction the module

1. checks the junction with the same rules as the screening (:func:`screening.check_chain`). The mechanism is the one the
   Fermi levels favour: S-scheme, Type-II, or - only when that fails and a redox couple fits - a mediated Z-scheme.
   When the Fermi levels are too close to decide, the route with the smaller redox margins is shown;
2. scores ten aspects from 0 to 1 (:data:`ASPECTS`), each with a sentence saying why;
3. says whether the pair is already reported (curated list, your saved literature checks, the mined abstract list).

The score of a design for one target is the weighted mean of the aspects (0-100). Over several targets it is the mean over
all of them, a target the design does not work for counting as 0. The weights are yours: :func:`rank` re-ranks without
recomputing.
The ranking orders designs by what the stored data and rules imply. It is not validated against experiments (see
:mod:`benchmark`): use it to choose what to check and measure first.
"""
from __future__ import annotations

import zlib
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from . import benchmark, reported
from .literature import search_name
from .materials import Material, MaterialDatabase
from .mechanism import HER_COCAT, OER_COCAT, _mismatch_score
from .physics import EPS_EV, equilibrate_chain
from .practicality import CHAIN_PENALTY
from .screening import AMBIGUOUS_EF_EV, MIN_OFFSET_EV, ChainCheck, _at_least, _staggered, check_chain, edge_nm
from .structures import chain_rule, symmetry_rule
from .targets import MEDIATORS, TARGETS, ApplicationTarget, resolve_target

#: (key, column title, default weight, what it measures)
ASPECTS: List[Tuple[str, str, float, str]] = [
    ("redox", "Redox power", 20, "smallest margin of the surviving electron and hole over the target's potentials (full at 0.30 V)"),
    ("mechanism", "Charge-transfer route", 15, "size of the Fermi step in the direction the scheme needs (full at 0.30 eV)"),
    ("robust", "Robustness", 15, "chance the design still works by this route when edges and Fermi levels vary by their uncertainty"),
    ("light", "Visible light", 15, "absorption edges of the members that must be excited: 0 = UV only (380 nm), 1 = 700 nm or beyond"),
    ("separation", "Charge separation", 10, "band bending in particles of the stored size and doping (not judged with default values)"),
    ("interface", "Crystal match", 10, "same crystal family and at most 5 % lattice deviation (symmetry rule)"),
    ("stability", "Stability", 15, "photocorrosion / dissolution (rough 1-5 rating); counts fully for the member that keeps the holes"),
    ("toxicity", "Low toxicity", 5, "most toxic member (rough 1-5 rating)"),
    ("cost", "Low cost", 5, "mean cost and scarcity of the members (rough 1-5 rating)"),
    ("data", "Data confidence", 10, "how well the band edges and Fermi levels of the weakest member are supported"),
]
ASPECT_KEYS = [a[0] for a in ASPECTS]
DEFAULT_WEIGHTS: Dict[str, float] = {a[0]: float(a[2]) for a in ASPECTS}
TITLES = {a[0]: a[1] for a in ASPECTS}
NOT_JUDGED = ("HER / OER overpotentials (needs measurement or surface DFT)", "carrier mobility and lifetime",
              "synthesis difficulty and real interface quality", "defects, pinning and surface states")
MAX_FETCHED_CHAINS = 1500           # chains with fetched compounds assessed per target (built-in chains are all assessed)
N_SAMPLES = 400                     # draws of the robustness estimate
VISIBLE_NM = 420.0                  # a design with no member absorbing beyond this is "UV only"
_DEFAULT_PARTICLE = (10.0, 1e17, 100.0)     # eps_r, doping (cm^-3), size (nm) when nothing was entered


@dataclass
class Assessment:
    """One design for one target."""
    members: List[Material]                  # reducing member first ... oxidising member last
    target: ApplicationTarget
    scheme: str
    check: ChainCheck
    aspects: Dict[str, float]
    why: Dict[str, str]
    warnings: List[str]


@dataclass
class PartnerResult:
    base: str
    targets: List[str]
    designs: pd.DataFrame                    # one row per valid (design, target)
    rejected: pd.DataFrame                   # partners that work for none of the targets, with the reason
    notes: List[str] = field(default_factory=list)


# ------------------------------------------------------------------------------------------------ uncertainty
_SAMPLE_CACHE: Dict[tuple, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}


def _samples(m: Material, n: int = N_SAMPLES) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(cb, vb, ef) draws of one material with the error model of :func:`screening.robustness`, vectorised and seeded by
    the formula so that the same material gives the same draws everywhere."""
    key = (m.formula, m.cb_ev, m.vb_ev, m.fermi_ev, m.cb_min_ev, m.cb_max_ev, m.vb_min_ev, m.vb_max_ev, n)
    if key not in _SAMPLE_CACHE:
        rng = np.random.default_rng(zlib.crc32(m.formula.encode()))
        sef = 0.45 if m.fermi_estimated else 0.20
        if m.has_range:
            cl, ch = _at_least(m.cb_min_ev, m.cb_max_ev, 0.15)
            vl, vh = _at_least(m.vb_min_ev, m.vb_max_ev, 0.15)
            cb, vb = rng.uniform(cl, ch, n), rng.uniform(vl, vh, n)
            for _ in range(20):
                bad = cb - vb < 0.3
                if not bad.any():
                    break
                cb[bad], vb[bad] = rng.uniform(cl, ch, int(bad.sum())), rng.uniform(vl, vh, int(bad.sum()))
            near = cb - m.cb_ev if m.ef_fraction >= 0.5 else vb - m.vb_ev
            ef = m.ef_ev + near + rng.normal(0, sef, n)
        else:
            shift, dg = rng.normal(0, 0.15, n), rng.normal(0, 0.05, n)
            cb, vb = m.cb_ev + shift, m.vb_ev + shift - dg
            ef = m.ef_ev + rng.normal(0, sef, n)
        _SAMPLE_CACHE[key] = (cb, vb, ef)
    return _SAMPLE_CACHE[key]


def p_valid(mats: Sequence[Material], tgt: ApplicationTarget, scheme: str, n: int = N_SAMPLES) -> float:
    """Fraction of draws in which :func:`screening.check_chain` would still accept the design (``mats`` reducing first)."""
    cb, vb, ef = (np.array(x) for x in zip(*(_samples(m, n) for m in mats)))        # members x draws
    if len(mats) == 2:                                                              # a pair is re-ordered by CB, as check_chain does
        order = np.where(cb[0] >= cb[1], 0, 1)
        cols = np.arange(n)
        cb, vb, ef = (np.array([x[order, cols], x[1 - order, cols]]) for x in (cb, vb, ef))
    ok = np.ones(n, bool)
    for k in range(len(mats) - 1):
        ok &= (cb[k] - cb[k + 1] >= MIN_OFFSET_EV - EPS_EV) & (vb[k] - vb[k + 1] >= MIN_OFFSET_EV - EPS_EV) & (vb[k] <= cb[k + 1])
        step = ef[k] - ef[k + 1] >= AMBIGUOUS_EF_EV - EPS_EV
        if scheme == "S-scheme":
            ok &= step
        elif scheme == "Type-II":
            ok &= ~step
    rhe = lambda ev: -4.44 - ev                                                     # E_VACUUM_NHE - E
    red = rhe(cb[-1] if scheme == "Type-II" else cb[0])
    ox = rhe(vb[0] if scheme == "Type-II" else vb[-1])
    if tgt.reduction is not None:
        ok &= red <= tgt.reduction
    if tgt.oxidation is not None:
        ok &= ox >= tgt.oxidation
    if scheme == "Z-scheme":
        lo, hi = np.sort([rhe(cb[1]), rhe(vb[0])], axis=0)
        ok &= np.any([(lo <= e) & (e <= hi) for e in MEDIATORS.values()], axis=0)
    return float(ok.mean())


def visible_score(gap_ev: float) -> float:
    """0 for a UV-only absorber (edge <= 380 nm), 1 for an edge at 700 nm or beyond."""
    return float(np.clip((edge_nm(gap_ev) - 380.0) / 320.0, 0, 1))


# ------------------------------------------------------------------------------------------------ one design
def choose_scheme(h: Material, l: Material, tgt: ApplicationTarget) -> Tuple[Optional[str], Optional[ChainCheck], str]:
    """(scheme, check, note) for the pair, h having the higher CB. scheme is None when nothing works; note says why."""
    msg = _staggered(h, l, MIN_OFFSET_EV)
    if msg:
        return None, None, msg
    d = h.ef_ev - l.ef_ev
    if d >= AMBIGUOUS_EF_EV - EPS_EV:
        order = [("S-scheme", True)]
    elif d <= -AMBIGUOUS_EF_EV + EPS_EV:
        order = [("Type-II", True)]
    else:
        order = [("S-scheme", False), ("Type-II", True)]
    found, first = [], None
    for scheme, strict in order:
        chk = check_chain([h, l], tgt, scheme, require_mechanism=strict)
        first = first or chk
        if chk.valid:
            margins = [x for x in chk.margins(tgt) if x == x]
            found.append((min(margins) if margins else 0.0, scheme, chk))
    if found:
        if len(order) == 1:
            _, scheme, chk = found[0]
            return scheme, chk, ""
        _, scheme, chk = min(found, key=lambda t: t[0])              # undecided: never take the more optimistic window
        note = ("the Fermi levels are too close to decide the route; margins are those of the less favourable one (Type-II)"
                if len(found) > 1 else
                f"the Fermi levels are too close to decide the route, and it reaches the target only as {scheme}")
        return scheme, chk, note
    z = check_chain([h, l], tgt, "Z-scheme", require_mediator=True)
    if z.valid:
        dissolved = [m for m in z.mediators if "(solid" not in m and "rGO" not in m]
        solid = [m for m in z.mediators if m not in dissolved]
        kinds = "; ".join(x for x in ("dissolved couple: " + ", ".join(dissolved) if dissolved else "",
                                      "solid conductor: " + ", ".join(solid) if solid else "") if x)
        return "Z-scheme", z, f"works only with a mediator ({kinds})"
    return None, None, "; ".join(first.reasons) or "no route reaches the target potentials"


def _ef_origin(m: Material) -> Tuple[float, str]:
    if m.fermi_estimated:
        return 0.0, "guessed (mid-gap)"
    if min(abs(m.ef_ev - (m.cb_ev - 0.2)), abs(m.ef_ev - (m.vb_ev + 0.2))) < 0.011:
        return 0.3, "assumed (0.2 eV from a band edge)"
    return 0.7, "stored value"


def _edge_support(m: Material) -> Tuple[float, str]:
    cls = m.evidence_class
    v = {"experimental": 1.0, "calculated": 0.6, "unverified": 0.4, "estimated": 0.2}[cls]
    if m.has_range and v < 0.7 and m.doi.strip():          # a range without a paper is no better than the single value
        return 0.7, "reported range from papers"
    return v, cls


def assess(mats: Sequence[Material], target: ApplicationTarget, scheme: str, chk: ChainCheck, note: str = "") -> Assessment:
    """Score the nine aspects of a valid design. ``mats`` run from the reducing (higher CB) to the oxidising member."""
    ms = list(mats)
    names = [m.formula for m in ms]
    itfs = chk.interfaces or equilibrate_chain(ms)
    a: Dict[str, float] = {}
    why: Dict[str, str] = {}
    warn: List[str] = []

    margins = [x for x in chk.margins(target) if x == x]
    a["redox"] = float(np.clip(min(margins) / 0.30, 0, 1)) if margins else 0.5
    cb_m, vb_m = chk.margins(target)
    why["redox"] = "; ".join(s for s in (f"electrons {chk.cb_red:+.2f} V ({cb_m:+.2f} V to spare)" if cb_m == cb_m else "",
                                         f"holes {chk.vb_ox:+.2f} V ({vb_m:+.2f} V to spare)" if vb_m == vb_m else "") if s)

    steps = [h.ef_ev - l.ef_ev for h, l in zip(ms, ms[1:])]
    if scheme == "Z-scheme":
        a["mechanism"] = 0.4
        why["mechanism"] = note
        warn.append("needs a redox mediator")
    else:
        want = 1.0 if scheme == "S-scheme" else -1.0
        step = min(want * s for s in steps)
        undecided = step < AMBIGUOUS_EF_EV - EPS_EV
        a["mechanism"] = 0.3 if undecided else float(np.clip(step / 0.30, 0, 1))
        why["mechanism"] = f"smallest Fermi step {min(steps, key=abs):+.2f} eV for the {scheme}" + (f"; {note}" if note else "")
        if undecided:
            warn.append("route undecided by the Fermi levels")
        trust = min(_ef_origin(m)[0] for m in ms)
        cap = 0.4 if trust == 0.0 else 0.7 if trust < 0.5 else 1.0
        if a["mechanism"] > cap:
            a["mechanism"] = cap
            why["mechanism"] += f" (limited to {cap:g}: an E_F is {'guessed' if trust == 0.0 else 'assumed'})"

    a["robust"] = p_valid(ms, target, scheme)
    why["robust"] = f"still works in {100 * a['robust']:.0f} % of {N_SAMPLES} draws of band edges and Fermi levels"
    if a["robust"] < 0.6:
        warn.append(f"fragile: works in only {100 * a['robust']:.0f} % of uncertainty draws")

    vis = [visible_score(m.gap) for m in ms]
    a["light"] = max(vis) if scheme == "Type-II" else float(np.mean(vis))      # S/Z-scheme needs every member excited
    why["light"] = ", ".join(f"{m.formula} absorbs to {edge_nm(m.gap):.0f} nm" for m in ms)
    uv = [m.formula for m in ms if edge_nm(m.gap) < 400]
    if uv and scheme != "Type-II":
        warn.append("needs UV light for " + ", ".join(uv))

    if all((m.eps_r, m.doping_cm3, m.size_nm) == _DEFAULT_PARTICLE for m in ms):
        a["separation"] = float("nan")          # it would only repeat the Fermi step, already scored as the route
        why["separation"] = "not judged: no doping or particle size entered (default 100 nm, 1e17 cm^-3 for every material)"
    else:
        order = ["none", "weak", "moderate", "strong"]
        ext = min((i.extent_class for i in itfs), key=order.index)
        a["separation"] = {"none": 0.1, "weak": 0.4, "moderate": 0.75, "strong": 1.0}[ext]
        why["separation"] = f"{ext} bending ({min(i.bend_total for i in itfs):.2f} eV develops)"
        if any(i.fully_depleted for i in itfs):
            warn.append("particles thinner than the depletion layer")

    rr = symmetry_rule(ms[0], ms[1]) if len(ms) == 2 else chain_rule(ms)
    if rr.status == "pass":
        a["interface"] = float(_mismatch_score(rr.deviation_pct))
        why["interface"] = f"symmetry rule obeyed (deviation {rr.deviation_pct:.1f} %)"
    elif rr.status == "fail":
        a["interface"] = 0.1
        why["interface"] = "symmetry rule not obeyed: " + "; ".join(rr.reasons)
        warn.append("crystal mismatch")
    else:
        a["interface"] = 0.4
        why["interface"] = "no crystal structure in the table: not judged (scored 0.4)"

    holes = ms[0] if scheme == "Type-II" else ms[-1]            # where the oxidising holes end up
    score = {m.formula: float(np.clip((m.stability - 1) / 4, 0, 1)) for m in ms}
    a["stability"] = min(v if n == holes.formula else 0.5 + 0.5 * v for n, v in score.items())
    why["stability"] = f"holes stay on {holes.formula} ({holes.stability:g}/5); " + ", ".join(
        f"{m.formula} {m.stability:g}/5" for m in ms if m is not holes)
    if holes.stability <= 2:
        warn.append(f"photocorrosion risk: {holes.formula} keeps the holes")
    elif min(m.stability for m in ms) <= 2:
        warn.append("low stability: " + ", ".join(m.formula for m in ms if m.stability <= 2))

    tox = max(m.toxicity for m in ms)
    a["toxicity"] = float(np.clip(1 - (tox - 1) / 4, 0, 1))
    why["toxicity"] = f"worst member {tox:g}/5"
    if tox >= 4:
        warn.append("toxic: " + ", ".join(m.formula for m in ms if m.toxicity >= 4))

    cost = float(np.mean([m.cost for m in ms]))
    a["cost"] = float(np.clip(1 - (cost - 1) / 4, 0, 1))
    why["cost"] = f"mean {cost:.1f}/5"
    if max(m.cost for m in ms) >= 4:
        warn.append("scarce or precious: " + ", ".join(m.formula for m in ms if m.cost >= 4))

    support = [(0.5 * _edge_support(m)[0] + 0.5 * _ef_origin(m)[0], m) for m in ms]
    a["data"] = float(min(s for s, _ in support))
    why["data"] = "; ".join(f"{m.formula}: edges {_edge_support(m)[1]}, E_F {_ef_origin(m)[1]}" for _, m in support)
    if any(m.evidence_class == "estimated" for m in ms):
        warn.append("estimated band edges")
    if any(m.type_conflict for m in ms):
        warn.append("stored E_F contradicts the carrier type")
    if any(_ef_origin(m)[0] < 0.5 for m in ms) and scheme != "Z-scheme":
        warn.append("route rests on an assumed E_F")
    return Assessment(ms, target, scheme, chk, {k: round(a[k], 3) for k in ASPECT_KEYS}, why, warn)


def _scheme_family(claim: str) -> str:
    return "Type-II" if claim == "Type-II" else "S/Z" if claim in ("S-scheme", "Z-scheme") else ""


# ------------------------------------------------------------------------------------------------ literature
class _Literature:
    """Already reported? Curated list and saved checks first, then the mined abstract list (curated materials only)."""

    def __init__(self, db: Optional[MaterialDatabase] = None):
        self.cache = reported.load_cache()
        self.curated = reported.load_curated()
        self.mined: Dict[str, Tuple[int, str]] = {}
        for _, r in benchmark.load_benchmark().iterrows():
            self.mined[reported.pair_key((r["a"], r["b"]))] = (int(r["n_papers"]), str(r["claim"] or "unclear"))
        groups = [m.group for m in (db or MaterialDatabase()).materials.values()]
        self.shared = {g for g in set(groups) if groups.count(g) > 1}

    def claim(self, names: Sequence[str]) -> str:
        hit = self.mined.get(reported.pair_key(names)) if len(names) == 2 else None
        return hit[1] if hit else ""

    def status(self, names: Sequence[str]) -> Tuple[str, bool]:
        """(text, is_new). 'New' means nothing was found - not that nothing exists."""
        saved = reported.status(names, self.cache, self.curated)
        hit = self.mined.get(reported.pair_key(names)) if len(names) == 2 else None
        if saved.startswith(("curated", "experimental", "theory", "reported")):
            return saved, False
        if hit:
            forms = [Material(n, 0, -1).group for n in names]
            forms = [g for g in forms if g in self.shared]
            return f"in {hit[0]} abstract(s){' (all forms of ' + ', '.join(forms) + ')' if forms else ''}: {hit[1]}", False
        if saved == reported.NONE_FOUND:
            return "no paper found", True
        return "not found yet (check literature)", True


# ------------------------------------------------------------------------------------------------ the search
def _resolve_targets(targets) -> List[ApplicationTarget]:
    if targets is None or targets == "all":
        return list(TARGETS.values())
    if isinstance(targets, (str, ApplicationTarget)):
        targets = [targets]
    return [resolve_target(t) if isinstance(t, str) else t for t in targets]


def partner_pool(db: MaterialDatabase, base: str, partners: Optional[Sequence[str]] = None, *, include_fetched: bool = False,
                 max_toxicity: int = 5) -> List[Material]:
    """The materials tried as partners: the given ones, or every usable material that is not the base itself."""
    own = db[base].group
    if partners:
        pool = [db[f] for f in dict.fromkeys(partners)]
    else:
        pool = [m for m in db.usable(0.5, 5.0) if include_fetched or m.family != "fetched"]
        pool = [m for m in pool if m.toxicity <= max_toxicity]
    return [m for m in pool if m.group != own]


def _row(x: Assessment, base: str, lit: _Literature) -> Dict[str, object]:
    names = [m.formula for m in x.members]
    others = [n for n in names if n != base]
    text, new = lit.status(names)
    cb_m, vb_m = x.check.margins(x.target)
    warn = list(x.warnings)
    claimed, predicted = _scheme_family(lit.claim(names)), "Type-II" if x.scheme == "Type-II" else "S/Z"
    if claimed and claimed != predicted and x.scheme != "Z-scheme":
        warn.append(f"abstracts mostly claim {lit.claim(names)}, the rules give {x.scheme}")
    row: Dict[str, object] = {
        "Design": " | ".join(names), "Partner": " + ".join(others), "Members": len(names), "Target": x.target.name, "Scheme": x.scheme,
        "CB margin (V)": round(cb_m, 2), "VB margin (V)": round(vb_m, 2),
        "dEf (eV)": round(min((h.ef_ev - l.ef_ev for h, l in zip(x.members, x.members[1:])), key=abs), 2),
        "Visible": any(edge_nm(m.gap) >= VISIBLE_NM for m in x.members),
        "Reported": text, "New": new, "Warnings": "; ".join(warn) or "none"}
    row.update({"a_" + k: v for k, v in x.aspects.items()})
    return row


def _chains_through(b: Material, pool: Sequence[Material], tgt: ApplicationTarget) -> List[Tuple[Material, ...]]:
    """Every double S-scheme chain (reducing member first) that contains ``b`` and reaches the target."""
    mats = [b] + list(pool)
    cb, vb, ef = (np.array([getattr(m, k) for m in mats]) for k in ("cb_ev", "vb_ev", "ef_ev"))
    grp = np.array([m.group for m in mats])
    low = MIN_OFFSET_EV - EPS_EV
    A = ((cb[:, None] - cb[None, :] >= low) & (vb[:, None] - vb[None, :] >= low) & (vb[:, None] <= cb[None, :])
         & (ef[:, None] - ef[None, :] >= AMBIGUOUS_EF_EV - EPS_EV) & (grp[:, None] != grp[None, :]))
    start = np.array([tgt.reduction_ok(m.cb_rhe) for m in mats])
    end = np.array([tgt.oxidation_ok(m.vb_rhe) for m in mats])
    down = lambda i: np.flatnonzero(A[i])
    up = lambda i: np.flatnonzero(A[:, i])
    paths = [(0, j, k) for j in down(0) for k in down(j)] if start[0] else []            # base reduces
    paths += [(i, 0, k) for i in up(0) if start[i] for k in down(0)]                     # base bridges
    paths += [(i, j, 0) for j in up(0) for i in up(j) if start[i]] if end[0] else []     # base oxidises
    return [tuple(mats[p] for p in path) for path in paths
            if end[path[2]] and len({grp[p] for p in path}) == 3]


def _cheap_score(ms: Sequence[Material], tgt: ApplicationTarget) -> float:
    """Quick stand-in for the full score, used only to choose among very many chains with fetched compounds."""
    margins = [x for x in ((tgt.reduction - ms[0].cb_rhe) if tgt.reduction is not None else None,
                           (ms[-1].vb_rhe - tgt.oxidation) if tgt.oxidation is not None else None) if x is not None]
    return (20 * min(1.0, min(margins, default=0.15) / 0.30) + 15 * float(np.mean([visible_score(m.gap) for m in ms]))
            + 15 * (min(m.stability for m in ms) - 1) / 4 + 10 * min(_edge_support(m)[0] + _ef_origin(m)[0] for m in ms) / 2)


def find_partners(db: MaterialDatabase, base: str, partners: Optional[Sequence[str]] = None, targets=None, *,
                  include_fetched: bool = False, triples: bool = False, max_toxicity: int = 5,
                  progress: Optional[Callable[[float, str], None]] = None, cancel=None) -> PartnerResult:
    """Every design that contains ``base`` and works for at least one target.

    ``partners=None`` tries all curated materials (``include_fetched`` adds the fetched ones); ``targets=None`` or
    ``"all"`` tries every target. ``triples=True`` adds double S-scheme chains of the base with two partners.
    After ``cancel`` only the targets that were checked completely are kept, and nothing is listed as rejected.
    """
    if base not in db:
        raise KeyError(f"unknown material {base!r}")
    b = db[base]
    tgts = _resolve_targets(targets)
    pool = partner_pool(db, base, partners, include_fetched=include_fetched, max_toxicity=max_toxicity)
    variants = [f for f in dict.fromkeys(partners or []) if db[f].group == b.group and f != base]
    if partners and base in partners:
        variants.insert(0, base)
    lit = _Literature(db)
    rows: List[Dict[str, object]] = []
    worked: set = set()
    why_not: Dict[str, str] = {}
    notes: List[str] = []
    done: List[str] = []
    stopped = lambda: cancel is not None and cancel.is_set()
    if triples and len(pool) < 2:
        notes.append("three-material chains need at least two partners besides the base material and its variants")
    for i, tgt in enumerate(tgts):
        if progress:
            progress(i / len(tgts), tgt.name)
        found: List[Dict[str, object]] = []
        for p in pool:
            if stopped():
                break
            h, l = (b, p) if b.cb_ev >= p.cb_ev else (p, b)
            scheme, chk, note = choose_scheme(h, l, tgt)
            if scheme is None:
                why_not.setdefault(p.formula, note)
                continue
            worked.add(p.formula)
            found.append(_row(assess([h, l], tgt, scheme, chk, note), base, lit))
        if triples and len(pool) >= 2 and not stopped():
            chains = _chains_through(b, pool, tgt)
            fetched = [c for c in chains if any(m.family == "fetched" and m is not b for m in c)]
            if len(fetched) > MAX_FETCHED_CHAINS:
                notes.append(f"{tgt.name}: {len(fetched)} chains use fetched compounds; the {MAX_FETCHED_CHAINS} most promising "
                             "by a quick estimate were assessed (all built-in chains are included)")
                keep = sorted(fetched, key=lambda c: -_cheap_score(c, tgt))[:MAX_FETCHED_CHAINS]
                used = {id(c) for c in fetched} - {id(c) for c in keep}
                chains = [c for c in chains if id(c) not in used]
            for ms in chains:
                if stopped():
                    break
                chk = check_chain(ms, tgt, "S-scheme")
                if chk.valid:
                    worked.update(m.formula for m in ms if m.formula != base)
                    found.append(_row(assess(ms, tgt, "S-scheme", chk), base, lit))
        if stopped():
            notes.append(f"stopped: only {len(done)} of {len(tgts)} targets were checked completely")
            break
        rows += found
        done.append(tgt.name)
    if progress:
        progress(1.0, "")
    rejected = [] if len(done) < len(tgts) else [
        {"Partner": p.formula, "Why it does not work": why_not.get(p.formula, "")} for p in pool if p.formula not in worked]
    rejected += [{"Partner": f, "Why it does not work": "a variant of the base material itself, not a junction"} for f in variants]
    return PartnerResult(base, done, pd.DataFrame(rows), pd.DataFrame(rejected, columns=["Partner", "Why it does not work"]), notes)


def refresh_literature(res: PartnerResult) -> None:
    """Re-read the Reported / New columns after a literature check, without recomputing the designs."""
    if res is None or res.designs.empty:
        return
    lit = _Literature()
    status = {d: lit.status(d.split(" | ")) for d in res.designs["Design"].unique()}
    res.designs["Reported"] = res.designs["Design"].map(lambda d: status[d][0])
    res.designs["New"] = res.designs["Design"].map(lambda d: status[d][1]).astype(bool)


# ------------------------------------------------------------------------------------------------ ranking
def score_rows(designs: pd.DataFrame, weights: Optional[Dict[str, float]] = None) -> pd.Series:
    """0-100: weighted mean of the judged aspects (a NaN aspect is left out), x 0.92 for every member beyond two."""
    w = {**DEFAULT_WEIGHTS, **(weights or {})}
    unknown = set(w) - set(ASPECT_KEYS)
    if unknown:
        raise ValueError(f"unknown aspect(s) {', '.join(sorted(unknown))}; choose from {', '.join(ASPECT_KEYS)}")
    weight = np.array([max(0.0, w[k]) for k in ASPECT_KEYS])
    if weight.sum() <= 0:
        raise ValueError("at least one weight must be above zero")
    values = designs[["a_" + k for k in ASPECT_KEYS]].to_numpy(float)
    total = (~np.isnan(values) * weight).sum(axis=1)
    mean = np.divide(np.nansum(values * weight, axis=1), total, out=np.zeros(len(values)), where=total > 0)
    return pd.Series(100 * mean * CHAIN_PENALTY ** (designs["Members"].to_numpy() - 2), index=designs.index).round(1)


def rank(res: PartnerResult, weights: Optional[Dict[str, float]] = None, *, target: Optional[str] = None,
         new_only: bool = False, visible_only: bool = False) -> pd.DataFrame:
    """Best designs first. With one ``target`` (or a single-target search): one row per design for that target.

    Over several targets: one row per design; ``Score`` is the mean over all of them (0 where it does not work), and the
    other columns describe its best target. ``visible_only`` drops designs in which no member absorbs visible light."""
    d = res.designs
    if d.empty:
        return d
    d = d.assign(Score=score_rows(d, weights))
    if new_only:
        d = d[d["New"]]
    if visible_only:
        d = d[d["Visible"]]
    if target:
        d = d[d["Target"] == resolve_target(target).name]
    if d.empty:
        return d
    d = d.sort_values(["Score", "Design"], ascending=[False, True])
    if target is None and len(res.targets) > 1:
        n = len(res.targets)
        total = d.groupby("Design")["Score"].sum()
        count = d.groupby("Design").size()
        mediated = d[d["Scheme"] == "Z-scheme"].groupby("Design").size()
        water = d[d["Target"] == "water splitting"].set_index("Design")
        d = d.drop_duplicates("Design").rename(columns={"Target": "Best target", "Score": "Best score"})
        d["Score"] = d["Design"].map(total / n).round(1)
        d["Works for"] = [f"{count[k]} of {n}" + (f" ({mediated[k]} need a mediator)" if k in mediated else "") for k in d["Design"]]
        if "water splitting" in res.targets:
            d["Water splitting"] = ["no" if k not in water.index else f"{water.at[k, 'Score']:.0f}" +
                                    (" (mediator)" if water.at[k, "Scheme"] == "Z-scheme" else "") for k in d["Design"]]
        d = d.sort_values(["Score", "Design"], ascending=[False, True])
    d = d.reset_index(drop=True)
    d.insert(0, "Rank", np.arange(1, len(d) + 1))
    first = ["Rank", "Partner", "Design", "Score", "Water splitting", "Best target", "Best score", "Works for", "Scheme", "Reported"]
    cols = [c for c in first if c in d.columns]
    cols += ["a_" + k for k in ASPECT_KEYS] + ["CB margin (V)", "VB margin (V)", "dEf (eV)", "Warnings"]
    cols += [c for c in d.columns if c not in cols]
    return d[cols]


def best_per_target(res: PartnerResult, weights: Optional[Dict[str, float]] = None, *, new_only: bool = False,
                    visible_only: bool = False, top: int = 3) -> pd.DataFrame:
    """For every target the best ``top`` designs ('water splitting and all other purposes' at one glance)."""
    rows = []
    for t in res.targets:
        d = rank(res, weights, target=t, new_only=new_only, visible_only=visible_only)
        row = {"Target": t, "Designs that work": len(d)}
        for k in range(top):
            row[f"Choice {k + 1}"] = f"{d.iloc[k]['Design']} ({d.iloc[k]['Score']:.0f}, {d.iloc[k]['Scheme']})" if len(d) > k else "-"
        rows.append(row)
    return pd.DataFrame(rows)


def explain(db: MaterialDatabase, members: Sequence[str], target: str, weights: Optional[Dict[str, float]] = None) -> str:
    """Plain-text reasoning behind one design: every aspect, the warnings, co-catalysts and what to measure."""
    tgt = resolve_target(target)
    ms = sorted((db[n] for n in members), key=lambda m: -m.cb_ev)
    if len({m.group for m in ms}) < len(ms):
        return (" | ".join(m.formula for m in ms) + f"  for  {tgt.name}\n\n"
                "Does not work: variants of one material are not a junction")
    if len(ms) == 2:
        scheme, chk, note = choose_scheme(ms[0], ms[1], tgt)
    else:
        chk, note = check_chain(ms, tgt, "S-scheme"), ""
        scheme = "S-scheme" if chk.valid else None
        note = "; ".join(chk.reasons)
    head = " | ".join(m.formula for m in ms) + f"  for  {tgt.name}"
    if scheme is None:
        return f"{head}\n\nDoes not work: {note}"
    x = assess(ms, tgt, scheme, chk, note)
    w = {**DEFAULT_WEIGHTS, **(weights or {})}
    frame = pd.DataFrame([{"Members": len(ms), **{"a_" + k: v for k, v in x.aspects.items()}}])
    out = [head, f"{scheme} (reducing member first); total {score_rows(frame, w).iloc[0]:.0f} of 100", ""]
    for k in ASPECT_KEYS:
        value = "   -" if x.aspects[k] != x.aspects[k] else f"{x.aspects[k]:>4.2f}"
        out.append(f"  {TITLES[k]:<22} {value}  (weight {w[k]:g})  {x.why[k]}")
    out += ["", "Warnings: " + ("; ".join(x.warnings) or "none flagged")]
    book = _Literature(db)
    names = [m.formula for m in ms]
    out.append(f"Literature: {book.status(names)[0]}")
    claim = book.claim(names)
    if _scheme_family(claim) and _scheme_family(claim) != ("Type-II" if scheme == "Type-II" else "S/Z"):
        out.append(f"  Note: the abstracts mostly claim {claim}; a direct Z-scheme in papers corresponds to the S-scheme here.")
    if tgt.reduction is not None:
        out.append("Co-catalyst for the reduction side: " + ", ".join(c for c, _ in HER_COCAT[:3]))
    if tgt.oxidation is not None:
        out.append("Co-catalyst for the oxidation side: " + ", ".join(c for c, _ in OER_COCAT[:3]))
    out += ["", "Not judged: " + "; ".join(NOT_JUDGED) + ".",
            "Measure before relying on it: Fermi level of each member (UPS / Kelvin probe), band edges (Mott-Schottky, UV-Vis Tauc),",
            "charge-transfer direction (in-situ irradiated XPS or KPFM). The route label alone is not evidence."]
    return "\n".join(out)
