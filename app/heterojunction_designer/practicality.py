"""Practical ranking: the best *realistic* single (pair) and double (3-material) junctions per target.

Thermodynamic validity (see ``screening``) is necessary but not sufficient. A design that works on
paper may use Cd, photocorrode in water, need Ta/In/Ag, or have no margin for error. This module
filters and ranks valid designs with transparent, adjustable criteria:

    score = w_light*light + w_cost*cost + w_tox*toxicity + w_stab*stability
          + w_margin*margin + w_lspr*lspr
    then  x 0.92 per extra material (more interfaces = harder synthesis)
          x 0.85 when an S-scheme conclusion rests on a guessed (mid-gap) Fermi level

All parts are 0..1 (1 = best):
    light   crude absorption-edge score (``screening.light_score``)
    cost    1 - (mean material cost - 1)/4            (cost 1 = cheap/abundant ... 5 = scarce/precious)
    tox     1 - (worst toxicity - 1)/4                (the worst member decides)
    stab    mean of (stability-1)/4 and its minimum   (photocorrosion / water stability)
    margin  min(CB margin, VB margin)/0.3, clipped    (headroom above/below the redox potentials)
    lspr    best plasmonic metal decorating the electron-collecting member (see ``PLASMONICS``)

The cost / toxicity / stability numbers are *qualitative 1-5 expert scores* stored in
``materials.csv`` - review and correct them for your own conditions.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from .materials import Material, MaterialDatabase
from .plasmonics import PLASMONICS, lspr_option  # noqa: F401 (re-exported)
from .screening import check_chain, generate_chains, generate_pairs, robustness
from .vacancies import vacancy_effects
from .targets import APP_NAMES, resolve_target

WEIGHTS: Dict[str, float] = dict(light=0.25, cost=0.15, tox=0.20, stab=0.20, margin=0.10, lspr=0.10)
CHAIN_PENALTY = 0.92
ESTIMATED_EF_PENALTY = 0.85


def _concerns(mats: Sequence[Material], row_ef_est: bool, scheme: str, partial: bool) -> str:
    c = []
    for m in mats:
        if m.toxicity >= 4:
            c.append(f"toxic: {m.formula}")
        if m.cost >= 4:
            c.append(f"costly/scarce: {m.formula}")
        if m.stability <= 2:
            c.append(f"photocorrosion risk: {m.formula}")
    for m in mats:
        if m.type_conflict:
            c.append(f"{m.formula} is usually {m.carrier}-type but its stored E_F is in the {'upper' if m.carrier == 'p' else 'lower'} half of the gap")
    if row_ef_est:
        c.append("E_F guessed -> verify with UPS/KPFM")
    return "; ".join(c) if c else "none flagged"


def score_design(mats: Sequence[Material], light: float, cb_margin: float, vb_margin: float, edge_nm: float,
                 scheme: str, ef_estimated: bool, weights: Optional[Dict[str, float]] = None,
                 use_lspr: bool = True, max_toxicity: int = 4) -> Dict[str, object]:
    w = {**WEIGHTS, **(weights or {})}
    cost = 1.0 - (np.mean([m.cost for m in mats]) - 1.0) / 4.0
    tox = 1.0 - (max(m.toxicity for m in mats) - 1.0) / 4.0
    st = [(m.stability - 1.0) / 4.0 for m in mats]
    stab = 0.5 * float(np.mean(st)) + 0.5 * min(st)
    finite = [x for x in (cb_margin, vb_margin) if x == x]
    margin = float(np.clip((min(finite) if finite else 0.3) / 0.3, 0.0, 1.0))
    host = mats[-1] if scheme == "Type-II" else mats[0]       # electron collector
    lo = lspr_option(host, edge_nm, max_toxicity) if use_lspr else {}
    lspr = float(lo.get("score", 0.0))
    total = (w["light"] * light + w["cost"] * cost + w["tox"] * tox + w["stab"] * stab
             + w["margin"] * margin + w["lspr"] * lspr) / sum(w.values())
    total *= CHAIN_PENALTY ** (len(mats) - 2)
    if ef_estimated and scheme == "S-scheme":
        total *= ESTIMATED_EF_PENALTY
    return dict(score=total, light=light, cost=cost, tox=tox, stab=stab, margin=margin, lspr=lspr, lspr_option=lo)


def _fmt_lspr(lo: Dict[str, object], host: str = "host") -> str:
    return f"{lo['metal']} on {host} (+{lo['gain_nm']} nm, barrier {lo['barrier_ev']} eV)" if lo else "-"


def _subset(db: MaterialDatabase, max_toxicity: int, ok: Optional[Callable[[Material], bool]] = None) -> MaterialDatabase:
    sub = MaterialDatabase(load_builtins=False)
    for m in db.materials.values():
        if m.toxicity <= max_toxicity and (ok is None or ok(m)):
            sub.materials[m.formula] = m
    return sub


def best_designs(db: MaterialDatabase, target, kind: str = "single", *, top: int = 5, max_toxicity: int = 4,
                 weights: Optional[Dict[str, float]] = None, use_lspr: bool = True,
                 schemes: Sequence[str] = ("S-scheme", "Type-II", "Z-scheme"),
                 with_robustness: bool = True, n_mc: int = 200, max_repeat: Optional[int] = None,
                 min_margin: float = 0.0, base: Optional[str] = None,
                 must_include: Sequence[str] = (), material_ok: Optional[Callable[[Material], bool]] = None,
                 min_edge_nm: float = 0.0, min_p_valid: float = 0.0) -> pd.DataFrame:
    """Top ``top`` practical designs. kind = 'single' (2 materials), 'double' (3, S-scheme chain)
    or 'triple' (4). ``max_toxicity`` excludes materials above that 1-5 score before the search
    (4 keeps V/Co/Ni-type materials but drops Cd and Pb compounds; use 5 to allow everything).
    ``min_margin`` (V) drops designs whose CB or VB headroom to the redox level is smaller.
    ``base`` (e.g. 'ZnO') keeps only designs that contain that material, so you get the best
    partners / bridges for one base material (the base is never excluded by the toxicity cap).
    ``max_repeat`` limits how often any other material may appear in the list (default 2, or 3
    when top > 10).

    Extra conditions (used by :mod:`heterojunction_designer.advisor`): ``must_include`` - every listed
    material must be in the design (never removed by the caps); ``material_ok`` - predicate that every
    other material must satisfy (cost, stability, elements ...); ``min_edge_nm`` - the design's
    absorption edge must reach at least this wavelength; ``min_p_valid`` - minimum Monte-Carlo
    probability (0-1) that the design survives data scatter (forces the Monte-Carlo step)."""
    tgt = resolve_target(target) if isinstance(target, str) else target
    length = {"single": 2, "double": 3, "triple": 4}[kind]
    sub = _subset(db, max_toxicity, material_ok)
    must = list(must_include)
    if base is not None and base not in must:
        must.append(base)
    must_groups = set()
    for b in must:
        if b not in db:
            raise KeyError(f"material {b!r} not in database")
        sub.materials[b] = db[b]
        must_groups.add(db[b].group)
    if min_p_valid > 0:
        with_robustness = True
    if max_repeat is None:
        max_repeat = 2 if top <= 10 else 3
    rows: List[dict] = []
    if length == 2:
        for sch in schemes:
            df = generate_pairs(sub, tgt, sch, require_mediator=(sch == "Z-scheme"))
            for r in df.to_dict("records"):
                rows.append(dict(names=[r["Reducing side (H)"], r["Oxidising side (L)"]], scheme=sch,
                                 light=r["Light score"], cbm=r["CB margin (V)"], vbm=r["VB margin (V)"],
                                 edge=r["Absorption edge (nm)"], ef=bool(r["Ef estimated"]),
                                 partial=bool(r["Partial bending"]), drive=r["Driving force (V)"]))
    else:
        df = generate_chains(sub, tgt, length)
        order = ["RP"] + sorted(c for c in df.columns if c.startswith("BP") and " " not in c) + ["OP"]
        if df.empty:
            return pd.DataFrame()
        for r in df.to_dict("records"):
            rows.append(dict(names=[r[c] for c in order], scheme="S-scheme", light=r["Light score"],
                             cbm=r["CB margin (V)"], vbm=r["VB margin (V)"], edge=r["Absorption edge (nm)"],
                             ef=bool(r["Ef estimated"]), partial=bool(r["Partial bending"]), drive=r["Driving force (V)"]))
    out = []
    for r in rows:
        if must_groups and not must_groups <= {sub[n].group for n in r["names"]}:
            continue
        if r["edge"] < min_edge_nm:
            continue
        finite = [x for x in (r["cbm"], r["vbm"]) if x == x]
        if finite and min(finite) < min_margin:
            continue
        mats = [sub[n] for n in r["names"]]
        s = score_design(mats, r["light"], r["cbm"], r["vbm"], r["edge"], r["scheme"], r["ef"], weights, use_lspr, max_toxicity)
        out.append({"Kind": kind, "Design": " | ".join(r["names"]), "_names": r["names"], "Scheme": r["scheme"],
                    "Types": "|".join(m.carrier_type for m in mats),
                    "Oxygen vacancy": "|".join(vacancy_effects(mats, r["scheme"])),
                    "Practical score": round(s["score"], 3), "Light": round(s["light"], 2), "Cost": round(s["cost"], 2),
                    "Toxicity": round(s["tox"], 2), "Stability": round(s["stab"], 2), "Margin": round(s["margin"], 2),
                    "LSPR option": _fmt_lspr(s["lspr_option"], (mats[-1] if r["scheme"] == "Type-II" else mats[0]).formula), "CB margin (V)": r["cbm"], "VB margin (V)": r["vbm"],
                    "Driving force (V)": r["drive"], "Absorption edge (nm)": r["edge"],
                    "Concerns": _concerns(mats, r["ef"], r["scheme"], r["partial"])})
    if not out:
        return pd.DataFrame()
    res = pd.DataFrame(out).sort_values("Practical score", ascending=False).reset_index(drop=True)
    # diversity: no material appears in more than ``max_repeat`` of the shortlisted designs
    short = []
    seen: Dict[str, int] = {}
    used_sets = set()
    limit = (max(top * 8, 40) if min_p_valid > 0 else max(top * 4, 20)) if with_robustness else top
    for i, r in res.iterrows():
        groups = [sub[n].group for n in r["_names"]]
        key = frozenset(groups)
        if key in used_sets or any(seen.get(g, 0) >= max_repeat for g in groups if g not in must_groups):
            continue                      # same materials under another scheme / polymorph, or over-used material
        used_sets.add(key)
        for g in groups:
            seen[g] = seen.get(g, 0) + 1
        short.append(i)
        if len(short) >= limit:
            break
    res = res.loc[short].reset_index(drop=True)
    if with_robustness:
        pv = []
        for _, r in res.iterrows():
            rb = robustness([sub[n] for n in r["_names"]], tgt, r["Scheme"], n=n_mc,
                            require_mechanism=(r["Scheme"] != "Z-scheme"))
            pv.append(round(rb["p_valid"], 2))
        res["P(valid)"] = pv
        res["Final score"] = (res["Practical score"] * (0.5 + 0.5 * res["P(valid)"])).round(3)
        if min_p_valid > 0:
            res = res[res["P(valid)"] >= min_p_valid - 1e-9]
        res = res.sort_values("Final score", ascending=False)
    else:
        res["Final score"] = res["Practical score"]
    res = res.head(top).reset_index(drop=True)
    res.insert(0, "Rank", np.arange(1, len(res) + 1))
    return res


def best_for_all_targets(db: MaterialDatabase, *, top: int = 3, **kw) -> pd.DataFrame:
    """One long table: the top ``top`` single and double designs for every built-in target."""
    parts = []
    for name in APP_NAMES:
        for kind in ("single", "double"):
            df = best_designs(db, name, kind, top=top, **kw)
            if not df.empty:
                df.insert(0, "Target", name)
                parts.append(df.drop(columns=["_names"]))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
