"""Screening of two-material junctions and N-material chains (double / triple S-scheme ...).

Selection rules (all potentials V vs RHE; "higher band" = more negative potential)
----------------------------------------------------------------------------------
Interface H|L is *staggered (type II)* when the higher-band material H has CB_H above CB_L and
VB_H above VB_L by at least ``min_offset`` and VB_H lies below CB_L (otherwise the gap is
broken / type III). The scheme is then fixed by the carrier path:

* **Type-II**  : e- collect in the lower CB (L), h+ in the higher VB (H).
                 usable window = CB_L ... VB_H  (the *inner* edges!).
* **S-scheme** : e- stay in the higher CB (H), h+ in the lower VB (L).
                 usable window = CB_H ... VB_L, and the Fermi levels must be ordered so the
                 internal field/band bending *blocks* the type-II path: E_F,H above E_F,L by
                 at least ``ef_tol`` (electrons flow H -> L in the dark).
* **Z-scheme** : same outer window as S-scheme, but recombination goes through a mediator whose
                 potential lies between CB_L and VB_H; no Fermi condition.
* **Chain (N>=3)**: an N-material S-scheme staircase RP -> BP... -> OP. Every junction must be a
                 staggered, correctly Fermi-ordered S-scheme interface (E_F strictly stepping
                 down RP > BP > OP in energy). The old code only *flagged* Fermi ordering; here
                 it is enforced, and a monotone CB/VB staircase is built from a pair-compatibility
                 graph instead of testing all 6 permutations of every triple.

Note: in a monotone staircase the end members RP|OP on their own already satisfy the redox
target. A middle member therefore pays off through light harvesting / charge-separation /
interface-engineering, not through extra thermodynamic driving force - the output reports the
absorption-edge gain for this reason.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence

import numpy as np
import pandas as pd

from .materials import junction_type, Material, MaterialDatabase
from .physics import (AMBIGUOUS_EF_EV, EPS_EV, MIN_OFFSET_EV, Interface, equilibrate_chain,
                      interface_equilibrium)
from .targets import ApplicationTarget, TARGETS, mediators_in_window, resolve_target

SCHEMES = ("S-scheme", "Type-II", "Z-scheme")
#: pair option "every junction the Fermi levels allow": S-scheme where E_F(H) >= E_F(L) + ef_tol, Type-II where
#: E_F(H) <= E_F(L) - ef_tol (each pair appears once, with its own mechanism in the 'Scheme' column).
#: Z-scheme needs no Fermi ordering and is not part of it.
AUTO = "Auto"
PAIR_SCHEMES = (AUTO,) + SCHEMES
NAN = float("nan")


def _tgt(target) -> ApplicationTarget:
    return resolve_target(target) if isinstance(target, str) else target


def edge_nm(gap_ev: float) -> float:
    return 1239.84 / gap_ev


def light_score(gaps, mode: str = "all") -> float:
    """Crude 0-1 light-harvesting heuristic: absorption edge of the member(s) that must be
    photo-excited, capped at 750 nm (visible/NIR beyond that is not rewarded).
    mode 'all' (S/Z-scheme: every member must absorb -> mean of members) or 'any' (type-II:
    the narrowest gap)."""
    e = [min(edge_nm(g), 750.0) / 750.0 for g in gaps]
    return round(float(np.mean(e)) if mode == "all" else max(e), 3)


# ---------------------------------------------------------------------------------------------
# single, authoritative validity check
# ---------------------------------------------------------------------------------------------
@dataclass
class ChainCheck:
    valid: bool
    reasons: List[str] = field(default_factory=list)
    cb_red: float = NAN           # V vs RHE: electrons available for reduction
    vb_ox: float = NAN            # V vs RHE: holes available for oxidation
    interfaces: List[Interface] = field(default_factory=list)
    mediators: List[str] = field(default_factory=list)

    @property
    def driving_force(self) -> float:
        return self.vb_ox - self.cb_red

    def margins(self, target: ApplicationTarget):
        cb_m = NAN if target.reduction is None else target.reduction - self.cb_red
        vb_m = NAN if target.oxidation is None else self.vb_ox - target.oxidation
        return cb_m, vb_m


def _staggered(h: Material, l: Material, min_offset: float) -> Optional[str]:
    if h.cb_ev - l.cb_ev < min_offset - EPS_EV:
        return f"CB offset {h.cb_ev - l.cb_ev:.2f} eV < {min_offset} ({h.formula} CB is not above {l.formula} CB)"
    if h.vb_ev - l.vb_ev < min_offset - EPS_EV:
        return f"VB offset {h.vb_ev - l.vb_ev:.2f} eV < {min_offset} (type I / straddling)"
    if h.vb_ev > l.cb_ev:
        return "broken-gap (type III) alignment"
    return None


def check_chain(materials: Sequence[Material], target, scheme: str = "S-scheme", *,
                min_offset: float = MIN_OFFSET_EV, ef_tol: float = AMBIGUOUS_EF_EV,
                require_mechanism: bool = True, require_mediator: bool = False) -> ChainCheck:
    """Decide whether the ordered list ``materials`` (RP first, OP last) works for ``target``."""
    tgt = _tgt(target)
    mats = list(materials)
    if len(mats) < 2:
        return ChainCheck(False, ["need at least two materials"])
    if len(mats) == 2 and mats[0].cb_ev < mats[1].cb_ev:      # pairs: auto-order by CB
        mats.reverse()
    if len(mats) > 2 and scheme != "S-scheme":
        return ChainCheck(False, [f"chains of {len(mats)} are only defined for the S-scheme"])
    reasons: List[str] = []
    for k in range(len(mats) - 1):
        h, l = mats[k], mats[k + 1]
        msg = _staggered(h, l, min_offset)
        if msg:
            reasons.append(f"J{k + 1} {h.formula}|{l.formula}: {msg}")
            continue
        d = h.ef_ev - l.ef_ev
        mech_s = d >= ef_tol - EPS_EV
        if scheme == "S-scheme" and require_mechanism and not mech_s:
            reasons.append(f"J{k + 1} {h.formula}|{l.formula}: E_F({h.formula}) is not >= {ef_tol} eV above "
                           f"E_F({l.formula}) (dEf={d:+.2f}) -> IEF/bending would favour type-II, not S-scheme")
        if scheme == "Type-II" and require_mechanism and mech_s:
            reasons.append(f"J{k + 1}: Fermi ordering (dEf={d:+.2f}) favours S-scheme, not type-II")
    if scheme == "Type-II":
        cb_red, vb_ox = mats[-1].cb_rhe, mats[0].vb_rhe
    else:
        cb_red, vb_ox = mats[0].cb_rhe, mats[-1].vb_rhe
    med: List[str] = []
    if scheme == "Z-scheme" and len(mats) == 2:
        med = mediators_in_window(mats[1].cb_rhe, mats[0].vb_rhe)
        if require_mediator and not med:
            reasons.append("no tabulated mediator lies between CB(L) and VB(H)")
    if not tgt.reduction_ok(cb_red):
        reasons.append(f"reduction: CB {cb_red:.2f} V is not above target {tgt.reduction:.2f} V")
    if not tgt.oxidation_ok(vb_ox):
        reasons.append(f"oxidation: VB {vb_ox:.2f} V is not below target {tgt.oxidation:.2f} V")
    return ChainCheck(not reasons, reasons, cb_red, vb_ox, equilibrate_chain(mats), med)


# ---------------------------------------------------------------------------------------------
# pairs
# ---------------------------------------------------------------------------------------------
def _arrays(mats):
    return (np.array([m.cb_rhe for m in mats]), np.array([m.vb_rhe for m in mats]),
            np.array([m.ef_ev for m in mats]), np.array([m.cb_ev for m in mats]),
            np.array([m.vb_ev for m in mats]))


def _pair_row(h: Material, l: Material, tgt, chk: ChainCheck, scheme: str) -> dict:
    itf = chk.interfaces[0]
    cb_m, vb_m = chk.margins(tgt)
    gmin = min(h.gap, l.gap)
    from .vacancies import vacancy_effects
    return {
        "Reducing side (H)": h.formula, "Oxidising side (L)": l.formula, "Scheme": scheme,
        "Predicted mechanism": itf.mechanism,
        "Types (H|L)": f"{h.carrier_type}|{l.carrier_type}", "Junction type": junction_type([h.carrier_type, l.carrier_type]),
        "Type vs Ef conflict": h.type_conflict or l.type_conflict,
        "Oxygen vacancy (H|L)": "|".join(vacancy_effects([h, l], scheme)),
        "H CB (V)": round(h.cb_rhe, 3), "H VB (V)": round(h.vb_rhe, 3), "H Ef (V)": round(h.fermi_rhe, 3),
        "L CB (V)": round(l.cb_rhe, 3), "L VB (V)": round(l.vb_rhe, 3), "L Ef (V)": round(l.fermi_rhe, 3),
        "dCB (eV)": round(l.cb_rhe - h.cb_rhe, 3), "dVB (eV)": round(l.vb_rhe - h.vb_rhe, 3),
        "dEf H-L (eV)": round(h.ef_ev - l.ef_ev, 3),
        "Active CB (V)": round(chk.cb_red, 3), "Active VB (V)": round(chk.vb_ox, 3),
        "CB margin (V)": round(cb_m, 3), "VB margin (V)": round(vb_m, 3),
        "Driving force (V)": round(chk.driving_force, 3),
        "V_bi (eV)": round(itf.v_bi, 3), "Bending H (eV)": round(itf.v_donor if itf.donor is h else itf.v_acceptor, 3),
        "Bending L (eV)": round(itf.v_donor if itf.donor is l else itf.v_acceptor, 3),
        "IEF est. (V/nm)": round(itf.e_field_v_per_nm, 4),
        "Bending realised (eV)": round(itf.bend_total, 3), "Bend extent (%)": round(100 * itf.extent),
        "Partial bending": itf.fully_depleted, "Ef estimated": itf.fermi_estimated,
        "Absorption edge (nm)": round(edge_nm(gmin)), "Limiting edge (nm)": round(edge_nm(max(h.gap, l.gap))),
        "Light score": light_score([h.gap, l.gap], "any" if scheme == "Type-II" else "all"),
        "Mediators": "; ".join(chk.mediators),
    }


def generate_pairs(db: MaterialDatabase, target, scheme: str = "S-scheme", *,
                   min_gap: float = 0.5, max_gap: float = 5.0, min_offset: float = MIN_OFFSET_EV,
                   ef_tol: float = AMBIGUOUS_EF_EV, require_mechanism: bool = True,
                   require_mediator: bool = False, allow_estimated_fermi: bool = True,
                   progress_cb: Optional[Callable[[float, int], None]] = None,
                   cancel=None) -> pd.DataFrame:
    """All two-material junctions in ``db`` that work for ``target`` under ``scheme``.

    ``scheme="Auto"`` returns every junction that the Fermi levels allow: the S-scheme pairs (E_F(H) above E_F(L)
    by at least ``ef_tol``) together with the Type-II pairs (E_F(H) below E_F(L) by at least ``ef_tol``). Pairs with
    |dEf| < ``ef_tol`` are left out (the Fermi levels cannot decide); each pair has its own mechanism in 'Scheme'."""
    if scheme == AUTO:
        kw = dict(min_gap=min_gap, max_gap=max_gap, min_offset=min_offset, ef_tol=ef_tol,
                  allow_estimated_fermi=allow_estimated_fermi, require_mechanism=True)
        parts = []
        for k, sch in enumerate(("S-scheme", "Type-II")):
            sub_cb = None if progress_cb is None else (lambda f, n, k=k: progress_cb((k + f) / 2, n))
            d = generate_pairs(db, target, sch, progress_cb=sub_cb, cancel=cancel, **kw)
            if sch == "Type-II" and not d.empty:
                d = d[d["dEf H-L (eV)"] <= -ef_tol + 1e-9]
            if not d.empty:
                parts.append(d)
        if not parts:
            return pd.DataFrame()
        df = pd.concat(parts, ignore_index=True)
        return df.sort_values(["Light score", "Driving force (V)"], ascending=[False, True]).reset_index(drop=True)
    if scheme not in SCHEMES:
        raise ValueError(f"scheme must be one of {PAIR_SCHEMES}")
    tgt = _tgt(target)
    mats = db.usable(min_gap, max_gap)
    if not allow_estimated_fermi and scheme in ("S-scheme", "Type-II"):
        mats = [m for m in mats if not m.fermi_estimated]
    n = len(mats)
    if n < 2:
        return pd.DataFrame()
    cb, vb, ef, cbe, vbe = _arrays(mats)
    grp = np.array([m.group for m in mats])
    ii, jj = np.triu_indices(n, k=1)
    swap = cb[ii] > cb[jj]                       # make H (higher CB = lower V) first
    H = np.where(swap, jj, ii); L = np.where(swap, ii, jj)
    # vectorised necessary conditions (check_chain below is the authority)
    ok = ((cbe[H] - cbe[L] >= min_offset - EPS_EV) & (vbe[H] - vbe[L] >= min_offset - EPS_EV) & (vbe[H] <= cbe[L])
          & (grp[H] != grp[L]))                       # variants of one material are not a junction
    if scheme == "S-scheme" and require_mechanism:
        ok &= (ef[H] - ef[L]) >= ef_tol - EPS_EV
    if scheme == "Type-II":
        a_cb, a_vb = cb[L], vb[H]
    else:
        a_cb, a_vb = cb[H], vb[L]
    if tgt.reduction is not None:
        ok &= a_cb <= tgt.reduction
    if tgt.oxidation is not None:
        ok &= a_vb >= tgt.oxidation
    cand = np.flatnonzero(ok)
    rows = []
    for c, idx in enumerate(cand):
        if cancel is not None and cancel.is_set():
            break
        h, l = mats[H[idx]], mats[L[idx]]
        chk = check_chain([h, l], tgt, scheme, min_offset=min_offset, ef_tol=ef_tol,
                          require_mechanism=require_mechanism, require_mediator=require_mediator)
        if chk.valid:
            rows.append(_pair_row(h, l, tgt, chk, scheme))
        if progress_cb and c % 200 == 0:
            progress_cb((c + 1) / max(1, len(cand)), len(rows))
    if progress_cb:
        progress_cb(1.0, len(rows))
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(["Light score", "Driving force (V)"], ascending=[False, True]).reset_index(drop=True)
        from .structures import annotate_symmetry
        df = annotate_symmetry(df)
    return df


# ---------------------------------------------------------------------------------------------
# chains: double (3) / triple (4) S-scheme
# ---------------------------------------------------------------------------------------------
def _chain_names(n: int) -> List[str]:
    if n == 2:
        return ["RP", "OP"]
    if n == 3:
        return ["RP", "BP", "OP"]
    return ["RP"] + [f"BP{k}" for k in range(1, n - 1)] + ["OP"]


def generate_chains(db: MaterialDatabase, target, length: int = 3, *,
                    min_gap: float = 0.5, max_gap: float = 5.0, min_offset: float = MIN_OFFSET_EV,
                    ef_tol: float = AMBIGUOUS_EF_EV, allow_estimated_fermi: bool = True,
                    bridge_extends_absorption: bool = False, max_results: int = 200_000,
                    progress_cb: Optional[Callable[[float, int], None]] = None,
                    cancel=None) -> pd.DataFrame:
    """Monotone S-scheme staircases RP -> BP(s) -> OP (length 3 = double S-scheme, 4 = triple).

    Every junction must be staggered by >= min_offset AND E_F must step down by >= ef_tol along
    the chain (the Fermi ordering is a hard requirement, not just a flag)."""
    if length < 3:
        raise ValueError("length must be >= 3; use generate_pairs for two materials")
    tgt = _tgt(target)
    mats = db.usable(min_gap, max_gap)
    if not allow_estimated_fermi:
        mats = [m for m in mats if not m.fermi_estimated]
    n = len(mats)
    if n < length:
        return pd.DataFrame()
    cb, vb, ef, cbe, vbe = _arrays(mats)
    grp = np.array([m.group for m in mats])
    # adjacency A[i, j]: i (higher band) -> j (lower band) is a valid S-scheme interface
    A = ((cbe[:, None] - cbe[None, :] >= min_offset - EPS_EV) & (vbe[:, None] - vbe[None, :] >= min_offset - EPS_EV)
         & (vbe[:, None] <= cbe[None, :]) & (ef[:, None] - ef[None, :] >= ef_tol - EPS_EV)
         & (grp[:, None] != grp[None, :]))
    starts = [i for i in range(n) if tgt.reduction_ok(cb[i])]
    ends_ok = np.array([tgt.oxidation_ok(v) for v in vb])
    nbrs = [np.flatnonzero(A[i]) for i in range(n)]
    names = _chain_names(length)
    rows: List[dict] = []
    done = [0]

    def emit(path):
        ms = [mats[p] for p in path]
        if len({m.group for m in ms}) < len(ms):
            return
        itfs = equilibrate_chain(ms)
        gaps = [m.gap for m in ms]
        direct_edge = edge_nm(min(ms[0].gap, ms[-1].gap))
        chain_edge = edge_nm(min(gaps))
        mid = ms[1:-1]
        if bridge_extends_absorption and not any(m.gap < min(ms[0].gap, ms[-1].gap) - 1e-9 for m in mid):
            return
        r = {}
        for nm, m in zip(names, ms):
            r[nm] = m.formula
        for nm, m in zip(names, ms):
            r[f"{nm} CB (V)"] = round(m.cb_rhe, 3); r[f"{nm} VB (V)"] = round(m.vb_rhe, 3)
            r[f"{nm} Ef (V)"] = round(m.fermi_rhe, 3)
        for k, it in enumerate(itfs, 1):
            r[f"dCB J{k} (eV)"] = round(it.b.cb_rhe - it.a.cb_rhe, 3)
            r[f"dVB J{k} (eV)"] = round(it.b.vb_rhe - it.a.vb_rhe, 3)
            r[f"dEf J{k} (eV)"] = round(it.delta_ef, 3)
            r[f"IEF J{k} (V/nm)"] = round(it.e_field_v_per_nm, 4)
            r[f"Bend extent J{k} (%)"] = round(100 * it.extent)
        r["CB margin (V)"] = round(NAN if tgt.reduction is None else tgt.reduction - ms[0].cb_rhe, 3)
        r["VB margin (V)"] = round(NAN if tgt.oxidation is None else ms[-1].vb_rhe - tgt.oxidation, 3)
        r["Driving force (V)"] = round(ms[-1].vb_rhe - ms[0].cb_rhe, 3)
        r["Light score"] = light_score(gaps, "all")
        r["Absorption edge (nm)"] = round(chain_edge)
        r["Edge gain vs RP|OP (nm)"] = round(chain_edge - direct_edge)
        r["Partial bending"] = any(it.fully_depleted for it in itfs)
        r["Ef estimated"] = any(m.fermi_estimated for m in ms)
        r["Types"] = "|".join(m.carrier_type for m in ms)
        r["Type vs Ef conflict"] = any(m.type_conflict for m in ms)
        from .vacancies import vacancy_effects
        r["Oxygen vacancy"] = "|".join(vacancy_effects(ms, "S-scheme"))
        rows.append(r)

    def dfs(path):
        if cancel is not None and cancel.is_set() or len(rows) >= max_results:
            return
        if len(path) == length:
            if ends_ok[path[-1]]:
                emit(path)
            return
        for j in nbrs[path[-1]]:
            dfs(path + [int(j)])

    for s_i, s in enumerate(starts):
        dfs([s])
        done[0] += 1
        if progress_cb:
            progress_cb(done[0] / max(1, len(starts)), len(rows))
        if cancel is not None and cancel.is_set():
            break
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(["Light score", "Edge gain vs RP|OP (nm)"], ascending=False).reset_index(drop=True)
        from .structures import annotate_symmetry
        df = annotate_symmetry(df)
    return df


# ---------------------------------------------------------------------------------------------
# robustness against data uncertainty
# ---------------------------------------------------------------------------------------------
def _at_least(lo: float, hi: float, sigma: float):
    """The interval [lo, hi], widened symmetrically so that a uniform draw has at least the standard deviation ``sigma``
    (width >= sigma * sqrt(12))."""
    c, w = (lo + hi) / 2.0, max(hi - lo, sigma * 12 ** 0.5)
    return c - w / 2.0, c + w / 2.0


def robustness(materials: Sequence[Material], target, scheme: str = "S-scheme", *, n: int = 1000,
               sigma_edge: float = 0.15, sigma_ef: float = 0.20, sigma_ef_estimated: float = 0.45,
               seed: int = 0, **check_kw) -> dict:
    """Monte-Carlo probability that a design stays valid when the literature band edges / Fermi
    levels are uncertain (Gaussian, in eV). Band-edge errors shift CB and VB of a material
    together (one value per material) plus an independent 0.05 eV gap error. Materials without a
    measured Fermi level get the larger ``sigma_ef_estimated``. Returns P(valid), the failing
    reasons by frequency, and the mean / std of the driving force."""
    rng = np.random.default_rng(seed)
    valid = 0
    reasons: dict = {}
    force = []
    for _ in range(n):
        pert = []
        for m in materials:
            sef = sigma_ef_estimated if m.fermi_estimated else sigma_ef
            if m.has_range:
                # reported spread: each edge uniform inside its own range (a gap below 0.3 eV is redrawn);
                # E_F follows the edge it sits closer to, plus the usual E_F scatter
                # a range with a smaller spread than the default error (one or two papers) is widened to it, so a reported
                # range never makes a material look more certain than the default error model does
                cl, ch = _at_least(m.cb_min_ev, m.cb_max_ev, sigma_edge)
                vl, vh = _at_least(m.vb_min_ev, m.vb_max_ev, sigma_edge)
                for _ in range(20):
                    cb = rng.uniform(cl, ch)
                    vb = rng.uniform(vl, vh)
                    if cb - vb >= 0.3:
                        break
                else:
                    cb, vb = m.cb_ev, m.vb_ev
                near = (cb - m.cb_ev) if m.ef_fraction >= 0.5 else (vb - m.vb_ev)
                ef = m.ef_ev + near + rng.normal(0, sef)
            else:
                shift = rng.normal(0, sigma_edge)
                dg = rng.normal(0, 0.05)
                cb = m.cb_ev + shift
                vb = m.vb_ev + shift - dg
                ef = m.ef_ev + rng.normal(0, sef)
            pert.append(Material(m.formula, cb, vb, ef, eps_r=m.eps_r, doping_cm3=m.doping_cm3, size_nm=m.size_nm,
                                  cost=m.cost, toxicity=m.toxicity, stability=m.stability))
        c = check_chain(pert, target, scheme, **check_kw)
        force.append(c.driving_force)
        if c.valid:
            valid += 1
        seen = set()
        for r in c.reasons:
            key = ("junction: " + ("Fermi order" if "E_F" in r or "Fermi" in r else "band stagger")) if r.startswith("J") else r.split(":")[0]
            if key not in seen:
                seen.add(key)
                reasons[key] = reasons.get(key, 0) + 1
    force = np.array(force)
    return dict(p_valid=valid / n, n=n, driving_force_mean=float(np.nanmean(force)),
                driving_force_std=float(np.nanstd(force)),
                failure_modes=dict(sorted(reasons.items(), key=lambda kv: -kv[1])))
