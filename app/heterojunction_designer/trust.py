"""How far can a screened heterojunction be trusted, extra restrictions, property tables and the research-gap analysis.

``trust_report`` runs the checks that the screening itself cannot show in one place: the physics test, the margins to the
redox levels, how the band edges and Fermi levels are known (experimental / calculated / estimated / unverified seed),
the type-versus-E_F consistency, whether the band bending can develop at the particle size, a Monte-Carlo test of the
design against the uncertainty of the data, and practical concerns. The grade is deliberately strict: a design built on
unverified seed values can never be graded *high*, however good its numbers look.

``research_gap`` (see below) turns literature-search results into a statement about what has and has not been reported
for the combination. Both are screening aids, not proofs.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

from .materials import Material, MaterialDatabase
from .physics import MIN_OFFSET_EV, Interface
from .screening import ChainCheck, _staggered, check_chain, edge_nm, robustness
from .targets import ApplicationTarget, resolve_target

NAN = float("nan")

#: what the program does NOT test (shown in every report)
NOT_CHECKED = [
    "interfacial strain and the real contact (only the lattice geometry of the symmetry rule is checked, from an unverified structure table)",
    "interface chemistry: reactions, inter-diffusion, solid solutions, whether the two phases survive the synthesis",
    "Fermi-level pinning, interface states and dipoles (the Anderson rule is used; real bending is often smaller)",
    "charge-transfer and recombination rates (thermodynamics only, no kinetics)",
    "pH of the solution (oxide band edges move about 0.059 V per pH unit; levels here are at pH 0 / the stored value)",
    "photocorrosion and dissolution under real conditions (only a 1-5 stability score)",
    "morphology, surface area, co-catalysts and the quality of the contact (see the morphology plan)",
]


@dataclass
class Check:
    name: str
    status: str            # ok | warn | fail | info
    detail: str

    @property
    def mark(self) -> str:
        return {"ok": "[ok]  ", "warn": "[warn]", "fail": "[FAIL]", "info": "[info]"}[self.status]


@dataclass
class TrustReport:
    mats: List[Material]
    target: ApplicationTarget
    scheme: str
    checks: List[Check] = field(default_factory=list)
    chain: Optional[ChainCheck] = None
    p_valid: float = NAN
    failure_modes: Dict[str, int] = field(default_factory=dict)
    grade: str = "low"
    score: float = 0.0
    not_checked: List[str] = field(default_factory=lambda: list(NOT_CHECKED))

    @property
    def names(self) -> str:
        return " | ".join(m.formula for m in self.mats)

    def counts(self) -> Dict[str, int]:
        c = {"ok": 0, "warn": 0, "fail": 0, "info": 0}
        for k in self.checks:
            c[k.status] += 1
        return c

    def text(self) -> str:
        c = self.counts()
        lines = [f"Trust report: {self.names}   target {self.target.name}   scheme {self.scheme}",
                 f"Grade: {self.grade.upper()}  (score {self.score:.0f}/100; {c['ok']} ok, {c['warn']} warnings, {c['fail']} failures)", ""]
        for k in self.checks:
            lines.append(f"{k.mark} {k.name}: {k.detail}")
        lines += ["", "Not checked by this program:"] + [f"  - {x}" for x in self.not_checked]
        lines += ["", "How to raise the trust: replace seed values by measured ones (UPS / KPFM for E_F, Mott-Schottky and UV-vis DRS for the edges), "
                  "confirm the S-scheme by in-situ irradiated XPS, KPFM-SPV and radical trapping, and compare with each member and a physical mixture."]
        return "\n".join(lines)


def _tgt(target) -> ApplicationTarget:
    return resolve_target(target) if isinstance(target, str) else target


def trust_report(mats: Sequence[Material], target, scheme: str = "S-scheme", *, n: int = 500, ef_tol: float = 0.10,
                 run_mc: bool = True, require_mechanism: bool = True, stored_ef: Sequence[str] = (),
                 moved_ef: Sequence[str] = (), your_ef: Sequence[str] = (),
                 same_material: Optional[bool] = None) -> TrustReport:
    """Collect every credibility check for the ordered design ``mats`` (RP first ... OP last).

    ``require_mechanism=False`` leaves the Fermi ordering out of the pass/fail test (a pair the Fermi levels cannot decide).
    ``stored_ef`` names members whose band edges were measured but whose Fermi level is still a stored value, ``moved_ef``
    members whose Fermi level was estimated from edited band edges, ``your_ef`` members whose Fermi level the user gave.
    ``same_material`` overrides the test for two variants of one material: True makes the design fail, False says the
    members are distinct; by default they are compared by name and only warned about."""
    tgt = _tgt(target)
    ms = list(mats)
    chk = check_chain(ms, tgt, scheme, ef_tol=ef_tol, require_mechanism=require_mechanism)
    ordered = ms[::-1] if len(ms) == 2 and ms[0].cb_ev < ms[1].cb_ev else ms
    rep = TrustReport(ordered, tgt, scheme, chain=chk)
    A = rep.checks.append
    # 1 physics
    if chk.valid and same_material:
        A(Check("Screening test", "info", "bands and redox levels pass, but the members are not distinct materials"))
    elif chk.valid:
        judged = require_mechanism and scheme != "Z-scheme"
        A(Check("Screening test", "ok", "passes: staggered bands, " + (f"Fermi ordering for the {scheme}, " if judged else "")
                + "CB/VB straddle the redox levels" + ("" if judged else " (Fermi ordering not judged)")))
    else:
        A(Check("Screening test", "fail", "; ".join(chk.reasons)))
    # 2 margins
    cb_m, vb_m = chk.margins(tgt)
    for nm, v in (("CB margin", cb_m), ("VB margin", vb_m)):
        if v != v:
            continue
        if v < 0:
            A(Check(nm, "fail", f"{v:+.2f} V: the band edge does not reach the redox level"))
        elif v < 0.10:
            A(Check(nm, "warn", f"{v:+.2f} V: very little headroom; a 0.1 V data error flips the verdict"))
        else:
            A(Check(nm, "ok", f"{v:+.2f} V headroom"))
    # 3 Fermi step
    if len(ordered) >= 2:
        for k, it in enumerate(chk.interfaces, 1):
            d = abs(it.delta_ef)
            lab = f"J{k} {it.a.formula}|{it.b.formula}"
            high, low = ordered[k - 1], ordered[k]
            step = high.ef_ev - low.ef_ev
            wrong = (scheme == "S-scheme" and step <= -ef_tol + 1e-9) or (scheme == "Type-II" and step >= ef_tol - 1e-9)
            if _staggered(high, low, MIN_OFFSET_EV):
                A(Check(f"Fermi step {lab}", "info", f"|dEf| = {d:.2f} eV; not judged, the bands are not staggered here"))
            elif scheme == "Z-scheme":
                A(Check(f"Fermi step {lab}", "info", f"|dEf| = {d:.2f} eV; a Z-scheme has no Fermi condition"))
            elif wrong:
                A(Check(f"Fermi step {lab}", "fail", f"|dEf| = {d:.2f} eV in the order that favours the other route, not {scheme}"))
            elif scheme == "Type-II" and d < ef_tol - 1e-9:
                A(Check(f"Fermi step {lab}", "warn", f"|dEf| = {d:.2f} eV is below the 0.10 eV threshold: the route is not decided"))
            elif scheme == "S-scheme" and d < 0.20:
                A(Check(f"Fermi step {lab}", "warn", f"|dEf| = {d:.2f} eV is close to the 0.10 eV threshold: weak built-in field, mechanism may be type-II"))
            else:
                A(Check(f"Fermi step {lab}", "ok", f"|dEf| = {d:.2f} eV, mechanism {it.mechanism}"))
    # 4 evidence of band edges
    ev = {m.formula: m.evidence_class for m in ordered}
    weak = [f"{f} ({c})" for f, c in ev.items() if c != "experimental"]
    if weak:
        A(Check("Band-edge data", "warn", "not experimentally verified: " + ", ".join(weak) + "; built-in values are typical literature seeds"))
    else:
        A(Check("Band-edge data", "ok", "all band edges are marked experimental (see the source column)"))
    # 5 Fermi levels
    est = [m.formula for m in ordered if m.fermi_estimated]
    old = [m.formula for m in ordered if m.formula in stored_ef and not m.fermi_estimated]
    moved = [m.formula for m in ordered if m.formula in moved_ef and not m.fermi_estimated]
    mine = [m.formula for m in ordered if m.formula in your_ef]
    if est and not (old or moved):
        A(Check("Fermi levels", "warn", "guessed (mid-gap) for " + ", ".join(est) + ": the S-scheme conclusion depends on them; measure E_F by UPS / KPFM"))
    elif old or moved:
        parts = [f"{what} for {', '.join(who)}" for what, who in (("guessed (mid-gap)", est),
                 ("estimated from your band edges", moved), ("stored, unverified value", old)) if who]
        A(Check("Fermi levels", "warn", "; ".join(parts) + ": the mechanism depends on it; measure E_F by UPS / KPFM"))
    elif mine and len(mine) == len(ordered):
        A(Check("Fermi levels", "ok", "your values for every member"))
    elif mine:
        others = ", ".join(m.formula for m in ordered if m.formula not in mine)
        A(Check("Fermi levels", "ok", f"your value for {', '.join(mine)}; stored value (not guessed) for {others}"))
    else:
        A(Check("Fermi levels", "ok", "stored values (not guessed); still check they refer to your preparation"))
    # 6 type conflict
    conf = [m.formula for m in ordered if m.type_conflict]
    if conf:
        A(Check("Carrier type vs E_F", "warn", ", ".join(conf) + ": the literature type contradicts the stored Fermi level"))
    # 7 bending
    part = [f"{it.a.formula}|{it.b.formula}" for it in chk.interfaces if it.fully_depleted]
    if part:
        A(Check("Band bending", "warn", "partial bending (depletion layer wider than half the particle) at " + ", ".join(part) + "; the field is weaker than shown"))
    elif chk.interfaces:
        A(Check("Band bending", "ok", "the depletion layers fit into the particle size used"))
    # 7b symmetry rule (same crystal family, coherent-interface deviation <= 5 %)
    from .structures import chain_rule
    rr = chain_rule(ordered)
    if rr.status == "pass":
        A(Check("Symmetry rule", "ok", f"same crystal families and best coherent-interface deviation {rr.deviation_pct:.1f} % (limit 5 %)"))
    elif rr.status == "fail":
        A(Check("Symmetry rule", "fail", "; ".join(rr.reasons) + ": the interface is unlikely to be coherent (see the Structure tab)"))
    else:
        A(Check("Symmetry rule", "info", "; ".join(rr.reasons) + ": cannot be checked (add a CIF or a table row)"))
    # 8 same material
    groups = [m.group for m in ordered]
    twins = len(set(groups)) < len(groups) if same_material is None else same_material
    if twins:
        A(Check("Distinct materials", "fail" if same_material else "warn",
                "two members are variants of one material (polymorph or morphology tag), not a true heterojunction"))
    # 9 practical
    pr = []
    for m in ordered:
        if m.toxicity >= 4:
            pr.append(f"{m.formula} toxic ({m.toxicity:.0f}/5)")
        if m.cost >= 4:
            pr.append(f"{m.formula} costly/scarce ({m.cost:.0f}/5)")
        if m.stability <= 2:
            pr.append(f"{m.formula} photocorrodes ({m.stability:.0f}/5)")
    A(Check("Practical", "warn" if pr else "ok", "; ".join(pr) if pr else "no toxicity, cost or stability flag"))
    # 10 robustness
    if run_mc and not same_material:
        r = robustness(ordered, tgt, scheme, n=n, ef_tol=ef_tol, require_mechanism=require_mechanism)
        rep.p_valid, rep.failure_modes = r["p_valid"], r["failure_modes"]
        st = "ok" if r["p_valid"] >= 0.8 else ("warn" if r["p_valid"] >= 0.5 else "fail")
        top = ", ".join(f"{k} ({v / r['n']:.0%})" for k, v in list(r["failure_modes"].items())[:2])
        A(Check("Robustness (Monte-Carlo)", st, f"P(valid) = {r['p_valid']:.0%} when edges vary by 0.15 eV and E_F by 0.2-0.45 eV"
                + ("" if require_mechanism else " (Fermi ordering left out)")
                + (f"; fails mostly by {top}" if top else "")))
    # grade
    c = rep.counts()
    pv = rep.p_valid if rep.p_valid == rep.p_valid else (1.0 if chk.valid else 0.0)
    rep.score = max(0.0, 100.0 * pv - 8.0 * c["warn"] - 40.0 * c["fail"])
    data_weak = any(k.name in ("Band-edge data", "Fermi levels") and k.status == "warn" for k in rep.checks)
    if same_material:
        rep.score = 0.0
    if not chk.valid or same_material:
        rep.grade = "fails"
    elif rep.score >= 85 and not data_weak:
        rep.grade = "high"
    elif rep.score >= 55:
        rep.grade = "medium"
    else:
        rep.grade = "low"
    return rep


# ----------------------------------------------------------------------------------------- tables
def member_properties(mats: Sequence[Material], target=None) -> pd.DataFrame:
    """Physicochemical properties of each member, one row per property (for the row popup)."""
    cols: Dict[str, List[object]] = {}

    def put(prop, fn):
        cols[prop] = [fn(m) for m in mats]
    put("Family", lambda m: m.family or "-")
    put("Carrier type", lambda m: f"{m.carrier_type}" + (" (conflict with E_F)" if m.type_conflict else ""))
    put("Band gap (eV)", lambda m: f"{m.gap:.2f}")
    from . import gaplit
    put("Band gap in the literature (text-mined)", lambda m: gaplit.describe(m.formula, m.gap))
    put("Absorption edge (nm)", lambda m: f"{edge_nm(m.gap):.0f}")
    put("CB (eV vs vacuum)", lambda m: f"{m.cb_ev:.2f}")
    put("VB (eV vs vacuum)", lambda m: f"{m.vb_ev:.2f}")
    put("CB (V vs RHE, pH 0)", lambda m: f"{m.cb_rhe:+.2f}")
    put("VB (V vs RHE, pH 0)", lambda m: f"{m.vb_rhe:+.2f}")
    def _rng(r):
        return "none (Gaussian +/-0.15 eV used)" if r is None else f"{r[0]:+.2f} ... {r[1]:+.2f}"
    put("CB reported range (V vs RHE)", lambda m: _rng(m.cb_range_rhe))
    put("VB reported range (V vs RHE)", lambda m: _rng(m.vb_range_rhe))
    put("Fermi level (eV vs vacuum)", lambda m: f"{m.ef_ev:.2f}" + (" (guessed)" if m.fermi_estimated else ""))
    put("Work function (eV)", lambda m: f"{m.work_function:.2f}")
    put("Relative permittivity", lambda m: f"{m.eps_r:g}")
    put("Doping density (cm-3)", lambda m: f"{m.doping_cm3:.1e}")
    put("Particle size used (nm)", lambda m: f"{m.size_nm:g}")
    put("Cost (1 cheap - 5 scarce)", lambda m: f"{m.cost:g}")
    put("Toxicity (1 benign - 5 severe)", lambda m: f"{m.toxicity:g}")
    put("Stability (1 corrodes - 5 robust)", lambda m: f"{m.stability:g}")
    put("Band-edge evidence", lambda m: m.evidence_class)
    put("Source / reference", lambda m: (m.source or "-")[:80])
    if target is not None:
        tgt = _tgt(target)
        put("Alone, for the target", lambda m: _alone(m, tgt))
    df = pd.DataFrame(cols, index=[m.formula for m in mats]).T
    df.insert(0, "Property", df.index)
    return df.reset_index(drop=True)


def _alone(m: Material, tgt: ApplicationTarget) -> str:
    from .single import single_status
    return single_status(m, tgt)


def junction_table(chk: ChainCheck) -> pd.DataFrame:
    rows = []
    for k, it in enumerate(chk.interfaces, 1):
        rows.append({"Junction": f"J{k} {it.a.formula} | {it.b.formula}", "Alignment": f"type {it.alignment}",
                     "Mechanism": it.mechanism, "dEf (eV)": round(it.delta_ef, 3), "dCB (eV)": round(it.d_cb, 3), "dVB (eV)": round(it.d_vb, 3),
                     "V_bi (eV)": round(it.v_bi, 3), "Donor": it.donor.formula, "Bending donor (eV)": round(it.v_donor, 3),
                     "Bending acceptor (eV)": round(it.v_acceptor, 3), "W donor (nm)": round(it.w_donor_nm, 1),
                     "W acceptor (nm)": round(it.w_acceptor_nm, 1), "Field (V/nm)": round(it.e_field_v_per_nm, 4),
                     "Partial bending": bool(it.fully_depleted), "E_F guessed": bool(it.fermi_estimated)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------ extra restrictions
NAME_COLS = ("RP", "BP", "BP1", "BP2", "OP")


def row_names(row: pd.Series) -> List[str]:
    names = [str(row[c]) for c in NAME_COLS if c in row.index]
    if not names and "Reducing side (H)" in row.index:
        names = [str(row["Reducing side (H)"]), str(row["Oxidising side (L)"])]
    return names


def filter_extra(df: Optional[pd.DataFrame], db: MaterialDatabase, *, min_cb_margin: Optional[float] = None,
                 min_vb_margin: Optional[float] = None, min_vbi: Optional[float] = None, max_vbi: Optional[float] = None,
                 min_edge: Optional[float] = None, max_toxicity: Optional[float] = None, max_cost: Optional[float] = None,
                 min_stability: Optional[float] = None, junction_types: Optional[Iterable[str]] = None,
                 experimental_only: bool = False, hide_conflict: bool = False, min_pvalid: Optional[float] = None,
                 distinct_only: bool = False, min_gap_each: Optional[float] = None,
                 literature: Optional[Iterable[str]] = None, symmetry: Optional[str] = None,
                 max_mismatch: Optional[float] = None) -> Optional[pd.DataFrame]:
    """Additional restrictions on a result table (pairs or chains). Options whose column is missing are ignored.
    ``symmetry``: 'only' keeps rows that obey the symmetry rule, 'allow-unknown' drops only the rows that fail it."""
    if df is None or df.empty:
        return df
    out = df
    if symmetry or max_mismatch is not None:
        from .structures import annotate_symmetry, filter_symmetry
        if "Symmetry rule" not in out.columns or max_mismatch is not None:
            out = annotate_symmetry(out, max_mismatch if max_mismatch is not None else 5.0, force=True)
        if symmetry:
            out = filter_symmetry(out, symmetry)

    def ge(col, v):
        nonlocal out
        if v is not None and col in out.columns:
            out = out[pd.to_numeric(out[col], errors="coerce") >= v]

    def le(col, v):
        nonlocal out
        if v is not None and col in out.columns:
            out = out[pd.to_numeric(out[col], errors="coerce") <= v]
    ge("CB margin (V)", min_cb_margin)
    ge("VB margin (V)", min_vb_margin)
    ge("V_bi (eV)", min_vbi)
    le("V_bi (eV)", max_vbi)
    ge("Limiting edge (nm)" if "Limiting edge (nm)" in out.columns else "Absorption edge (nm)", min_edge)
    ge("P(valid)", min_pvalid)
    if hide_conflict and "Type vs Ef conflict" in out.columns:
        out = out[~out["Type vs Ef conflict"].astype(bool)]
    if literature:
        from .reported import filter_status
        out = filter_status(out, literature)
    types = [t for t in (junction_types or []) if t]
    if types:
        col = "Junction type" if "Junction type" in out.columns else ("Types" if "Types" in out.columns else None)
        if col:
            out = out[out[col].astype(str).isin(types)]
    if any(v is not None for v in (max_toxicity, max_cost, min_stability, min_gap_each)) or experimental_only or distinct_only:
        ok_cache: Dict[str, bool] = {}

        def mat_ok(name: str) -> bool:
            if name not in ok_cache:
                m = db.get(name)
                ok_cache[name] = m is not None and not (
                    (max_toxicity is not None and m.toxicity > max_toxicity) or (max_cost is not None and m.cost > max_cost)
                    or (min_stability is not None and m.stability < min_stability)
                    or (experimental_only and m.evidence_class != "experimental")
                    or (min_gap_each is not None and m.gap < min_gap_each))
            return ok_cache[name]

        def keep(row) -> bool:
            names = row_names(row)
            if not all(mat_ok(n) for n in names):
                return False
            if distinct_only:
                gs = [db[n].group for n in names if n in db]
                if len(set(gs)) < len(gs):
                    return False
            return True
        out = out[out.apply(keep, axis=1)] if not out.empty else out
    return out


def annotate_trust(df: pd.DataFrame, db: MaterialDatabase, target, scheme: str = "S-scheme", *, top: int = 300, n: int = 200,
                   progress=None) -> pd.DataFrame:
    """Add 'P(valid)' (Monte-Carlo) and 'Trust' (grade) to the first ``top`` rows (the others get NaN / '').
    The scheme of a pair row comes from its 'Scheme' column when present."""
    out = df.copy()
    pv = [NAN] * len(out)
    gr = [""] * len(out)
    tgt = _tgt(target)
    for i, (_, row) in enumerate(out.head(top).iterrows()):
        names = row_names(row)
        if not all(nm in db for nm in names):
            continue
        sch = str(row["Scheme"]) if "Scheme" in out.columns else ("S-scheme" if len(names) > 2 else scheme)
        rep = trust_report([db[nm] for nm in names], tgt, sch, n=n)
        pv[i] = round(rep.p_valid, 3)
        gr[i] = rep.grade
        if progress:
            progress(i + 1, min(top, len(out)))
    out["P(valid)"] = pv
    out["Trust"] = gr
    return out


# ----------------------------------------------------------------------------------------- research gap
#: angles of study that can be looked for in the titles / abstracts of the papers on the combination
ANGLES: Dict[str, str] = {
    "S-scheme described": r"s-scheme|step-scheme",
    "Z-scheme described": r"z-scheme|all-solid-state z",
    "type-II described": r"type[- ]ii|type 2|p-n junction",
    "doping / heteroatom": r"dop(ed|ing|ant)",
    "oxygen / sulfur vacancies": r"vacanc",
    "plasmonic / noble-metal decoration": r"plasmon|lspr|au nanoparticle|ag nanoparticle|pt (nano)?particle|co-?catalyst",
    "morphology control (sheets, rods, hollow, QD...)": r"nanosheet|nanorod|nanowire|nanotube|hollow|core[- ]shell|quantum dot|flower|nanoplate|array|facet",
    "DFT / theory": r"dft|density functional|first[- ]principles",
    "in-situ / irradiated XPS or KPFM proof": r"in[- ]?situ (irradiat\w+ )?xps|kpfm|kelvin probe|surface photovoltage",
    "mechanism proof (radical trapping, EPR)": r"epr|esr|radical trap|scavenger",
    "real-water / scale-up / reactor": r"real (waste)?water|wastewater|scale[- ]up|reactor|flow",
}

TARGET_ANGLES: Dict[str, str] = {
    "hydrogen evolution": r"hydrogen (evolution|production)|h2 (evolution|production)|water splitting",
    "overall water splitting": r"overall water splitting|full water splitting",
    "CO2 reduction": r"co2 reduction|carbon dioxide reduction|co2 conversion",
    "pollutant degradation": r"degrad|photodegradation|rhodamine|methylene blue|antibiotic|tetracycline|phenol",
    "H2O2 production": r"h2o2|hydrogen peroxide",
    "nitrogen fixation": r"nitrogen fixation|ammonia|n2 reduction",
    "Cr(VI) reduction": r"cr\(vi\)|chromium",
}


@dataclass
class GapReport:
    materials: List[str]
    n_examined: int
    n_exact: int
    member_counts: Dict[str, int]
    angles: Dict[str, int]
    target_angles: Dict[str, int]
    years: List[int]
    most_cited: str
    verdict: str
    open_angles: List[str]
    design_gaps: List[str]
    notes: List[str] = field(default_factory=list)
    record: Optional[dict] = None          # cached literature status of the design (see reported.py)

    def text(self) -> str:
        L = [f"Research gap: {' + '.join(self.materials)}", f"Verdict: {self.verdict}", ""]
        L.append(f"Papers examined: {self.n_examined};  mention every material: {self.n_exact}")
        for m, c in self.member_counts.items():
            L.append(f"  {m} alone: {c} paper(s) in its own search")
        if self.years:
            L.append(f"Years of the papers on the combination: {min(self.years)}-{max(self.years)}")
        if self.most_cited:
            L.append(f"Most cited: {self.most_cited}")
        if self.n_exact:
            L += ["", "Angles found among the papers on the combination (count of papers mentioning them):"]
            for k, v in self.angles.items():
                L.append(f"  {'x' if v == 0 else ' '} {k}: {v}")
            for k, v in self.target_angles.items():
                L.append(f"  {'x' if v == 0 else ' '} application: {k}: {v}")
        if self.open_angles:
            L += ["", "Not found in these papers (candidate gaps, 'x' above):"] + [f"  - {a}" for a in self.open_angles]
        if self.design_gaps:
            L += ["", "Gaps from the design data of this program:"] + [f"  - {a}" for a in self.design_gaps]
        L += [""] + self.notes
        return "\n".join(L)


def design_gaps(mats: Sequence[Material], chk: Optional[ChainCheck] = None) -> List[str]:
    """Open questions that follow from the data used (independent of the literature)."""
    g = []
    for m in mats:
        if m.evidence_class != "experimental":
            g.append(f"{m.formula}: band edges not experimentally verified here ({m.evidence_class}); measure them for your own sample")
        if m.fermi_estimated:
            g.append(f"{m.formula}: Fermi level unknown (guessed); UPS / KPFM / Mott-Schottky would settle the S-scheme question")
    if chk is not None:
        for it in chk.interfaces:
            if it.fully_depleted:
                g.append(f"{it.a.formula}|{it.b.formula}: particle size vs depletion width: does the field develop at your size?")
    g.append("interface structure (lattice match, strain, chemical bonding) is not in the data: HRTEM and DFT of the interface")
    return g


def research_gap(mats: Sequence[Material], pair_result, member_results: Dict[str, object], target: Optional[str] = None,
                 chk: Optional[ChainCheck] = None) -> GapReport:
    """Interpret literature results: ``pair_result`` is the LitResult of the whole design, ``member_results`` maps each
    member formula to the LitResult of its own search (used only for how well each member is known)."""
    names = [m.formula for m in mats]
    pap = list(pair_result.papers)
    exact = list(pair_result.exact)
    text = [(p.title + " " + p.abstract).lower() for p in exact]
    angles = {k: sum(1 for t in text if re.search(rx, t)) for k, rx in ANGLES.items()}
    tgt_angles = {k: sum(1 for t in text if re.search(rx, t)) for k, rx in TARGET_ANGLES.items()}
    if target:
        wanted = {"water splitting": ["hydrogen evolution", "overall water splitting"], "H2 evolution": ["hydrogen evolution"],
                  "CO2": ["CO2 reduction"], "pollutant": ["pollutant degradation"], "H2O2": ["H2O2 production"],
                  "N2": ["nitrogen fixation"], "Cr(VI)": ["Cr(VI) reduction"]}
        keep = [k for key, v in wanted.items() if key.lower() in target.lower() for k in v]
        if keep:
            tgt_angles = {k: v for k, v in tgt_angles.items() if k in keep}
    mc = {m: sum(1 for p in r.papers if p.n_match >= 1) for m, r in member_results.items()}
    n_ex = len(exact)
    best = max(exact, key=lambda p: p.cited_by) if exact else None
    years = [p.year for p in exact if p.year]
    notes = ["Counts come from the top results of OpenAlex / Crossref (and Google Scholar if used): a zero means 'not found here', not 'never done'. "
             "Search Google Scholar and the Web of Science with synonyms before claiming a gap."]
    if not any(p.abstract for p in pap):
        notes.append("No abstracts were returned, so the angle counts use titles only and are too low.")
    if n_ex == 0:
        verdict = ("POSSIBLE GAP: no paper among the results mentions all of " + " + ".join(names) +
                   (f" (the members are known separately: " + ", ".join(f"{k} {v}" for k, v in mc.items()) + ")" if mc else "") +
                   ". Check synonyms and Scholar.")
    elif n_ex <= 3:
        verdict = f"LITTLE EXPLORED: only {n_ex} paper(s) in the results report this combination; the angles marked x are open."
    elif n_ex <= 15:
        verdict = f"STUDIED: {n_ex} papers report it; novelty must come from a specific angle (see x), a new target, morphology or proof of the mechanism."
    else:
        verdict = f"WELL STUDIED: {n_ex}+ papers report it; only a specific, new angle is publishable."
    open_a = [k for k, v in angles.items() if v == 0] if n_ex else []
    open_a += [f"application: {k}" for k, v in tgt_angles.items() if v == 0] if n_ex else []
    # S-scheme claim vs literature
    if chk is not None and n_ex and any(it.mechanism == "S-scheme" for it in chk.interfaces) and angles["S-scheme described"] == 0:
        open_a.append("the predicted S-scheme has not been named in these papers (they use another label): a mechanism-proof study is open")
    return GapReport(names, len(pap), n_ex, mc, angles, tgt_angles, years, (f"{best.title[:90]} ({best.year}, {best.cited_by} citations)" if best else ""),
                     verdict, open_a, design_gaps(mats, chk), notes)


def literature_gap(mats: Sequence[Material], target=None, *, chk: Optional[ChainCheck] = None, sources=("openalex", "crossref"),
                   rows: int = 40, mailto: Optional[str] = None, since: Optional[int] = None, serpapi_key: Optional[str] = None,
                   timeout: int = 30) -> "GapReport":
    """Search the literature for the whole design and for each member alone, then interpret it (needs the network)."""
    from . import literature as L
    tname = getattr(target, "name", target)
    names = [m.formula for m in mats]
    kw = dict(sources=sources, rows=rows, mailto=mailto, since=since, timeout=timeout, serpapi_key=serpapi_key)
    pair = L.search_literature(names, tname, **kw)
    members = {n: L.search_literature([n], tname, **kw) for n in names}
    rep = research_gap(mats, pair, members, tname, chk)
    if pair.papers:                                           # remember the result for the 'Literature' column
        from .reported import record
        rep.record = record(names, pair)
    rep.notes += [f"search: {pair.query}"] + [f"warning: {w}" for w in pair.notes]
    return rep
