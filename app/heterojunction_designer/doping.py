"""Rule-based doping-agent suggestions for the members of a heterojunction.

What the rules do
-----------------
1. **Fermi-level target.** For an S-scheme the E_F of the members must step *down* from the
   reduction photocatalyst (RP) to the oxidation photocatalyst (OP) by at least ``step`` eV at every
   junction (this makes the band bending/IEF block the type-II path). For a Type-II design the step
   is reversed. The smallest set of E_F shifts that reaches that (|shift| <= ``max_shift``) is
   found by solving a tiny least-squares problem (KKT enumeration). Positive shift = raise E_F
   (n-type: donor dopants), negative = lower E_F (p-type: acceptor dopants).
2. **Substitution rules.** The host formula is split into cation sites with oxidation states from
   charge balance. A dopant cation can replace a site when the Shannon ionic radii differ by at most
   30 % (<=10 % excellent, <=15 % good); the valence difference decides the doping type
   (higher valence = donor, lower = acceptor, equal = isovalent / band-edge tuning). Anion dopants
   (N, S, C, F, P, ...) replace the host anion.
3. **Design fit.** Donors are preferred for members that must rise in E_F, acceptors for those that
   must fall; dopants that raise the VB (anion dopants) are penalised - or rejected - for the
   oxidation-limiting member when the VB margin would disappear; toxic / costly dopants are
   penalised; wide-gap members get a bonus for gap-narrowing dopants.
4. **What-if.** The junction is recomputed with the shifted Fermi levels (band edges rigid) to show
   the new Delta E_F, built-in potential, internal field and mechanism.

Limits: this is a *screening* heuristic from valence/size rules. Real doping depends on
solubility, defect chemistry (compensation, vacancies), synthesis route and charge-carrier
recombination at the dopant. The E_F shift per at.% is not predicted - verify with Mott-Schottky,
UPS/KPFM, XPS and photoluminescence. Edit ``data/dopants.csv`` to add dopants.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from importlib import resources
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .fetch import parse_formula
from .materials import Material
from .physics import equilibrate_chain
from .screening import check_chain
from .targets import ApplicationTarget, resolve_target

# Shannon ionic radii (Angstrom, 6-coordinate, approximate) keyed by (element, oxidation state)
RADII: Dict[Tuple[str, int], float] = {
    ("Li", 1): 0.76, ("Na", 1): 1.02, ("K", 1): 1.38, ("Rb", 1): 1.52, ("Cs", 1): 1.67, ("Ag", 1): 1.15, ("Cu", 1): 0.77,
    ("Mg", 2): 0.72, ("Ca", 2): 1.00, ("Sr", 2): 1.18, ("Ba", 2): 1.35, ("Zn", 2): 0.74, ("Cd", 2): 0.95, ("Pb", 2): 1.19,
    ("Mn", 2): 0.83, ("Fe", 2): 0.78, ("Co", 2): 0.745, ("Ni", 2): 0.69, ("Cu", 2): 0.73, ("Sn", 2): 1.15,
    ("Al", 3): 0.535, ("Ga", 3): 0.62, ("In", 3): 0.80, ("Sc", 3): 0.745, ("Y", 3): 0.90, ("La", 3): 1.03, ("Bi", 3): 1.03,
    ("Fe", 3): 0.645, ("Cr", 3): 0.615, ("Mn", 3): 0.645, ("Co", 3): 0.545, ("Ni", 3): 0.56, ("Ti", 3): 0.67, ("Sb", 3): 0.76,
    ("Ce", 3): 1.01, ("Eu", 3): 0.947, ("Er", 3): 0.89,
    ("Ti", 4): 0.605, ("Zr", 4): 0.72, ("Hf", 4): 0.71, ("Sn", 4): 0.69, ("Ge", 4): 0.53, ("Si", 4): 0.40, ("Ce", 4): 0.87,
    ("Mn", 4): 0.53, ("V", 4): 0.58, ("Mo", 4): 0.65, ("W", 4): 0.66, ("Ru", 4): 0.62, ("Ir", 4): 0.625, ("Pt", 4): 0.625,
    ("Re", 4): 0.63, ("Pb", 4): 0.775,
    ("V", 5): 0.54, ("Nb", 5): 0.64, ("Ta", 5): 0.64, ("Sb", 5): 0.60, ("Bi", 5): 0.76, ("P", 5): 0.38,
    ("W", 6): 0.60, ("Mo", 6): 0.59,
}
COMMON_STATES: Dict[str, List[int]] = {
    "Ti": [4, 3], "Zn": [2], "Fe": [3, 2], "Cu": [2, 1], "Bi": [3, 5], "V": [5, 4, 3], "W": [6, 4], "Mo": [6, 4], "Sn": [4, 2],
    "Cd": [2], "In": [3], "Ga": [3], "Ta": [5], "Nb": [5], "Ce": [4, 3], "Co": [2, 3], "Ni": [2, 3], "Mn": [2, 3, 4], "Ag": [1],
    "Sr": [2], "Ba": [2], "Ca": [2], "Mg": [2], "Al": [3], "La": [3], "Sb": [3, 5], "Zr": [4], "Cs": [1], "Rb": [1], "Pb": [2, 4],
    "Cr": [3], "Y": [3], "Li": [1], "Na": [1], "K": [1], "Si": [4], "Ge": [4], "P": [5], "Hf": [4], "Sc": [3], "Ru": [4],
    "Ir": [4], "Pt": [4], "Re": [4], "Eu": [3], "Er": [3],
}
ANION_CHARGE = {"O": -2, "S": -2, "Se": -2, "Te": -2, "N": -3, "F": -1, "Cl": -1, "Br": -1, "I": -1}
# anions a dopant anion may replace, by host anion
ANION_SWAPS = {"O": ["N", "S", "C", "F", "P", "B", "I", "Se", "Cl"], "S": ["Se", "O", "Cl"], "Se": ["S", "O"],
               "N": ["O", "S", "P", "B", "F"], "Cl": ["Br", "I", "F"], "Br": ["I", "Cl"], "I": ["Br", "Cl"]}
# hosts that are not simple ionic solids: curated lists (dopant, note)
SPECIAL_HOSTS: Dict[str, List[Tuple[str, str]]] = {
    "C3N4": [("P", "P replaces C/N; n-type, raises E_F and the CB, extends absorption"), ("S", "S replaces N: narrows the gap"),
             ("B", "B replaces C: narrows the gap, p-type character"), ("O", "O replaces N: raises the CB/widens the gap"),
             ("K", "K+ intercalation in the interlayer: n-type, raises E_F"), ("Na", "Na+ intercalation: n-type, raises E_F"),
             ("Fe", "Fe single atoms / Fe-N coordination: charge trapping, visible response (keep below 1 at.%)"),
             ("F", "F replaces N: n-type, surface fluorination"), ("Cl", "Cl- doping: n-type character")],
    "P3HT": [], "MEH-PPV": [], "PTB7": [], "PCBM": [], "PEDOT:PSS": [], "Polyaniline": [],
}
ORGANIC = {"P3HT", "MEH-PPV", "PTB7", "PCBM", "PEDOT:PSS", "Polyaniline"}


def load_dopants() -> pd.DataFrame:
    res = resources.files("heterojunction_designer.data").joinpath("dopants.csv")
    with res.open("r", encoding="utf-8") as fh:
        return pd.read_csv(fh)


# ------------------------------------------------------------------------------------ host analysis
def assign_oxidation_states(comp: Dict[str, float]) -> Optional[Dict[str, int]]:
    """Cation oxidation states from charge balance against the anions (None if impossible)."""
    anions = {e: n for e, n in comp.items() if e in ANION_CHARGE and not (e == "P")}
    cations = [e for e in comp if e not in anions]
    if not anions or not cations or any(e not in COMMON_STATES for e in cations):
        return None
    need = -sum(ANION_CHARGE[e] * n for e, n in anions.items())
    options = [COMMON_STATES[e] for e in cations]
    for combo in itertools.product(*options):
        if abs(sum(q * comp[e] for q, e in zip(combo, cations)) - need) < 1e-6:
            return dict(zip(cations, combo))
    if len(cations) == 1:                                       # mixed valence (e.g. Co3O4): use nearest common state
        e = cations[0]
        mean = need / comp[e]
        return {e: min(COMMON_STATES[e], key=lambda q: abs(q - mean))}
    return None


def host_sites(m: Material) -> Tuple[List[Tuple[str, int, float]], Optional[str]]:
    """([(element, oxidation state, radius)], main anion) for a host material."""
    comp = parse_formula(m.group)
    states = assign_oxidation_states(comp)
    if not states:
        return [], None
    anion = next((e for e in comp if e in ANION_CHARGE), None)
    return [(e, q, RADII[(e, q)]) for e, q in states.items() if (e, q) in RADII], anion


# ------------------------------------------------------------------------------------ Fermi shifts
def _min_norm(B: np.ndarray, need: np.ndarray) -> Optional[np.ndarray]:
    """argmin ||s||^2  s.t.  B s >= need  (KKT enumeration over active constraint subsets; few constraints)."""
    k, n = B.shape
    best, best_norm = None, np.inf
    for r in range(k + 1):
        for A in itertools.combinations(range(k), r):
            if r == 0:
                s, lam_ok = np.zeros(n), True
            else:
                BA = B[list(A)]
                try:
                    lam = np.linalg.solve(BA @ BA.T, need[list(A)])
                except np.linalg.LinAlgError:
                    continue
                s, lam_ok = BA.T @ lam, bool(np.all(lam >= -1e-9))
            if lam_ok and np.all(B @ s >= need - 1e-9) and np.linalg.norm(s) < best_norm:
                best, best_norm = s, np.linalg.norm(s)
    return best


def ef_shift_bounds(materials: Sequence[Material], max_shift: float) -> Tuple[np.ndarray, np.ndarray]:
    """Realistic (lower, upper) E_F shift per material: +/-max_shift, and E_F stays between VB+0.05 eV and CB+0.10 eV."""
    lo = np.array([max(-max_shift, (m.vb_ev + 0.05) - m.ef_ev) for m in materials])
    hi = np.array([min(max_shift, (m.cb_ev + 0.10) - m.ef_ev) for m in materials])
    return np.minimum(lo, 0.0), np.maximum(hi, 0.0)


def required_ef_shifts(materials: Sequence[Material], scheme: str, step: float = 0.30,
                       max_shift: float = 0.35) -> np.ndarray:
    """Smallest E_F shifts (eV, + = raise) giving |step| between neighbours with the sign the scheme needs.

    S-scheme (chain): E_F(i) - E_F(i+1) >= step.  Type-II: <= -step.  Z-scheme: no requirement.
    Shifts respect ``ef_shift_bounds`` (active-set solve); if the step is unreachable the closest
    feasible shifts are returned (``plan_doping`` reports the achieved step)."""
    n = len(materials)
    if scheme == "Z-scheme" or n < 2:
        return np.zeros(n)
    sigma = -1.0 if scheme == "Type-II" else 1.0
    ef = np.array([m.ef_ev for m in materials])
    need = step - sigma * (ef[:-1] - ef[1:])               # sigma*(s_i - s_{i+1}) >= need_i
    B = np.zeros((n - 1, n))
    for i in range(n - 1):
        B[i, i], B[i, i + 1] = sigma, -sigma
    lo, hi = ef_shift_bounds(materials, max_shift)
    fixed: Dict[int, float] = {}
    s = np.zeros(n)
    for _ in range(n + 1):
        free = [i for i in range(n) if i not in fixed]
        sf = np.array([fixed.get(i, 0.0) for i in range(n)])
        need_f = need - B @ sf
        sol = _min_norm(B[:, free], need_f) if free else None
        if sol is None:                                    # infeasible with these fixed values: best effort = bounds
            s = np.clip(sf, lo, hi)
            break
        s = sf.copy()
        s[free] = sol
        bad = [i for i in free if s[i] < lo[i] - 1e-9 or s[i] > hi[i] + 1e-9]
        if not bad:
            break
        j = max(bad, key=lambda i: max(lo[i] - s[i], s[i] - hi[i]))
        fixed[j] = float(np.clip(s[j], lo[j], hi[j]))
    return np.clip(s, lo, hi)


def shifted(m: Material, shift: float) -> Material:
    ef = min(max(m.ef_ev + shift, m.vb_ev + 0.05), m.cb_ev + 0.10)       # stay in / just above the gap
    return Material(m.formula, m.cb_ev, m.vb_ev, ef, family=m.family, source=m.source, eps_r=m.eps_r,
                    doping_cm3=m.doping_cm3, size_nm=m.size_nm, cost=m.cost, toxicity=m.toxicity, stability=m.stability)


# ------------------------------------------------------------------------------------ suggestions
@dataclass
class DopingPlan:
    materials: List[str]
    scheme: str
    step: float
    shifts: np.ndarray
    suggestions: pd.DataFrame
    before_after: pd.DataFrame
    notes: List[str] = field(default_factory=list)


def _radius_class(mis: float) -> Tuple[float, str]:
    return (1.5, "excellent") if mis <= 0.10 else (1.0, "good") if mis <= 0.15 else (0.3, "marginal")


MAX_RADIUS_MISMATCH = 0.30     # aliovalent doping tolerates more than Hume-Rothery's 15 % (e.g. Al3+ in ZnO ~28 %)


def suggest_for_material(m: Material, shift: float, *, is_ox_limited: bool = False, vb_margin: float = float("nan"),
                         wants_narrowing: bool = False, max_toxicity: int = 4, top: int = 6) -> pd.DataFrame:
    dop = load_dopants()
    rows: List[dict] = []
    want = "n" if shift > 0.02 else "p" if shift < -0.02 else "iso"

    def fit_type(dq: int, anion: bool) -> Tuple[str, str]:
        if anion:
            return "anion", "anion substitution"
        return ("donor (n-type)", "n") if dq > 0 else ("acceptor (p-type)", "p") if dq < 0 else ("isovalent", "iso")

    def score_row(r, ftype: str, rad_score: float) -> Tuple[float, List[str]]:
        s, why = rad_score, []
        if want == "n" and ftype == "n":
            s += 2.0; why.append("raises E_F as the design needs")
        elif want == "p" and ftype == "p":
            s += 2.0; why.append("lowers E_F as the design needs")
        elif want == "iso" and ftype == "iso":
            s += 1.0
        if want == "iso":
            why.append("optional: the junction needs no E_F shift")
        if want in ("n", "p") and getattr(r, "gap_effect", "none") == "midgap":
            s -= 1.0; why.append("mid-gap states: recombination centres at higher loading")
        elif getattr(r, "gap_effect", "none") == "none" and ftype in ("n", "p"):
            s += 0.7; why.append("shallow dopant")
        elif want in ("n", "p") and ftype in ("n", "p"):
            s -= 1.5; why.append("moves E_F the wrong way for this design")
        if wants_narrowing and r.gap_effect in ("narrow", "midgap"):
            s += 0.8; why.append("narrows the gap / adds visible response")
        if r.vb_up_ev > 0 and is_ox_limited:
            after = vb_margin - r.vb_up_ev
            if after == after and after < 0:
                s -= 4.0; why.append(f"VB rises ~{r.vb_up_ev:.2f} eV: oxidation margin would drop to {after:.2f} V (fails)")
            elif after == after and after < 0.3:
                s -= 1.5; why.append(f"VB rises ~{r.vb_up_ev:.2f} eV: oxidation margin only ~{after:.2f} V")
        if r.cost >= 4:
            s -= 0.5
        if r.toxicity >= 4:
            s -= 2.0
        return s, why

    if m.group in ORGANIC:
        return pd.DataFrame([{"Dopant": "-", "Type": "organic", "Site": "-", "Score": 0.0,
                              "Expected effect": "molecular doping: p-type F4TCNQ / MoO3 interlayers, n-type N-DMBI; "
                                                 "no rule-based inorganic dopant list", "Caution": "", "Precursor": ""}])
    if m.group in SPECIAL_HOSTS and SPECIAL_HOSTS[m.group]:
        for name, note in SPECIAL_HOSTS[m.group]:
            r = dop[dop.dopant == name]
            if r.empty:
                continue
            r = next(r.itertuples())
            ftype = "n" if name in ("P", "K", "Na", "F", "Cl") else "p" if name in ("B",) else "iso"
            s, why = score_row(r, ftype, 1.0)
            rows.append(dict(Dopant=name, Type={"n": "donor (n-type)", "p": "acceptor (p-type)", "iso": "isovalent"}[ftype],
                             Site="host-specific", **{"Valence change": "-", "Radius mismatch (%)": float("nan")},
                             **{"Typical at.%": r.typical_at_pct}, Precursor=r.precursor, **{"Expected effect": note},
                             Score=round(s, 2), Caution="; ".join(why), Tox=r.toxicity, Cost=r.cost))
    else:
        sites, anion = host_sites(m)
        for el, q, rad in sites:
            for r in dop.itertuples():
                if r.kind != "cation" or r.dopant == el or (r.dopant, int(r.charge)) not in RADII:
                    continue
                if r.toxicity > max_toxicity:
                    continue
                rd = RADII[(r.dopant, int(r.charge))]
                mis = abs(rd - rad) / rad
                if mis > MAX_RADIUS_MISMATCH:
                    continue
                dq = int(r.charge) - q
                ftype_name, ftype = fit_type(dq, False)
                rs, rc = _radius_class(mis)
                s, why = score_row(r, ftype, rs)
                rows.append(dict(Dopant=r.dopant, Type=ftype_name, Site=f"{el}{q}+", **{"Valence change": f"{q}+ -> {int(r.charge)}+"},
                                 **{"Radius mismatch (%)": round(100 * mis, 1), "Typical at.%": r.typical_at_pct},
                                 Precursor=r.precursor, **{"Expected effect": f"{rc} size match; {r.note}"},
                                 Score=round(s, 2), Caution="; ".join(why), Tox=r.toxicity, Cost=r.cost))
        for r in dop.itertuples():
            if r.kind != "anion" or anion is None or r.dopant not in ANION_SWAPS.get(anion, []) or r.toxicity > max_toxicity:
                continue
            ftype = "n" if r.dopant in ("F", "Cl", "P") and anion == "N" else "p" if r.dopant in ("N", "C", "B", "P") and anion == "O" \
                else "n" if r.dopant in ("F", "Cl") else "iso"
            ftype_name = {"n": "donor (n-type)", "p": "acceptor (p-type)", "iso": "isovalent"}[ftype]
            s, why = score_row(r, ftype, 1.0)
            rows.append(dict(Dopant=r.dopant, Type="anion: " + ftype_name, Site=f"{anion} site", **{"Valence change": f"{anion} -> {r.dopant}"},
                             **{"Radius mismatch (%)": float("nan"), "Typical at.%": r.typical_at_pct}, Precursor=r.precursor,
                             **{"Expected effect": r.note}, Score=round(s, 2), Caution="; ".join(why), Tox=r.toxicity, Cost=r.cost))
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame([{"Dopant": "-", "Type": "-", "Site": "-", "Score": 0.0,
                              "Expected effect": "no rule-based match (no radius-compatible dopant); consult the literature"}])
    return df.sort_values("Score", ascending=False).drop_duplicates("Dopant").head(top).reset_index(drop=True)


def plan_doping(materials: Sequence[Material], target=None, scheme: str = "S-scheme", *, step: float = 0.30,
                max_shift: float = 0.35, max_toxicity: int = 4, top: int = 6) -> DopingPlan:
    """Doping plan for a design listed RP first ... OP last (pairs are auto-ordered)."""
    mats = list(materials)
    if len(mats) == 2 and mats[0].cb_ev < mats[1].cb_ev:
        mats.reverse()
    tgt: Optional[ApplicationTarget] = resolve_target(target) if isinstance(target, str) else target
    n = len(mats)
    shifts = required_ef_shifts(mats, scheme, step, max_shift)
    after = [shifted(m, s) for m, s in zip(mats, shifts)]
    ox_i = 0 if scheme == "Type-II" else n - 1
    names = (["RP", "OP"] if n == 2 else ["RP"] + [f"BP{i}" if n > 3 else "BP" for i in range(1, n - 1)] + ["OP"])
    recs = []
    for i, (m, s) in enumerate(zip(mats, shifts)):
        vbm = float("nan")
        if tgt is not None and tgt.oxidation is not None and i == ox_i:
            vbm = m.vb_rhe - tgt.oxidation
        wants_narrow = m.gap > 2.7
        df = suggest_for_material(m, float(s), is_ox_limited=(i == ox_i), vb_margin=vbm, wants_narrowing=wants_narrow,
                                  max_toxicity=max_toxicity, top=top)
        df.insert(0, "Needed E_F shift (eV)", round(float(s), 3))
        df.insert(0, "Role", names[i])
        df.insert(0, "Member", m.formula)
        recs.append(df)
    suggestions = pd.concat(recs, ignore_index=True)
    ba_rows = []
    b_if, a_if = equilibrate_chain(mats), equilibrate_chain(after)
    for k, (b, a) in enumerate(zip(b_if, a_if), 1):
        ba_rows.append({"Junction": f"J{k} {b.a.formula}|{b.b.formula}", "dEf before (eV)": round(b.delta_ef, 3),
                        "dEf after (eV)": round(a.delta_ef, 3), "Mechanism before": b.mechanism, "Mechanism after": a.mechanism,
                        "V_bi before (eV)": round(b.v_bi, 3), "V_bi after (eV)": round(a.v_bi, 3),
                        "IEF before (V/nm)": round(b.e_field_v_per_nm, 4), "IEF after (V/nm)": round(a.e_field_v_per_nm, 4)})
    before_after = pd.DataFrame(ba_rows)
    notes: List[str] = []
    if any(i.alignment != "II" for i in b_if):
        notes.append("At least one junction is not a staggered (type-II) alignment: Fermi-level doping cannot fix a "
                     "type-I / broken-gap band alignment - pick different materials.")
    if scheme == "Z-scheme":
        notes.append("Z-scheme: no Fermi-level ordering is required; dopants are ranked for visible response and conductivity only.")
    elif np.allclose(shifts, 0, atol=1e-6):
        notes.append(f"The E_F staircase already steps by >= {step:.2f} eV at every junction: doping is not required for the junction. "
                     "Use doping only for visible response or conductivity.")
    else:
        notes.append("Target: " + ", ".join(f"{m.formula} {s:+.2f} eV" for m, s in zip(mats, shifts) if abs(s) > 0.005)
                     + f" (E_F step >= {step:.2f} eV, shifts limited to +/-{max_shift:.2f} eV).")
        sig = -1.0 if scheme == "Type-II" else 1.0
        achieved = [sig * (a1.ef_ev - a2.ef_ev) for a1, a2 in zip(after[:-1], after[1:])]
        if min(achieved) < step - 1e-6:
            notes.append(f"The E_F step of {step:.2f} eV is NOT reachable with realistic doping (E_F must stay inside the gap): "
                         f"best achievable step {min(achieved):.2f} eV - consider materials with a larger intrinsic E_F difference.")
    if any(m.fermi_estimated for m in mats):
        notes.append("Some E_F values are mid-gap guesses: measure them (UPS / Mott-Schottky) before choosing a dopant.")
    if tgt is not None:
        chk_b = check_chain(mats, tgt, scheme, require_mechanism=True)
        chk_a = check_chain(after, tgt, scheme, require_mechanism=True)
        notes.append(f"Thermodynamic check (band edges rigid): before = {'valid' if chk_b.valid else 'NOT valid'}, "
                     f"after Fermi shifts = {'valid' if chk_a.valid else 'NOT valid'}.")
    notes.append("Rule-based screening only: solubility, compensation, vacancies and recombination at the dopant decide the real outcome "
                 "(verify with Mott-Schottky, UPS/KPFM, XPS, PL).")
    return DopingPlan([m.formula for m in mats], scheme, step, shifts, suggestions, before_after, notes)
