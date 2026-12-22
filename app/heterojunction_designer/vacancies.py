"""Oxygen vacancies (V_O) in the members of a heterojunction: what they do and where they help.

What the rules do
-----------------
1. **Can the host form V_O?** Only oxides (the formula contains O). The ease of removing oxygen is
   graded *easy / moderate / hard* from the most reducible cation of the host (WO3, MoO3, V2O5, CeO2,
   Cu, Co oxides: easy; TiO2, ZnO, SnO2, Fe2O3, BiVO4: moderate; Al2O3, MgO, SiO2, ZrO2, SrTiO3: hard).
2. **Donor action.** Every V_O can give up to two electrons. With an ionised fraction ``ionization``
   (default 1 %, most V_O electrons stay bound as polarons / deep states) the extra electron density is
   ``dN = 2 * x * N_O * ionization`` (x = V_O fraction of the O sites, N_O = 5e22 cm^-3). The Fermi
   level moves by the non-degenerate (Boltzmann) estimate ``dE_F = kT ln((N + dN) / N)`` towards the CB,
   limited to CB + 0.10 eV. In a p-type host the V_O electrons first **compensate** the acceptors
   (``dE_F = kT ln(p / (p - dN))``; type inversion is flagged).
3. **Defect level.** V_O adds states below the CB (a tabulated depth per host, a default of 0.30 eV
   for others). Shallow states (< 0.15 eV) give conductivity; deeper states give sub-gap absorption
   (onset at gap - depth) and, above the optimum concentration, recombination centres.
4. **What-if for the junction.** The members are rebuilt with the shifted Fermi levels and the larger
   donor density (band edges rigid, like the doping module) and the junction is recomputed: the
   E_F step, built-in potential, internal field, mechanism and the thermodynamic check. V_O in the
   *reduction* photocatalyst (higher E_F) strengthens an S-scheme; V_O in the *oxidation*
   photocatalyst weakens it (Type-II scheme: reversed).

Limits: screening heuristic. The formation energy, the ionised fraction, the defect depth and the
re-oxidation in air or water are material-, preparation- and surface-specific. The depth and ease
tables are general-knowledge values (unverified). Verify with EPR (g = 2.003), XPS O1s (about
531-532 eV shoulder), Raman, PL, UV-Vis tail, positron annihilation and Mott-Schottky (N_D).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from math import log
from typing import Dict, List, Optional, Sequence

import pandas as pd

from .doping import ef_shift_bounds
from .fetch import parse_formula
from .materials import Material
from .physics import equilibrate_chain
from .screening import check_chain
from .targets import ApplicationTarget, resolve_target

KT_EV = 0.025852                 # kT at 300 K
N_O_SITES = 5e22                 # oxygen sites per cm^3 (typical oxide)
IONIZATION = 0.01                # fraction of the V_O electrons that become free carriers (default)
LEVELS = (0.1, 0.3, 1.0, 3.0)    # V_O fraction of the O sites, in %
OPTIMUM_MAX_PCT = 3.0            # above this the recombination centres dominate (rule of thumb)
SHALLOW_EV = 0.15                # defect depth below which the donor is called shallow
STEP_EV = 0.30                   # E_F step the S-scheme should reach (as in the doping module)

#: ease of oxygen removal by cation: 1 = easy, 2 = moderate, 3 = hard (general knowledge, unverified)
CATION_EASE: Dict[str, int] = {
    "W": 1, "Mo": 1, "V": 1, "Ce": 1, "Cu": 1, "Co": 1, "Mn": 1, "Ag": 1, "Pb": 1, "Bi": 1, "Ni": 1,
    "Ti": 2, "Zn": 2, "Sn": 2, "Fe": 2, "In": 2, "Cd": 2, "Cr": 2, "Nb": 2, "Sb": 2, "Ge": 2, "Ga": 2,
    "Al": 3, "Mg": 3, "Ca": 3, "Sr": 3, "Ba": 3, "Si": 3, "Zr": 3, "Hf": 3, "La": 3, "Y": 3, "Sc": 3, "Ta": 3,
    "Li": 3, "Na": 3, "K": 3, "Rb": 3, "Cs": 3,
}
EASE_NAME = {1: "easy", 2: "moderate", 3: "hard"}
#: depth of the V_O-related donor level below the CB, eV (general knowledge, unverified; default 0.30)
DEFECT_DEPTH_EV: Dict[str, float] = {
    "TiO2": 0.75, "ZnO": 0.20, "WO3": 0.30, "SnO2": 0.10, "In2O3": 0.05, "Fe2O3": 0.50, "BiVO4": 0.30, "CeO2": 1.00,
    "Bi2O3": 0.40, "SrTiO3": 0.10, "Nb2O5": 0.40, "MoO3": 0.40, "V2O5": 0.50, "Cu2O": 0.40, "CuO": 0.30, "NiO": 0.40,
    "Co3O4": 0.30, "ZrO2": 1.00, "Ga2O3": 0.05, "BiOCl": 0.40, "BiOBr": 0.40, "BiOI": 0.30, "ZnFe2O4": 0.40,
}
#: V_O help the surface chemistry of these targets (adsorption and activation of the molecule)
ACTIVATION_TARGETS = ("n2", "nitrogen", "co2", "h2o2", "nh3", "no ", "nox", "cr(vi)", "o2 reduction")

_SUB = str.maketrans("₀₁₂₃₄₅₆₇₈₉⁺⁻", "0123456789+-")

LAB = [
    ("Prepare", "H2/Ar or vacuum annealing (300-500 C), NaBH4 or LiAlH4 reduction, Ar plasma, calcination in N2, "
                "solvothermal reduction (ethylene glycol), UV or electron-beam treatment, low-valence doping (Cu+, Zn2+ in an oxide)."),
    ("Prove V_O", "EPR: g = 2.003 (electron on V_O) or Ti3+/W5+ lines; XPS O1s: extra component at 531-532 eV and shifted cation lines "
                  "(Ti3+, W5+, Fe2+); Raman: broadened / shifted lattice modes; positron annihilation (PALS); XANES / EXAFS coordination number."),
    ("Prove the effect", "Mott-Schottky: N_D rises (flatter slope), flat-band shifts negative; UPS / KPFM: lower work function (E_F up); "
                         "DRS: Urbach tail or sub-gap band; PL: quenching (good) or new deep emission (bad); photocurrent and the H2 / O2 rate."),
    ("Check the loss", "Re-oxidation in air or water heals surface V_O (keep a before / after XPS, repeat the activity test); too many V_O make "
                       "the powder grey / black and increase recombination: test several concentrations."),
]


def _anion_oxygen(m: Material) -> Optional[float]:
    try:
        return parse_formula(m.group).get("O")
    except Exception:  # noqa: BLE001
        return None


def vacancy_ease(m: Material) -> int:
    """1 easy / 2 moderate / 3 hard to remove oxygen (0 = not an oxide), from the most reducible cation."""
    try:
        comp = parse_formula(m.group)
    except Exception:  # noqa: BLE001
        return 0
    if comp.get("O", 0) <= 0:
        return 0
    cations = [e for e in comp if e != "O"]
    return min([CATION_EASE.get(e, 2) for e in cations] or [2])


def defect_depth(m: Material) -> float:
    return DEFECT_DEPTH_EV.get(m.group, 0.30)


def vacancy_ef_shift(m: Material, level_pct: float, ionization: float = IONIZATION, n_sites: float = N_O_SITES):
    """(E_F shift in eV, added electron density in cm^-3, note) for V_O at ``level_pct`` of the O sites."""
    if level_pct <= 0:
        return 0.0, 0.0, ""
    dn = 2.0 * level_pct / 100.0 * n_sites * ionization
    n0 = max(m.doping_cm3, 1.0)
    note = ""
    if m.carrier_type == "p":                                      # electrons first compensate the acceptors
        p_new = n0 - dn
        if p_new <= 1e-3 * n0:
            p_new, note = 1e-3 * n0, "p-type host compensated (type inversion possible)"
        shift = KT_EV * log(n0 / p_new)
    else:
        shift = KT_EV * log((n0 + dn) / n0)
    hi = float(ef_shift_bounds([m], 1.0)[1][0])
    if shift > hi:
        shift = hi
        note = (note + "; " if note else "") + "E_F limited by the CB (stored E_F already near the CB)"
    return float(shift), float(dn), note


def with_vacancies(m: Material, level_pct: float, **kw) -> Material:
    """Copy of ``m`` with the V_O-shifted Fermi level and the larger (or compensated) carrier density; bands rigid."""
    shift, dn, _ = vacancy_ef_shift(m, level_pct, **kw)
    if shift == 0.0:
        return m
    n0 = max(m.doping_cm3, 1.0)
    new_n = max(n0 - dn, 1e-3 * n0) if m.carrier_type == "p" else n0 + dn
    return replace(m, fermi_ev=m.ef_ev + shift, doping_cm3=new_n)


def _steps(mats: Sequence[Material], scheme: str) -> List[float]:
    sigma = -1.0 if scheme == "Type-II" else 1.0
    return [sigma * (a.ef_ev - b.ef_ev) for a, b in zip(mats[:-1], mats[1:])]


def vacancy_effects(mats: Sequence[Material], scheme: str, level_pct: float = 1.0, ionization: float = IONIZATION) -> List[str]:
    """Fast per-member verdict for the result tables: 'helps' / 'hurts' / 'neutral' / 'n/a' (not an oxide).

    ``mats`` are listed RP first ... OP last. V_O at ``level_pct`` raise the E_F of one member; the verdict compares the
    smallest E_F step between neighbours (sign set by the scheme) with and without that shift."""
    n = len(mats)
    out: List[str] = []
    sigma = -1.0 if scheme == "Type-II" else 1.0
    steps = [sigma * (a.ef_ev - b.ef_ev) for a, b in zip(mats[:-1], mats[1:])]
    for i, m in enumerate(mats):
        if not vacancy_ease(m):
            out.append("n/a")
            continue
        if n < 2 or scheme == "Z-scheme":
            out.append("neutral")
            continue
        s = vacancy_ef_shift(m, level_pct, ionization)[0]
        new = list(steps)
        if i < n - 1:
            new[i] += sigma * s
        if i > 0:
            new[i - 1] -= sigma * s
        d = min(new) - min(steps)
        out.append("helps" if d > 0.01 else "hurts" if d < -0.01 else "neutral")
    return out


@dataclass
class VacancyPlan:
    materials: List[str]
    scheme: str
    members: pd.DataFrame
    sweep: pd.DataFrame
    notes: List[str] = field(default_factory=list)
    best: Optional[dict] = None


def _junction_summary(mats: Sequence[Material], scheme: str, tgt: Optional[ApplicationTarget]) -> dict:
    ifs = equilibrate_chain(mats)
    steps = _steps(mats, scheme)
    valid = ""
    if tgt is not None:
        valid = "yes" if check_chain(list(mats), tgt, scheme, require_mechanism=True).valid else "NO"
    weakest = min(range(len(ifs)), key=lambda i: steps[i]) if ifs else 0
    return {"min_step": min(steps) if steps else float("nan"),
            "dEf": " ; ".join(f"{i.delta_ef:+.2f}" for i in ifs),
            "mechanism": " ; ".join(i.mechanism for i in ifs),
            "v_bi": ifs[weakest].v_bi if ifs else float("nan"),
            "ief": ifs[weakest].e_field_v_per_nm if ifs else float("nan"),
            "valid": valid}


def plan_vacancies(materials: Sequence[Material], target=None, scheme: str = "S-scheme", *, levels: Sequence[float] = LEVELS,
                   ionization: float = IONIZATION) -> VacancyPlan:
    """Oxygen-vacancy analysis for a design listed RP first ... OP last (pairs are auto-ordered)."""
    mats = list(materials)
    if len(mats) == 2 and mats[0].cb_ev < mats[1].cb_ev:
        mats.reverse()
    tgt: Optional[ApplicationTarget] = resolve_target(target) if isinstance(target, str) else target
    n = len(mats)
    names = (["RP", "OP"] if n == 2 else ["RP"] + [f"BP{i}" if n > 3 else "BP" for i in range(1, n - 1)] + ["OP"])
    levels = [float(x) for x in levels if x > 0]
    mid = levels[min(len(levels) - 1, 2)] if levels else 1.0           # level used in the member table
    base = _junction_summary(mats, scheme, tgt)
    oxide = [vacancy_ease(m) > 0 for m in mats]
    # ---------------------------------------------------------------- member table
    mrows = []
    for i, m in enumerate(mats):
        ease = vacancy_ease(m)
        if not ease:
            mrows.append({"Member": m.formula, "Role": names[i], "Oxide": "no", "V_O formation": "-", "Type": m.carrier_type,
                          "Defect level (eV below CB)": "", "Sub-gap onset (nm)": "", f"E_F shift at {mid:g} % (eV)": "",
                          "Effect on the junction": "not applicable", "Advice": "no oxygen: use the anion vacancy of the host instead "
                          "(S in CdS / MoS2, N in g-C3N4, Br / I in BiOX) - not modelled here."})
            continue
        depth = defect_depth(m)
        shift, dn, note = vacancy_ef_shift(m, mid, ionization)
        after = list(mats)
        after[i] = with_vacancies(m, mid, ionization=ionization)
        d = min(_steps(after, scheme)) - base["min_step"] if n > 1 and scheme != "Z-scheme" else 0.0
        effect = "helps" if d > 0.01 else "hurts" if d < -0.01 else "neutral"
        onset = 1239.84 / (m.gap - depth) if depth >= SHALLOW_EV and m.gap - depth > 0.2 else ""
        if scheme == "Z-scheme":
            advice = "Z-scheme: V_O do not change the E_F ordering; use them for light absorption and adsorption."
        elif effect == "helps":
            advice = f"V_O raise E_F of this member and enlarge the E_F step by {d:+.2f} eV: introduce them here."
        elif effect == "hurts":
            advice = f"V_O raise E_F of this member and shrink the E_F step by {d:+.2f} eV: avoid them here (use mild or none)."
        else:
            advice = "little effect on the E_F ordering."
        if ease == 3:
            advice += " The oxide resists oxygen loss (high formation energy): V_O will be rare or only at the surface."
        if note:
            advice += " " + note + "."
        mrows.append({"Member": m.formula, "Role": names[i], "Oxide": "yes", "V_O formation": EASE_NAME[ease], "Type": m.carrier_type,
                      "Defect level (eV below CB)": round(depth, 2), "Sub-gap onset (nm)": round(onset) if onset != "" else "",
                      f"E_F shift at {mid:g} % (eV)": round(shift, 3), "Effect on the junction": effect, "Advice": advice})
    members = pd.DataFrame(mrows)
    # ---------------------------------------------------------------- sweep
    srows = [{"V_O level (% of O sites)": 0.0, "Where": "none (reference)", "E_F shifts (eV)": "-",
              "Min E_F step (eV)": round(base["min_step"], 3), "dEf per junction (eV)": base["dEf"], "Mechanism": base["mechanism"],
              "V_bi (eV)": round(base["v_bi"], 3), "IEF (V/nm)": round(base["ief"], 4), "Valid for target": base["valid"],
              "Verdict": "reference"}]
    best, best_step = None, base["min_step"]
    options = [(f"{mats[i].formula} only", [i]) for i in range(n) if oxide[i]]
    if sum(oxide) > 1:
        options.append(("all oxide members", [i for i in range(n) if oxide[i]]))
    for lv in levels:
        for label, idxs in options:
            after = [with_vacancies(m, lv, ionization=ionization) if k in idxs else m for k, m in enumerate(mats)]
            s = _junction_summary(after, scheme, tgt)
            shifts = ", ".join(f"{mats[k].formula} {vacancy_ef_shift(mats[k], lv, ionization)[0]:+.2f}" for k in idxs)
            too_much = lv > OPTIMUM_MAX_PCT
            if scheme == "Z-scheme":
                verdict = "n/a (no E_F ordering)"
            elif s["min_step"] > base["min_step"] + 0.01:
                verdict = "improves" + (" (too many V_O: recombination)" if too_much else "")
            elif s["min_step"] < base["min_step"] - 0.01:
                verdict = "worse"
            elif s["ief"] > 1.2 * base["ief"]:
                verdict = "E_F step unchanged, field stronger (more donors, thinner depletion layer)"
            else:
                verdict = "no change"
            if s["valid"] == "NO" and base["valid"] == "yes":
                verdict = "breaks the design"
            elif s["valid"] == "NO" and verdict.startswith("improves"):
                verdict += "; design still not valid"
            srows.append({"V_O level (% of O sites)": lv, "Where": label, "E_F shifts (eV)": shifts,
                          "Min E_F step (eV)": round(s["min_step"], 3), "dEf per junction (eV)": s["dEf"], "Mechanism": s["mechanism"],
                          "V_bi (eV)": round(s["v_bi"], 3), "IEF (V/nm)": round(s["ief"], 4), "Valid for target": s["valid"],
                          "Verdict": verdict})
            if (verdict.startswith("improves") and not too_much and s["valid"] != "NO" and s["min_step"] > best_step + 1e-9
                    and scheme != "Z-scheme"):
                best, best_step = {"level": lv, "where": label, "step": s["min_step"], "mechanism": s["mechanism"]}, s["min_step"]
    sweep = pd.DataFrame(srows)
    # ---------------------------------------------------------------- notes
    notes: List[str] = []
    if any(i.alignment != "II" for i in equilibrate_chain(mats)):
        notes.append("At least one junction is not a staggered (type-II) alignment: V_O shift the Fermi levels but not the band "
                     "offsets (in this model), so they cannot repair it - pick different materials.")
    elif base["valid"] == "NO":
        notes.append("The design is not valid for the target as it stands; V_O do not move the band edges here, so they do not fix that.")
    if not any(oxide):
        notes.append("None of the members is an oxide: there are no oxygen vacancies to engineer. Consider the anion vacancies of the host.")
    elif scheme == "Z-scheme":
        notes.append("Z-scheme: the E_F ordering is not part of the mechanism, so V_O are judged only by absorption, adsorption and recombination.")
    elif best:
        notes.append(f"Best use of V_O: {best['where']} at {best['level']:g} % of the O sites -> E_F step {base['min_step']:+.2f} -> "
                     f"{best['step']:+.2f} eV, mechanism {best['mechanism']}.")
    elif not notes:
        notes.append("V_O of any member do not enlarge the E_F step of this design within the usual limits (see the sweep).")
    helps = [r["Member"] for r in mrows if r["Effect on the junction"] == "helps"]
    hurts = [r["Member"] for r in mrows if r["Effect on the junction"] == "hurts"]
    if helps:
        notes.append("V_O strengthen the junction in: " + ", ".join(helps) + ".")
    if hurts:
        notes.append("V_O weaken the junction in: " + ", ".join(hurts) + " - keep that member stoichiometric (anneal in O2 / air).")
    if tgt is not None and any(k in (tgt.name + " ").translate(_SUB).lower() for k in ACTIVATION_TARGETS):
        notes.append(f"Target '{tgt.name}': V_O are also adsorption and activation sites of the molecule (N2, CO2, O2 are bound at V_O, "
                     "electrons are transferred into antibonding orbitals) - an effect that the thermodynamic model does not include.")
    deep = [m.formula for m, o in zip(mats, oxide) if o and defect_depth(m) >= 0.5]
    if deep:
        notes.append("Deep V_O levels (>= 0.5 eV below the CB) in " + ", ".join(deep) + ": sub-gap absorption but trapping; keep the "
                     f"concentration below about {OPTIMUM_MAX_PCT:g} % and check the PL.")
    near = [m.formula for m, o in zip(mats, oxide) if o and float(ef_shift_bounds([m], 1.0)[1][0]) < 0.05]
    if near:
        notes.append("E_F is already at the CB in " + ", ".join(near) + ": the stored Fermi level may already contain native V_O, so extra "
                     "V_O shift it very little; the gain then comes from absorption and adsorption.")
    if any(m.fermi_estimated for m in mats):
        notes.append("Some E_F values are mid-gap guesses: measure them (UPS / Mott-Schottky) before relying on the E_F step.")
    notes.append("Rule-based screening: ionised fraction (1 %), the depth table and the formation-energy classes are typical values, not "
                 "predictions; bands are kept rigid. Prove V_O by EPR / XPS and test several concentrations.")
    return VacancyPlan([m.formula for m in mats], scheme, members, sweep, notes, best)
