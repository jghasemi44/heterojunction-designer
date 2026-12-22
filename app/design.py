"""Logic of the "Check my design" page: apply a visitor's measured values, then run the desktop program's checks.

No Streamlit here, so it can be tested directly. All energies passed in are eV vs vacuum.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from typing import List, Optional, Sequence, Tuple

from heterojunction_designer.materials import Material
from heterojunction_designer.mechanism import pathway_report
from heterojunction_designer.physics import AMBIGUOUS_EF_EV, EPS_EV
from heterojunction_designer.protocols import generate_protocol, synthesis_hint
from heterojunction_designer.screening import ChainCheck, check_chain
from heterojunction_designer.structures import lookup
from heterojunction_designer.targets import E_VACUUM_NHE, resolve_target
from heterojunction_designer.trust import trust_report

VACUUM, RHE = "eV vs vacuum", "V vs RHE"
UNITS = [VACUUM, RHE]
AUTO = "Auto (from the Fermi levels)"
SCHEMES = [AUTO, "S-scheme", "Type-II", "Z-scheme"]
GAP_TOLERANCE_EV = 0.10
FAR_FROM_STORED_EV = 0.8
NAME_CHARS = 40
GAP_LIMITS_EV = (0.1, 7.5)
# where the levels of a semiconductor can plausibly lie (eV vs vacuum); a number on the wrong scale falls outside
WINDOWS = {"cb": ("conduction band", -6.5, -1.2), "vb": ("valence band", -10.0, -3.8), "ef": ("Fermi level", -8.5, -2.0)}
LABELS = (("cb", "conduction band"), ("vb", "valence band"), ("gap", "band gap"), ("ef", "Fermi level"),
          ("size", "particle size"), ("doping", "carrier density"))

# wording of the desktop reports that would mislead on this page
REWORD = (("Thermodynamic screening: ", "Band stagger and redox levels (the Fermi ordering is judged in step 2): "),
          ("0. VALIDITY (thermodynamic screening)", "0. BAND STAGGER AND REDOX LEVELS (Fermi ordering: see the mechanism report)"),
          ("with the weights of the guide", "with built-in weights"),
          ("(expert table)", "(rough 1-5 rating)"),
          ("all band edges are marked experimental (see the source column)", "all band edges are the values you entered"),
          ("contradicts the stored Fermi level", "contradicts the Fermi level used here"),
          ("(V vs RHE, from the database - verify experimentally)",
           "(V vs RHE; anything you did not enter is a stored or estimated, unverified value - verify experimentally)"),
          (" (see the Structure tab)", ""), (" (add a CIF or a table row)", ""),
          (" (use --lattice a1 a2 ... or add a table row)", ""))


def convert(value: Optional[float], unit: str) -> Optional[float]:
    """Between eV vs vacuum and V vs RHE. The same formula works in both directions."""
    return value if value is None or unit == VACUUM else E_VACUUM_NHE - value


@dataclass
class Member:
    material: Material
    edges: str = "stored"             # "yours" | "partly yours" | "stored"
    ef: str = "stored"                # "yours" | "moved with your edges" | "assumed mid-gap" | "stored"
    typed: List[str] = field(default_factory=list)      # what the visitor filled in
    notes: List[str] = field(default_factory=list)
    own: bool = False


def _plausible(name: str, key: str, value: float) -> None:
    label, low, high = WINDOWS[key]
    if not low <= value <= high:
        raise ValueError(f"{name}: a {label} at {value:.2f} eV vs vacuum ({convert(value, RHE):.2f} V vs RHE) is not plausible. "
                         "Check the energy unit chosen in the sidebar and your numbers.")


def _edges(name: str, cb, vb, gap, stored_gap, notes: List[str]) -> Tuple[Optional[float], Optional[float], str]:
    """(CB, VB, whose) as far as the entries fix them. One edge alone keeps the stored gap and moves the other edge."""
    if gap is not None and not GAP_LIMITS_EV[0] < gap <= GAP_LIMITS_EV[1]:
        raise ValueError(f"{name}: the band gap must be between {GAP_LIMITS_EV[0]} and {GAP_LIMITS_EV[1]} eV")
    if cb is not None and vb is not None:
        if gap is not None and abs((cb - vb) - gap) > GAP_TOLERANCE_EV:
            notes.append(f"{name}: your two edges give a gap of {cb - vb:.2f} eV, not {gap:.2f} eV; the edges are used.")
        return cb, vb, "yours"
    if cb is None and vb is None:
        if gap is not None:
            notes.append(f"{name}: a band gap alone does not fix the band edges, so it is not used. Enter one edge too.")
        return None, None, "stored"
    if gap is not None:
        return (cb, cb - gap, "yours") if cb is not None else (vb + gap, vb, "yours")
    if stored_gap is None:
        return cb, vb, "partly yours"
    top, bottom = (cb, cb - stored_gap) if cb is not None else (vb + stored_gap, vb)
    notes.append(f"{name}: you gave one band edge, so the stored gap of {stored_gap:.2f} eV is kept and the other edge moves with it. "
                 "Enter the gap or the other edge if you measured it.")
    return top, bottom, "partly yours"


def _check_levels(name: str, top: float, bottom: float, ef) -> None:
    if top <= bottom:
        raise ValueError(f"{name}: the conduction band must lie above the valence band "
                         "(in V vs RHE the CB number is the smaller one)")
    _plausible(name, "cb", top)
    _plausible(name, "vb", bottom)
    if ef is not None:
        _plausible(name, "ef", ef)


def _typed(**values) -> List[str]:
    return [label for key, label in LABELS if values.get(key) is not None]


def _used_gap(cb, vb, gap):
    """The typed gap if the result depends on it or agrees with it, else None."""
    if gap is None or (cb is None and vb is None):
        return None
    if cb is not None and vb is not None and abs((cb - vb) - gap) > GAP_TOLERANCE_EV:
        return None
    return gap


def apply_values(m: Material, cb=None, vb=None, gap=None, ef=None, size=None, doping=None) -> Member:
    """``m`` with the visitor's values in place of the stored ones. ``None`` = keep the stored value."""
    notes: List[str] = []
    top, bottom, edges = _edges(m.formula, cb, vb, gap, m.gap, notes)
    if top is None:
        top, bottom = m.cb_ev, m.vb_ev
    if edges != "stored" or ef is not None:
        _check_levels(m.formula, top, bottom, ef)
    for value, old, label in ((cb, m.cb_ev, "conduction band"), (vb, m.vb_ev, "valence band")):
        if value is not None and abs(value - old) > FAR_FROM_STORED_EV:
            notes.append(f"{m.formula}: your {label} is {abs(value - old):.1f} eV from the stored value. "
                         "Check the energy unit and the reference before using the result.")
    moved = abs(top - m.cb_ev) > 1e-9 or abs(bottom - m.vb_ev) > 1e-9
    change = dict(cb_ev=top, vb_ev=bottom)
    if ef is not None:
        change["fermi_ev"], source = ef, "yours"
    elif m.fermi_ev is None:
        source = "assumed mid-gap"
    elif moved:
        change["fermi_ev"], source = bottom + m.ef_fraction * (top - bottom), "moved with your edges"
        notes.append(f"{m.formula}: you changed the band edges but gave no Fermi level, so the stored one was moved to the "
                     "same relative position in the gap. Measure it before trusting the mechanism.")
    else:
        source = "stored"
    if moved or edges == "yours":                     # a literature range belongs to the stored values, not to these
        change.update(cb_min_ev=None, cb_max_ev=None, vb_min_ev=None, vb_max_ev=None, range_method="", doi="")
    if edges == "yours":
        change.update(evidence="experimental", source="entered on this page")
    if size is not None:
        change["size_nm"] = size
    if doping is not None:
        change["doping_cm3"] = doping
    new = replace(m, **change)
    notes += [f"{m.formula}: {w}." for w in new.validate()]
    return Member(new, edges, source, _typed(cb=cb, vb=vb, gap=_used_gap(cb, vb, gap), ef=ef, size=size, doping=doping), notes)


def clean_name(name: str) -> str:
    """Only characters that the page, the diagrams and the reports can all show."""
    return " ".join(re.sub(r"[^\w\s\-+/().,']", "", name).split())[:NAME_CHARS].strip()


def _stem(formula: str) -> str:
    return Material(formula, 0.0, -1.0).group.lower()


def own_material(name: str, cb=None, vb=None, gap=None, ef=None, size=None, doping=None,
                 known: Sequence[str] = ()) -> Member:
    """A material that is not in the list, defined by the visitor's numbers only. ``known`` = the names in the list."""
    shown = clean_name(name)
    if not shown:
        raise ValueError("Give your material a name (letters and numbers)")
    match = next((k for k in known if _stem(k) == _stem(shown)), None)
    if match is not None or lookup(shown) is not None:
        raise ValueError(f"'{shown}' reads as {match or 'a known compound'}, and the program would take its crystal structure "
                         "from the name. Choose it from the list and enter your values there, or use a neutral name such as "
                         "'sample A'.")
    notes: List[str] = []
    if shown != " ".join(name.split()):
        notes.append(f"Your material is shown as '{shown}': some characters of the name cannot be displayed.")
    top, bottom, _ = _edges(shown, cb, vb, gap, None, notes)
    if top is None or bottom is None:
        raise ValueError(f"{shown}: enter two of conduction band, valence band and band gap")
    _check_levels(shown, top, bottom, ef)
    extra = {k: v for k, v in (("size_nm", size), ("doping_cm3", doping)) if v is not None}
    m = Material(shown, top, bottom, ef, source="entered on this page", evidence="experimental", **extra)
    notes.append(f"{shown}: cost, toxicity and stability are not known for your material; middle values are used.")
    if ef is None:
        notes.append(f"{shown}: no Fermi level given, so the middle of the gap is assumed. The mechanism depends on it.")
    notes += [f"{shown}: {w}." for w in m.validate()]
    return Member(m, "yours", "yours" if ef is not None else "assumed mid-gap",
                  _typed(cb=cb, vb=vb, gap=_used_gap(cb, vb, gap), ef=ef, size=size, doping=doping), notes, own=True)


def screen(mats: Sequence[Material], target, scheme: str) -> Tuple[ChainCheck, bool]:
    """(check, undecided). A pair whose Fermi levels are too close to decide the route is judged on its bands and redox
    levels only, as the Partner finder does; ``undecided`` says so."""
    undecided = False
    if len(mats) == 2 and scheme in ("S-scheme", "Type-II"):
        high, low = sorted(mats, key=lambda m: -m.cb_ev)
        undecided = abs(high.ef_ev - low.ef_ev) < AMBIGUOUS_EF_EV - EPS_EV
    return check_chain(mats, target, scheme, require_mechanism=not undecided), undecided


def choose_scheme(mats: Sequence[Material], target, choice: str) -> Tuple[str, str]:
    """(scheme to test, note for the visitor)."""
    if len(mats) > 2:
        note = "" if choice in (AUTO, "S-scheme") else "Three materials are only defined as a double S-scheme, so that is tested."
        return "S-scheme", note
    if choice != AUTO:
        return choice, ""
    high, low = sorted(mats, key=lambda m: -m.cb_ev)
    step = high.ef_ev - low.ef_ev
    if step >= AMBIGUOUS_EF_EV - EPS_EV:
        return "S-scheme", ""
    if step <= -(AMBIGUOUS_EF_EV - EPS_EV):
        return "Type-II", ""
    # undecided: Type-II has the narrower window, so S-scheme is shown only when it alone reaches the target
    only_s = (check_chain(mats, target, "S-scheme", require_mechanism=False).valid
              and not check_chain(mats, target, "Type-II").valid)
    return ("S-scheme" if only_s else "Type-II"), ""


def judge(mats: Sequence[Material], target, scheme: str, twins: Optional[bool] = None):
    """(verdict, reasons, check, undecided); the verdict is "pass", "caution" or "fail". ``twins`` says whether two members
    are variants of one material; by default their names are compared."""
    check, undecided = screen(mats, target, scheme)
    reasons = list(check.reasons)
    if len({m.group for m in mats}) < len(mats) if twins is None else twins:
        reasons.append("two of the members are variants of one material: that is not a heterojunction")
    if reasons:
        return "fail", reasons, replace(check, valid=False, reasons=reasons), undecided
    doubts = []
    if undecided:
        doubts.append(f"the two Fermi levels are within {AMBIGUOUS_EF_EV:.2f} eV, so this model cannot tell S-scheme from "
                      f"Type-II; {scheme} is shown")
    if scheme == "S-scheme":
        doubts += [f"the bands of {i.a.formula} | {i.b.formula} bend only {i.bend_total:.2f} eV at this particle size and carrier "
                   "density, so nothing in this model blocks the Type-II path"
                   for i in check.interfaces if i.extent_class in ("none", "weak")]
    if scheme == "Z-scheme" and len(mats) == 2 and not check.mediators:
        doubts.append("no tabulated redox mediator lies between the two bands")
    return ("caution" if doubts else "pass"), doubts, check, undecided


def reword(text: str) -> str:
    for old, new in REWORD:
        text = text.replace(old, new)
    return text


def analyse(members: Sequence[Member], target: str, choice: str = AUTO, ph: float = 7.0) -> dict:
    """Run the desktop checks. ``members`` run from the first (reducing) to the last (oxidising); a pair is ordered by CB."""
    tgt = resolve_target(target)
    mats = [x.material for x in members]
    scheme, note = choose_scheme(mats, tgt, choice)
    # a tag in brackets marks a form of a listed material, but is just part of the name of a visitor's own one
    keys = [x.material.formula if x.own else x.material.group for x in members]
    twins = len(set(keys)) < len(keys)
    verdict, reasons, check, undecided = judge(mats, tgt, scheme, twins)

    def names(source):
        return [x.material.formula for x in members if x.ef == source]

    trust = trust_report(mats, tgt, scheme, require_mechanism=not undecided, same_material=twins,
                         stored_ef=[x.material.formula for x in members if x.ef == "stored" and x.edges == "yours"],
                         moved_ef=names("moved with your edges"), your_ef=names("yours"))
    result = {"target": tgt, "scheme": scheme, "scheme_note": note, "verdict": verdict, "reasons": reasons, "check": check,
              "trust": trust, "trust_text": reword(trust.text()), "notes": [n for x in members for n in x.notes],
              "mechanism": None, "mechanism_text": "", "protocol": ""}
    if verdict == "fail":                   # no mechanism story or recipe for a design that does not work
        return result
    mech = pathway_report(mats, tgt, scheme, ph=ph)
    mech_text = reword(mech.text())
    protocol = reword(generate_protocol(mats, tgt, scheme))
    moved = [x.material for x in members if x.ef == "moved with your edges"]
    for m in moved:
        line = f"{m.formula}: CB={m.cb_rhe:.2f}  VB={m.vb_rhe:.2f}  Ef={m.fermi_rhe:.2f}"
        protocol = protocol.replace(line, line + "  (Ef estimated from your edges, not measured)")
    if moved:
        mech_text = ("Fermi level estimated from your band edges, not measured: " + ", ".join(m.formula for m in moved)
                     + "\n" + mech_text)
    for x in members:
        if x.own:
            f = x.material.formula
            protocol = protocol.replace(f"{f}: {synthesis_hint(f)}",
                                        f"{f}: your own material, the program knows no synthesis route for it")
    head = "Screening verdict: PASSES" if verdict == "pass" else \
        "Screening verdict: PASSES WITH A RESERVATION" + "".join(f"\n  - {r}" for r in reasons)
    result.update(mechanism=mech, mechanism_text=mech_text, protocol=f"{head}\n\n{protocol}")
    return result
