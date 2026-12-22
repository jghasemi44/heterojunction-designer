"""Mechanism of the charge-transfer pathway of one heterojunction, step by step.

For a chosen design (two materials or a chain) and scheme (S-scheme, Type-II, Z-scheme) the report lists the
sequence **light absorption -> contact (dark) -> interfacial carrier path -> surviving carriers -> surface
reactions**, with the energies behind every step (V vs RHE and vs NHE at the chosen pH), the band bending that
really develops in the particles (finite-size corrected, see ``physics``), the co-catalysts that fit the surviving
carriers, the experiments that would prove or refute the mechanism, and a 100-point score with the weights of the
water-splitting guide (band alignment 20, S/Z feasibility 15, light 10, separation 10, interface 10, stability 15,
HER/OER activity 10, toxicity/availability 5, synthesis 5). Criteria that the database cannot judge (mobility,
lattice mismatch unless given, HER/OER free energies, synthesis) are reported as *not assessable* and are left out of
the normalised score instead of being guessed.

Rule-based screening only: every number comes from the material table (seed values are unverified) and the
equilibrium model of ``physics``; nothing here replaces DFT or an experiment.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from .materials import Material
from .physics import KT_EV, WEAK_BENDING_EV, Interface, equilibrate_chain
from .screening import SCHEMES, check_chain, edge_nm, light_score
from .targets import MEDIATORS, OVERPOTENTIAL, POTENTIALS, ApplicationTarget, resolve_target

NERNST = 0.0591          # V per pH unit at 25 C
OWS_MIN_GAP = POTENTIALS["OER"] - POTENTIALS["HER"] + OVERPOTENTIAL["HER"] + OVERPOTENTIAL["OER"]   # 1.63 V

#: weights of the 100-point ranking of the guide (section 14)
GUIDE_WEIGHTS = [("Band alignment and redox power", 20), ("S/Z-scheme feasibility", 15), ("Light absorption", 10),
                 ("Charge separation and mobility", 10), ("Interface compatibility", 10),
                 ("Chemical and photochemical stability", 15), ("HER/OER catalytic activity", 10),
                 ("Toxicity and availability", 5), ("Synthesis", 5)]

HER_COCAT = [("Pt", "best known HER site (dGH* ~ 0), but precious; also catalyses H2 + O2 recombination, so overall water splitting usually needs a Cr2O3 shell"),
             ("Ni2P", "cheap, noble-metal-free, good in acid"),
             ("MoS2", "edge sites; cheap, stable in acid and neutral"),
             ("NiS", "cheap; check photo-corrosion")]
OER_COCAT = [("CoOx", "cheap, works near neutral pH"),
             ("NiFeOx", "among the most active non-precious OER catalysts, best in base"),
             ("IrO2", "very stable in acid, precious"),
             ("RuO2", "very active, precious; dissolves under strong anodic bias")]

EVIDENCE = [
    ("UPS / KPFM (Kelvin probe)", "work function / Fermi level of each member alone",
     "gives the sign and size of the Fermi step that decides S-scheme or Type-II"),
    ("Mott-Schottky (flat-band potential, carrier density)", "semiconductor type, band-edge position, N for the depletion width",
     "frequency dependent; measure at several frequencies"),
    ("UV-Vis DRS (Tauc)", "absorption edge and gap", "a direct/indirect choice changes the gap by tenths of an eV"),
    ("XPS and in-situ irradiated XPS", "core-level shifts: donor to higher, acceptor to lower binding energy in the dark, reversed under light",
     "the strongest direct sign of charge transfer and of the S-scheme"),
    ("KPFM under light (surface photovoltage)", "sign of the surface potential change = direction of the internal field",
     "also shows the field is screened under light"),
    ("DFT charge-density difference, Bader, work function of a slab", "direction and amount of transferred charge, interface dipole",
     "needs a real interface model, not two separate slabs"),
    ("EPR spin trapping (DMPO) and radical scavengers", "which carriers survive: O2.- and OH. or H2 / O2 sites",
     "radicals prove the reaction, not the S-scheme path; compare with Type-II prediction"),
    ("PL, TRPL, EIS, transient photocurrent", "less recombination, longer lifetime, better transfer",
     "NOT proof of the S-scheme: any good junction does this"),
    ("HRTEM / XRD", "phases, lattice fringes and the quality of the contact", "a thin amorphous layer can block the field"),
    ("GC / GC-MS of H2 and O2", "products", "overall water splitting needs H2:O2 ~ 2:1, no sacrificial agent, dark and no-catalyst controls, "
                                           "long-term stability and ideally an H2-18O test"),
]

STATUS_MARK = {"ok": "[ok]  ", "warn": "[warn]", "fail": "[FAIL]", "info": "[info]"}


@dataclass
class Step:
    n: str                  # "1", "2a", ...
    stage: str
    text: str
    status: str = "info"    # ok | warn | fail | info

    @property
    def mark(self) -> str:
        return STATUS_MARK[self.status]


@dataclass
class ScoreRow:
    criterion: str
    weight: int
    value: Optional[float]      # 0..1 or None = not assessable
    basis: str

    @property
    def points(self) -> Optional[float]:
        return None if self.value is None else self.weight * self.value


@dataclass
class MechanismReport:
    mats: List[Material]                  # RP / H first ... OP / L last
    target: ApplicationTarget
    scheme: str
    ph: float
    pathway: str
    valid: bool
    reasons: List[str]
    steps: List[Step] = field(default_factory=list)
    levels: List[dict] = field(default_factory=list)
    interfaces: List[Interface] = field(default_factory=list)
    mediators: List[str] = field(default_factory=list)
    cocatalysts: Dict[str, list] = field(default_factory=dict)
    score_rows: List[ScoreRow] = field(default_factory=list)
    hard: List[str] = field(default_factory=list)
    risks: List[str] = field(default_factory=list)
    electron_in: int = 0                  # index of the member that keeps the reducing electrons
    hole_in: int = 0
    mismatch: List[dict] = field(default_factory=list)
    symmetry: List[dict] = field(default_factory=list)       # symmetry rule per junction (pair, status, deviation, reasons)

    # ------------------------------------------------------------------ derived
    @property
    def names(self) -> str:
        return " | ".join(m.formula for m in self.mats)

    @property
    def score_known(self) -> float:
        return sum(r.weight for r in self.score_rows if r.value is not None)

    @property
    def score(self) -> float:
        """Points of the assessable criteria, scaled to 100 (None if nothing could be assessed)."""
        k = self.score_known
        return float("nan") if k == 0 else 100.0 * sum(r.points for r in self.score_rows if r.value is not None) / k

    def table(self) -> pd.DataFrame:
        return pd.DataFrame([dict(Step=s.n, Stage=s.stage, Status=s.status, Description=s.text) for s in self.steps])

    def score_table(self) -> pd.DataFrame:
        return pd.DataFrame([dict(Criterion=r.criterion, Weight=r.weight,
                                  Points=("n/a" if r.points is None else round(r.points, 1)), Basis=r.basis)
                             for r in self.score_rows])

    def level_table(self) -> pd.DataFrame:
        return pd.DataFrame(self.levels)

    # ------------------------------------------------------------------ text
    def text(self) -> str:
        L = [f"Mechanism of the pathway: {self.names}   target {self.target.name}   scheme {self.scheme}   pH {self.ph:g}",
             f"Pathway: {self.pathway}",
             "Thermodynamic screening: " + ("PASSED" if self.valid else "NOT PASSED - " + "; ".join(self.reasons)), ""]
        L.append("Step by step")
        for s in self.steps:
            L.append(f"{s.mark} {s.n}. {s.stage}: {s.text}")
        L += ["", f"Energy levels (V vs RHE; vs NHE at pH {self.ph:g} assuming Nernstian band edges, E_NHE = E_RHE - {NERNST} pH)"]
        for r in self.levels:
            L.append("  " + "  ".join(f"{k}: {v}" for k, v in r.items()))
        if self.mismatch:
            L += ["", "Lattice mismatch (one-dimensional estimate |a1 - a2| / a1)"]
            L += [f"  {m['pair']}: {m['pct']:.1f} %  -> {m['verdict']}" for m in self.mismatch]
        if self.symmetry:
            L += ["", "Symmetry rule (same crystal family and coherent-interface deviation <= 5 %)"]
            for s in self.symmetry:
                dev = "" if s["deviation"] != s["deviation"] else f"  best deviation {s['deviation']:.1f} %"
                L.append(f"  {s['pair']}: {s['status'].upper()}{dev}")
                L += [f"      - {r}" for r in s["reasons"]]
        L += ["", "Co-catalysts that fit the surviving carriers"]
        for key, label in (("HER", f"HER (on {self.mats[self.electron_in].formula}, where the electrons stay)"),
                           ("OER", f"OER (on {self.mats[self.hole_in].formula}, where the holes stay)")):
            if self.cocatalysts.get(key):
                L.append(f"  {label}:")
                L += [f"    - {n}: {why}" for n, why in self.cocatalysts[key]]
        L += ["", "Ranking with the weights of the guide (100 points; criteria the database cannot judge are left out)"]
        for r in self.score_rows:
            p = "  n/a " if r.points is None else f"{r.points:5.1f}"
            L.append(f"  {p} / {r.weight:2d}  {r.criterion}: {r.basis}")
        sc = self.score
        L.append("  => " + ("not assessable" if np.isnan(sc) else f"{sc:.0f}/100 of the assessable part ({self.score_known:.0f} of 100 weight points could be judged)"))
        L.append("  Hard constraints: " + ("none violated" if not self.hard else "; ".join(self.hard)))
        if self.risks:
            L += ["", "What can go wrong (check these first)"] + [f"  - {x}" for x in self.risks]
        L += ["", "How to confirm this mechanism (and what does not prove it)"]
        L += [f"  - {t}: {a}. Caution: {c}." for t, a, c in EVIDENCE]
        L += ["", "Rule-based screening. Seed band edges and Fermi levels are unverified general-knowledge values; the bending is "
              "a depletion-approximation model (finite-size corrected) without surface states or interface dipoles."]
        return "\n".join(L)

    # ------------------------------------------------------------------ figure
    def figure(self, figsize=(10.5, 6.4)):
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        fig = Figure(figsize=figsize, dpi=100)
        FigureCanvasAgg(fig)
        self.draw(fig)
        return fig

    def draw(self, fig):
        from matplotlib import rc_context
        from . import plotting as P
        import logging
        fig.clear()
        P._SCALE = float(np.clip(fig.get_figwidth() / 13.0, 0.66, 1.0))
        flt = P._NoBoldWarning()
        log = logging.getLogger("matplotlib.font_manager")
        log.addFilter(flt)
        try:
            self._draw(fig, P, rc_context)
        finally:
            log.removeFilter(flt)
        return fig

    def _draw(self, fig, P, rc_context):
        mats, n = self.mats, len(self.mats)
        with rc_context({"font.weight": "bold"}):
            ax = fig.add_subplot(111)
            P._panel_isolated(ax, mats, self.target)
            half = 0.31
            fs = P._f(8.5)
            AMBER, BLUE, RED, ORANGE = "#ffb300", "#0057ff", "#ff1744", "#e65100"

            def num(x, y, txt):
                ax.text(x, y, txt, ha="center", va="center", fontsize=fs, color="white", zorder=12,
                        bbox=dict(boxstyle="circle,pad=0.25", fc="#37474f", ec="none"))

            for i, m in enumerate(mats):                                  # 1 excitation
                ax.annotate("", xy=(i - 0.14, m.cb_rhe + 0.02), xytext=(i - 0.14, m.vb_rhe - 0.02),
                            arrowprops=dict(arrowstyle="-|>", color=AMBER, lw=2.6), zorder=8)
                num(i - 0.22, (m.cb_rhe + m.vb_rhe) / 2, "1")
            for k in range(n - 1):
                h, l = mats[k], mats[k + 1]
                xm = k + 0.5
                if self.scheme == "Type-II":
                    ax.annotate("", xy=(k + 1 - half, l.cb_rhe), xytext=(k + half, h.cb_rhe),
                                arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=2.4, connectionstyle="arc3,rad=-0.2"), zorder=9)
                    ax.annotate("", xy=(k + half, h.vb_rhe), xytext=(k + 1 - half, l.vb_rhe),
                                arrowprops=dict(arrowstyle="-|>", color=RED, lw=2.4, connectionstyle="arc3,rad=0.2"), zorder=9)
                    num(xm, (h.cb_rhe + l.cb_rhe) / 2 - 0.18, "2")
                    num(xm, (h.vb_rhe + l.vb_rhe) / 2 + 0.18, "2")
                elif self.scheme == "Z-scheme" and n == 2 and self.mediators:
                    med = MEDIATORS.get(self.mediators[0], (l.cb_rhe + h.vb_rhe) / 2)
                    ax.plot([k + half, k + 1 - half], [med, med], color=ORANGE, ls="--", lw=1.8, zorder=8)
                    ax.text(xm, med - 0.06, self.mediators[0], ha="center", va="bottom", fontsize=fs, color=ORANGE, zorder=9, bbox=P._WHITE)
                    ax.annotate("", xy=(xm, med), xytext=(k + 1 - half, l.cb_rhe), arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=2), zorder=9)
                    ax.annotate("", xy=(k + half, h.vb_rhe), xytext=(xm, med), arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=2), zorder=9)
                    num(xm, med + 0.2, "2")
                else:                                                       # S-scheme (and Z without a listed mediator)
                    ax.annotate("", xy=(k + half, h.vb_rhe), xytext=(k + 1 - half, l.cb_rhe),
                                arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=2.8, ls="--"), zorder=9)
                    num(xm, (h.vb_rhe + l.cb_rhe) / 2 - 0.2, "2")
                    ax.text(xm, (h.vb_rhe + l.cb_rhe) / 2 + 0.1, "recombine\n(IEF)", ha="center", va="top", fontsize=fs,
                            color=ORANGE, zorder=9, bbox=P._WHITE)
            # 3 surviving carriers and the reactions
            e_i, h_i = self.electron_in, self.hole_in
            e_m, h_m = mats[e_i], mats[h_i]
            ax.annotate("", xy=(e_i + 0.14, e_m.cb_rhe - 0.42), xytext=(e_i + 0.14, e_m.cb_rhe - 0.02),
                        arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=3.0), zorder=9)
            ax.annotate("", xy=(h_i + 0.14, h_m.vb_rhe + 0.42), xytext=(h_i + 0.14, h_m.vb_rhe + 0.02),
                        arrowprops=dict(arrowstyle="-|>", color=RED, lw=3.0), zorder=9)
            num(e_i + 0.25, e_m.cb_rhe - 0.22, "3")
            num(h_i + 0.25, h_m.vb_rhe + 0.22, "3")
            ax.text(e_i + 0.14, e_m.cb_rhe - 0.5, f"e-  {self.target.red_name or 'reduction'}", ha="center", va="bottom", fontsize=fs,
                    color=BLUE, zorder=10, bbox=P._WHITE)
            ax.text(h_i + 0.14, h_m.vb_rhe + 0.5, f"h+  {self.target.ox_name or 'oxidation'}", ha="center", va="top", fontsize=fs,
                    color=RED, zorder=10, bbox=P._WHITE)
            ax.set_title(f"Mechanism: {self.pathway}\n{self.names}  -  {self.target.name}  (1 absorb, 2 interface path, 3 surviving carriers react)",
                         fontsize=P._f(10), fontweight="bold")
            bend = "; ".join(f"J{k + 1} {it.donor.formula}->{it.acceptor.formula}: V_bi {it.v_bi:.2f} eV, bending that develops "
                             f"{it.bend_total:.2f} eV ({it.extent:.0%}, {it.extent_class}), IEF {it.e_field_v_per_nm:.4f} V/nm"
                             for k, it in enumerate(self.interfaces))
            fig.text(0.5, 0.012, bend, ha="center", va="bottom", fontsize=P._f(8), color="#37474f")
            fig.tight_layout(rect=(0, 0.04, 1, 1))
        return fig


# ----------------------------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------------------------
def mismatch_verdict(pct: float) -> str:
    """Rule of thumb of the guide (not a hard boundary)."""
    if pct < 3:
        return "favourable (< 3 %)"
    if pct < 5:
        return "usually workable (3-5 %)"
    if pct < 8:
        return "check the strain in both directions (5-8 %)"
    return "needs a structural justification (> 8 %): coincidence lattice, buffer layer or amorphous contact"


def lattice_mismatch_pct(a1: float, a2: float) -> float:
    """One-dimensional mismatch |a1 - a2| / a1 x 100 (guide section 4)."""
    return abs(a1 - a2) / a1 * 100.0


def _mismatch_score(pct: float) -> float:
    return 1.0 if pct < 3 else 0.7 if pct < 5 else 0.4 if pct < 8 else 0.1


def _resolve_scheme(mats: Sequence[Material], scheme: str) -> str:
    if scheme in SCHEMES:
        return scheme
    if len(mats) == 2:                                   # "Auto": let the Fermi levels decide
        hi, lo = (mats[0], mats[1]) if mats[0].cb_ev >= mats[1].cb_ev else (mats[1], mats[0])
        d = hi.ef_ev - lo.ef_ev
        return "S-scheme" if d >= 0.10 - 1e-6 else "Type-II" if d <= -0.10 + 1e-6 else "S-scheme"
    return "S-scheme"


def _nhe(v: float, ph: float) -> float:
    return v - NERNST * ph


def _pm(x: float) -> str:
    return f"{x:+.2f}"


def _bending_text(it: Interface) -> str:
    d, a = it.donor, it.acceptor
    s = (f"{d.formula} (E_F {d.ef_ev:.2f} eV, Phi {-d.ef_ev:.2f} eV) gives electrons to {a.formula} (E_F {a.ef_ev:.2f} eV, Phi {-a.ef_ev:.2f} eV) "
         f"until E_F is common (V_bi = {it.v_bi:.2f} eV). {d.formula} is left positive and its bands bend UP, {a.formula} negative and bends DOWN; "
         f"the internal field points {d.formula} -> {a.formula}. The bending that really develops inside the particles is "
         f"{it.bend_donor:.2f} eV (donor) + {it.bend_acceptor:.2f} eV (acceptor) = {it.bend_total:.2f} eV, i.e. {it.extent:.0%} of V_bi "
         f"({it.extent_class}); depletion width {it.w_donor_nm:.0f} / {it.w_acceptor_nm:.0f} nm, peak field {it.e_field_v_per_nm:.4f} V/nm.")
    if it.res_donor + it.res_acceptor > 1e-6:
        s += (f" The remaining {it.res_donor + it.res_acceptor:.2f} eV cannot be carried as bending (a particle is thinner than its depletion layer): "
              "it is taken up by a shift of E_F inside the fully depleted particle, so a thicker or more heavily doped member would bend more.")
    return s


def open_type2_path(mats: Sequence[Material], itfs: Sequence[Interface]) -> List[str]:
    """Junctions of an S-scheme at which this model shows no field that would block the Type-II path, with the reason."""
    return [f"{mats[k].formula} | {mats[k + 1].formula}: " + (
                "the Fermi levels are too close to fix the direction of the field" if i.mechanism == "ambiguous"
                else "the field points the other way" if i.donor is not mats[k]
                else f"the bands bend only {i.bend_total:.2f} eV")
            for k, i in enumerate(itfs)
            if i.mechanism == "ambiguous" or i.donor is not mats[k] or i.extent_class in ("none", "weak")]


def _stage_text(scheme: str, h: Material, l: Material, it: Interface, shown: bool = True) -> str:
    if scheme == "S-scheme" and not shown:
        return (f"an S-scheme needs the weak carriers, {l.formula} CB electrons ({l.cb_rhe:+.2f} V) and {h.formula} VB holes ({h.vb_rhe:+.2f} V), "
                "to recombine at the interface, but this model shows no field that drives them there (see 3b). If they do, the strong "
                f"carriers stay: {h.formula} electrons at {h.cb_rhe:+.2f} V and {l.formula} holes at {l.vb_rhe:+.2f} V.")
    if scheme == "S-scheme":
        return (f"{l.formula} CB electrons ({l.cb_rhe:+.2f} V) and {h.formula} VB holes ({h.vb_rhe:+.2f} V) are the weak carriers; the internal field and "
                f"the band bending drive them to the interface where they recombine. The strong carriers stay: {h.formula} electrons at {h.cb_rhe:+.2f} V "
                f"and {l.formula} holes at {l.vb_rhe:+.2f} V.")
    if scheme == "Type-II":
        return (f"electrons slide down to the lower CB of {l.formula} ({l.cb_rhe:+.2f} V) and holes climb to the higher VB of {h.formula} ({h.vb_rhe:+.2f} V). "
                f"Separation is good, but the carriers keep only the inner window {l.cb_rhe:+.2f} ... {h.vb_rhe:+.2f} V "
                f"({h.vb_rhe - l.cb_rhe:.2f} V wide) instead of the outer one.")
    return (f"electrons from the {l.formula} CB ({l.cb_rhe:+.2f} V) are handed to the oxidised form of the mediator and the reduced form gives electrons "
            f"to the {h.formula} VB holes ({h.vb_rhe:+.2f} V); the strong carriers stay at {h.cb_rhe:+.2f} V ({h.formula}) and {l.vb_rhe:+.2f} V ({l.formula}).")


# ----------------------------------------------------------------------------------------------------------
# main entry
# ----------------------------------------------------------------------------------------------------------
def pathway_report(materials: Sequence[Material], target, scheme: str = "S-scheme", *, ph: float = 7.0,
                   lattice: Optional[Dict[str, float]] = None) -> MechanismReport:
    """Mechanism of the pathway of the design ``materials`` (RP first ... OP last; a pair is ordered by CB)."""
    tgt = resolve_target(target) if isinstance(target, str) else target
    mats = list(materials)
    if len(mats) < 2:
        raise ValueError("need at least two materials")
    if len(mats) == 2 and mats[0].cb_ev < mats[1].cb_ev:
        mats.reverse()
    scheme = _resolve_scheme(mats, scheme)
    n = len(mats)
    chk = check_chain(mats, tgt, scheme, require_mechanism=False)
    itfs = equilibrate_chain(mats)
    names = (["H", "L"] if n == 2 else ["RP"] + [f"BP{k}" for k in range(1, n - 1)] + ["OP"])
    pathway = {"S-scheme": "S-scheme (step-scheme): strong carriers survive, weak ones recombine at the interface under the internal field",
               "Type-II": "Type-II (staggered) charge transfer: electrons and holes end in different members, redox power drops to the inner window",
               "Z-scheme": "Z-scheme with a redox mediator: weak carriers recombine through the mediator, strong ones survive"}[scheme]
    if scheme == "S-scheme" and n > 2:
        pathway = f"{n - 1}-fold S-scheme staircase " + " -> ".join(names)
    open_at = open_type2_path(mats, itfs) if scheme == "S-scheme" else []
    if open_at:
        pathway = "S-scheme (step-scheme), not shown by this model: see step 3b"
    rep = MechanismReport(mats, tgt, scheme, ph, pathway, chk.valid, list(chk.reasons), interfaces=itfs, mediators=list(chk.mediators))
    e_i, h_i = (n - 1, 0) if scheme == "Type-II" else (0, n - 1)
    rep.electron_in, rep.hole_in = e_i, h_i
    S = rep.steps

    # ---- 0. data quality
    fest = [m.formula for m in mats if m.fermi_estimated]
    unver = [m.formula for m in mats if m.evidence_class in ("unverified", "estimated")]
    if fest:
        S.append(Step("0", "Data quality", f"the Fermi level of {', '.join(fest)} is a mid-gap guess: the direction and size of the charge transfer below are unverified.", "warn"))
    if unver:
        S.append(Step("0", "Data quality", f"band edges of {', '.join(unver)} are seed / estimated values, not measured ones.", "info"))

    # ---- 1. absorption
    edges = [(m.formula, edge_nm(m.gap)) for m in mats]
    need_all = scheme != "Type-II"
    lim = max(edges, key=lambda e: -e[1])
    txt = "; ".join(f"{f}: Eg {m.gap:.2f} eV, edge {e:.0f} nm" for (f, e), m in zip(edges, mats))
    if need_all:
        st = "ok" if lim[1] >= 450 else "warn"
        txt += f". Every member has to be excited (the weak carriers of each must be produced): the limiting edge is {lim[0]} at {lim[1]:.0f} nm"
        txt += "; mostly UV light for that member." if lim[1] < 400 else "."
    else:
        st = "ok"
        txt += ". Either member can be excited; the narrower gap sets the visible response."
    S.append(Step("1", "Light absorption", txt, st))

    # ---- 2. contact in the dark, band bending
    for k, it in enumerate(itfs, 1):
        h, l = mats[k - 1], mats[k]
        st = "ok"
        note = ""
        if it.fermi_estimated:
            st = "warn"
        if it.mechanism == "ambiguous":
            st, note = "warn", " |dEf| < 0.10 eV: the Fermi levels cannot decide the mechanism."
        elif scheme == "S-scheme" and it.donor is not h:
            st, note = "fail", f" The field points the other way: it would favour the Type-II path, not the S-scheme (E_F of {h.formula} should lie >= 0.10 eV above {l.formula})."
        elif scheme == "Type-II" and it.donor is not l:
            st, note = "warn", " The Fermi ordering favours an S-scheme, so the field would block the Type-II path."
        elif scheme == "S-scheme" and it.extent_class in ("none", "weak"):
            st, note = "warn", f" The realised bending ({it.bend_total:.2f} eV) is below ~4 kT: the field is weak, so the S-scheme rests mainly on the band offsets."
        S.append(Step(f"2.{k}" if n > 2 else "2", "Contact in the dark (band bending, internal field)", _bending_text(it) + note, st))

    # ---- 3. interface path under light
    for k, it in enumerate(itfs, 1):
        h, l = mats[k - 1], mats[k]
        shown = not any(o.startswith(f"{h.formula} | {l.formula}:") for o in open_at)
        S.append(Step(f"3.{k}" if n > 2 else "3", "Carrier path under light (interface)",
                      _stage_text(scheme, h, l, it, shown), "info" if shown else "warn"))
    if scheme == "S-scheme":
        it0 = itfs[0]
        if open_at:
            S.append(Step("3b", "Is the Type-II path blocked?",
                          "not shown by this model (" + "; ".join(open_at) + "). Without a field that opposes it, the photo-generated "
                          "carriers can follow the Type-II path of the same band offsets.", "warn"))
        else:
            S.append(Step("3b", "Why the Type-II path is blocked",
                          f"for the RP electrons to slide into the lower CB they would have to climb the realised donor bending of {it0.bend_donor:.2f} eV "
                          f"and the field of {it0.e_field_v_per_nm:.4f} V/nm pushes them away from the interface; the same holds for the OP holes. "
                          "This is what separates the S-scheme from the Type-II junction with the same band offsets. The dark charge transfer of the contact "
                          "is not the photo-generated path: the field is partly screened under light.", "info"))
    if scheme == "Z-scheme":
        S.append(Step("3b", "Mediator", ("candidates between CB(L) and VB(H): " + ", ".join(chk.mediators)) if chk.mediators
                      else "no tabulated mediator lies between CB(L) and VB(H): choose one by its potential or use a direct (solid) contact, which behaves like an S-scheme without the field argument.",
                      "ok" if chk.mediators else "warn"))

    # ---- 4. levels / thermodynamics
    def lev(role, m, v, tgt_v, ok_dir):
        marg = (np.nan if tgt_v is None else (tgt_v - v if ok_dir == "red" else v - tgt_v))
        rep.levels.append({"Carrier": role, "Member": m.formula, "V vs RHE": _pm(v), f"V vs NHE (pH {ph:g})": _pm(_nhe(v, ph)),
                           "Target level (RHE)": "n/a" if tgt_v is None else _pm(tgt_v),
                           "Margin (V)": "n/a" if np.isnan(marg) else _pm(marg)})
        return marg
    em, hm = mats[e_i], mats[h_i]
    cbm = lev("surviving electron (CB)", em, em.cb_rhe, tgt.reduction, "red")
    vbm = lev("surviving hole (VB)", hm, hm.vb_rhe, tgt.oxidation, "ox")
    rep.levels.append({"Carrier": "reference", "Member": "H+/H2", "V vs RHE": _pm(POTENTIALS["HER"]),
                       f"V vs NHE (pH {ph:g})": _pm(-NERNST * ph), "Target level (RHE)": "", "Margin (V)": ""})
    rep.levels.append({"Carrier": "reference", "Member": "O2/H2O", "V vs RHE": _pm(POTENTIALS["OER"]),
                       f"V vs NHE (pH {ph:g})": _pm(POTENTIALS["OER"] - NERNST * ph), "Target level (RHE)": "", "Margin (V)": ""})
    st = "ok" if (np.isnan(cbm) or cbm >= 0) and (np.isnan(vbm) or vbm >= 0) else "fail"
    parts = []
    if not np.isnan(cbm):
        parts.append(f"reduction: electrons at {em.cb_rhe:+.2f} V vs {tgt.reduction:+.2f} V required ({cbm:+.2f} V margin)")
    if not np.isnan(vbm):
        parts.append(f"oxidation: holes at {hm.vb_rhe:+.2f} V vs {tgt.oxidation:+.2f} V required ({vbm:+.2f} V margin)")
    force = hm.vb_rhe - em.cb_rhe
    parts.append(f"usable window {force:.2f} V")
    if "water splitting" in tgt.name:
        if force < OWS_MIN_GAP:
            st = "fail" if st == "ok" else st
            parts.append(f"below the {OWS_MIN_GAP:.2f} V needed for overall water splitting (1.23 V + HER {OVERPOTENTIAL['HER']:.2f} + OER {OVERPOTENTIAL['OER']:.2f} V overpotentials)")
        else:
            parts.append(f"above the practical minimum of {OWS_MIN_GAP:.2f} V")
    parts.append(f"on the NHE scale at pH {ph:g} the couples sit at H+/H2 {-NERNST * ph:+.2f} V and O2/H2O {POTENTIALS['OER'] - NERNST * ph:+.2f} V; "
                 "the margins above are pH-independent only if the band edges also shift by -59 mV/pH (true for most oxides, not for all sulfides and organics)")
    S.append(Step("4", "Surviving carriers and thermodynamics", "; ".join(parts) + ".", st))

    # ---- 5. surface reactions
    red = f"{tgt.red_name or 'reduction'}"
    ox = f"{tgt.ox_name or 'oxidation'}"
    if "water splitting" in tgt.name:
        rx = (f"HER on {em.formula}: 2H+ + 2e- -> H2;  OER on {hm.formula}: 2H2O + 4h+ -> O2 + 4H+;  overall 2H2O -> 2H2 + O2 (H2:O2 = 2:1). "
              "H2 with a sacrificial agent does not prove overall water splitting.")
    elif "pollutant" in tgt.name:
        o2 = em.cb_rhe <= POTENTIALS["O2_SUPEROXIDE"]
        oh = hm.vb_rhe >= POTENTIALS["OH_FROM_OH"]
        rx = (f"electrons on {em.formula}: O2 + e- -> .O2- ({'allowed' if o2 else 'NOT allowed'}: CB {em.cb_rhe:+.2f} V vs {POTENTIALS['O2_SUPEROXIDE']:+.2f} V); "
              f"holes on {hm.formula}: OH- + h+ -> .OH ({'allowed' if oh else 'NOT allowed'}: VB {hm.vb_rhe:+.2f} V vs {POTENTIALS['OH_FROM_OH']:+.2f} V) "
              "and direct hole oxidation of the pollutant. The radicals attack the pollutant (N-dealkylation, hydroxylation, ring opening ...); "
              "`hjd massspec POLLUTANT --ros ...` predicts the products.")
    else:
        rx = f"electrons on {em.formula}: {red};  holes on {hm.formula}: {ox}."
    S.append(Step("5", "Surface reactions", rx, "ok" if chk.valid else "warn"))

    # ---- co-catalysts
    rep.cocatalysts = {"HER": HER_COCAT if tgt.reduction is not None else [], "OER": OER_COCAT if tgt.oxidation is not None else []}

    # ---- lattice mismatch
    if lattice:
        for k in range(n - 1):
            a1, a2 = lattice.get(mats[k].formula), lattice.get(mats[k + 1].formula)
            if a1 and a2:
                pct = lattice_mismatch_pct(a1, a2)
                rep.mismatch.append(dict(pair=f"{mats[k].formula} | {mats[k + 1].formula}", pct=pct, verdict=mismatch_verdict(pct)))

    # ---- symmetry rule (same crystal family, deviation <= 5 %)
    from .structures import symmetry_rule
    for k in range(n - 1):
        rr = symmetry_rule(mats[k], mats[k + 1])
        rep.symmetry.append(dict(pair=f"{mats[k].formula} | {mats[k + 1].formula}", status=rr.status, deviation=rr.deviation_pct,
                                 reasons=list(rr.reasons)))

    # ---- risks
    risks = rep.risks
    if any(i.mechanism == "ambiguous" for i in itfs):
        risks.append("Fermi levels almost equal: S-scheme and Type-II cannot be told apart from this model.")
    if fest:
        risks.append("guessed Fermi level(s): measure E_F (UPS / KPFM) before building on the S-scheme.")
    if any(i.fully_depleted for i in itfs):
        risks.append("particles are thinner than the depletion layer: only part of V_bi appears as bending; use larger or more heavily doped particles, or accept a weaker field.")
    if any(m.stability <= 2 for m in mats):
        risks.append("photo-corrosion / dissolution risk for " + ", ".join(m.formula for m in mats if m.stability <= 2) + " (stability score <= 2): check the mass balance and a long run.")
    if "water splitting" in tgt.name:
        risks.append("overall water splitting also needs a co-catalyst that does not promote the back reaction (H2 + O2 -> H2O) and gas products analysed together (GC).")
    if scheme == "Type-II" and "water splitting" in tgt.name:
        risks.append("Type-II keeps only the inner window; check that the inner edges still straddle both water levels.")
    risks.append("the S-scheme or Z-scheme label must be supported by independent evidence (work function, in-situ XPS, KPFM, radical species); PL quenching or a higher photocurrent alone is not proof.")

    # ---- guide score
    rows = rep.score_rows
    wt = dict(GUIDE_WEIGHTS)
    margins = [x for x in (cbm, vbm) if not np.isnan(x)]
    if margins:
        s1 = float(np.clip(min(margins) / 0.30, 0, 1)) if chk.valid else 0.0
        rows.append(ScoreRow("Band alignment and redox power", wt["Band alignment and redox power"], s1,
                             f"smallest margin {min(margins):+.2f} V (full points at +0.30 V)"))
    else:
        rows.append(ScoreRow("Band alignment and redox power", wt["Band alignment and redox power"], None, "the target has no redox limits"))
    if scheme == "Z-scheme":
        s2, b2 = (1.0, "mediator in the window") if chk.mediators else (0.3, "no tabulated mediator")
    else:
        want = [(i.donor is mats[k]) if scheme == "S-scheme" else (i.donor is mats[k + 1]) for k, i in enumerate(itfs)]
        step = min(abs(i.delta_ef) for i in itfs)
        s2 = float(np.clip(step / 0.30, 0, 1)) if all(want) else 0.0
        order = ("too small to decide the order" if any(i.mechanism == "ambiguous" for i in itfs)
                 else "in the right order" if all(want) else "in the WRONG order for this scheme")
        b2 = f"smallest Fermi step {step:.2f} eV " + order
        if any(i.fermi_estimated for i in itfs):
            s2 *= 0.6
            b2 += " (guessed E_F: x0.6)"
    rows.append(ScoreRow("S/Z-scheme feasibility", wt["S/Z-scheme feasibility"], s2, b2))
    ls = light_score([m.gap for m in mats], "any" if scheme == "Type-II" else "all")
    rows.append(ScoreRow("Light absorption", wt["Light absorption"], ls, f"edge-based light score {ls:.2f} (capped at 750 nm)"))
    ext = min(i.extent for i in itfs)
    sep = {"none": 0.1, "weak": 0.4, "moderate": 0.75, "strong": 1.0}[min((i.extent_class for i in itfs),
                                                                         key=lambda c: ["none", "weak", "moderate", "strong"].index(c))]
    rows.append(ScoreRow("Charge separation and mobility", wt["Charge separation and mobility"], sep,
                         f"bending that develops {min(i.bend_total for i in itfs):.2f} eV ({ext:.0%} of V_bi); mobility and lifetime are not in the database"))
    cand, basis = [], []
    if rep.mismatch:
        cand.append(min(_mismatch_score(m["pct"]) for m in rep.mismatch))
        basis.append("; ".join(f"{m['pct']:.1f} %" for m in rep.mismatch) + " lattice mismatch (1-D estimate)")
    known = [s for s in rep.symmetry if s["status"] != "unknown"]
    if known and len(known) == len(rep.symmetry):
        cand.append(min((0.2 if s["status"] == "fail" else _mismatch_score(s["deviation"])) for s in known))
        basis.append("symmetry rule: " + "; ".join(f"{s['status']}" + ("" if s["deviation"] != s["deviation"] else f" ({s['deviation']:.1f} %)") for s in known))
    if cand:
        rows.append(ScoreRow("Interface compatibility", wt["Interface compatibility"], min(cand), "; ".join(basis)))
    else:
        rows.append(ScoreRow("Interface compatibility", wt["Interface compatibility"], None,
                             "no structure in the table for a member and no lattice parameters given (use --lattice a1 a2 ... or add a table row)"))
    stab = min(m.stability for m in mats)
    rows.append(ScoreRow("Chemical and photochemical stability", wt["Chemical and photochemical stability"], (stab - 1) / 4,
                         f"weakest member scores {stab:g}/5 (expert table)"))
    rows.append(ScoreRow("HER/OER catalytic activity", wt["HER/OER catalytic activity"], None, "needs dGH* and the OER step energies (surface DFT)"))
    tox, cost = max(m.toxicity for m in mats), max(m.cost for m in mats)
    rows.append(ScoreRow("Toxicity and availability", wt["Toxicity and availability"], 1 - (0.6 * (tox - 1) + 0.4 * (cost - 1)) / 4,
                         f"worst toxicity {tox:g}/5, worst cost {cost:g}/5"))
    rows.append(ScoreRow("Synthesis", wt["Synthesis"], None, "not judged (see `hjd protocol` for a starting recipe)"))
    # hard constraints of the guide
    if not chk.valid:
        rep.hard.append("no pathway keeps the redox power the target needs (" + "; ".join(chk.reasons[:2]) + ")")
    if stab <= 1:
        rep.hard.append("a member photo-corrodes or dissolves in water")
    if tox >= 5:
        rep.hard.append("a member is severely toxic")
    for s in rep.symmetry:
        if s["status"] == "fail":
            rep.hard.append(f"symmetry rule not obeyed at {s['pair']}: " + "; ".join(s["reasons"]))
    if any(m["pct"] > 8 for m in rep.mismatch):
        rep.hard.append("lattice mismatch above 8 % needs a structural justification")
    return rep
