"""LSPR (localized surface plasmon resonance) options for a chosen heterojunction.

For every plasmonic candidate and every member of the design the table gives the physics that
decides whether decorating that member helps:

* **Hot-electron injection** into the host conduction band needs the photon energy at the LSPR
  peak to exceed the Schottky barrier  phi_B = WF(metal) + CB(host)  (CB in eV vs vacuum, negative).
  A negative phi_B means an ohmic contact (easy injection, but also easy back flow).
* **Spectral gain**: the LSPR peak should lie beyond the design's absorption edge to add sub-gap response.
* **Near-field / PIRET** enhancement needs spectral overlap between the LSPR band and the host's
  absorption (peak within ~100 nm of the host edge or inside its absorption range) - works even
  without injection.
* **Electron sink**: if WF(metal) > WF(host) electrons flow host -> metal in the dark (a co-catalyst-like
  trap; on the reduction-side member this supports charge separation).
* **Z-scheme mediator**: a metal whose Fermi level lies between VB(H) and CB(L) can shuttle charges
  at the interface of a two-material design.

Values are typical literature numbers (LSPR depends strongly on size, shape and surroundings) and
the verdict is a heuristic - confirm with UV-Vis DRS / photocurrent action spectra. Plasmonic
semiconductors (Cu2-xS, W18O49, MoO3-x) have free-carrier LSPR in the NIR and are listed as
*extra components*, not as Schottky decorations.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import pandas as pd

from .materials import Material


@dataclass(frozen=True)
class Plasmonic:
    name: str
    work_function_ev: float
    lspr_nm: float            # typical peak for ~20-60 nm particles in water (tunable with size/shape)
    cost: int
    toxicity: int
    stability: int
    kind: str = "metal"


PLASMONICS: List[Plasmonic] = [
    Plasmonic("Au", 5.10, 530, 5, 1, 5),
    Plasmonic("Ag", 4.26, 420, 4, 2, 2),
    Plasmonic("Cu", 4.65, 590, 1, 2, 2),
    Plasmonic("Bi", 4.22, 480, 2, 1, 3),
    Plasmonic("TiN", 4.50, 650, 2, 1, 4),
    Plasmonic("Al", 4.28, 250, 1, 1, 3),
]
PLASMONIC_SEMICONDUCTORS: List[Plasmonic] = [
    Plasmonic("Cu2-xS", 0.0, 1100, 1, 2, 2, "semiconductor"),
    Plasmonic("W18O49 (WO3-x)", 0.0, 900, 2, 1, 3, "semiconductor"),
    Plasmonic("MoO3-x", 0.0, 800, 2, 1, 3, "semiconductor"),
]
EV_NM = 1239.84


def edge_nm(gap_ev: float) -> float:
    return EV_NM / gap_ev


def _penalty(p: Plasmonic) -> float:
    return 1.0 - 0.5 * ((p.cost - 1) + (p.toxicity - 1) + (5 - p.stability)) / 12.0


def lspr_option(host: Material, edge_nm: float, max_toxicity: int = 4) -> Dict[str, object]:
    """Best Schottky-type plasmonic metal for ``host`` given the design's absorption edge (nm).
    Returns {} if nothing helps. (Used by the practical ranking.)"""
    best: Dict[str, object] = {}
    best_s = 0.0
    for p in PLASMONICS:
        if p.toxicity > max_toxicity:
            continue
        barrier = p.work_function_ev + host.cb_ev
        gain = p.lspr_nm - edge_nm
        if gain <= 0 or EV_NM / p.lspr_nm < max(barrier, 0.0):
            continue
        s = min(gain, 200.0) / 200.0 * _penalty(p)
        if s > best_s:
            best_s = s
            best = dict(metal=p.name, gain_nm=round(gain), barrier_ev=round(barrier, 2), score=round(s, 3))
    return best


def electron_host_index(n: int, scheme: str) -> int:
    """Index (in RP -> OP order) of the member where useful electrons accumulate."""
    return n - 1 if scheme == "Type-II" else 0


def lspr_analysis(materials: Sequence[Material], scheme: str = "S-scheme", *, max_toxicity: int = 5) -> pd.DataFrame:
    """All plasmonic options for the design (materials listed RP first ... OP last), best first."""
    mats = list(materials)
    if len(mats) == 2 and mats[0].cb_ev < mats[1].cb_ev:
        mats.reverse()
    n = len(mats)
    pref = electron_host_index(n, scheme)
    design_edge = edge_nm(min(m.gap for m in mats))
    rows: List[dict] = []
    for p in PLASMONICS:
        if p.toxicity > max_toxicity:
            continue
        photon = EV_NM / p.lspr_nm
        for i, m in enumerate(mats):
            role = ("reduction side (electron host)" if i == pref else
                    "oxidation side" if i == n - 1 - pref and n > 1 else "bridge")
            barrier = p.work_function_ev + m.cb_ev
            injects = photon >= max(barrier, 0.0)
            host_edge = edge_nm(m.gap)
            gain = p.lspr_nm - design_edge
            overlap = p.lspr_nm <= host_edge + 100 and p.lspr_nm >= 250
            sink = p.work_function_ev > m.work_function
            mediator = (n == 2 and mats[0].vb_ev < -p.work_function_ev < mats[1].cb_ev)
            inj = min(max(gain, 0.0), 200.0) / 200.0 if injects else 0.0
            piret = 0.35 if overlap else 0.0
            role_w = 1.0 if i == pref else 0.5
            score = round(max(inj, piret) * role_w * _penalty(p), 3)
            verdict = "recommended" if score >= 0.5 else "possible" if score >= 0.2 else "not useful"
            notes = []
            if barrier > 0 and not injects:
                notes.append("photon energy below Schottky barrier")
            if gain <= 0:
                notes.append("LSPR does not extend beyond the design's absorption edge")
            if overlap:
                notes.append("overlaps host absorption: near-field / PIRET enhancement possible")
            if sink and i == pref:
                notes.append("metal traps electrons from the host (supports charge separation)")
            if sink and i != pref:
                notes.append("would trap electrons on a non-reduction member: may compete with the junction")
            if mediator:
                notes.append("Fermi level lies in the Z-scheme mediator window: can sit at the interface")
            if p.stability <= 2:
                notes.append("oxidises / dissolves under oxidising holes: protect with thin shell")
            rows.append({"Plasmonic": p.name, "Host": m.formula, "Role": role, "LSPR (nm)": p.lspr_nm,
                         "Photon (eV)": round(photon, 2), "Barrier (eV)": round(barrier, 2),
                         "Contact": "ohmic" if barrier <= 0 else "Schottky", "Hot-e- injection": "yes" if injects else "no",
                         "Gain beyond edge (nm)": round(gain), "Near-field overlap": "yes" if overlap else "no",
                         "Z-scheme mediator": "yes" if mediator else "no", "Cost": p.cost, "Toxicity": p.toxicity,
                         "Stability": p.stability, "Score": score, "Verdict": verdict, "Notes": "; ".join(notes)})
    for p in PLASMONIC_SEMICONDUCTORS:
        gain = p.lspr_nm - design_edge
        score = round(min(max(gain, 0.0), 400.0) / 400.0 * 0.5 * _penalty(p), 3)
        rows.append({"Plasmonic": p.name, "Host": "(extra component)", "Role": "third component",
                     "LSPR (nm)": p.lspr_nm, "Photon (eV)": round(EV_NM / p.lspr_nm, 2), "Barrier (eV)": float("nan"),
                     "Contact": "heterojunction", "Hot-e- injection": "n/a", "Gain beyond edge (nm)": round(gain),
                     "Near-field overlap": "n/a", "Z-scheme mediator": "n/a", "Cost": p.cost, "Toxicity": p.toxicity,
                     "Stability": p.stability, "Score": score,
                     "Verdict": "possible" if score >= 0.15 else "not useful",
                     "Notes": "free-carrier LSPR in the NIR: near-field / hot-hole route; adds a 4th component and an interface"})
    return pd.DataFrame(rows).sort_values("Score", ascending=False).reset_index(drop=True)


def summarize(df: pd.DataFrame, top: int = 3) -> str:
    good = df[df["Verdict"] != "not useful"].head(top)
    if good.empty:
        return "No plasmonic decoration is expected to help this design (see the table for why)."
    def one(r):
        where = "as an extra component" if str(r["Host"]).startswith("(") else f"on {r['Host']} ({r['Role']})"
        return f"{r['Plasmonic']} {where}, LSPR {r['LSPR (nm)']} nm, {r['Verdict']}"
    return "Best options: " + "; ".join(one(r) for r in good.to_dict("records"))
