"""Redox targets (all potentials V vs RHE, i.e. pH-independent for H+-coupled couples)."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Optional

E_VACUUM_NHE = -4.44   # E(NHE) = -4.44 V on the absolute (vacuum) scale, eV = -(4.44 + E_NHE)

POTENTIALS = dict(HER=0.00, OER=1.23, ORR_H2O2=0.68, O2_SUPEROXIDE=-0.33,
                  OH_FROM_OH=1.99, CO2_CO=-0.11, CO2_CH3OH=0.02, CO2_CH4=0.17,
                  N2_NH3=-0.16, CR6=0.51)
OVERPOTENTIAL = dict(HER=0.15, OER=0.25, ORR=0.15, CO2=0.20)

REFERENCE_LINES = [(POTENTIALS["HER"], "H⁺/H₂"),
                   (POTENTIALS["OER"], "H₂O/O₂"),
                   (POTENTIALS["O2_SUPEROXIDE"], "O₂/·O₂⁻"),
                   (POTENTIALS["OH_FROM_OH"], "OH⁻/·OH")]


@dataclass(frozen=True)
class ApplicationTarget:
    """A photocatalytic task. The conduction band edge of the *reducing* photocatalyst must be
    at or above (more negative than) ``reduction``; the valence band edge of the *oxidising*
    photocatalyst at or below (more positive than) ``oxidation``. Either may be None for
    half-reaction targets (sacrificial agent on the other side)."""
    name: str
    reduction: Optional[float]
    oxidation: Optional[float]
    red_name: str = ""
    ox_name: str = ""

    def reduction_ok(self, cb: float) -> bool:
        return self.reduction is None or cb <= self.reduction

    def oxidation_ok(self, vb: float) -> bool:
        return self.oxidation is None or vb >= self.oxidation


def _t(name, red, ox, rn, on):
    return ApplicationTarget(name, red, ox, rn, on)

_OER = POTENTIALS["OER"] + OVERPOTENTIAL["OER"]
TARGETS: Dict[str, ApplicationTarget] = {t.name: t for t in [
    _t("water splitting", POTENTIALS["HER"] - OVERPOTENTIAL["HER"], _OER, "H⁺→H₂", "H₂O→O₂"),
    _t("H₂ evolution (sacrificial)", POTENTIALS["HER"] - OVERPOTENTIAL["HER"], None, "H⁺→H₂", "sacrificial donor"),
    _t("H₂O₂ production", POTENTIALS["ORR_H2O2"] - OVERPOTENTIAL["ORR"], _OER, "O₂→H₂O₂", "H₂O→O₂"),
    _t("pollutant (·O₂⁻ + ·OH)", POTENTIALS["O2_SUPEROXIDE"], POTENTIALS["OH_FROM_OH"], "O₂→·O₂⁻", "OH⁻→·OH"),
    _t("pollutant (·O₂⁻ only)", POTENTIALS["O2_SUPEROXIDE"], None, "O₂→·O₂⁻", "hole oxidation"),
    _t("pollutant (·OH only)", None, POTENTIALS["OH_FROM_OH"], "any e⁻ sink", "OH⁻→·OH"),
    _t("Cr(VI) reduction", POTENTIALS["CR6"], None, "Cr(VI)→Cr(III)", "hole scavenger"),
    _t("CO₂→CO", POTENTIALS["CO2_CO"] - OVERPOTENTIAL["CO2"], _OER, "CO₂→CO", "H₂O→O₂"),
    _t("CO₂→CH₃OH", POTENTIALS["CO2_CH3OH"] - OVERPOTENTIAL["CO2"], _OER, "CO₂→CH₃OH", "H₂O→O₂"),
    _t("CO₂→CH₄", POTENTIALS["CO2_CH4"] - OVERPOTENTIAL["CO2"], _OER, "CO₂→CH₄", "H₂O→O₂"),
    _t("N₂ fixation", POTENTIALS["N2_NH3"] - OVERPOTENTIAL["CO2"], _OER, "N₂→NH₃", "H₂O→O₂"),
]}
APP_NAMES = list(TARGETS)


def custom_target(name: str, reduction: Optional[float], oxidation: Optional[float]) -> ApplicationTarget:
    """Build your own target, e.g. ``custom_target("my reaction", -0.4, 1.6)`` (V vs RHE)."""
    return ApplicationTarget(name, reduction, oxidation, "reduction", "oxidation")


# Redox mediators for liquid-phase / solid-state Z-schemes (V vs NHE ~ RHE at the stated pH 0 values)
MEDIATORS = {"Fe³⁺/Fe²⁺": 0.77, "IO₃⁻/I⁻ (pH0)": 1.09, "Ag⁺/Ag": 0.80,
             "[Co(bpy)₃]³⁺/²⁺": 0.30, "Fe(CN)₆³⁻/⁴⁻": 0.36,
             "Au (solid, work-function ~5.1 eV)": 0.66, "Ag (solid, WF ~4.3 eV)": -0.14,
             "rGO / graphene (solid, ~4.5 eV)": 0.06}


def mediators_in_window(cb_ox_V: float, vb_red_V: float):
    """Mediators whose potential lies between the CB of the oxidising PC and the VB of the
    reducing PC (the thermodynamic condition for a mediated Z-scheme)."""
    lo, hi = sorted((cb_ox_V, vb_red_V))
    return [n for n, e in MEDIATORS.items() if lo <= e <= hi]


_FOLD = str.maketrans({**{c: str(i) for i, c in enumerate("₀₁₂₃₄₅₆₇₈₉")},
                       "⁺": "+", "⁻": "-", "→": ">", "·": ".", " ": "", "-": "", ">": ""})


def _fold(s: str) -> str:
    return s.translate(_FOLD).lower().replace(">", "").replace("-", "").replace("(", "").replace(")", "")


def resolve_target(name: str) -> ApplicationTarget:
    """Look a target up by its display name or an ASCII spelling, e.g. 'h2 evolution (sacrificial)',
    'co2->ch4', 'pollutant (.oh only)'."""
    if name in TARGETS:
        return TARGETS[name]
    key = _fold(name)
    hits = [t for n, t in TARGETS.items() if _fold(n) == key] or            [t for n, t in TARGETS.items() if key and key in _fold(n)]
    if len(hits) == 1:
        return hits[0]
    raise KeyError(f"unknown/ambiguous target {name!r}; choices: {', '.join(TARGETS)}")
