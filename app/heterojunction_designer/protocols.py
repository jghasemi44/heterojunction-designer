"""Plain-text experimental protocol generator (a starting point to adapt, not a validated recipe)."""
from __future__ import annotations

from typing import Sequence

from .materials import Material
from .mechanism import open_type2_path
from .physics import equilibrate_chain
from .screening import check_chain
from .targets import ApplicationTarget, resolve_target

_ORGANIC = ("P3HT", "MEH-PPV", "PEDOT", "Polyaniline", "PTB7", "PCBM")
_COLLOID = ("ZnS", "ZnSe", "CdSe", "CdTe", "InP", "CuInS2", "CuInSe2", "CsPb", "MAPb", "FAPb")
_OXIDES = ("TiO2", "WO3", "ZnO", "SnO2", "BiVO4", "Fe2O3", "In2O3", "CeO2", "Bi2O3", "Nb2O5", "Ta2O5",
           "V2O5", "MnO2", "Co3O4", "Ga2O3", "BaSnO3", "LaFeO3", "LaCoO3", "SrTiO3", "BiOCl", "BiOBr", "BiOI")
_SULFIDES = ("CdS", "MoS2", "WS2", "ZnIn2S4", "SnS2", "In2S3", "Bi2S3", "Sb2S3", "MoSe2", "WSe2")


def synthesis_hint(f: str) -> str:
    h = []
    if any(p in f for p in _ORGANIC):
        h.append("dissolve in organic solvent, spin-coat / drop-cast")
    if any(p in f for p in _COLLOID):
        h.append("colloidal hot-injection or ligand-assisted deposition")
    if "C3N4" in f:
        h.append("thermal polymerisation of urea/melamine, 550 °C, 4 h")
    if "Black phosphorus" in f:
        h.append("liquid-phase exfoliation")
    if "Ti3C2" in f:
        h.append("selective HF/LiF-HCl etching of Ti3AlC2")
    if any(p in f for p in _OXIDES):
        h.append("sol-gel or hydrothermal (160-200 °C, 12-24 h)")
    if any(p in f for p in _SULFIDES):
        h.append("solvothermal (200 °C, 18 h) or hot-injection")
    if any(p in f for p in ("Ta3N5", "TaON", "GaN")):
        h.append("nitridation of the oxide under NH3, ~800 °C")
    return " + ".join(h) if h else "solid-state sintering or wet-chemical precipitation"


def _testing(t: ApplicationTarget) -> list:
    n = t.name
    if "CO₂" in n:
        return ["Gas-tight Pyrex reactor, 300 W Xe (AM1.5G), 50 mg catalyst, CO₂/H₂O vapour",
                "GC-TCD/FID (CO, CH4, H2); NMR/HPLC for liquid products; 13CO2 isotope tracing is mandatory"]
    if "N₂" in n:
        return ["Gas-tight, N₂ purge, no NOx/NH3 contamination checks; indophenol blue or ion chromatography",
                "15N2 isotope control is mandatory"]
    if "H₂O₂" in n:
        return ["50 mg in 50 mL H₂O, O₂ bubbling, Ti-oxalate / iodometric quantification, scavenger tests"]
    if "pollutant" in n or "Cr(VI)" in n:
        return ["RhB/MB/phenol/Cr(VI) 10 ppm, 50 mg; scavengers EDTA (h+), t-BuOH (·OH), BQ (·O₂⁻); EPR (DMPO); TOC"]
    return ["50 mg in 50 mL H₂O (add sacrificial agent only if target says so); GC-TCD H₂/O₂; AQE at 365/420/450 nm; STH (%)"]


def generate_protocol(materials: Sequence[Material], target, scheme: str = "S-scheme") -> str:
    tgt = resolve_target(target) if isinstance(target, str) else target
    mats = list(materials)
    if len(mats) == 2 and mats[0].cb_ev < mats[1].cb_ev:
        mats.reverse()
    chk = check_chain(mats, tgt, scheme, require_mechanism=False)
    itfs = equilibrate_chain(mats)
    names = (["RP", "OP"] if len(mats) == 2 else ["RP"] + ["BP"] * (len(mats) - 2) + ["OP"])
    title = " / ".join(f"{n}:{m.formula}" for n, m in zip(names, mats))
    L = ["=" * 80, f"{scheme.upper()} PROTOCOL  -  {title}  -  {tgt.name}", "=" * 80, "",
         "0. VALIDITY (thermodynamic screening)",
         f"   {'PASS' if chk.valid else 'FAIL: ' + '; '.join(chk.reasons)}", "",
         "1. BAND ALIGNMENT (V vs RHE, from the database - verify experimentally)"]
    for n, m in zip(names, mats):
        L.append(f"   {n} {m.formula}: CB={m.cb_rhe:.2f}  VB={m.vb_rhe:.2f}  Ef={m.fermi_rhe:.2f}"
                 + ("  (Ef = mid-gap GUESS)" if m.fermi_estimated else ""))
    for k, it in enumerate(itfs, 1):
        L += [f"   J{k} {it.a.formula}|{it.b.formula}: alignment type {it.alignment}, dEf={it.delta_ef:+.2f} eV, "
              f"V_bi={it.v_bi:.2f} eV, W(donor/acceptor)={it.w_donor_nm:.0f}/{it.w_acceptor_nm:.0f} nm, "
              f"IEF~{it.e_field_v_per_nm:.4f} V/nm, Fermi-predicted: {it.mechanism}"
              + (f"  [partial bending: only {it.bend_total:.2f} eV = {it.extent:.0%} of V_bi develops in these particles]" if it.fully_depleted else "")]
    L += [f"   Active CB={chk.cb_red:.2f} V, VB={chk.vb_ox:.2f} V, driving force={chk.driving_force:.2f} V", ""]
    L += ["2. CHARGE-TRANSFER MECHANISM",
          f"   Dark: electrons flow {itfs[0].donor.formula} -> {itfs[0].acceptor.formula} until E_F is common;",
          "   the donor bends UP (positive), the acceptor DOWN (negative); IEF points donor -> acceptor."]
    if scheme == "S-scheme":
        doubt = open_type2_path(mats, itfs)
        if doubt:
            L.append("   NOT SHOWN by this model (" + "; ".join(doubt) + "): treat the path below as a hypothesis to test.")
        L.append("   Light: electrons in the lower CB recombine with holes in the higher VB at each junction;")
        L.append(f"   useful e- stay in {mats[0].formula} CB, useful h+ in {mats[-1].formula} VB.")
    elif scheme == "Z-scheme":
        L.append(f"   Light: mediator shuttle ({'; '.join(chk.mediators) or 'choose a redox couple/solid mediator'}).")
    else:
        L.append("   Light: e- drift to the lower CB, h+ to the higher VB (spatial separation, reduced redox power).")
    L += ["", "3. SYNTHESIS"]
    for n, m in zip(names, mats):
        L.append(f"   {n} {m.formula}: {synthesis_hint(m.formula)}")
    L += ["   Build interfaces in sequence (in-situ growth > physical mixing); mass ratio sweep 1:1 ... 1:10.",
          "   Co-catalysts: Pt/Pd on the reduction side, CoOx/RuO2/IrO2 on the oxidation side.", "",
          "4. CHARACTERISATION - prove the mechanism, not only activity",
          "   XRD, Raman, HR-TEM (lattice-matched interface), UV-Vis DRS + Tauc, PL/TRPL, EIS, photocurrent, Mott-Schottky",
          "   UPS / Kelvin-probe -> work functions (the Fermi ordering is the key assumption!)",
          "   XPS valence band + binding-energy shifts (donor +, acceptor -), in-situ irradiated XPS",
          "   KPFM under dark/light (surface potential), EPR, ns-TA, scavenger and 13C/15N isotope controls", ""]
    L.append("5. TESTING")
    L += ["   " + s for s in _testing(tgt)]
    L += ["", "6. STABILITY", "   4-5 cycles; XRD/XPS/TEM post-reaction; ICP-MS leaching", "", "=" * 80]
    return "\n".join(L)
