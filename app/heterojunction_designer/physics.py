"""Equilibrium band alignment of semiconductor junctions (Anderson rule + depletion approximation).

Conventions
-----------
* Energies are in eV on the vacuum scale and **energy increases upwards** (a *higher* Fermi level
  means a *less negative* number, e.g. -4.2 eV is higher than -5.5 eV).
* When two materials touch, electrons flow from the higher-Fermi-level material (the *donor*,
  low work function; "reduction photocatalyst" in an S-scheme) to the lower one (the *acceptor*).
  The donor is left positively charged -> its bands bend **up** toward the interface; the
  acceptor charges negatively -> its bands bend **down**. The internal electric field (IEF)
  points donor -> acceptor.
* After equilibration there is one flat Fermi level. Far from the junction each bulk keeps its
  own (E_C - E_F, E_V - E_F); the vacuum level is continuous across the interface (Anderson), so
  the isolated band offsets reappear as steps at the interface, and the *total* bending equals the
  Fermi-level difference |E_F,a - E_F,b| (the built-in potential), shared between the two sides
  as eps_a*N_a : eps_b*N_b (charge neutrality of the depletion layers).

The old program placed the common E_F at the plain average of the two Fermi levels, left the bulk
bands at their *isolated* positions, and bent each side by an equal +/- half of the difference.
That is inconsistent (bulk E_C - E_F was not conserved, the split ignored doping/permittivity, and
nothing could change the sign of the bending with the Fermi ordering).

Finite-size correction (v1.14.0)
--------------------------------
The depletion layer cannot be thicker than the half-size R = size/2 of the particle. The earlier version
only *flagged* W > R and still reported the full V_bi as bending and 2V/W as field. Now the charge per area
sigma is limited to q N R of the thinnest particle (a fully depleted particle cannot give more charge). The
bending that really develops *inside* the particles (``bend_donor`` / ``bend_acceptor``), the widths and the
field are computed from that capped sigma. The part of the Fermi-level difference that the bending cannot
carry (``res_donor`` / ``res_acceptor``) is taken up by a shift of E_F inside the fully depleted particle
(charging); the step of the band edges at the interface is unchanged (Anderson). A thermal kT/q term
is also taken off each side before the depletion width is computed (standard depletion approximation), and an
optional Fermi-level pinning factor S (``pinning``, 1 = ideal Schottky-Mott, 0 = Bardeen limit) scales V_bi.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from typing import Dict, List, Sequence

import numpy as np

from .materials import Material

EPS0_F_PER_CM = 8.8541878128e-14
Q_C = 1.602176634e-19
AMBIGUOUS_EF_EV = 0.10      # |dEf| below this -> mechanism cannot be decided from Fermi levels alone
MIN_OFFSET_EV = 0.10        # smallest band offset counted as "staggered"
EPS_EV = 1e-6               # rounding slack: -4.0 - (-4.1) is 0.0999999..., which must still count as 0.10 eV
KT_EV = 0.02585             # kT/q at 300 K
WEAK_BENDING_EV = 0.10      # about 4 kT: a realised bending below this cannot steer carriers against thermal motion
STRONG_BENDING_EV = 0.30


def band_alignment_type(a: Material, b: Material, min_offset: float = MIN_OFFSET_EV) -> str:
    """'I' (straddling), 'II' (staggered) or 'III' (broken gap) for the pair, using isolated edges."""
    hi, lo = (a, b) if a.cb_ev >= b.cb_ev else (b, a)       # hi = higher conduction band
    if hi.cb_ev - lo.cb_ev < min_offset - EPS_EV and abs(hi.vb_ev - lo.vb_ev) < min_offset - EPS_EV:
        return "I"
    if hi.vb_ev - lo.vb_ev >= min_offset - EPS_EV and hi.cb_ev - lo.cb_ev >= min_offset - EPS_EV:
        # staggered if hi.VB is above lo.VB; broken gap if hi.VB above lo.CB
        return "III" if hi.vb_ev > lo.cb_ev else "II"
    return "I"


@dataclass
class Interface:
    """Equilibrium description of one junction between material ``a`` (left) and ``b`` (right)."""
    a: Material
    b: Material
    delta_ef: float            # E_F,a - E_F,b in eV (>0: electrons flow a -> b)
    donor: Material
    acceptor: Material
    v_donor: float             # band bending on the donor side (eV, bands bend UP)
    v_acceptor: float          # band bending on the acceptor side (eV, bands bend DOWN)
    w_donor_nm: float
    w_acceptor_nm: float
    e_field_v_per_nm: float    # peak IEF at the interface, donor -> acceptor
    d_cb: float                # CB(b) - CB(a), isolated, eV (Anderson step)
    d_vb: float
    alignment: str             # 'I', 'II' or 'III'
    fully_depleted: bool       # depletion width exceeds half the particle size -> bending is partial
    mechanism: str             # 'S-scheme' | 'Type-II' | 'ambiguous' | 'n/a (type I)'
    fermi_estimated: bool      # at least one Fermi level was a mid-gap guess
    # --- finite-size correction (v1.14.0); v_donor / v_acceptor stay the *interface* shifts (V_bi shares) ---
    bend_donor: float = float("nan")      # bending that really develops inside the donor particle (eV, up)
    bend_acceptor: float = float("nan")   # same for the acceptor (eV, down)
    res_donor: float = 0.0                # part of v_donor taken up by an E_F shift of a fully depleted donor
    res_acceptor: float = 0.0
    w_donor_free_nm: float = float("nan") # width an infinitely large particle would have (old value)
    w_acceptor_free_nm: float = float("nan")
    e_field_free_v_per_nm: float = float("nan")   # field without the size cap (old value, upper bound)
    pinning: float = 1.0                  # Fermi-level pinning factor S used (1 = none)

    @property
    def v_bi(self) -> float:
        return abs(self.delta_ef)

    @property
    def a_is_donor(self) -> bool:
        return self.donor is self.a

    @property
    def bend_total(self) -> float:
        """Bending that really develops inside the particles (donor + acceptor), eV."""
        return self.bend_donor + self.bend_acceptor

    @property
    def extent(self) -> float:
        """Realised bending / V_bi (1 = the full Fermi difference is carried as bending, <1 = partial)."""
        return self.bend_total / self.v_bi if self.v_bi > 1e-12 else 1.0

    @property
    def extent_class(self) -> str:
        """none | weak | moderate | strong, from the bending that really develops (rule of thumb: 4 kT, 0.3 eV)."""
        b = self.bend_total
        if self.v_bi < 1e-9 or b < 2 * KT_EV:
            return "none"
        return "weak" if b < WEAK_BENDING_EV - EPS_EV else "moderate" if b < STRONG_BENDING_EV - EPS_EV else "strong"


def _depletion(v: float, m: Material) -> float:
    """Depletion width (nm) of material m supporting a potential drop v (V), no size limit."""
    if v <= 0:
        return 0.0
    w_cm = sqrt(2.0 * m.eps_r * EPS0_F_PER_CM * v / (Q_C * m.doping_cm3))
    return w_cm * 1e7


def _sigma_to_v(sigma: float, m: Material) -> float:
    """Potential drop (V) over a depletion layer that carries sigma (C/cm^2) in material m."""
    return sigma * sigma / (2.0 * Q_C * m.doping_cm3 * m.eps_r * EPS0_F_PER_CM)


def interface_equilibrium(a: Material, b: Material, pinning: float = 1.0) -> Interface:
    """Dark equilibrium of the junction a|b, with the finite-size correction (see the module docstring).

    ``pinning`` is the interface index S (1 = ideal, the whole Fermi difference is available; 0 = the
    Fermi level is fully pinned by interface states, no bending)."""
    pinning = min(1.0, max(0.0, float(pinning)))
    delta = a.ef_ev - b.ef_ev
    donor, acc = (a, b) if delta >= 0 else (b, a)
    dabs = abs(delta) * pinning
    cd, ca = donor.eps_r * donor.doping_cm3, acc.eps_r * acc.doping_cm3
    # ideal (semi-infinite) solution: every side keeps a kT/q majority-carrier tail
    v_dep = max(dabs - 2.0 * KT_EV, 0.0)
    if v_dep > 0:
        v_d = v_dep * ca / (cd + ca) + KT_EV
        v_a = dabs - v_d
        sigma0 = sqrt(2.0 * Q_C * EPS0_F_PER_CM * v_dep / (1.0 / cd + 1.0 / ca))     # C/cm^2
    else:                                               # |dEf| < 2 kT: nothing worth calling a depletion layer
        v_d = dabs * ca / (cd + ca)
        v_a = dabs - v_d
        sigma0 = 0.0
    w_d_free = sigma0 / (Q_C * donor.doping_cm3) * 1e7 if sigma0 > 0 else 0.0
    w_a_free = sigma0 / (Q_C * acc.doping_cm3) * 1e7 if sigma0 > 0 else 0.0
    # a fully depleted particle (half-size R) cannot supply more than q N R per area
    cap_d = Q_C * donor.doping_cm3 * (donor.size_nm / 2.0) * 1e-7
    cap_a = Q_C * acc.doping_cm3 * (acc.size_nm / 2.0) * 1e-7
    sigma = min(sigma0, cap_d, cap_a)
    hit_d = sigma0 > 0 and sigma >= cap_d * (1 - 1e-12) and cap_d <= sigma0
    hit_a = sigma0 > 0 and sigma >= cap_a * (1 - 1e-12) and cap_a <= sigma0
    capped = sigma < sigma0 * (1 - 1e-12)
    w_d = sigma / (Q_C * donor.doping_cm3) * 1e7 if sigma > 0 else 0.0
    w_a = sigma / (Q_C * acc.doping_cm3) * 1e7 if sigma > 0 else 0.0
    if not capped:
        bend_d, bend_a = v_d, v_a                       # ideal case, identical to the old numbers (+ kT term)
        res_d = res_a = 0.0
    else:
        bend_d = _sigma_to_v(sigma, donor) + (0.0 if hit_d else KT_EV)
        bend_a = _sigma_to_v(sigma, acc) + (0.0 if hit_a else KT_EV)
        left_d, left_a = max(v_d - bend_d, 0.0), max(v_a - bend_a, 0.0)
        total_left = max(dabs - bend_d - bend_a, 0.0)   # what the bending cannot carry
        if hit_d and hit_a:
            share = left_d / (left_d + left_a) if (left_d + left_a) > 0 else 0.5
            res_d, res_a = total_left * share, total_left * (1 - share)
        elif hit_d:
            res_d, res_a = total_left, 0.0
        else:
            res_d, res_a = 0.0, total_left
    e_max = sigma / (donor.eps_r * EPS0_F_PER_CM) * 1e-7 if sigma > 0 else 0.0   # V/nm
    e_free = sigma0 / (donor.eps_r * EPS0_F_PER_CM) * 1e-7 if sigma0 > 0 else 0.0
    align = band_alignment_type(a, b)
    if align == "I":
        mech = "n/a (type I)"
    else:
        hi, lo = (a, b) if a.cb_ev >= b.cb_ev else (b, a)
        d = hi.ef_ev - lo.ef_ev
        mech = "S-scheme" if d >= AMBIGUOUS_EF_EV - EPS_EV else "Type-II" if d <= -AMBIGUOUS_EF_EV + EPS_EV else "ambiguous"
    return Interface(a, b, delta, donor, acc, v_d, v_a, w_d, w_a, e_max,
                     b.cb_ev - a.cb_ev, b.vb_ev - a.vb_ev, align,
                     bool(w_d_free > donor.size_nm / 2 or w_a_free > acc.size_nm / 2), mech,
                     a.fermi_estimated or b.fermi_estimated,
                     bend_donor=bend_d, bend_acceptor=bend_a, res_donor=res_d, res_acceptor=res_a,
                     w_donor_free_nm=w_d_free, w_acceptor_free_nm=w_a_free, e_field_free_v_per_nm=e_free,
                     pinning=pinning)


def bending_vs_size(a: Material, b: Material, sizes=(10, 20, 50, 100, 200, 500, 1000, 5000), pinning: float = 1.0):
    """How much of V_bi develops as bending for particle sizes ``sizes`` (nm; both members get that size).
    Columns: size, bending that develops (eV), extent (%), depletion widths, field, field of an infinite particle."""
    from dataclasses import replace
    import pandas as pd
    rows = []
    for s in sizes:
        it = interface_equilibrium(replace(a, size_nm=float(s)), replace(b, size_nm=float(s)), pinning)
        rows.append({"Size (nm)": s, "V_bi (eV)": round(it.v_bi, 3), "Bending that develops (eV)": round(it.bend_total, 3),
                     "Extent (%)": round(100 * it.extent), "Class": it.extent_class,
                     "W donor / acceptor (nm)": f"{it.w_donor_nm:.0f} / {it.w_acceptor_nm:.0f}",
                     "Field (V/nm)": round(it.e_field_v_per_nm, 4), "Field, infinite particle (V/nm)": round(it.e_field_free_v_per_nm, 4),
                     "E_F shift in the particle (eV)": round(it.res_donor + it.res_acceptor, 3)})
    return pd.DataFrame(rows)


def equilibrate_chain(materials: Sequence[Material]) -> List[Interface]:
    return [interface_equilibrium(materials[i], materials[i + 1]) for i in range(len(materials) - 1)]


def band_profile(materials: Sequence[Material], n_points: int = 120, bulk_nm: float | None = None) -> Dict:
    """Spatial band profile of a chain at dark equilibrium, energies relative to the common E_F (=0).

    Returns dict with keys: x (nm), cb, vb, vac (arrays), regions (list of dict with 'material',
    'x0', 'x1', 'xs' (xs start of each SCR) ), interfaces (list[Interface]), x_interfaces.
    The depletion layers are parabolic (Poisson, uniform doping)."""
    ifs = equilibrate_chain(materials)
    nmat = len(materials)
    # per-material depletion widths and shifts on its left/right side
    wl = [0.0] * nmat; wr = [0.0] * nmat; vl = [0.0] * nmat; vr = [0.0] * nmat
    uni = [0.0] * nmat           # rigid shift of a fully depleted particle (E_F moves inside it)
    for k, itf in enumerate(ifs):
        for side_mat, idx, is_left_of_pair in ((itf.a, k, True), (itf.b, k + 1, False)):
            donor = itf.donor is side_mat
            w = itf.w_donor_nm if donor else itf.w_acceptor_nm
            v = (itf.bend_donor if donor else -itf.bend_acceptor)     # signed bending inside the particle, eV
            uni[idx] += (itf.res_donor if donor else -itf.res_acceptor)
            if is_left_of_pair:       # material k's RIGHT side
                wr[idx], vr[idx] = w, v
            else:                     # material k+1's LEFT side
                wl[idx], vl[idx] = w, v
    widest = max([1.0] + wl + wr)
    bulk = bulk_nm if bulk_nm is not None else max(25.0, 0.8 * widest)
    xs, cbs, vbs, vacs, regions, x_if = [], [], [], [], [], []
    x0 = 0.0
    for i, m in enumerate(materials):
        length = wl[i] + bulk + wr[i]
        x = np.linspace(x0, x0 + length, max(8, int(n_points * length / (widest + bulk)) + 2))
        shift = np.full_like(x, uni[i])
        if wl[i] > 0:
            d = np.clip((x - x0) / wl[i], 0, 1)
            shift += vl[i] * (1 - d) ** 2
        if wr[i] > 0:
            d = np.clip((x0 + length - x) / wr[i], 0, 1)
            shift += vr[i] * (1 - d) ** 2
        rel_cb, rel_vb, phi = m.cb_ev - m.ef_ev, m.vb_ev - m.ef_ev, -m.ef_ev
        xs.append(x); cbs.append(rel_cb + shift); vbs.append(rel_vb + shift); vacs.append(phi + shift)
        regions.append(dict(material=m, x0=x0, x1=x0 + length, scr_left=wl[i], scr_right=wr[i]))
        x0 += length
        if i < nmat - 1:
            x_if.append(x0)
    return dict(x=xs, cb=cbs, vb=vbs, vac=vacs, regions=regions, interfaces=ifs, x_interfaces=x_if)


def chain_flags(materials: Sequence[Material]) -> Dict[str, object]:
    """Summary diagnostics for a chain used by screening and plots."""
    ifs = equilibrate_chain(materials)
    return dict(
        all_staggered=all(i.alignment == "II" for i in ifs),
        mechanisms=[i.mechanism for i in ifs],
        total_ief=[round(i.e_field_v_per_nm, 5) for i in ifs],
        partial_bending=any(i.fully_depleted for i in ifs),
        fermi_estimated=any(i.fermi_estimated for i in ifs),
    )
