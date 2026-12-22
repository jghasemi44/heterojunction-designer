"""Crystal structures of the built-in materials and the **symmetry rule** for heterojunctions.

Symmetry rule (v1.15.0)
-------------------------------------
A heterojunction ``A | B`` obeys the rule when

1. both members belong to the **same crystal family** (cubic, tetragonal, orthorhombic, hexagonal - trigonal
   groups are counted with the hexagonal family -, monoclinic, triclinic), and
2. a **coherent interface** exists whose **maximum deviation is at most 5 %**: for low-index planes of A and B
   (indices -1 ... 1, centring translations included) the two shortest in-plane lattice vectors and the angle
   between them are compared; supercells up to 3 : 2 are allowed per direction (1:1, 1:2, 2:1, 2:3, 3:2, each side at
   most six cells). The deviation is ``max(|du|/u, |dv|/v, |d_angle|/angle)`` of the best plane pair.

Members without a structure in the table give the status *unknown* (never a guess). The structures are typical
literature cell parameters and atom positions, **unverified** (checked here only for density and bond lengths); replace
them by a CIF with ``hjd xrd --cif`` or by ``load_cif``.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import product
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

DATA = Path(__file__).parent / "data" / "structures.csv"
MAX_DEVIATION_PCT = 5.0
RATIOS = ((1, 1), (1, 2), (2, 1), (2, 3), (3, 2))        # supercell multiples (cells of A : cells of B) per in-plane direction
MAX_CELLS = 6
PLANES = [(h, k, l) for h, k, l in product((-1, 0, 1), repeat=3) if (h, k, l) != (0, 0, 0)
          and next(x for x in (h, k, l) if x) > 0 and np.gcd.reduce([abs(h), abs(k), abs(l)]) == 1]

FAMILIES = ("cubic", "tetragonal", "orthorhombic", "hexagonal", "monoclinic", "triclinic")


def crystal_family(sg: int) -> str:
    """Crystal family from the space-group number (trigonal groups belong to the hexagonal family)."""
    if sg <= 2:
        return "triclinic"
    if sg <= 15:
        return "monoclinic"
    if sg <= 74:
        return "orthorhombic"
    if sg <= 142:
        return "tetragonal"
    if sg <= 194:
        return "hexagonal"
    return "cubic"


@dataclass
class StructureEntry:
    formula: str
    spacegroup: int
    symbol: str
    cell: Tuple[float, float, float, float, float, float]
    sites: List[Tuple[Dict[str, float], Tuple[float, float, float]]] = field(default_factory=list)
    ref_peaks: List[Tuple[float, float, str]] = field(default_factory=list)       # (d in angstrom, relative intensity, label)
    note: str = ""

    @property
    def family(self) -> str:
        return crystal_family(self.spacegroup)

    @property
    def centering(self) -> str:
        return self.symbol[:1].upper() if self.symbol else "P"

    @property
    def has_sites(self) -> bool:
        return bool(self.sites)

    def matrix(self) -> np.ndarray:
        return _lattice_matrix(*self.cell)


def _lattice_matrix(a, b, c, al, be, ga) -> np.ndarray:
    al, be, ga = np.radians([al, be, ga])
    ax = np.array([a, 0.0, 0.0])
    bx = np.array([b * np.cos(ga), b * np.sin(ga), 0.0])
    cx = c * np.cos(be)
    cy = c * (np.cos(al) - np.cos(be) * np.cos(ga)) / np.sin(ga)
    cz = np.sqrt(max(c * c - cx * cx - cy * cy, 0.0))
    return np.array([ax, bx, [cx, cy, cz]])


def _parse_sites(text: str):
    out = []
    for part in str(text or "").split(";"):
        t = part.split()
        if len(t) != 4:
            continue
        occ = {}
        for tok in t[0].split("+"):
            el, _, o = tok.partition(":")
            occ[el] = float(o) if o else 1.0
        out.append((occ, (float(t[1]), float(t[2]), float(t[3]))))
    return out


def _parse_peaks(text: str):
    out = []
    for part in str(text or "").split(";"):
        t = part.strip().split(":")
        if len(t) == 3:
            out.append((float(t[0]), float(t[1]), t[2].strip()))
    return out


@lru_cache(maxsize=1)
def load_structures() -> Dict[str, StructureEntry]:
    """The seed table keyed by the formula used in ``materials.csv``."""
    df = pd.read_csv(DATA, keep_default_na=False)
    out = {}
    for r in df.itertuples():
        out[r.formula] = StructureEntry(r.formula, int(r.spacegroup), r.symbol,
                                        (float(r.a), float(r.b), float(r.c), float(r.alpha), float(r.beta), float(r.gamma)),
                                        _parse_sites(r.sites), _parse_peaks(r.ref_peaks), r.note)
    return out


def base_name(formula: str) -> str:
    """'MoS2 (2L)' -> 'MoS2', 'g-C3N4/rGO' -> 'g-C3N4'."""
    return re.split(r"\s*\(|/", formula.strip())[0].strip()


def lookup(material) -> Optional[StructureEntry]:
    """Structure entry of a Material (or formula string): exact formula first, then the base name."""
    f = material if isinstance(material, str) else material.formula
    tab = load_structures()
    return tab.get(f) or tab.get(base_name(f))


# ------------------------------------------------------------------------------------------------ 2-D nets
_CENTERING = {"P": [], "I": [(0.5, 0.5, 0.5)], "F": [(0, 0.5, 0.5), (0.5, 0, 0.5), (0.5, 0.5, 0)],
              "C": [(0.5, 0.5, 0)], "A": [(0, 0.5, 0.5)], "B": [(0.5, 0, 0.5)], "R": [(2 / 3, 1 / 3, 1 / 3), (1 / 3, 2 / 3, 2 / 3)]}


def plane_net(entry: StructureEntry, hkl: Sequence[int]) -> Tuple[float, float, float]:
    """(u, v, angle in degrees): the two shortest independent in-plane lattice vectors of the plane (hkl)."""
    M = entry.matrix()
    trans = [(0.0, 0.0, 0.0)] + list(_CENTERING.get(entry.centering, []))
    h = np.array(hkl, dtype=float)
    vecs = []
    for n in product(range(-3, 4), repeat=3):
        for t in trans:
            f = np.array(n, dtype=float) + np.array(t)
            if abs(f @ h) < 1e-9 and np.any(np.abs(f) > 1e-9):
                vecs.append(f @ M)
    vecs = np.array(vecs)
    ln = np.linalg.norm(vecs, axis=1)
    order = np.argsort(ln)
    v1 = vecs[order[0]]
    v2 = None
    for i in order[1:]:
        if np.linalg.norm(np.cross(v1, vecs[i])) > 1e-6 * ln[order[0]] ** 2:
            v2 = vecs[i]
            break
    if v2 is None:
        return float(ln[order[0]]), float(ln[order[0]]), 90.0
    for _ in range(20):                                           # Gauss reduction
        mu = round(float(v1 @ v2 / (v1 @ v1)))
        v2 = v2 - mu * v1
        if np.linalg.norm(v2) < np.linalg.norm(v1):
            v1, v2 = v2, v1
        elif mu == 0:
            break
    u, v = np.linalg.norm(v1), np.linalg.norm(v2)
    ang = np.degrees(np.arccos(np.clip(v1 @ v2 / (u * v), -1, 1)))
    if ang > 90.0:
        ang = 180.0 - ang
    return float(u), float(v), float(ang)


@lru_cache(maxsize=256)
def nets_of(formula: str) -> Optional[np.ndarray]:
    e = lookup(formula)
    if e is None:
        return None
    return np.array([plane_net(e, p) for p in PLANES])             # (P, 3)


@dataclass
class Mismatch:
    deviation_pct: float
    plane_a: Tuple[int, int, int]
    plane_b: Tuple[int, int, int]
    cells: str                      # e.g. "1x1 : 1x2"
    u_pct: float
    v_pct: float
    angle_pct: float


def best_match(na: np.ndarray, nb: np.ndarray) -> Mismatch:
    """Lowest maximum deviation over all plane pairs, orientations and supercell ratios."""
    best = None
    for swap in (False, True):
        for (p1, q1), (p2, q2) in product(RATIOS, RATIOS):
            if p1 * p2 > MAX_CELLS or q1 * q2 > MAX_CELLS:
                continue
            ub, vb = (nb[:, 1], nb[:, 0]) if swap else (nb[:, 0], nb[:, 1])
            # deviation relative to the SMALLER of the two lengths (angles): symmetric in a and b and the conservative choice
            la, lb = p1 * na[:, 0][:, None], q1 * ub[None, :]
            eu = np.abs(lb - la) / np.minimum(la, lb)
            la, lb = p2 * na[:, 1][:, None], q2 * vb[None, :]
            ev = np.abs(lb - la) / np.minimum(la, lb)
            aa, ab = na[:, 2][:, None], nb[:, 2][None, :]
            ea = np.abs(ab - aa) / np.minimum(aa, ab)
            dev = np.maximum(np.maximum(eu, ev), ea)
            size = p1 * p2 + q1 * q2
            i, j = np.unravel_index(np.argmin(dev + 1e-4 * size), dev.shape)
            key = dev[i, j] + 1e-4 * size
            if best is None or key < best[0]:
                best = (key, i, j, f"{p1}x{p2} : {q1}x{q2}", eu[i, j], ev[i, j], ea[i, j])
    _, i, j, cells, eu, ev, ea = best
    return Mismatch(float(max(eu, ev, ea) * 100), PLANES[i], PLANES[j], cells, float(eu * 100), float(ev * 100), float(ea * 100))


@dataclass
class RuleResult:
    status: str                     # pass | fail | unknown
    family_a: str = ""
    family_b: str = ""
    same_family: Optional[bool] = None
    mismatch: Optional[Mismatch] = None
    reasons: List[str] = field(default_factory=list)

    @property
    def deviation_pct(self) -> float:
        return self.mismatch.deviation_pct if self.mismatch else float("nan")


@lru_cache(maxsize=20000)
def _rule(fa: str, fb: str, max_dev: float, require_family: bool) -> RuleResult:
    ea, eb = lookup(fa), lookup(fb)
    if ea is None or eb is None:
        miss = [f for f, e in ((fa, ea), (fb, eb)) if e is None]
        return RuleResult("unknown", ea.family if ea else "", eb.family if eb else "", None, None,
                          [f"no crystal structure in the table for {', '.join(miss)}"])
    m = best_match(nets_of(fa), nets_of(fb))
    same = ea.family == eb.family
    reasons = []
    if require_family and not same:
        reasons.append(f"different crystal families ({fa}: {ea.family}, {fb}: {eb.family})")
    if m.deviation_pct > max_dev:
        reasons.append(f"best coherent-interface deviation {m.deviation_pct:.1f} % > {max_dev:g} % "
                       f"({fa} {m.plane_a} | {fb} {m.plane_b}, {m.cells})")
    if reasons and not same and m.deviation_pct <= max_dev:
        reasons[0] += f"; the cells do match within {m.deviation_pct:.1f} % (pseudo-symmetric), the strict rule still fails"
    return RuleResult("fail" if reasons else "pass", ea.family, eb.family, same, m, reasons)


def symmetry_rule(a, b, max_dev: float = MAX_DEVIATION_PCT, require_same_family: bool = True) -> RuleResult:
    """Apply the symmetry rule to two Materials (or formulas)."""
    fa = a if isinstance(a, str) else a.formula
    fb = b if isinstance(b, str) else b.formula
    return _rule(fa, fb, float(max_dev), bool(require_same_family))


def chain_rule(mats: Sequence, max_dev: float = MAX_DEVIATION_PCT) -> RuleResult:
    """A chain passes when every junction passes; fails if any fails; otherwise unknown."""
    res = [symmetry_rule(mats[k], mats[k + 1], max_dev) for k in range(len(mats) - 1)]
    if any(r.status == "fail" for r in res):
        bad = [r for r in res if r.status == "fail"]
        return RuleResult("fail", reasons=[x for r in bad for x in r.reasons], mismatch=max((r.mismatch for r in bad if r.mismatch), key=lambda m: m.deviation_pct, default=None))
    if any(r.status == "unknown" for r in res):
        return RuleResult("unknown", reasons=[x for r in res for x in r.reasons])
    return RuleResult("pass", mismatch=max((r.mismatch for r in res), key=lambda m: m.deviation_pct))


def annotate_symmetry(df: pd.DataFrame, max_dev: float = MAX_DEVIATION_PCT, force: bool = False) -> pd.DataFrame:
    """Add 'Symmetry rule', 'Mismatch (%)' and 'Crystal families' to a pair table (RP/OP or H/L columns).
    An existing annotation is kept unless ``force`` (use it when the deviation limit changes)."""
    if df is None or df.empty or ("Symmetry rule" in df.columns and not force):
        return df
    out = df.drop(columns=[c for c in ("Symmetry rule", "Mismatch (%)", "Crystal families") if c in df.columns])
    cols = [c for c in ("RP", "BP", "BP1", "BP2", "BP3", "OP") if c in out.columns]
    if not cols:
        cols = ["Reducing side (H)", "Oxidising side (L)"]
    st, dv, fam = [], [], []
    for row in out[cols].itertuples(index=False):
        r = chain_rule(list(row), max_dev)
        st.append(r.status)
        dv.append(round(r.deviation_pct, 1) if r.mismatch else np.nan)
        fl = [lookup(f).family if lookup(f) else "?" for f in row]
        fam.append(" | ".join(fl))
    pos = list(out.columns).index(cols[-1]) + 1
    out.insert(pos, "Symmetry rule", st)
    out.insert(pos + 1, "Mismatch (%)", dv)
    out.insert(pos + 2, "Crystal families", fam)
    return out


def filter_symmetry(df: pd.DataFrame, mode: str = "only") -> pd.DataFrame:
    """mode 'only' keeps rows that pass; 'allow-unknown' keeps pass + unknown (drops only the failures)."""
    if df is None or df.empty or "Symmetry rule" not in df.columns or mode in ("", "off", None):
        return df
    keep = ["pass"] if mode == "only" else ["pass", "unknown"]
    return df[df["Symmetry rule"].isin(keep)]


def explain(mats: Sequence, max_dev: float = MAX_DEVIATION_PCT) -> str:
    """Plain-text report of the symmetry rule for a design."""
    L = []
    for m in mats:
        e = lookup(m)
        L.append(f"  {m.formula:16s} " + (f"{e.symbol} (No. {e.spacegroup}), {e.family}; a, b, c = {e.cell[0]:.3f}, {e.cell[1]:.3f}, {e.cell[2]:.3f} A; "
                                         f"angles {e.cell[3]:g}, {e.cell[4]:g}, {e.cell[5]:g}" if e else "no structure in the table"))
    for k in range(len(mats) - 1):
        r = symmetry_rule(mats[k], mats[k + 1], max_dev)
        head = f"  J{k + 1} {mats[k].formula} | {mats[k + 1].formula}: {r.status.upper()}"
        if r.mismatch:
            m = r.mismatch
            head += (f"  (best deviation {m.deviation_pct:.1f} % = u {m.u_pct:.1f} %, v {m.v_pct:.1f} %, angle {m.angle_pct:.1f} %; planes "
                     f"{m.plane_a} | {m.plane_b}, cells {m.cells})")
        L.append(head)
        L += [f"      - {x}" for x in r.reasons]
    return "\n".join(L)
