"""Material records and the material database (band edges vs vacuum, in eV)."""
from __future__ import annotations

import re
import warnings
from dataclasses import dataclass
from importlib import resources
from typing import Dict, List, Optional, Tuple

import pandas as pd

from .targets import E_VACUUM_NHE

_GAS_RE = re.compile(
    r"^(H2|O2|N2|F2|Cl2|Br2|I2|CO2|CO|H2O|NH3|NO2|SO2|CH4|HCl|HF|HBr|HI|He|Ne|Ar|Kr|Xe|Rn)$", re.I)


def is_gas(formula: str) -> bool:
    return bool(_GAS_RE.match(formula.strip()))


@dataclass
class Material:
    """A photocatalyst. Energies are vs vacuum (eV, negative numbers).

    ``fermi_ev=None`` means unknown: the intrinsic (mid-gap) level is assumed and
    ``fermi_estimated`` is True - treat any S-scheme conclusion that depends on it as unverified.

    ``eps_r`` (relative permittivity), ``doping_cm3`` (net carrier density, cm^-3) and
    ``size_nm`` (particle / film thickness) only enter the depletion-width model.
    """
    formula: str
    cb_ev: float
    vb_ev: float
    fermi_ev: Optional[float] = None
    family: str = ""
    source: str = ""
    eps_r: float = 10.0
    doping_cm3: float = 1e17
    size_nm: float = 100.0
    # qualitative 1-5 expert scores used by the practicality ranking (edit them in materials.csv):
    cost: float = 3.0        # 1 = very cheap / abundant ... 5 = precious or scarce (In, Ta, Ag, Ga, ...)
    toxicity: float = 3.0    # 1 = benign ... 5 = severe (Cd, Pb, Hg, As)
    stability: float = 3.0   # 1 = photocorrodes / dissolves in water ... 5 = robust in water under light
    #: typical majority carrier from the literature: "n", "p", "amb" (ambipolar / depends on preparation) or "" (not known).
    #: When empty the type is inferred from the Fermi-level position (see ``carrier_type``).
    carrier: str = ""
    #: how the band edges are known: "experimental" (measured: UPS / XPS / flat-band potential, cited in ``source``),
    #: "calculated" (DFT / theory), "estimated" (empirical rule such as the Mulliken scale) or "" = seed value, unverified.
    evidence: str = ""
    #: reported spread of the band edges (eV vs vacuum, ``*_min_ev`` <= value <= ``*_max_ev``), taken from several papers
    #: or methods. ``None`` = no range known: the robustness test then uses a Gaussian error around the stored value.
    cb_min_ev: Optional[float] = None
    cb_max_ev: Optional[float] = None
    vb_min_ev: Optional[float] = None
    vb_max_ev: Optional[float] = None
    #: how the range was obtained (method, pH, reference electrode) and the paper(s) behind it (DOI).
    range_method: str = ""
    doi: str = ""

    @property
    def has_range(self) -> bool:
        """True when both band edges carry a reported range."""
        return None not in (self.cb_min_ev, self.cb_max_ev, self.vb_min_ev, self.vb_max_ev)

    @property
    def cb_range_rhe(self) -> Optional[Tuple[float, float]]:
        """CB range as (lowest, highest) V vs RHE, or None."""
        if self.cb_min_ev is None or self.cb_max_ev is None:
            return None
        return (E_VACUUM_NHE - self.cb_max_ev, E_VACUUM_NHE - self.cb_min_ev)

    @property
    def vb_range_rhe(self) -> Optional[Tuple[float, float]]:
        if self.vb_min_ev is None or self.vb_max_ev is None:
            return None
        return (E_VACUUM_NHE - self.vb_max_ev, E_VACUUM_NHE - self.vb_min_ev)

    @property
    def evidence_class(self) -> str:
        """experimental | calculated | estimated | unverified. Materials fetched online are always 'estimated'."""
        e = (self.evidence or "").strip().lower()
        if e in ("experimental", "calculated", "estimated"):
            return e
        return "estimated" if self.family == "fetched" else "unverified"

    @property
    def gap(self) -> float:
        return abs(self.cb_ev - self.vb_ev)

    @property
    def group(self) -> str:
        """Chemical identity without polymorph / morphology tags ('TiO2 (rutile)' -> 'TiO2',
        'g-C3N4/rGO' and 'CN-rich C3N4' -> 'C3N4'). Two variants of one material are not a heterojunction."""
        f = re.sub(r"\s*\(.*?\)", "", self.formula)
        return f.replace("/rGO", "").replace("CN-rich ", "").replace("g-", "").strip()

    @property
    def fermi_estimated(self) -> bool:
        return self.fermi_ev is None

    @property
    def ef_fraction(self) -> float:
        """Position of E_F in the gap: 0 = at the VB, 0.5 = mid-gap, 1 = at the CB."""
        g = self.cb_ev - self.vb_ev
        return (self.ef_ev - self.vb_ev) / g if g else 0.5

    @property
    def ef_type(self) -> str:
        """Type implied by the stored Fermi level: n (upper 40 % of the gap), p (lower 40 %), else intrinsic;
        'unknown' when E_F is only the mid-gap guess."""
        if self.fermi_estimated:
            return "unknown"
        f = self.ef_fraction
        return "n" if f >= 0.6 else "p" if f <= 0.4 else "intrinsic"

    @property
    def carrier_type(self) -> str:
        """Majority-carrier type used in the tables: the literature value when known, otherwise implied by E_F."""
        c = (self.carrier or "").strip().lower()
        if c in ("n", "p", "amb"):
            return c
        return self.ef_type if self.ef_type in ("n", "p") else "?"

    @property
    def carrier_source(self) -> str:
        c = (self.carrier or "").strip().lower()
        if c in ("n", "p", "amb"):
            return "literature (typical)"
        return "inferred from E_F" if self.ef_type in ("n", "p") else "not known"

    @property
    def type_conflict(self) -> bool:
        """True when the literature type (n or p) contradicts the stored Fermi level (p-type with E_F in the upper
        half of the gap, or n-type with E_F in the lower half). Such data make S-scheme verdicts unreliable."""
        c = (self.carrier or "").strip().lower()
        return c in ("n", "p") and self.ef_type in ("n", "p") and c != self.ef_type

    @property
    def ef_ev(self) -> float:
        return self.fermi_ev if self.fermi_ev is not None else (self.cb_ev + self.vb_ev) / 2.0

    # V vs RHE (band-edge positions of H+-coupled oxides keep the same RHE value at any pH)
    @property
    def cb_rhe(self) -> float:
        return E_VACUUM_NHE - self.cb_ev

    @property
    def vb_rhe(self) -> float:
        return E_VACUUM_NHE - self.vb_ev

    @property
    def fermi_rhe(self) -> float:
        return E_VACUUM_NHE - self.ef_ev

    @property
    def work_function(self) -> float:
        return -self.ef_ev

    def validate(self) -> List[str]:
        """Physical-consistency warnings (empty list = fine)."""
        w = []
        if self.cb_ev <= self.vb_ev:
            w.append("CB is not above VB (cb_ev must be less negative than vb_ev)")
        if self.fermi_ev is not None and not (self.vb_ev - 0.3 <= self.fermi_ev <= self.cb_ev + 0.3):
            w.append("Fermi level lies >0.3 eV outside the band gap (degenerate, or wrong reference?)")
        if self.cb_ev > -1.0 or self.vb_ev < -9.5:
            w.append("band edges outside the usual -1 ... -9.5 eV window (wide-gap p-type oxides such as NiO reach about -1.5 eV); check the vacuum reference")
        for name, lo, hi, v in (("CB", self.cb_min_ev, self.cb_max_ev, self.cb_ev), ("VB", self.vb_min_ev, self.vb_max_ev, self.vb_ev)):
            if (lo is None) != (hi is None):
                w.append(f"{name} range needs both a minimum and a maximum")
            elif lo is not None and not (lo <= v <= hi):
                w.append(f"{name} value {v} eV lies outside its own range [{lo}, {hi}]")
        if self.has_range and self.cb_max_ev <= self.vb_min_ev:
            w.append("the CB range lies entirely below the VB range")
        return w


def junction_type(types) -> str:
    """'p-n', 'n-n', 'p-p' ... from the carrier types of the members; chains give e.g. 'n-n-p'.
    Members that are ambipolar or unknown are written 'amb' / '?'."""
    t = [str(x) for x in types]
    if len(t) == 2 and set(t) == {"n", "p"}:
        return "p-n"
    return "-".join(t)


def types_table(db) -> pd.DataFrame:
    """One row per material: assigned type, where it comes from, what the Fermi level implies, and whether they conflict."""
    rows = []
    for m in db._m.values():
        rows.append({"Material": m.formula, "Family": m.family, "Type": m.carrier_type, "Type source": m.carrier_source,
                     "E_F position (% gap from VB)": "guessed" if m.fermi_estimated else round(100 * m.ef_fraction),
                     "Type implied by E_F": m.ef_type, "Conflict": "YES" if m.type_conflict else "",
                     "Gap (eV)": round(m.gap, 2), "CB (V)": round(m.cb_rhe, 2), "VB (V)": round(m.vb_rhe, 2),
                     "E_F (V)": round(m.fermi_rhe, 2), "Evidence": m.evidence_class})
    return pd.DataFrame(rows)


def _clean(v, default):
    return default if v is None or pd.isna(v) else v


def _opt(v) -> Optional[float]:
    """Optional number from a CSV cell: empty / non-numeric -> None."""
    try:
        return None if v is None or pd.isna(v) or str(v).strip() == "" else float(v)
    except (TypeError, ValueError):
        return None


class MaterialDatabase:
    def __init__(self, load_builtins: bool = True):
        self._m: Dict[str, Material] = {}
        if load_builtins:
            self.load_builtins()

    # -- container behaviour -------------------------------------------------
    @property
    def materials(self) -> Dict[str, Material]:
        return self._m

    def __len__(self) -> int:
        return len(self._m)

    @property
    def count(self) -> int:
        return len(self._m)

    def __getitem__(self, formula: str) -> Material:
        return self._m[formula]

    def get(self, formula: str) -> Optional[Material]:
        return self._m.get(formula)

    def __contains__(self, formula: str) -> bool:
        return formula in self._m

    # -- loading -------------------------------------------------------------
    def load_builtins(self) -> int:
        res = resources.files("heterojunction_designer.data").joinpath("materials.csv")
        with res.open("r", encoding="utf-8") as fh:
            df = pd.read_csv(fh)
        return self._ingest(df)

    def reset_to_builtins(self, include_saved: bool = False) -> None:
        self._m.clear()
        self.load_builtins()
        if include_saved:
            self.load_saved()

    def load_saved(self) -> int:
        """Add the materials saved by earlier online fetches (see ``store``); curated entries are
        never overwritten. Returns how many were added."""
        from . import store
        try:
            df = store.load_all_saved()
        except Exception:  # noqa: BLE001 - a damaged store must never block start-up
            return 0
        return self._ingest(df) if len(df) else 0

    def _ingest(self, df: pd.DataFrame, overwrite: bool = False) -> int:
        added = 0
        for _, r in df.iterrows():
            f = str(r["formula"]).strip()
            if not f or is_gas(f) or (f in self._m and not overwrite):
                continue
            fe = _clean(r.get("fermi_ev", None), None)
            self._m[f] = Material(
                f, float(r["cb_ev"]), float(r["vb_ev"]),
                None if fe is None else float(fe),
                family=str(_clean(r.get("family", ""), "")),
                source=str(_clean(r.get("source", ""), "")),
                eps_r=float(_clean(r.get("eps_r", None), 10.0)),
                doping_cm3=float(_clean(r.get("doping_cm3", None), 1e17)),
                size_nm=float(_clean(r.get("size_nm", None), 100.0)),
                cost=float(_clean(r.get("cost", None), 3.0)),
                toxicity=float(_clean(r.get("toxicity", None), 3.0)),
                stability=float(_clean(r.get("stability", None), 3.0)),
                carrier=str(_clean(r.get("carrier", ""), "")).strip().lower(),
                evidence=str(_clean(r.get("evidence", ""), "")).strip().lower(),
                cb_min_ev=_opt(r.get("cb_min_ev", None)), cb_max_ev=_opt(r.get("cb_max_ev", None)),
                vb_min_ev=_opt(r.get("vb_min_ev", None)), vb_max_ev=_opt(r.get("vb_max_ev", None)),
                range_method=str(_clean(r.get("range_method", ""), "")).strip(),
                doi=str(_clean(r.get("doi", ""), "")).strip())
            added += 1
        return added

    def add(self, material: Material, overwrite: bool = False) -> bool:
        if is_gas(material.formula) or (material.formula in self._m and not overwrite):
            return False
        for msg in material.validate():
            warnings.warn(f"{material.formula}: {msg}", stacklevel=2)
        self._m[material.formula] = material
        return True

    def add_manual(self, f: str, cb: float, vb: float, fe: Optional[float] = None, **kw) -> bool:
        return self.add(Material(f, cb, vb, fe, **kw))

    def load_csv(self, path, filter_unreal: bool = True) -> Tuple[str, int, int]:
        """Load a CSV in this package's schema (formula,cb_ev,vb_ev[,fermi_ev,family,source,
        eps_r,doping_cm3,size_nm]) or the legacy 'Base/Partner ... CB ... eV vac' pair layout."""
        try:
            df = pd.read_csv(path)
        except Exception as e:  # noqa: BLE001
            return f"Error: {e}", 0, 0
        added = skipped = 0
        if {"formula", "cb_ev", "vb_ev"} <= set(df.columns):
            if filter_unreal:
                bad = df["cb_ev"] >= 0
                skipped += int(bad.sum())
                df = df[~bad]
            before = len(self._m)
            self._ingest(df)
            added = len(self._m) - before
            return f"Added {added}, skipped {skipped}", added, skipped
        for fc in ("Partner", "Base"):
            if fc not in df.columns:
                continue
            cc = vc = fec = None
            for c in df.columns:
                cl = c.lower()
                if fc in c and "CB" in c and "eV" in c and "vac" in cl:
                    cc = c
                if fc in c and "VB" in c and "eV" in c and "vac" in cl:
                    vc = c
                if fc in c and "fermi" in cl and "eV" in c:
                    fec = c
            if not cc or not vc:
                continue
            for _, row in df.iterrows():
                f = str(row[fc]).strip()
                if not f or is_gas(f) or f in self._m:
                    continue
                try:
                    cb, vb = float(row[cc]), float(row[vc])
                    fe = float(row[fec]) if fec and pd.notna(row.get(fec)) else None
                except (TypeError, ValueError):
                    continue
                if filter_unreal and cb >= 0:
                    skipped += 1
                    continue
                self._m[f] = Material(f, cb, vb, fe, source=f"imported from {path}")
                added += 1
        return f"Added {added}, skipped {skipped}", added, skipped

    def fetch_from_mp(self, api_key: str, **kw) -> Tuple[str, int, int]:
        """Kept for backwards compatibility; see ``heterojunction_designer.fetch`` (edges are
        *estimated* from composition + gap because MP band edges are not vacuum-aligned)."""
        from .fetch import fetch_into
        msg, added = fetch_into(self, "materials_project", key=api_key, **kw)
        return msg, added, 0

    # -- views ---------------------------------------------------------------
    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame([{
            "formula": m.formula, "cb_ev": m.cb_ev, "vb_ev": m.vb_ev, "fermi_ev": m.fermi_ev, "type": m.carrier_type,
            "gap_ev": round(m.gap, 3), "family": m.family, "eps_r": m.eps_r,
            "doping_cm3": m.doping_cm3, "size_nm": m.size_nm, "cost": m.cost,
            "toxicity": m.toxicity, "stability": m.stability, "evidence": m.evidence_class, "source": m.source,
            "cb_min_ev": m.cb_min_ev, "cb_max_ev": m.cb_max_ev, "vb_min_ev": m.vb_min_ev, "vb_max_ev": m.vb_max_ev,
            "range_method": m.range_method, "doi": m.doi}
            for m in self._m.values()])

    def usable(self, min_gap: float = 0.5, max_gap: float = 5.0) -> List[Material]:
        return [m for m in self._m.values() if min_gap <= m.gap <= max_gap]

    def validate_all(self) -> Dict[str, List[str]]:
        out = {}
        for f, m in self._m.items():
            w = m.validate()
            if w:
                out[f] = w
        return out
