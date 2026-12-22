"""Find the best heterojunction for *your* conditions.

You describe the situation - reaction, light, how many components, toxicity / cost / stability limits,
materials you must use, have in the lab or want to avoid, chemical elements to exclude, priorities - and
:func:`find_best` returns one ranked table of single, double (and triple) junctions that

1. are thermodynamically valid for the reaction (see :mod:`screening`),
2. satisfy every condition, and
3. are ranked by the practical score of :mod:`practicality` (light, cost, toxicity, stability, redox
   headroom, LSPR) re-weighted by your *priority profile* and by the Monte-Carlo probability that the design
   survives the scatter of literature band edges / Fermi levels.

If no design satisfies all conditions the result says which single condition, once relaxed, would give
results (and shows the best design it would then find).
"""
from __future__ import annotations

import difflib
import json
from dataclasses import asdict, dataclass, field, fields, replace
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import pandas as pd

from .fetch import parse_formula
from .materials import Material, MaterialDatabase
from .practicality import WEIGHTS, best_designs
from .screening import SCHEMES
from .targets import ApplicationTarget, custom_target, resolve_target

KINDS = {2: "single", 3: "double", 4: "triple"}

#: weights of the practical score (keys as in ``practicality.WEIGHTS``); they are normalised by the score.
PROFILES: Dict[str, Dict[str, float]] = {
    "Balanced": dict(WEIGHTS),
    "Maximum activity (light and redox headroom first)": dict(light=0.40, cost=0.05, tox=0.10, stab=0.15, margin=0.25, lspr=0.05),
    "Lowest cost": dict(light=0.20, cost=0.40, tox=0.15, stab=0.15, margin=0.05, lspr=0.05),
    "Safest / greenest": dict(light=0.15, cost=0.15, tox=0.40, stab=0.25, margin=0.05, lspr=0.00),
    "Longest-lived (photostable)": dict(light=0.15, cost=0.10, tox=0.20, stab=0.40, margin=0.10, lspr=0.05),
}

#: illumination presets -> minimum absorption edge (nm) that the design must reach (its narrowest-gap member)
LIGHT_PRESETS: Dict[str, float] = {
    "Any light (UV lamp or sunlight)": 0.0,
    "Visible-light driven (edge >= 420 nm)": 420.0,
    "Extended visible (edge >= 500 nm)": 500.0,
    "Solar-optimised (edge >= 600 nm)": 600.0,
}

_ELEMENTS = set("H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb "
                "Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au "
                "Hg Tl Pb Bi".split())
#: materials whose short names are not chemical formulas
ELEMENT_OVERRIDES: Dict[str, set] = {
    "Black phosphorus": {"P"}, "MAPbI3": {"C", "N", "H", "Pb", "I"}, "FAPbI3": {"C", "N", "H", "Pb", "I"},
    "P3HT": {"C", "H", "S"}, "MEH-PPV": {"C", "H", "O"}, "Polyaniline": {"C", "H", "N"}, "PEDOT:PSS": {"C", "H", "O", "S"},
    "PTB7": {"C", "H", "O", "S", "F"}, "PCBM": {"C", "H", "O"},
}


def elements_of(m: Material) -> set:
    """Chemical elements of a material (best effort for polymers / hybrid perovskites)."""
    if m.group in ELEMENT_OVERRIDES:
        return set(ELEMENT_OVERRIDES[m.group])
    try:
        return {e for e in parse_formula(m.group) if e in _ELEMENTS}
    except Exception:  # noqa: BLE001
        return set()


def resolve_names(db: MaterialDatabase, names: Sequence[str], what: str = "material") -> List[str]:
    """Match formulas case-insensitively against the database; unknown names raise KeyError with suggestions."""
    lower = {f.lower(): f for f in db.materials}
    out, bad = [], []
    for n in names:
        n = n.strip()
        if not n:
            continue
        if n in db.materials:
            out.append(n)
        elif n.lower() in lower:
            out.append(lower[n.lower()])
        else:
            near = difflib.get_close_matches(n, list(db.materials), n=3, cutoff=0.5)
            bad.append(f"{n!r}" + (f" (did you mean {', '.join(near)}?)" if near else ""))
    if bad:
        raise KeyError(f"unknown {what}: " + "; ".join(bad))
    return out


def split_list(text: str) -> List[str]:
    """'ZnO, TiO2 ; BiVO4' -> ['ZnO', 'TiO2', 'BiVO4']"""
    return [t.strip() for t in text.replace(";", ",").split(",") if t.strip()]


@dataclass
class Conditions:
    """Everything the user may want to constrain. Every field has a sensible default."""
    target: object = "water splitting"             # built-in name or an ApplicationTarget
    custom_reduction: Optional[float] = None       # V vs RHE; if either custom value is set, a custom target is built
    custom_oxidation: Optional[float] = None
    sizes: Tuple[int, ...] = (2, 3)                # number of components: 2 = single, 3 = double, 4 = triple junction
    schemes: Tuple[str, ...] = SCHEMES             # allowed mechanisms for pairs (chains are always S-scheme)
    min_edge_nm: float = 0.0                       # design must absorb at least to this wavelength
    max_toxicity: int = 4                          # 1-5 (4 keeps V/Co/Ni, excludes Cd/Pb/Hg/As)
    max_cost: float = 5.0                          # 1-5 per material (5 allows precious / scarce elements)
    min_stability: float = 1.0                     # 1-5 per material (photocorrosion / water stability)
    min_margin: float = 0.0                        # V of headroom above/below the redox levels
    min_p_valid: float = 0.0                       # 0-1, Monte-Carlo probability of staying valid
    must_include: Tuple[str, ...] = ()
    allowed: Tuple[str, ...] = ()                  # if not empty: only these materials (plus must_include)
    exclude: Tuple[str, ...] = ()
    exclude_elements: Tuple[str, ...] = ()
    families: Tuple[str, ...] = ()                 # if not empty: only these material families
    measured_fermi_only: bool = False
    verified_only: bool = False                    # only materials whose band edges are experimental (evidence column)
    use_lspr: bool = True
    profile: str = "Balanced"
    top: int = 10
    n_mc: int = 200

    # ---- helpers
    def resolved_target(self) -> ApplicationTarget:
        if self.custom_reduction is not None or self.custom_oxidation is not None:
            return custom_target("custom target", self.custom_reduction, self.custom_oxidation)
        return resolve_target(self.target) if isinstance(self.target, str) else self.target

    def weights(self) -> Dict[str, float]:
        if self.profile not in PROFILES:
            raise KeyError(f"unknown profile {self.profile!r}; choices: {', '.join(PROFILES)}")
        return PROFILES[self.profile]

    def validate(self) -> None:
        if not self.sizes or any(s not in KINDS for s in self.sizes):
            raise ValueError("sizes must be a non-empty subset of (2, 3, 4)")
        if not self.schemes or any(s not in SCHEMES for s in self.schemes):
            raise ValueError(f"schemes must be a non-empty subset of {SCHEMES}")
        if not 1 <= self.max_toxicity <= 5:
            raise ValueError("max_toxicity must be 1-5")
        if not 1 <= self.max_cost <= 5 or not 1 <= self.min_stability <= 5:
            raise ValueError("max_cost and min_stability must be 1-5")
        if not 0 <= self.min_p_valid <= 1:
            raise ValueError("min_p_valid must be between 0 and 1")
        if self.top < 1:
            raise ValueError("top must be >= 1")
        self.weights()

    def to_dict(self) -> dict:
        d = asdict(self)
        d["target"] = self.target if isinstance(self.target, str) else getattr(self.target, "name", str(self.target))
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in d.items()}

    @classmethod
    def from_dict(cls, d: dict) -> "Conditions":
        names = {f.name for f in fields(cls)}
        kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in d.items() if k in names}
        return cls(**kw)

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2)

    @classmethod
    def load(cls, path: str) -> "Conditions":
        with open(path, encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))

    def describe(self) -> List[str]:
        t = self.resolved_target()
        red = "no requirement" if t.reduction is None else f"CB at or above {t.reduction:+.2f} V vs RHE"
        ox = "no requirement" if t.oxidation is None else f"VB at or below {t.oxidation:+.2f} V vs RHE"
        lines = [f"Reaction: {t.name}  (reduction: {red}; oxidation: {ox})",
                 f"Components: {', '.join(KINDS[s] + f' ({s})' for s in sorted(self.sizes))}; pair mechanisms: {', '.join(self.schemes)}",
                 "Light: " + (f"absorption edge >= {self.min_edge_nm:.0f} nm" if self.min_edge_nm > 0 else "no minimum edge"),
                 f"Material limits: toxicity <= {self.max_toxicity}, cost <= {self.max_cost:g}, stability >= {self.min_stability:g}"
                 + (", measured Fermi levels only" if self.measured_fermi_only else "")
                 + (", experimentally verified band edges only" if self.verified_only else "")]
        if self.min_margin > 0 or self.min_p_valid > 0:
            lines.append(f"Quality: redox headroom >= {self.min_margin:g} V; P(valid) >= {self.min_p_valid:.0%}")
        if self.must_include:
            lines.append("Must contain: " + ", ".join(self.must_include))
        if self.allowed:
            lines.append("Only these materials: " + ", ".join(self.allowed))
        if self.exclude:
            lines.append("Excluded materials: " + ", ".join(self.exclude))
        if self.exclude_elements:
            lines.append("Excluded elements: " + ", ".join(self.exclude_elements))
        if self.families:
            lines.append("Families: " + ", ".join(self.families))
        lines.append(f"Priorities: {self.profile}; LSPR {'considered' if self.use_lspr else 'ignored'}")
        return lines


@dataclass
class AdvisorResult:
    designs: pd.DataFrame
    conditions: Conditions
    target: ApplicationTarget
    n_materials_total: int
    n_materials_used: int
    notes: List[str] = field(default_factory=list)

    @property
    def empty(self) -> bool:
        return self.designs.empty

    def table(self) -> pd.DataFrame:
        """The ranked designs without internal columns."""
        return self.designs[[c for c in self.designs.columns if not c.startswith("_")]]


def material_filter(db: MaterialDatabase, c: Conditions) -> Callable[[Material], bool]:
    """Predicate implementing the material-level conditions (cost, stability, lists, elements, families)."""
    allowed = set(resolve_names(db, c.allowed, "allowed material")) if c.allowed else None
    excluded = set(resolve_names(db, c.exclude, "excluded material")) if c.exclude else set()
    bad_el = {e.strip().capitalize() for e in c.exclude_elements if e.strip()}
    fams = {f.lower() for f in c.families}
    unknown = bad_el - _ELEMENTS
    if unknown:
        raise KeyError(f"unknown element symbol(s): {', '.join(sorted(unknown))}")

    def ok(m: Material) -> bool:
        if m.cost > c.max_cost or m.stability < c.min_stability:
            return False
        if allowed is not None and m.formula not in allowed:
            return False
        if m.formula in excluded:
            return False
        if fams and m.family.lower() not in fams:
            return False
        if c.measured_fermi_only and m.fermi_estimated:
            return False
        if c.verified_only and m.evidence_class != "experimental":
            return False
        return not (bad_el and elements_of(m) & bad_el)
    return ok


def _run(db: MaterialDatabase, c: Conditions, *, robust: bool = True, top: Optional[int] = None,
         progress: Optional[Callable[[str], None]] = None) -> pd.DataFrame:
    tgt = c.resolved_target()
    ok = material_filter(db, c)
    must = tuple(resolve_names(db, c.must_include, "required material"))
    parts = []
    for size in sorted(c.sizes):
        schemes = c.schemes if size == 2 else ("S-scheme",)
        if size > 2 and "S-scheme" not in c.schemes:
            continue
        if progress:
            progress(f"searching {KINDS[size]} junctions ({size} components) ...")
        df = best_designs(db, tgt, KINDS[size], top=top or c.top, max_toxicity=c.max_toxicity, weights=c.weights(),
                          use_lspr=c.use_lspr, schemes=schemes, with_robustness=robust, n_mc=c.n_mc,
                          min_margin=c.min_margin, must_include=must, material_ok=ok,
                          min_edge_nm=c.min_edge_nm, min_p_valid=c.min_p_valid if robust else 0.0)
        if not df.empty:
            df = df.drop(columns=["Rank"])
            df.insert(0, "Components", size)
            parts.append(df)
    if not parts:
        return pd.DataFrame()
    res = pd.concat(parts, ignore_index=True).sort_values("Final score", ascending=False).head(top or c.top)
    res = res.reset_index(drop=True)
    res.insert(0, "Rank", range(1, len(res) + 1))
    return res


def _relaxations(c: Conditions) -> List[Tuple[str, Conditions]]:
    out: List[Tuple[str, Conditions]] = []
    if c.must_include:
        out.append(("the 'must include' list", replace(c, must_include=())))
    if c.allowed:
        out.append(("the 'only these materials' list", replace(c, allowed=())))
    if c.exclude or c.exclude_elements:
        out.append(("the excluded materials / elements", replace(c, exclude=(), exclude_elements=())))
    if c.families:
        out.append(("the family restriction", replace(c, families=())))
    if c.measured_fermi_only:
        out.append(("'measured Fermi levels only'", replace(c, measured_fermi_only=False)))
    if c.verified_only:
        out.append(("'experimentally verified band edges only'", replace(c, verified_only=False)))
    if c.max_toxicity < 5:
        out.append((f"toxicity <= {c.max_toxicity} (allow up to 5: Cd / Pb / Hg compounds)", replace(c, max_toxicity=5)))
    if c.max_cost < 5:
        out.append((f"cost <= {c.max_cost:g} (allow precious / scarce elements)", replace(c, max_cost=5.0)))
    if c.min_stability > 1:
        out.append((f"stability >= {c.min_stability:g}", replace(c, min_stability=1.0)))
    if c.min_edge_nm > 0:
        out.append((f"minimum absorption edge {c.min_edge_nm:.0f} nm", replace(c, min_edge_nm=0.0)))
    if c.min_margin > 0:
        out.append((f"redox headroom >= {c.min_margin:g} V", replace(c, min_margin=0.0)))
    if set(c.schemes) != set(SCHEMES):
        out.append(("the restriction on pair mechanisms", replace(c, schemes=SCHEMES)))
    if c.min_p_valid > 0:
        out.append((f"P(valid) >= {c.min_p_valid:.0%}", replace(c, min_p_valid=0.0)))
    return out


def find_best(db: MaterialDatabase, c: Conditions, *, progress: Optional[Callable[[str], None]] = None) -> AdvisorResult:
    """Rank the best heterojunction systems for the conditions ``c`` (see module docstring)."""
    c.validate()
    tgt = c.resolved_target()
    ok = material_filter(db, c)
    must = resolve_names(db, c.must_include, "required material")
    used = {f for f, m in db.materials.items() if ok(m) and m.toxicity <= c.max_toxicity} | set(must)
    notes: List[str] = []
    if len(used) < 2:
        notes.append(f"Only {len(used)} material(s) pass the material filters - relax the limits or add materials "
                     "(Load CSV / Fetch online).")
        return AdvisorResult(pd.DataFrame(), c, tgt, db.count, len(used), notes)
    if any(s > 2 for s in c.sizes) and "S-scheme" not in c.schemes:
        notes.append("Double / triple junctions are S-scheme chains and were skipped because S-scheme is not allowed.")
    if 4 in c.sizes:
        notes.append("Triple junctions (4 components) were searched too: this is the slowest part (about 15 s).")
    res = _run(db, c, progress=progress)
    if res.empty:
        notes.append("No design satisfies all conditions.")
        if progress:
            progress("nothing found - checking which condition is the bottleneck ...")
        quick = replace(c, sizes=tuple(s for s in c.sizes if s < 4) or c.sizes)
        for what, c2 in _relaxations(quick)[:10]:
            try:
                r2 = _run(db, c2, robust=False, top=1)
            except KeyError:
                continue
            if not r2.empty:
                notes.append(f"Relaxing {what} would give results, e.g. {r2.iloc[0]['Design']} [{r2.iloc[0]['Scheme']}].")
        if len(notes) == 1:
            notes.append("Even without any restriction nothing is valid for this reaction with the current database: "
                         "check the target potentials or add materials.")
    else:
        if len(res) < c.top:
            notes.append(f"Only {len(res)} design(s) satisfy all conditions (you asked for {c.top}).")
        if res["Concerns"].astype(str).str.contains("E_F guessed").any():
            notes.append("Some designs rely on guessed (mid-gap) Fermi levels: verify them with UPS / Kelvin-probe.")
        n_fetched = sum(any(db[n].family == "fetched" for n in names) for names in res["_names"])
        if n_fetched:
            notes.append(f"{n_fetched} design(s) contain materials fetched from online databases: their band EDGES are estimated "
                         "from the database gap (typical error 0.3-0.6 eV, up to ~1.4 eV) - treat them as leads to verify.")
    return AdvisorResult(res, c, tgt, db.count, len(used), notes)


def members_table(db: MaterialDatabase, names: Sequence[str]) -> pd.DataFrame:
    """Band data of the members of one design (V vs RHE) for the detail view."""
    n = len(names)
    labels = ["H (higher bands)", "L (lower bands)"] if n == 2 else ["RP"] + ["BP"] * (n - 2) + ["OP"]
    rows = []
    for lab, nm in zip(labels, names):
        m = db[nm]
        rows.append({"Role": lab, "Material": nm, "CB (V)": round(m.cb_rhe, 2), "VB (V)": round(m.vb_rhe, 2),
                     "Gap (eV)": round(m.gap, 2), "Edge (nm)": round(1239.84 / m.gap), "Ef (V)": round(m.fermi_rhe, 2),
                     "Ef": "guessed" if m.fermi_estimated else "reported",
                     "Type": m.carrier_type, "Type source": m.carrier_source, "Cost": m.cost, "Toxicity": m.toxicity,
                     "Stability": m.stability, "Edges": "ESTIMATED" if m.family == "fetched" else "tabulated", "Evidence": m.evidence_class})
    return pd.DataFrame(rows)
