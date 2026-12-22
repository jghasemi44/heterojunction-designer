"""Find previous studies on a heterojunction using free bibliographic metadata APIs.

Sources (no API key): OpenAlex (https://api.openalex.org, titles + abstracts + citation counts) and
Crossref (https://api.crossref.org). Optional third source: Google Scholar through the SerpApi service
(``scholar``; needs your own SerpApi key). Google Scholar has no official API and forbids automated
scraping, so the program never scrapes it: it either calls SerpApi with your key or just builds the
Scholar search link (:func:`scholar_url`) for you to open in the browser. Results are merged by DOI and then *checked locally*: a paper
only counts as a report on your junction when its title / abstract mentions every material
(by formula or common name, e.g. ``g-C3N4`` ~ "graphitic carbon nitride"). Keyword search alone
returns many papers about only one component.

Notes
-----
* Absence of hits in the top results is *not* proof that a junction is novel - formulas are written
  in many ways, abstracts can be missing, and only the first ``rows`` hits per source are examined.
  Use ``novelty()`` as a hint and read the literature.
* Crossref/OpenAlex politely ask for a contact address. None is sent unless you pass ``mailto``
  (or set the environment variable ``HJD_MAILTO``).
"""
from __future__ import annotations

import html
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence

import pandas as pd

from . import __version__

_SUB = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")

ALIASES: Dict[str, List[str]] = {
    "TiO2": ["titania", "titanium dioxide", "titanium oxide"], "ZnO": ["zinc oxide"], "CdS": ["cadmium sulfide", "cadmium sulphide"],
    "C3N4": ["carbon nitride", "graphitic carbon nitride", "gcn", "g-cn", "gc3n4"], "Polyaniline": ["polyaniline", "pani"], "Fe2O3": ["hematite", "iron oxide", "alpha-fe2o3"],
    "WO3": ["tungsten oxide", "tungsten trioxide"], "BiVO4": ["bismuth vanadate"], "Bi2WO6": ["bismuth tungstate"],
    "Bi2MoO6": ["bismuth molybdate"], "BiOBr": ["bismuth oxybromide"], "BiOCl": ["bismuth oxychloride"], "BiOI": ["bismuth oxyiodide"],
    "SnO2": ["tin oxide", "stannic oxide"], "MoS2": ["molybdenum disulfide", "molybdenum disulphide"], "WS2": ["tungsten disulfide"],
    "ZnS": ["zinc sulfide", "zinc sulphide"], "ZnSe": ["zinc selenide"], "CdSe": ["cadmium selenide"], "CdTe": ["cadmium telluride"],
    "SrTiO3": ["strontium titanate"], "BaTiO3": ["barium titanate"], "ZnFe2O4": ["zinc ferrite"], "CuO": ["copper oxide", "cupric oxide"],
    "Cu2O": ["cuprous oxide", "copper(i) oxide"], "Ag3PO4": ["silver phosphate"], "Nb2O5": ["niobium pentoxide", "niobium oxide"],
    "Ta3N5": ["tantalum nitride"], "ZnIn2S4": ["zinc indium sulfide", "znins"], "In2S3": ["indium sulfide"], "SnS2": ["tin disulfide"],
    "CeO2": ["ceria", "cerium oxide"], "In2O3": ["indium oxide"], "Co3O4": ["cobalt oxide"], "NiO": ["nickel oxide"],
    "MnO2": ["manganese dioxide", "manganese oxide"], "V2O5": ["vanadium pentoxide"], "ZrO2": ["zirconia", "zirconium oxide"],
    "Ga2O3": ["gallium oxide"], "GaN": ["gallium nitride"], "CsPbBr3": ["cesium lead bromide"], "Bi2S3": ["bismuth sulfide"],
    "Sb2S3": ["antimony sulfide"], "Black phosphorus": ["black phosphorus", "phosphorene"], "Ti3C2Tx": ["mxene", "ti3c2"],
}

TARGET_TERMS = {"water splitting": "water splitting hydrogen", "H₂ evolution": "hydrogen evolution", "H₂O₂": "H2O2 production",
                "pollutant": "degradation pollutant", "Cr(VI)": "Cr(VI) reduction", "CO₂": "CO2 reduction",
                "N₂": "nitrogen fixation ammonia"}


def search_name(formula: str) -> str:
    """'TiO2 (rutile)' -> 'TiO2'; 'g-C3N4/rGO' -> 'C3N4' (polymorph / morphology tags removed)."""
    f = re.sub(r"\s*\(.*?\)", "", formula)
    return f.replace("/rGO", "").replace("CN-rich ", "").replace("g-", "").strip()


def _norm(text: str) -> str:
    t = html.unescape(re.sub(r"<[^>]+>", "", text or "")).translate(_SUB)
    return re.sub(r"\s+", " ", t).lower()


def _patterns(formula: str) -> List[re.Pattern]:
    base = search_name(formula)
    names = [base] + ALIASES.get(base, [])
    pats = []
    for n in names:
        n = _norm(n)
        # allow "ZnIn2S4" to also match "ZnIn 2 S 4"; formulas must not sit inside a longer token
        pats.append(re.compile(r"(?<![a-z0-9])" + re.escape(n).replace(r"\ ", r"[\s-]?") + r"(?![a-z0-9])"))
    return pats


def count_matches(text: str, formulas: Sequence[str]) -> int:
    t = _norm(text)
    return sum(1 for f in formulas if any(p.search(t) for p in _patterns(f)))


def _doi(d: Optional[str]) -> str:
    return re.sub(r"^https?://(dx\.)?doi\.org/", "", (d or "").strip(), flags=re.I).lower()


@dataclass
class Paper:
    title: str
    authors: str = ""
    year: Optional[int] = None
    journal: str = ""
    doi: str = ""
    cited_by: int = 0
    abstract: str = ""
    sources: List[str] = field(default_factory=list)
    n_match: int = 0
    n_total: int = 0
    link: str = ""

    @property
    def url(self) -> str:
        return f"https://doi.org/{self.doi}" if self.doi else self.link

    @property
    def is_review(self) -> bool:
        return bool(re.search(r"(?<![a-z])(review|progress|perspective|advances|overview|roadmap)(?![a-z])", self.title, re.I))

    @property
    def match(self) -> str:
        return "all" if self.n_total and self.n_match == self.n_total else f"{self.n_match}/{self.n_total}"

    def bibtex(self) -> str:
        key = re.sub(r"\W+", "", (self.authors.split(",")[0].split()[-1] if self.authors else "anon")) + str(self.year or "nd")
        authors = self.authors.replace(" et al.", " and others").replace(", ", " and ")
        f = [f"  title = {{{self.title}}}", f"  author = {{{authors}}}"]
        if self.journal:
            f.append(f"  journal = {{{self.journal}}}")
        if self.year:
            f.append(f"  year = {{{self.year}}}")
        if self.doi:
            f.append(f"  doi = {{{self.doi}}}")
        return "@article{" + key + ",\n" + ",\n".join(f) + "\n}"


@dataclass
class LitResult:
    materials: List[str]
    papers: List[Paper] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    query: str = ""
    scholar: str = ""          # Google Scholar search link for the same query (open in a browser)

    @property
    def exact(self) -> List[Paper]:
        return [p for p in self.papers if p.n_total and p.n_match == p.n_total]


# ------------------------------------------------------------------------------------ HTTP
def _get_json(url: str, mailto: Optional[str], timeout: int) -> dict:
    ua = f"heterojunction-designer/{__version__}" + (f" (mailto:{mailto})" if mailto else "")
    req = urllib.request.Request(url, headers={"User-Agent": ua, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def _abstract_from_index(inv: Optional[dict]) -> str:
    if not inv:
        return ""
    words: Dict[int, str] = {}
    for w, pos in inv.items():
        for p in pos:
            words[p] = w
    return " ".join(words[i] for i in sorted(words))


def _short_authors(names: List[str]) -> str:
    return ", ".join(names[:3]) + (" et al." if len(names) > 3 else "")


def search_openalex(query: str, rows: int = 25, mailto: Optional[str] = None, timeout: int = 30,
                    since: Optional[int] = None) -> List[Paper]:
    p = {"search": query, "per-page": min(rows, 100),
         "select": "id,doi,title,publication_year,cited_by_count,primary_location,authorships,abstract_inverted_index,type"}
    if since:
        p["filter"] = f"from_publication_date:{since}-01-01"
    if mailto:
        p["mailto"] = mailto
    out = []
    for w in _get_json("https://api.openalex.org/works?" + urllib.parse.urlencode(p), mailto, timeout).get("results", []):
        loc = w.get("primary_location") or {}
        out.append(Paper(
            title=w.get("title") or "", year=w.get("publication_year"), doi=_doi(w.get("doi")),
            journal=((loc.get("source") or {}).get("display_name") or ""), cited_by=int(w.get("cited_by_count") or 0),
            authors=_short_authors([(a.get("author") or {}).get("display_name", "") for a in w.get("authorships", [])]),
            abstract=_abstract_from_index(w.get("abstract_inverted_index")), sources=["OpenAlex"]))
    return out


def search_crossref(query: str, rows: int = 25, mailto: Optional[str] = None, timeout: int = 30,
                    since: Optional[int] = None) -> List[Paper]:
    p = {"query.bibliographic": query, "rows": min(rows, 100),
         "select": "DOI,title,author,issued,container-title,is-referenced-by-count,abstract,type"}
    if since:
        p["filter"] = f"from-pub-date:{since}"
    if mailto:
        p["mailto"] = mailto
    out = []
    for it in _get_json("https://api.crossref.org/works?" + urllib.parse.urlencode(p), mailto, timeout).get("message", {}).get("items", []):
        doi = _doi(it.get("DOI"))
        title = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", (it.get("title") or [""])[0]))).strip()
        year = ((it.get("issued") or {}).get("date-parts") or [[None]])[0][0]
        if re.search(r"\.s\d+$", doi) or not title or year is None:      # supplementary files / empty records
            continue
        au = [f"{a.get('given', '')} {a.get('family', '')}".strip() for a in it.get("author", [])]
        out.append(Paper(title=title, authors=_short_authors(au), year=year, doi=doi,
                         journal=(it.get("container-title") or [""])[0], cited_by=int(it.get("is-referenced-by-count") or 0),
                         abstract=_norm(it.get("abstract", "")), sources=["Crossref"]))
    return out


def scholar_url(query: str, since: Optional[int] = None) -> str:
    """Link to the Google Scholar search for ``query`` (open it in a browser; nothing is fetched)."""
    p = {"q": query, "hl": "en"}
    if since:
        p["as_ylo"] = str(since)
    return "https://scholar.google.com/scholar?" + urllib.parse.urlencode(p)


def search_scholar(query: str, rows: int = 20, mailto: Optional[str] = None, timeout: int = 30,
                   since: Optional[int] = None, api_key: Optional[str] = None) -> List[Paper]:
    """Google Scholar results through SerpApi (https://serpapi.com, engine google_scholar). Needs ``api_key`` or the
    environment variable SERPAPI_KEY. Scholar gives title, a short snippet, the authors / journal / year line and the
    'cited by' count, but no DOI; papers are merged with the other sources by title."""
    key = api_key or os.environ.get("SERPAPI_KEY")
    if not key:
        raise ValueError("Google Scholar needs a SerpApi key (option --serpapi-key or environment variable SERPAPI_KEY)")
    p = {"engine": "google_scholar", "q": query, "num": min(max(rows, 1), 20), "hl": "en", "api_key": key}
    if since:
        p["as_ylo"] = since
    data = _get_json("https://serpapi.com/search.json?" + urllib.parse.urlencode(p), None, timeout)
    if data.get("error"):
        raise ValueError(f"SerpApi: {data['error']}")
    out = []
    for r in data.get("organic_results", []):
        info = r.get("publication_info") or {}
        summary = info.get("summary", "")
        m = re.search(r"\b(19|20)\d\d\b", summary)
        parts = [x.strip() for x in summary.split(" - ")]
        journal = re.sub(r",?\s*(19|20)\d\d\s*$", "", parts[1]).strip() if len(parts) > 1 else ""
        names = [a.get("name", "") for a in info.get("authors", [])] or ([parts[0]] if parts and parts[0] else [])
        title = re.sub(r"^\[[A-Z]+\]\s*", "", r.get("title", ""))
        out.append(Paper(title=title, authors=_short_authors(names), year=int(m.group(0)) if m else None, journal=journal,
                         cited_by=int(((r.get("inline_links") or {}).get("cited_by") or {}).get("total") or 0),
                         abstract=r.get("snippet", ""), sources=["Google Scholar"], link=r.get("link", "")))
    return out


SOURCES = {"openalex": search_openalex, "crossref": search_crossref, "scholar": search_scholar}


# ------------------------------------------------------------------------------------ public API
def build_query(materials: Sequence[str], target: Optional[str] = None,
                extra: str = "heterojunction photocatalyst") -> str:
    names = [search_name(m) for m in materials]
    t = ""
    if target:
        t = next((v for k, v in TARGET_TERMS.items() if k in target), "")
    return " ".join(names + [extra, t]).strip()


def search_literature(materials: Sequence[str], target: Optional[str] = None, *,
                      sources: Iterable[str] = ("openalex", "crossref"), rows: int = 30, require_all: bool = False,
                      mailto: Optional[str] = None, since: Optional[int] = None, timeout: int = 30,
                      serpapi_key: Optional[str] = None) -> LitResult:
    """Papers about the junction made of ``materials`` (formulas, any order), best match first.

    ``require_all`` keeps only papers whose title/abstract mention every material."""
    mailto = mailto or os.environ.get("HJD_MAILTO") or None
    res = LitResult(list(materials), query=build_query(materials, target))
    merged: Dict[str, Paper] = {}
    by_title: Dict[str, str] = {}
    for src in sources:
        try:
            if src == "scholar":
                papers = search_scholar(res.query, min(rows, 20), mailto, timeout, since, serpapi_key)
            else:
                papers = SOURCES[src](res.query, rows, mailto, timeout, since)
        except (urllib.error.URLError, TimeoutError, ValueError, KeyError) as e:
            res.notes.append(f"{src}: {type(e).__name__}: {e}")
            continue
        for p in papers:
            tkey = re.sub(r"\W+", "", _norm(p.title))
            if p.title.rstrip().endswith(("...", "\u2026")):          # Scholar truncates long titles
                stem = tkey.rstrip(".")
                tkey = next((t for t in by_title if t.startswith(stem)), tkey) if stem else tkey
            key = p.doi or by_title.get(tkey) or tkey
            if p.doi and tkey in by_title and by_title[tkey] != p.doi and by_title[tkey] in merged and not merged[by_title[tkey]].doi:
                old = merged.pop(by_title[tkey])                          # a DOI-less (Scholar) record gets the DOI
                old.doi = p.doi
                merged[key] = old
            if key in merged:
                q = merged[key]
                q.sources = sorted(set(q.sources) | set(p.sources))
                q.abstract = q.abstract if len(q.abstract) >= len(p.abstract) else p.abstract
                q.cited_by = max(q.cited_by, p.cited_by)
                q.journal = q.journal or p.journal
                q.link = q.link or p.link
                q.doi = q.doi or p.doi
            else:
                merged[key] = p
            by_title.setdefault(tkey, key)
    res.scholar = scholar_url(res.query, since)
    for p in merged.values():
        p.n_total = len(materials)
        p.n_match = count_matches(p.title + " " + p.abstract, materials)
    papers = [p for p in merged.values() if p.n_match >= (len(materials) if require_all else 1)]
    papers.sort(key=lambda p: (-p.n_match, -p.cited_by, -(p.year or 0)))
    res.papers = papers
    return res


def novelty(res: LitResult) -> str:
    """Human-readable hint, deliberately cautious."""
    n = len(res.exact)
    if n == 0:
        return (f"no paper in the top results mentions all of {' + '.join(res.materials)} (possible gap, but check names/synonyms "
                "and search manually)")
    best = max(res.exact, key=lambda p: p.cited_by)
    return f"{n} paper(s) already report this combination; most cited: {best.title[:80]} ({best.year}, {best.cited_by} citations)"


def to_frame(results: Iterable[LitResult]) -> pd.DataFrame:
    rows = []
    for r in results:
        for p in r.papers:
            rows.append({"Design": " | ".join(r.materials), "Match": p.match, "Year": p.year, "Cited by": p.cited_by,
                         "Type": "review" if p.is_review else "article", "Title": p.title, "Authors": p.authors, "Journal": p.journal, "DOI": p.doi, "URL": p.url,
                         "Sources": "+".join(p.sources)})
    return pd.DataFrame(rows)


def to_bibtex(results: Iterable[LitResult], only_exact: bool = False) -> str:
    seen, out = set(), []
    for r in results:
        for p in (r.exact if only_exact else r.papers):
            k = p.doi or p.title
            if k not in seen:
                seen.add(k)
                out.append(p.bibtex())
    return "\n\n".join(out) + "\n"


def search_many(designs: Sequence[Sequence[str]], target: Optional[str] = None, *, pause: float = 0.4,
                progress=None, **kw) -> List[LitResult]:
    """Search several designs politely (short pause between requests)."""
    out = []
    for i, d in enumerate(designs):
        out.append(search_literature(d, target, **kw))
        if progress:
            progress(i + 1, len(designs))
        if i < len(designs) - 1:
            time.sleep(pause)
    return out
