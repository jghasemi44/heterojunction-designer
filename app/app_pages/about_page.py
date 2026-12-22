from pathlib import Path

import streamlit as st

from webdata import IN_BROWSER, material_names

st.title("About and limits")
st.markdown(f"""
This is a test web version of **Heterojunction Designer**, a screening tool for photocatalyst heterojunctions
(Type-II, S-scheme, Z-scheme and double S-scheme). It holds {len(material_names())} materials with stored band edges and
Fermi levels.

### Read this before using a result
* The ranking is **not validated**. Compared with mechanisms claimed in published abstracts, the Fermi-level rule does no
  better than chance (see the Benchmark page).
* **None of the stored band edges or Fermi levels has been verified.** They are starting values, literature summaries or
  assumptions. Measure them for your own samples: Fermi level (UPS or Kelvin probe), band edges (Mott-Schottky, Tauc plot).
* Show the charge-transfer direction by experiment (for example in-situ irradiated XPS or KPFM) before calling a junction
  an S-scheme.
* Each reaction assumes a fixed typical overpotential; the overpotential of your materials, carrier lifetimes, synthesis
  and defects are not judged.

### Data sources
* Band gaps of CuInSe2, AgInS2, In2Se3, Cu2ZnSnS4, Cu2ZnSnSe4, Zn3P2, BaSnO3, YVO4 and BiPO4: medians computed from a
  filtered selection of the band-gap database of Q. Dong and J. M. Cole, *Auto-generated database of semiconductor band
  gaps using ChemDataExtractor*, Scientific Data 9, 193 (2022), https://doi.org/10.1038/s41597-022-01294-6.
* Reported heterojunction pairs: mined from abstracts in OpenAlex; each row of the Benchmark page links to a paper.

The desktop program has more: screening of all pairs for a reaction, a saved materials database, doping and vacancy analysis,
XRD / XPS simulation and literature search.
""")
if IN_BROWSER:
    st.caption("Calculations run in your browser; nothing you choose is sent to a server by this app.")
here = Path(__file__).resolve()
for licence in (here.parents[1] / "LICENSE.txt", here.parents[2] / "LICENSE"):    # built site, then the repository
    if licence.is_file():
        with st.expander("Licence (MIT)"):
            st.text(licence.read_text(encoding="utf-8"))
        break
