import pandas as pd
import streamlit as st

from heterojunction_designer.plotting import plot_design
from heterojunction_designer.targets import APP_NAMES

import design as D
from webdata import database, material_names

KEEP = "session"
OWN, NONE = "My own material", "(none)"
FIELDS = [("cb", "Conduction band", "energy"), ("vb", "Valence band", "energy"), ("gap", "Band gap (eV)", "gap"),
          ("ef", "Fermi level", "energy"), ("size", "Particle size (nm)", "size"), ("doping", "Carrier density (cm⁻³)", "doping")]
# symmetric about -2.22, the point that the unit conversion leaves unchanged, so that no typed value is dropped by it
ENERGY_RANGE = (-20.22, 15.78)


def clear_entries(ident):
    for field, *_ in FIELDS:
        st.session_state[f"v|{ident}|{field}"] = None


def convert_entries():
    """Keep what the visitor typed meaning the same thing when the energy unit changes."""
    for key in list(st.session_state):
        parts = str(key).split("|")
        if len(parts) == 3 and parts[0] == "v" and parts[2] in ("cb", "vb", "ef") and st.session_state[key] is not None:
            st.session_state[key] = round(D.convert(float(st.session_state[key]), D.RHE), 4)


db = database()
names = material_names()

st.title("Check my design")
st.caption("Choose two or three materials, enter what you measured, and see whether the design passes the screening rules. "
           "A pass is a reason to do the experiment, not evidence that the junction works.")

for key, value in (("m1", "g-C3N4"), ("m2", "WO3"), ("m3", NONE), ("d_reaction", "water splitting"), ("mech", D.AUTO),
                   ("unit", D.VACUUM), ("ph", 7.0)):
    st.session_state.setdefault(key, value)

with st.sidebar:
    chosen = [st.selectbox("First material", [OWN] + names, key="m1", persist_state=KEEP),
              st.selectbox("Second material", [OWN] + names, key="m2", persist_state=KEEP),
              st.selectbox("Third material (optional)", [NONE, OWN] + names, key="m3", persist_state=KEEP)]
    st.caption("For three materials the order matters: first the reducing one, last the oxidising one.")
    reaction = st.selectbox("Reaction", APP_NAMES, key="d_reaction", persist_state=KEEP)
    choice = st.selectbox("Mechanism", D.SCHEMES, key="mech", persist_state=KEEP)
    unit = st.radio("Energy unit", D.UNITS, key="unit", persist_state=KEEP, on_change=convert_entries,
                    help="V vs RHE = -4.44 - (eV vs vacuum). From Ag/AgCl (saturated KCl): E_RHE = E + 0.197 + 0.059 pH.")
    ph = st.number_input("pH (mechanism report)", 0.0, 14.0, step=0.5, key="ph", persist_state=KEEP)

slots = [(i, name) for i, name in enumerate(chosen, 1) if name != NONE]
listed = [name for _, name in slots if name != OWN]
if len(listed) != len(set(listed)):
    st.error("Choose different materials: a material with itself is not a heterojunction.")
    st.stop()

st.subheader("Your measured values")
st.caption(f"Energies in {unit}. Leave a box empty to keep the stored value, shown in grey; none of the stored values is verified. "
           "Two of conduction band, valence band and gap fix the edges. The Fermi level comes from UPS or a Kelvin probe "
           "(work function Φ means -Φ eV vs vacuum).")
entries = []
for column, (slot, name) in zip(st.columns(len(slots)), slots):
    with column:
        stored = None if name == OWN else db[name]
        ident = f"own{slot}" if stored is None else name
        if stored is None:
            st.session_state.setdefault(f"name|{slot}", f"My material {slot}")
            label = st.text_input("Name of your material", key=f"name|{slot}", max_chars=D.NAME_CHARS, persist_state=KEEP)
            st.caption("The numbers below belong to this column: renaming the material keeps them.")
        else:
            label = name
            st.markdown(f"**{name}**")
        values = {}
        for field, title, kind in FIELDS:
            args = {"key": f"v|{ident}|{field}", "value": None, "persist_state": KEEP}
            if kind == "energy":
                hint = None
                if stored is not None:
                    level = {"cb": stored.cb_ev, "vb": stored.vb_ev, "ef": stored.ef_ev}[field]
                    hint = f"{D.convert(level, unit):.2f}" + (" (guess)" if field == "ef" and stored.fermi_estimated else "")
                args.update(min_value=ENERGY_RANGE[0], max_value=ENERGY_RANGE[1], step=0.01, format="%.2f", placeholder=hint)
            elif kind == "gap":
                args.update(min_value=0.0, max_value=10.0, step=0.01, format="%.2f",
                            placeholder=None if stored is None else f"{stored.gap:.2f}")
            elif kind == "size":
                args.update(min_value=1.0, max_value=1e6, step=1.0, format="%.0f",
                            placeholder=f"{100 if stored is None else stored.size_nm:.0f}")
            else:
                args.update(min_value=1e10, max_value=1e23, step=1e16, format="%.1e",
                            placeholder=f"{1e17 if stored is None else stored.doping_cm3:.1e}")
            values[field] = st.number_input(title, **args)
        st.button("Clear my values", key=f"clear|{slot}", on_click=clear_entries, args=(ident,),
                  disabled=all(v is None for v in values.values()))
        entries.append((label, stored, values))

try:
    members = []
    for label, stored, values in entries:
        given = {k: (D.convert(v, unit) if k in ("cb", "vb", "ef") else v) for k, v in values.items()}
        members.append(D.own_material(label, **given, known=names) if stored is None else D.apply_values(stored, **given))
    if len({m.material.formula for m in members}) != len(members):
        raise ValueError("Two members have the same name: give your material another one")
except ValueError as error:
    st.error(str(error))
    st.stop()

with st.spinner("Checking the design ..."):
    result = D.analyse(members, reaction, choice, ph)

trust, scheme, target = result["trust"], result["scheme"], result["target"]
title = " | ".join(m.formula for m in trust.mats)
st.subheader(f"{title}: {scheme} for {target.name}")
applied = [f"{x.material.formula} ({', '.join(x.typed)})" for x in members if x.typed]
if applied:
    st.info("Your values are used for " + "; ".join(applied) + ".", icon=":material/edit:")
reasons = "\n".join(f"- {r}" for r in result["reasons"])
grade = (f"Trust grade: **{trust.grade}** ({trust.score:.0f} of 100); it stays valid in {trust.p_valid:.0%} of trials "
         "with the data uncertainty.")
if result["verdict"] == "pass":
    st.success(f"Passes the screening rules. {grade}", icon=":material/check_circle:")
elif result["verdict"] == "caution":
    st.warning(f"Passes the band and redox rules, with a reservation:\n\n{reasons}\n\n{grade}", icon=":material/help:")
else:
    st.error(f"Does not pass the screening rules:\n\n{reasons}", icon=":material/cancel:")
if result["scheme_note"]:
    st.info(result["scheme_note"])
for note in result["notes"]:
    st.warning(note)

st.pyplot(plot_design([m.material for m in members], target, scheme, check=result["check"]),
          alt=f"Band diagram of {title} as a {scheme}")

works = result["verdict"] != "fail"
if not works:
    st.caption("No mechanism or protocol is written for a design that does not pass.")
tabs = dict(zip(names_of_tabs := ["Trust report"] + (["Mechanism", "Protocol"] if works else []) + ["Values used"],
                st.tabs(names_of_tabs)))
with tabs["Trust report"]:
    st.code(result["trust_text"], language=None, wrap_lines=True)
if works:
    with tabs["Mechanism"]:
        st.pyplot(result["mechanism"].figure(), alt=f"Charge-transfer pathway of {title}")
        st.code(result["mechanism_text"], language=None, wrap_lines=True)
        st.caption("This score has other weights than the Partner finder's. Commands starting with hjd belong to the desktop program.")
    with tabs["Protocol"]:
        st.caption("A starting point to adapt, not a validated recipe. Some routes use hazardous chemicals (for example HF, NH₃ "
                   "or cadmium compounds): follow your laboratory's safety rules.")
        st.code(result["protocol"], language=None, wrap_lines=True)
        st.download_button("Download protocol (TXT)", result["protocol"], file_name="protocol.txt", mime="text/plain",
                           icon=":material/download:", on_click="ignore")
with tabs["Values used"]:
    by_name = {m.material.formula: m for m in members}
    rows = []
    for m in trust.mats:
        x = by_name[m.formula]
        rows.append({"Material": m.formula, "CB": D.convert(m.cb_ev, unit), "VB": D.convert(m.vb_ev, unit),
                     "Gap (eV)": m.gap, "Fermi level": D.convert(m.ef_ev, unit),
                     "Band edges": x.edges, "Fermi level from": x.ef})
    st.dataframe(pd.DataFrame(rows), hide_index=True, alt="Energy levels used in this check",
                 column_config={c: st.column_config.NumberColumn(format="%.2f") for c in ("CB", "VB", "Gap (eV)", "Fermi level")})
    st.caption(f"Energies in {unit}.")
