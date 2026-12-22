import streamlit as st

from heterojunction_designer import partners as P
from heterojunction_designer.plotting import plot_design
from heterojunction_designer.targets import APP_NAMES, resolve_target

from webdata import IN_BROWSER, database, material_names, search

ALL = "All reactions"
KEEP = "session"                  # widget values survive a visit to another page
NOT_ON_WEB = "separation"         # needs particle size and doping, which only the desktop program can enter
TABLE = ["Rank", "Partner", "Score", "Water splitting", "Best target", "Best score", "Works for", "Scheme", "Reported", "Warnings"]


def reset_weights():
    for key, value in P.DEFAULT_WEIGHTS.items():
        st.session_state[f"w_{key}"] = int(value)


db = database()
names = material_names()

st.title("Partner finder")
st.caption("Which materials can form a heterojunction with yours, ranked aspect by aspect. The order follows the stored data "
           "and rules; it has not been validated against experiments. Use it to choose what to measure first.")

with st.sidebar:
    with st.form("search"):
        base = st.selectbox("Base material", names, index=names.index("TiO2"), key="base", persist_state=KEEP)
        reaction = st.selectbox("Reaction", [ALL] + APP_NAMES, key="reaction", persist_state=KEEP)
        chosen = st.multiselect("Partners to try (empty = all)", names, key="chosen", persist_state=KEEP)
        triples = st.checkbox("Also three-material chains", key="triples", persist_state=KEEP)
        go = st.form_submit_button("Find heterojunctions", type="primary", width="stretch")
    if IN_BROWSER:
        st.caption("The calculation runs on your own computer, so a search can take a few seconds or more.")
    visible = st.toggle("Hide UV-only designs", value=True, help="Designs in which no member absorbs beyond 420 nm.",
                        key="visible", persist_state=KEEP)
    new_only = st.toggle("Only designs not found in the literature data", key="new_only", persist_state=KEEP)
    with st.expander("Importance of each aspect"):
        weights = {NOT_ON_WEB: 0}
        for key, title, default, meaning in P.ASPECTS:
            if key == NOT_ON_WEB:
                continue
            st.session_state.setdefault(f"w_{key}", int(default))
            weights[key] = st.slider(title, 0, 30, step=5, key=f"w_{key}", help=meaning, persist_state=KEEP)
        st.button("Reset weights", on_click=reset_weights)
        st.caption(f"{P.TITLES[NOT_ON_WEB]} is not judged here: it needs your particle sizes and doping (desktop program).")

if go:
    st.session_state["query"] = (base, tuple(chosen), triples, None if reaction == ALL else reaction)
query = st.session_state.get("query")
if query is None:
    st.info("Choose a base material and a reaction in the sidebar, then press **Find heterojunctions**.",
            icon=":material/arrow_back:")
    st.stop()
if not any(weights.values()):
    st.warning("All weights are zero: give at least one aspect some importance.")
    st.stop()

base, chosen, triples, target = query
with st.spinner("Checking every partner ..."):
    res = search(base, chosen, triples, target)

table = P.rank(res, weights, target=target, new_only=new_only, visible_only=visible)
st.subheader(f"{base}: {len(table)} design{'' if len(table) == 1 else 's'} for {target or 'all reactions'}")
for note in res.notes:
    st.info(note)
if visible:
    hidden = len(P.rank(res, weights, target=target, new_only=new_only, visible_only=False)) - len(table)
    if hidden:
        st.caption(f"{hidden} UV-only designs are hidden (switch in the sidebar).")

ranking, per_target, failed = st.tabs(["Ranking", "Best for each reaction", "Do not work"])

with per_target:
    if res.designs.empty:
        st.write("No design works.")
    else:
        st.dataframe(P.best_per_target(res, weights, new_only=new_only, visible_only=visible), hide_index=True,
                     alt="Best three designs for each reaction")

with failed:
    st.dataframe(res.rejected, hide_index=True, alt="Partners that work for no reaction, with the reason")

with ranking:
    if table.empty:
        st.write("No design to show with these settings.")
    else:
        columns = [c for c in TABLE if c in table.columns]
        event = st.dataframe(table[columns], hide_index=True, on_select="rerun", selection_mode="single-row",
                             column_config={"Score": st.column_config.NumberColumn(format="%.1f"),
                                            "Best score": st.column_config.NumberColumn(format="%.1f")},
                             alt="Ranked heterojunction designs; select a row for the details")
        st.download_button("Download ranking (CSV)", table.rename(columns={"a_" + k: t for k, t in P.TITLES.items()})
                           .to_csv(index=False), file_name=f"partners_{base}.csv", mime="text/csv",
                           icon=":material/download:", on_click="ignore")
        picked = event.selection.rows
        if picked and picked[0] < len(table):
            st.session_state["picked"] = table.iloc[picked[0]]["Design"]
        # a change of weights or filters rebuilds the table and clears its selection: stay on the design being read
        kept = table[table["Design"] == st.session_state.get("picked")]
        row = kept.iloc[0] if len(kept) else table.iloc[0]
        members = str(row["Design"]).split(" | ")
        tname = target or row["Best target"]
        st.subheader(f"{row['Design']}  ({tname})")
        if not picked:
            st.caption(f"Showing {'the design you selected last' if len(kept) else 'the first design'}. "
                       "Select a row in the table to see another.")
        if st.button("Check this design in detail", icon=":material/science:",
                     help="Trust report, mechanism and protocol, and you can enter your measured values."):
            for slot, name in zip(("m1", "m2", "m3"), members + ["(none)"]):
                st.session_state[slot] = name
            st.session_state["d_reaction"], st.session_state["mech"] = tname, row["Scheme"]
            st.switch_page("app_pages/design_page.py")
        st.code(P.explain(db, members, tname, weights), language=None, wrap_lines=True)
        figure = plot_design([db[n] for n in members], resolve_target(tname), row["Scheme"])
        st.pyplot(figure, alt=f"Band diagram of {row['Design']} as a {row['Scheme']}")
