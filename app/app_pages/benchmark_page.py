import streamlit as st

from webdata import MIN_PAPERS, benchmark_results

st.title("Benchmark")
st.caption("Do the screening rules give the mechanism that published papers claim? This compares the program with what "
           "abstracts say, not with experimental truth. A balanced accuracy of 50 % means the rule carries no information.")

with st.container(horizontal=True):
    st.session_state.setdefault("min_papers", 1)
    min_papers = st.segmented_control("Pairs named in at least (papers)", MIN_PAPERS, key="min_papers",
                                      persist_state="session") or 1
    photocat = st.toggle("Only abstracts about photocatalysis", key="photocat", persist_state="session")
    disagree = st.toggle("Only disagreements", key="disagree", persist_state="session")
text = st.text_input("Material", placeholder="type part of a formula, e.g. TiO2", key="material", persist_state="session")

with st.spinner("Judging the reported pairs ..."):
    summary, table = benchmark_results(min_papers, photocat)
st.code(summary, language=None, wrap_lines=True)

shown = table
if text.strip():
    shown = shown[shown["Pair"].str.lower().str.contains(text.strip().lower(), regex=False)]
if disagree:
    shown = shown[shown["Rules agree?"] == "no"]
st.caption(f"{len(shown)} pairs shown. Click a column title to sort; the summary above ignores the last two filters.")
shown = shown.assign(Paper=["https://doi.org/" + d.split()[0] if d.split() else None for d in shown["DOIs"]])
st.dataframe(shown.drop(columns="DOIs"), hide_index=True,
             column_config={"dEf (eV)": st.column_config.NumberColumn(format="%+.2f"),
                            "Paper": st.column_config.LinkColumn(display_text="open", help="One paper naming the pair")},
             alt="Reported material pairs with the claimed mechanism and the call of the program")
st.download_button("Download table (CSV)", shown.to_csv(index=False), file_name="benchmark_pairs_judged.csv",
                   mime="text/csv", icon=":material/download:", on_click="ignore")
