"""Web interface of Heterojunction Designer.

Locally:  streamlit run web/streamlit_app.py
Static site that runs in the visitor's browser (stlite):  python web/build.py
"""
import streamlit as st

st.set_page_config(page_title="Heterojunction Designer", page_icon=":material/hub:", layout="wide")

page = st.navigation([
    st.Page("app_pages/partners_page.py", title="Partner finder", icon=":material/hub:", default=True),
    st.Page("app_pages/design_page.py", title="Check my design", icon=":material/science:"),
    st.Page("app_pages/benchmark_page.py", title="Benchmark", icon=":material/fact_check:"),
    st.Page("app_pages/about_page.py", title="About and limits", icon=":material/info:"),
])
page.run()
