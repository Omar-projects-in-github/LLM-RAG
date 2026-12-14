import streamlit as st

from app.main import main as initialize_backend
from app.notebooks.service import list_notebooks
from app.ui.notebook_library import render_notebook_library
from app.ui.notebook_workspace import render_notebook_workspace


st.set_page_config(
    page_title="Research Notebooks",
    layout="wide",
)

if "backend_initialized" not in st.session_state:
    initialize_backend()
    st.session_state["backend_initialized"] = True

notebooks = list_notebooks()
selected_notebook_id = st.session_state.get("selected_notebook_id")
selected_notebook = next(
    (
        notebook
        for notebook in notebooks
        if notebook.id == selected_notebook_id
    ),
    None,
)

if selected_notebook_id is not None and selected_notebook is None:
    st.session_state.pop("selected_notebook_id", None)

if selected_notebook is None:
    render_notebook_library(notebooks)
else:
    render_notebook_workspace(selected_notebook)