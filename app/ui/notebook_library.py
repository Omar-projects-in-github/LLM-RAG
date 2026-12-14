import streamlit as st

from app.notebooks.service import (
    Notebook,
    create_notebook,
    delete_notebook,
    list_notebooks,
    rename_notebook,
)


def _open_notebook(notebook_id: str) -> None:
    st.session_state["selected_notebook_id"] = notebook_id


@st.dialog("Delete notebook?")
def _confirm_delete(notebook: Notebook) -> None:
    st.write(f"Delete **{notebook.title}**? This action cannot be undone.")

    delete_column, cancel_column = st.columns(2)

    with delete_column:
        confirmed = st.button(
            "Delete permanently",
            key=f"confirm_delete_{notebook.id}",
            type="primary",
        )

    with cancel_column:
        cancelled = st.button(
            "Cancel",
            key=f"cancel_delete_{notebook.id}",
        )

    if confirmed:
        delete_notebook(notebook.id)
        st.session_state["notebook_notice"] = (
            f"Deleted notebook: {notebook.title}"
        )
        st.rerun()

    if cancelled:
        st.rerun()


def render_notebook_library(notebooks: list[Notebook]) -> None:
    notice = st.session_state.pop("notebook_notice", None)
    if notice:
        st.success(notice)

    st.title("Research notebooks")
    st.write("Create a notebook to keep your research sources organized.")

    with st.form("create_notebook_form", clear_on_submit=True):
        title = st.text_input("Notebook title", max_chars=120)
        description = st.text_area("Description (optional)", max_chars=500)
        submitted = st.form_submit_button("Create notebook", type="primary")

    if submitted:
        try:
            notebook = create_notebook(title, description)
        except ValueError as error:
            st.error(str(error))
        else:
            st.session_state["notebook_notice"] = (
                f"Created notebook: {notebook.title}"
            )
            st.rerun()

    search_text = st.text_input(
        "Search notebooks",
        placeholder="Search by title or description",
    )
    search_term = search_text.strip().casefold()

    visible_notebooks = [
        notebook
        for notebook in notebooks
        if search_term in notebook.title.casefold()
        or (
            notebook.description is not None
            and search_term in notebook.description.casefold()
        )
    ]

    st.subheader("Your notebooks")

    if not notebooks:
        st.info("No notebooks yet. Create one above to get started.")
    elif not visible_notebooks:
        st.info("No notebooks match your search.")
    else:
        for notebook in visible_notebooks:
            with st.container(border=True):
                notebook_column, action_column = st.columns([4, 1])

                with notebook_column:
                    st.markdown(f"**{notebook.title}**")
                    if notebook.description:
                        st.write(notebook.description)
                    else:
                        st.caption("No description")
                    st.caption(f"Last updated: {notebook.updated_at}")

                with action_column:
                    st.button(
                        "Open",
                        key=f"open_{notebook.id}",
                        on_click=_open_notebook,
                        args=(notebook.id,),
                    )

                with st.expander("Manage notebook"):
                    with st.form(f"rename_form_{notebook.id}"):
                        new_title = st.text_input(
                            "New title",
                            value=notebook.title,
                            max_chars=120,
                        )
                        rename_submitted = st.form_submit_button("Rename")

                    if rename_submitted:
                        try:
                            renamed_notebook = rename_notebook(
                                notebook.id,
                                new_title,
                            )
                        except ValueError as error:
                            st.error(str(error))
                        else:
                            st.session_state["notebook_notice"] = (
                                f"Renamed notebook to: {renamed_notebook.title}"
                            )
                            st.rerun()

                    if st.button(
                        "Delete notebook",
                        key=f"delete_{notebook.id}",
                    ):
                        _confirm_delete(notebook)