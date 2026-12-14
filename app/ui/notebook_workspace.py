import streamlit as st

from app.ingestion.service import (
    DocumentNotFoundError,
    add_document,
    delete_document,
    list_documents,
    process_document,
)
from app.notebooks.service import Notebook, NotebookNotFoundError


def _return_to_library() -> None:
    st.session_state.pop("selected_notebook_id", None)


def _render_sources(notebook: Notebook) -> None:
    st.subheader("Sources")
    st.caption(
        "Files are stored locally. Prepare text chunks before embeddings "
        "and retrieval are available."
    )

    with st.form(
        f"source_upload_form_{notebook.id}",
        clear_on_submit=True,
    ):
        uploaded_files = st.file_uploader(
            "Upload PDF, DOCX, TXT, or Markdown files",
            type=["pdf", "docx", "txt", "md", "markdown"],
            accept_multiple_files=True,
        )
        upload_submitted = st.form_submit_button(
            "Add selected files",
            type="primary",
        )

    if upload_submitted:
        if not uploaded_files:
            st.warning("Choose at least one file to upload.")
        else:
            for uploaded_file in uploaded_files:
                try:
                    with st.spinner(f"Adding {uploaded_file.name}..."):
                        document = add_document(
                            notebook.id,
                            uploaded_file.name,
                            uploaded_file.getvalue(),
                        )
                except (
                    ValueError,
                    OSError,
                    NotebookNotFoundError,
                ) as error:
                    st.error(f"Could not add {uploaded_file.name}: {error}")
                else:
                    st.success(
                        f"Added {document.original_filename}; "
                        "prepare its text before indexing."
                    )

    documents = list_documents(notebook.id)
    if not documents:
        st.info("No sources yet. Upload a document to get started.")
        return

    st.caption(f"{len(documents)} source(s)")

    for document in documents:
        with st.container(border=True):
            file_column, status_column, process_column, action_column = (
                st.columns([5, 2, 2, 1])
            )

            with file_column:
                st.markdown(f"**{document.original_filename}**")
                st.caption(f"Uploaded: {document.uploaded_at}")

            with status_column:
                if document.chunk_count:
                    st.caption(
                        f"{document.chunk_count} chunks prepared; "
                        "embeddings pending"
                    )
                else:
                    st.caption("Pending text preparation")

            with process_column:
                if document.chunk_count == 0 and st.button(
                    "Prepare text",
                    key=f"prepare_document_{document.id}",
                ):
                    try:
                        with st.spinner(
                            f"Preparing {document.original_filename}..."
                        ):
                            chunks = process_document(document.id)
                    except (
                        DocumentNotFoundError,
                        OSError,
                        ValueError,
                    ) as error:
                        st.error(f"Could not prepare the source: {error}")
                    else:
                        st.success(f"Prepared {len(chunks)} text chunks.")
                        st.rerun()

            with action_column:
                if st.button(
                    "Remove",
                    key=f"remove_document_{document.id}",
                ):
                    try:
                        delete_document(document.id)
                    except (DocumentNotFoundError, OSError) as error:
                        st.error(f"Could not remove the source: {error}")
                    else:
                        st.rerun()


def render_notebook_workspace(notebook: Notebook) -> None:
    with st.sidebar:
        st.markdown("### Notebook")
        st.caption(notebook.title)
        st.button("Back to notebooks", on_click=_return_to_library)

    st.title(notebook.title)
    if notebook.description:
        st.write(notebook.description)

    sources_tab, chat_tab = st.tabs(["Sources", "Chat"])

    with sources_tab:
        _render_sources(notebook)

    with chat_tab:
        st.info(
            "Notebook chat is not connected yet. It will be added after "
            "document ingestion and retrieval are implemented."
        )