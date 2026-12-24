import streamlit as st

from app.ingestion.service import (
    DocumentNotFoundError,
    add_document,
    delete_document,
    list_documents,
    process_document,
)
from app.llm.ollama_provider import OllamaProvider
from app.notebooks.service import Notebook, NotebookNotFoundError
from app.rag.service import build_rag_messages
from app.chat.service import add_chat_message, list_chat_messages


def _return_to_library() -> None:
    st.session_state.pop("selected_notebook_id", None)


def _render_sources(notebook: Notebook) -> None:
    st.subheader("Sources")
    st.caption(
        "Files are stored locally. Prepare and index a source to make it "
        "searchable in this notebook."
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
                if document.status == "ready":
                    st.caption(
                        f"{document.chunk_count} chunks indexed and searchable"
                    )
                elif document.chunk_count:
                    st.caption(
                        f"{document.chunk_count} chunks prepared; "
                        "indexing pending"
                    )
                else:
                    st.caption("Pending preparation and indexing")

            with process_column:
                if document.status != "ready" and st.button(
                    "Prepare & index",
                    key=f"prepare_document_{document.id}",
                ):
                    try:
                        with st.spinner(
                            f"Preparing and indexing "
                            f"{document.original_filename}..."
                        ):
                            chunks = process_document(document.id)
                    except (
                        DocumentNotFoundError,
                        OSError,
                        RuntimeError,
                        ValueError,
                    ) as error:
                        st.error(f"Could not index the source: {error}")
                    else:
                        st.success(
                            f"Indexed {len(chunks)} chunks; "
                            "the source is searchable."
                        )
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

def _render_chat(notebook: Notebook) -> None:
    messages = list_chat_messages(notebook.id)

    for message in messages:
        with st.chat_message(message.role):
            st.markdown(message.content)

    prompt = st.chat_input("Ask a question about your sources")

    if not prompt:
        return

    add_chat_message(
        notebook.id,
        "user",
        prompt,
    )

    with st.chat_message("user"):
        st.markdown(prompt)

    try:
        rag_messages, context = build_rag_messages(
            notebook_id=notebook.id,
            query=prompt,
            top_k=5,
        )
        provider = OllamaProvider()

        if not provider.health_check():
            raise RuntimeError(
                "The qwen2.5:3b Ollama model is unavailable."
            )

        with st.chat_message("assistant"):
            answer = st.write_stream(
                provider.generate_stream(rag_messages)
            )

        if context:
            with st.expander("Retrieved sources"):
                for index, item in enumerate(context, start=1):
                    if item.page_number is not None:
                        location = f"page {item.page_number}"
                    else:
                        location = f"chunk {item.chunk_index + 1}"

                    st.markdown(
                        f"{index}. **{item.source_name}**, {location} "
                        f"(RRF: {item.rrf_score:.4f})"
                    )
                    st.caption(item.text)

    except (OSError, RuntimeError, ValueError) as error:
        answer = f"Could not generate an answer: {error}"
        with st.chat_message("assistant"):
            st.error(answer)

    add_chat_message(
        notebook.id,
        "assistant",
        answer,
    )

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
        _render_chat(notebook)