import os
from pathlib import Path

import lancedb
import streamlit as st
from document_knowledge_system.qa import answer_question
from dotenv import load_dotenv
from google import genai
from google.genai import errors

PROJECT_ROOT = Path(__file__).resolve().parent
DATABASE_PATH = PROJECT_ROOT / "data" / "lancedb"
TABLE_NAME = "document_chunks"
TOP_K = 3


@st.cache_resource
def get_table():
    """Open and cache the existing LanceDB table."""
    if not DATABASE_PATH.is_dir():
        raise FileNotFoundError(f"Existing LanceDB database not found: {DATABASE_PATH}")

    database = lancedb.connect(str(DATABASE_PATH))
    return database.open_table(TABLE_NAME)


st.title("Document Q&A")
st.write("Ask a question about the indexed Docling technical report.")

if "last_result" not in st.session_state:
    st.session_state["last_result"] = None

with st.form("question_form", enter_to_submit=False):
    question = st.text_input("Your question")
    submitted = st.form_submit_button("Get answer")

if submitted:
    st.session_state["last_result"] = None
    question = question.strip()

    if not question:
        st.error("Please enter a question.")
    else:
        load_dotenv(PROJECT_ROOT / ".env")
        api_key = os.getenv("GEMINI_API_KEY")

        if not api_key or not api_key.strip():
            st.error("GEMINI_API_KEY is not set in the project environment.")
        else:
            try:
                table = get_table()

                with (
                    st.spinner("Searching the document and generating an answer..."),
                    genai.Client(api_key=api_key) as client,
                ):
                    result = answer_question(
                        client,
                        table,
                        question,
                        top_k=TOP_K,
                    )

                st.session_state["last_result"] = {
                    "answer": result["answer"],
                    "sources": result["sources"],
                }

            except errors.ServerError as error:
                if error.code != 503:
                    raise

                st.error(
                    "Gemini is temporarily unavailable (503). Please try again later."
                )

            except FileNotFoundError as error:
                st.error(str(error))

last_result = st.session_state["last_result"]

if last_result:
    st.markdown("### Answer")
    st.markdown(last_result["answer"])

    st.markdown("### Retrieved sources")

    for source_number, source in enumerate(last_result["sources"], start=1):
        metadata = source.get("metadata") or {}
        filename = metadata.get("filename") or "Not provided"
        title = metadata.get("title") or "Not provided"
        page_numbers = metadata.get("page_numbers")
        pages = (
            ", ".join(str(page) for page in page_numbers)
            if page_numbers
            else "Not provided"
        )

        with st.expander(f"[{source_number}] {filename}"):
            st.markdown(f"**Pages:** {pages}")
            st.markdown(f"**Heading:** {title}")

            distance = source.get("_distance")
            if distance is not None:
                st.caption(f"Cosine distance: {distance:.4f}")

            st.text(source.get("text", ""))