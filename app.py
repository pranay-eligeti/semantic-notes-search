"""Streamlit demo: streamlit run app.py

NOTES_APP_BACKEND=hash runs without the model. NOTES_APP_DB overrides the index path.
"""
from __future__ import annotations

import os
from pathlib import Path
import tempfile

import streamlit as st

from search import make_encoder
from store import NoteIndex

ROOT = Path(__file__).resolve().parent
SAMPLES = [ROOT / "data" / "notes.json", ROOT / "data" / "corpus"]
LABELS = {"semantic": "Meaning", "bm25": "Keywords (BM25)"}


@st.cache_resource(show_spinner="Loading the embedding model...")
def encoder(backend: str):
    return make_encoder(backend)


def open_index() -> NoteIndex:
    default = ROOT / "runs" / f"app-{backend}.db"
    return NoteIndex(os.getenv("NOTES_APP_DB") or default, encoder(backend))


st.set_page_config(page_title="Semantic notes search", layout="wide")
st.title("Semantic notes search")
backend = os.getenv("NOTES_APP_BACKEND", "minilm")

with st.sidebar:
    folder = st.text_input("Folder or file to index", placeholder="blank = bundled sample notes")
    uploads = st.file_uploader("Or upload notes", type=["txt", "md", "json", "pdf"], accept_multiple_files=True)
    reindex = st.button("Index / re-index")

try:
    index = open_index()
    if reindex or index.stats()["documents"] == 0:
        if uploads:
            upload_dir = ROOT / "runs" / "uploads"
            upload_dir.mkdir(parents=True, exist_ok=True)
            for item in uploads:
                (upload_dir / Path(item.name).name).write_bytes(item.getvalue())
            sources = [upload_dir]
        else:
            sources = [Path(folder)] if folder.strip() else SAMPLES
        for source in sources:
            report = index.sync(source)
            st.sidebar.success(f"{source.name}: {report.summary()}")
            for name, reason in report.errors.items():
                st.sidebar.warning(f"skipped {name}: {reason}")
    stats = index.stats()
except (OSError, ValueError, RuntimeError) as exc:
    st.error(str(exc))
    st.stop()

st.caption(f"{stats['documents']} documents, {stats['chunks']} chunks | {stats['encoder']}")
query = st.text_input("Search", "two wheeler drivetrain is squeaking after rain")
left, middle, right = st.columns(3)
tags = left.multiselect("Must have all tags", list(stats["tags"]))
area = middle.text_input("Metadata filter (key=value)", placeholder="area=work")
top_k = right.slider("Results", 1, 10, 3)

where = {}
if area.strip():
    key, separator, value = area.partition("=")
    if separator and key.strip() and value.strip():
        where[key.strip()] = value.strip()
    else:
        st.warning("Metadata filter must look like key=value; ignoring it.")

if query.strip():
    try:
        for column, mode in zip(st.columns(2), LABELS):
            column.subheader(LABELS[mode])
            results = index.search(query, top_k, tags, where, mode)
            if not results:
                column.write("No matches.")
            for result in results:
                page = f" (page {result.page})" if result.page else ""
                column.markdown(f"**{result.title}**{page}  \n`{result.doc_id}` | score {result.score:.3f} | "
                                f"{', '.join(result.tags)}")
                column.caption(result.excerpt)
        st.caption("Scores rank results within one method. They are not probabilities and are not comparable across methods.")
    except (OSError, ValueError, RuntimeError) as exc:
        st.error(str(exc))
index.close()
