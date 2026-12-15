"""PadhaiMitra - chat with your college notes (RAG tutor, Phase 1)."""

import os

import streamlit as st

from retriever import NoteIndex, chunk_pages, generated_answer, is_relevant, load_text_pages

st.set_page_config(page_title="PadhaiMitra", page_icon="📚", layout="wide")
st.title("📚 PadhaiMitra - Chat with Your Notes")
st.write("Upload PDF/TXT notes, ask questions, get answers from *your* material with page references.")

HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLE = os.path.join(HERE, "sample_notes.txt")

with st.sidebar:
    st.header("1. Add notes")
    use_sample = st.checkbox("Use sample notes (Photosynthesis + French Revolution)", value=True)
    uploads = st.file_uploader("Or upload your own PDF/TXT or photo of notes (PNG/JPG, OCR)",
                               type=["pdf", "txt", "png", "jpg", "jpeg"],
                               accept_multiple_files=True)
    if st.button("Build Index", type="primary"):
        pages = []
        if use_sample:
            pages.extend(load_text_pages(SAMPLE))
        for up in uploads or []:
            tmp = os.path.join(HERE, "_upload_" + up.name)
            with open(tmp, "wb") as f:
                f.write(up.getvalue())
            try:
                pages.extend(load_text_pages(tmp))
            finally:
                os.remove(tmp)
        chunks = chunk_pages(pages)
        if not chunks:
            st.error("No readable text found. Scanned-image PDFs need OCR first (Phase 2 idea).")
        else:
            with st.spinner(f"Embedding {len(chunks)} chunks (first run downloads the embedding model)..."):
                st.session_state["index"] = NoteIndex(chunks)
            st.success(f"Index ready: {len(chunks)} chunks from {len(pages)} page(s).")
    st.caption("Tip: set GEMINI_API_KEY in your terminal env for generated answers; "
               "otherwise answers are the most relevant passages (extractive).")

st.header("2. Ask a question")


def _voice_question():
    """Record a spoken question (callback: runs before rerun, may set widget state).

    A heard question also sets voice_auto_ask so the app answers immediately,
    without a second click.
    """
    try:
        from voice_input import listen

        question = listen(seconds=5)
        st.session_state["question_input"] = question
        st.session_state["voice_error"] = ""
        if question:
            st.session_state["voice_auto_ask"] = True
    except Exception as exc:
        st.session_state["voice_error"] = f"{type(exc).__name__}: {exc}"


st.button("🎤 Ask by Voice (5 seconds)", on_click=_voice_question,
          help="Records 5 seconds from your microphone and fills the question box (Whisper-tiny, offline after first download).")
if st.session_state.get("voice_error"):
    st.error(f"Voice input failed: {st.session_state['voice_error']}")
question = st.text_input("e.g. What gas do plants absorb for photosynthesis?", key="question_input")
_auto_ask = bool(st.session_state.get("voice_auto_ask"))
if _auto_ask or st.button("Ask PadhaiMitra", type="primary"):
    st.session_state["voice_auto_ask"] = False  # voice-asked question fires exactly once
    index = st.session_state.get("index")
    if index is None:
        st.warning("Build the index first (sidebar → Build Index).")
    elif not question.strip():
        st.warning("Type a question first.")
    else:
        with st.spinner("Searching your notes..."):
            hits = index.search(question, top_k=3)
        answer = generated_answer(question, hits)
        if hits and hits[0]["score"] < 0.25:
            st.warning("No passage matches this question well (low similarity score). "
                       "The answer may not be in your notes - rephrase or check the sources below.")
        st.subheader("Answer")
        if answer:
            st.write(answer)
            st.caption("Generated with Gemini, grounded on the passages below.")
        elif not is_relevant(hits):
            st.write("I couldn't find this in your notes. Try rephrasing, "
                     "or check the closest passages below just in case.")
        else:
            st.write("Most relevant passage from your notes:")
            st.info(hits[0]["text"])
        st.subheader("Sources")
        for i, hit in enumerate(hits, 1):
            with st.expander(f"Source {i} — page {hit['page']} · match {hit['score']:.0%}"):
                st.write(hit["text"])
