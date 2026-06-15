import streamlit as st
from pdfreader import extract_text, chunk_text
from embeddings import embed_chunks
from faiss1 import build_faiss_index, search
from llm import get_answer
import tempfile
import os


st.set_page_config(
    page_title="Chat with PDF",
    page_icon="📄",
    layout="centered"
)

if "chunks" not in st.session_state:
    st.session_state.chunks = None

if "index" not in st.session_state:
    st.session_state.index = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "pdf_processed" not in st.session_state:
    st.session_state.pdf_processed = False


st.title("📄 Chat with your PDF")
st.write("Upload a PDF and ask questions about it")


with st.sidebar:
    st.header("Upload your PDF")

    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type="pdf"
    )

    if uploaded_file and not st.session_state.pdf_processed:
       
        with st.spinner("Processing your PDF... this may take a moment"):

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".pdf"
            ) as tmp:
                tmp.write(uploaded_file.read())
                tmp_path = tmp.name

            text = extract_text(tmp_path)
            chunks = chunk_text(text, chunk_size=500, overlap=50)

            embeddings = embed_chunks(chunks)

            index = build_faiss_index(embeddings)

            st.session_state.chunks = chunks
            st.session_state.index = index
            st.session_state.pdf_processed = True

            os.unlink(tmp_path)

        st.success(f"Ready! {len(chunks)} chunks processed.")

   
    if st.session_state.pdf_processed:
        if st.button("Upload a different PDF"):
            st.session_state.chunks = None
            st.session_state.index = None
            st.session_state.chat_history = []
            st.session_state.pdf_processed = False
            st.rerun()



for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.write(message["content"])


question = st.chat_input(
    "Ask a question about your PDF...",
    disabled=not st.session_state.pdf_processed
)

if question:
    
    with st.chat_message("user"):
        st.write(question)

    st.session_state.chat_history.append({
        "role": "user",
        "content": question
    })


    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):

        
            results = search(
                question,
                st.session_state.index,
                st.session_state.chunks,
                top_k=3
            )

            
            relevant_chunks = [r["chunk"] for r in results]

            
            answer = get_answer(question, relevant_chunks)

        st.write(answer)

    
    st.session_state.chat_history.append({
        "role": "assistant",
        "content": answer
    })


# ── show placeholder when no PDF uploaded ──────────────────────
if not st.session_state.pdf_processed:
    st.info("👈 Upload a PDF from the sidebar to get started")