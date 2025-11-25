# frontend/app.py
import streamlit as st
import requests
from PIL import Image
import os

API_URL = "http://127.0.0.1:8000"
QUERY_URL = f"{API_URL}/query"
INGEST_URL = f"{API_URL}/ingest-file"
INGEST_TEXT_URL = f"{API_URL}/ingest"
STATUS_URL = f"{API_URL}/status"
REBUILD_URL = f"{API_URL}/rebuild"

# Demo image path (the file you uploaded)
DEMO_IMAGE_PATH = "/mnt/data/262b74ed-4027-4ece-b38b-9302b35a0f9d.png"

st.set_page_config(page_title="RAG QA (FastAPI + Streamlit)", layout="wide")
st.title("🔎 RAG Question Answering (BERT / RoBERTa style pipeline)")

with st.sidebar:
    st.header("⚙️ Settings")
    top_k = st.slider("Retriever: top_k", 1, 10, 5)
    max_len = st.slider("Generator: max tokens", 32, 512, 128)
    min_len = st.slider("Generator: min tokens", 8, 32, 10)
    st.markdown("---")
    st.markdown("Demo preview image:")
    if os.path.exists(DEMO_IMAGE_PATH):
        st.image(Image.open(DEMO_IMAGE_PATH), use_column_width=True)
    else:
        st.info("Demo image not found locally.")

st.subheader("Index status")
try:
    r = requests.get(STATUS_URL, timeout=5)
    if r.ok:
        status = r.json()
        st.write(status)
    else:
        st.write({"error": "Could not fetch status"})
except Exception as e:
    st.write({"error": str(e)})

st.markdown("---")
st.subheader("📥 Ingest a text file (.txt / .md)")
uploaded_file = st.file_uploader("Upload a text file to ingest into the RAG index", type=["txt", "md"])
if uploaded_file is not None:
    files = {"file": (uploaded_file.name, uploaded_file.getvalue())}
    with st.spinner("Uploading and ingesting..."):
        resp = requests.post(INGEST_URL, files=files)
    if resp.ok:
        st.success(resp.json())
    else:
        st.error(resp.text)

st.markdown("---")
st.subheader("✍️ Or paste text to ingest (small docs)")
paste_text = st.text_area("Paste text (one or multiple documents separated by '---' line):", height=150)
if st.button("Ingest pasted text"):
    docs = [d.strip() for d in paste_text.split("\n---\n") if d.strip()]
    if len(docs) == 0:
        st.warning("No text found")
    else:
        payload = {"texts": docs}
        resp = requests.post(INGEST_TEXT_URL, json=payload, timeout=60)
        if resp.ok:
            st.success(resp.json())
        else:
            st.error(resp.text)

st.markdown("---")
st.subheader("❓ Ask a question")
contextual_question = st.text_input("Enter your question:")
if st.button("Get Answer"):
    if not contextual_question.strip():
        st.warning("Please enter a question")
    else:
        payload = {
            "question": contextual_question,
            "top_k": top_k,
            "model_max_length": max_len,
            "model_min_length": min_len
        }
        with st.spinner("Querying the RAG backend..."):
            try:
                resp = requests.post(QUERY_URL, json=payload, timeout=60)
                if resp.ok:
                    data = resp.json()
                    st.markdown("### ✅ Answer")
                    st.success(data.get("answer", ""))
                    st.markdown("#### Retrieved Documents (top results)")
                    for i, d in enumerate(data.get("retrieved", [])):
                        st.markdown(f"**Doc {i+1}** (score: {d.get('score'):.4f}) — Source: {d.get('source')}")
                        st.write(d.get("text")[:1000] + ("..." if len(d.get("text")) > 1000 else ""))
                else:
                    st.error(resp.text)
            except Exception as e:
                st.error(f"Error: {e}")

st.markdown("---")
st.subheader("⚠️ Utilities")
if st.button("Rebuild index from data/sample_docs (backend)"):
    with st.spinner("Requesting rebuild..."):
        resp = requests.post(REBUILD_URL)
        if resp.ok:
            st.success(resp.json())
        else:
            st.error(resp.text)
