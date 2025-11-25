# backend/main.py
from fastapi import FastAPI, HTTPException, UploadFile, File
from pydantic import BaseModel
from typing import List, Optional
from indexer import get_indexer
from generator import generate_answer
import uvicorn
import os
import io

app = FastAPI(title="⚡ RAG QA API")

indexer = get_indexer()

# --- Request/Response models
class IngestRequest(BaseModel):
    texts: List[str]
    sources: Optional[List[str]] = None

class QueryRequest(BaseModel):
    question: str
    top_k: int = 5
    model_max_length: int = 128
    model_min_length: int = 10

# --- Simple chunker to split large documents into smaller pieces (improves retrieval)
def chunk_text(text: str, max_chars: int = 800):
    text = text.replace("\r\n", "\n").strip()
    if len(text) <= max_chars:
        return [text]
    sentences = text.split(". ")
    chunks = []
    curr = ""
    for s in sentences:
        s_full = s.strip()
        if not s_full:
            continue
        if len(curr) + len(s_full) + 2 <= max_chars:
            curr = curr + (". " if curr else "") + s_full
        else:
            if curr:
                chunks.append(curr.strip() + ".")
            curr = s_full
    if curr:
        chunks.append(curr.strip() + ".")
    return chunks

@app.get("/status")
def status():
    return {"ok": True, "index_count": indexer.count()}

@app.post("/ingest")
def ingest(req: IngestRequest):
    if not req.texts:
        raise HTTPException(status_code=400, detail="No texts provided")
    all_chunks = []
    all_sources = []
    for i, txt in enumerate(req.texts):
        chunks = chunk_text(txt)
        src = (req.sources[i] if req.sources and i < len(req.sources) else "")
        for c in chunks:
            all_chunks.append(c)
            all_sources.append(src)
    indexer.add(all_chunks, all_sources)
    return {"added_chunks": len(all_chunks), "total_indexed": indexer.count()}

@app.post("/ingest-file")
async def ingest_file(file: UploadFile = File(...), source: Optional[str] = None):
    """
    Accepts a text file upload (.txt, .md) and ingest its contents.
    """
    contents = await file.read()
    try:
        text = contents.decode("utf-8")
    except Exception:
        raise HTTPException(status_code=400, detail="File must be UTF-8 text")
    chunks = chunk_text(text)
    sources = [source or file.filename] * len(chunks)
    indexer.add(chunks, sources)
    return {"filename": file.filename, "added_chunks": len(chunks), "total_indexed": indexer.count()}

@app.post("/query")
def query(req: QueryRequest):
    if indexer.count() == 0:
        raise HTTPException(status_code=400, detail="Index is empty. Ingest documents first.")

    # Retrieve
    results = indexer.search(req.question, top_k=req.top_k)
    retrieved_docs = []
    for meta, score in results:
        retrieved_docs.append({"text": meta["text"], "source": meta.get("source", ""), "score": score})

    # Generate answer
    answer = generate_answer(req.question, retrieved_docs, max_length=req.model_max_length, min_length=req.model_min_length)

    return {
        "answer": answer,
        "retrieved": retrieved_docs
    }

@app.post("/rebuild")
def rebuild_index():
    """
    Rebuild index from scratch using data in ./data/sample_docs (if present).
    This helper reads .txt files and ingests them.
    """
    data_dir = os.path.join(os.path.dirname(__file__), "..", "data", "sample_docs")
    data_dir = os.path.abspath(data_dir)
    if not os.path.exists(data_dir):
        return {"ok": False, "message": f"No data folder at {data_dir}"}
    texts = []
    sources = []
    for fname in os.listdir(data_dir):
        if not fname.lower().endswith((".txt", ".md")):
            continue
        path = os.path.join(data_dir, fname)
        with open(path, "r", encoding="utf-8") as f:
            txt = f.read()
            texts.append(txt)
            sources.append(fname)
    if not texts:
        return {"ok": False, "message": "No text files found in sample_docs"}
    # For full rebuild we make a new index
    from indexer import FaissIndexer
    new_indexer = FaissIndexer()
    all_chunks = []
    all_sources = []
    # chunk and collect
    from main import chunk_text as chunker  # careful relative import
    for i, t in enumerate(texts):
        chks = chunker(t)
        for c in chks:
            all_chunks.append(c)
            all_sources.append(sources[i])
    new_indexer.build(all_chunks, all_sources)
    # replace global indexer
    global indexer
    indexer = new_indexer
    return {"ok": True, "total_indexed": indexer.count()}

if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
