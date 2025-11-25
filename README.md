# RAG Question Answering (FastAPI + Streamlit)

## Overview
This project implements a Retrieval-Augmented Generation (RAG) pipeline:
- FAISS vector store for retrieval (sentence-transformers embeddings)
- Flan-T5 generator for producing answers conditioned on retrieved passages
- FastAPI backend and Streamlit frontend

## Setup
1. Create a virtual env and activate it
2. Install backend deps:
   cd backend
   pip install -r requirements.txt
3. Install frontend deps:
   cd ../frontend
   pip install -r requirements.txt

## Run
1. Start backend (keep running):
   cd backend
   uvicorn main:app --reload --port 8000
2. Start frontend:
   cd frontend
   streamlit run app.py

Frontend: http://localhost:8501
Backend docs: http://127.0.0.1:8000/docs

## Usage
- Ingest documents via upload or paste
- Ask questions — retrieved passages will be used to generate answers

## Notes
- First-time runs download models; make sure internet is available.
- For improved performance, run on a machine with GPU and set `device=0` in generator/embedding if supported.
