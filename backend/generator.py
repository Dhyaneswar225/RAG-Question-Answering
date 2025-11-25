# backend/generator.py
from transformers import pipeline
from functools import lru_cache

# We use a text2text model (Flan-T5) for generation.
GEN_MODEL = "google/flan-t5-base"

@lru_cache(maxsize=1)
def get_generator():
    # device=-1 uses CPU. Set device=0 for GPU if available.
    gen = pipeline("text2text-generation", model=GEN_MODEL, device=-1)
    return gen

def generate_answer(question: str, retrieved_docs: list, max_length: int = 128, min_length: int = 10):
    """
    Prepare a prompt combining retrieved docs and ask the generator to answer.
    retrieved_docs: list of dicts with 'text' and 'source'
    """
    # Create a context string from retrieved docs (concatenate with separators)
    context_parts = []
    for i, doc in enumerate(retrieved_docs):
        src = doc.get("source", "")
        txt = doc.get("text", "")
        header = f"[DOC {i+1} - {src}]" if src else f"[DOC {i+1}]"
        context_parts.append(f"{header}\n{txt.strip()}\n")
    context = "\n".join(context_parts).strip()

    # Prompt template: be explicit to the model.
    prompt = (
        "You are a helpful assistant. Use the following context to answer the question.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}\n\n"
        "Answer concisely and cite no sources in the text (just provide the answer)."
    )

    gen = get_generator()
    out = gen(prompt, max_length=max_length, min_length=min_length, do_sample=False, truncation=True)
    # pipeline returns list of dicts with 'generated_text'
    text = out[0]["generated_text"]
    return text.strip()
