"""
RAG Pipeline Backend
====================
Uses ChromaDB for vector storage, Nomic Embed for embeddings,
and Groq LLM for answer generation.
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, FileResponse
from pydantic import BaseModel
from typing import List, Optional
import chromadb
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader
from groq import Groq
import os
import time
import httpx

# ─── Configuration ───────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
CHROMA_DIR = os.path.join(BASE_DIR, "chroma_db")
COLLECTION_NAME = "rag_documents"

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(CHROMA_DIR, exist_ok=True)

# ─── FastAPI App ─────────────────────────────────────────────────────────────
app = FastAPI(title="RAG Pipeline - VWO Product Requirements")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── ChromaDB Client ────────────────────────────────────────────────────────
chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)

# ─── Embedding Model (Lazy Load) ────────────────────────────────────────────
_embedding_model = None


def get_embedding_model():
    global _embedding_model
    if _embedding_model is None:
        print("Loading Nomic Embed Text v1.5 model...")
        _embedding_model = SentenceTransformer(
            "nomic-ai/nomic-embed-text-v1.5",
            trust_remote_code=True,
        )
        print("Nomic Embed model loaded successfully!")
    return _embedding_model


def embed_texts(texts: List[str], task_type: str = "search_document"):
    """Generate embeddings using Nomic Embed with task prefix."""
    model = get_embedding_model()
    prefixed = [f"{task_type}: {t}" for t in texts]
    embeddings = model.encode(prefixed, normalize_embeddings=True)
    return embeddings.tolist()


# ─── PDF Processing ─────────────────────────────────────────────────────────
def extract_pdf_text(pdf_path: str):
    """Extract text from a PDF file, page by page."""
    reader = PdfReader(pdf_path)
    pages = []
    full_text = ""
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        pages.append({"page_number": i + 1, "text": text.strip()})
        full_text += text + "\n\n"
    return full_text.strip(), pages


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50):
    """Split text into overlapping chunks."""
    if not text.strip():
        return []

    separators = ["\n\n", "\n", ". ", ", ", " "]

    def _split(text, seps):
        if len(text) <= chunk_size:
            return [text] if text.strip() else []

        chosen_sep = seps[0] if seps else " "
        remaining_seps = seps[1:] if len(seps) > 1 else [" "]

        parts = text.split(chosen_sep)
        chunks = []
        current = ""

        for part in parts:
            candidate = f"{current}{chosen_sep}{part}" if current else part
            if len(candidate) <= chunk_size:
                current = candidate
            else:
                if current.strip():
                    chunks.append(current.strip())
                if len(part) > chunk_size:
                    sub = _split(part, remaining_seps)
                    chunks.extend(sub)
                else:
                    current = part

        if current.strip():
            chunks.append(current.strip())

        return chunks

    raw_chunks = _split(text, separators)

    # Apply overlap
    if overlap > 0 and len(raw_chunks) > 1:
        overlapped = [raw_chunks[0]]
        for i in range(1, len(raw_chunks)):
            prev = raw_chunks[i - 1]
            overlap_text = prev[-overlap:] if len(prev) > overlap else prev
            overlapped.append(overlap_text + " " + raw_chunks[i])
        return overlapped

    return raw_chunks


# ─── Pydantic Models ────────────────────────────────────────────────────────
class IngestRequest(BaseModel):
    chunk_size: int = 500
    overlap: int = 50


class QueryRequest(BaseModel):
    question: str
    api_key: str
    model: str = "llama-3.2-1b-preview"
    top_k: int = 5


# ─── API Endpoints ──────────────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
async def serve_frontend():
    """Serve the frontend HTML file."""
    html_path = os.path.join(BASE_DIR, "index.html")
    with open(html_path, "r", encoding="utf-8") as f:
        return f.read()


@app.get("/style.css")
async def serve_css():
    """Serve the CSS file."""
    return FileResponse(os.path.join(BASE_DIR, "style.css"), media_type="text/css")


@app.get("/app.js")
async def serve_js():
    """Serve the JavaScript file."""
    return FileResponse(os.path.join(BASE_DIR, "app.js"), media_type="application/javascript")


@app.get("/api/pdfs")
async def list_pdfs():
    """List all PDFs in the data directory."""
    pdfs = []
    for folder in [DATA_DIR, os.path.join(BASE_DIR, "input")]:
        if os.path.exists(folder):
            for f in os.listdir(folder):
                if f.lower().endswith(".pdf"):
                    path = os.path.join(folder, f)
                    size = os.path.getsize(path)
                    pdfs.append({"name": f, "size": size, "path": path, "folder": folder})
    return {"pdfs": pdfs}


@app.post("/api/ingest")
async def ingest_pdfs(request: IngestRequest):
    """Ingest all PDFs from data/ and input/ directories into ChromaDB."""
    pdf_files = []
    for folder in [DATA_DIR, os.path.join(BASE_DIR, "input")]:
        if os.path.exists(folder):
            for f in os.listdir(folder):
                if f.lower().endswith(".pdf"):
                    pdf_files.append(os.path.join(folder, f))

    if not pdf_files:
        raise HTTPException(
            status_code=404,
            detail="No PDFs found in the data/ or input/ directories.",
        )

    # Recreate collection
    try:
        chroma_client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = chroma_client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    all_chunks = []
    all_pages = []
    total_docs = 0

    for pdf_path in pdf_files:
        pdf_name = os.path.basename(pdf_path)
        full_text, pages = extract_pdf_text(pdf_path)
        all_pages.extend(pages)

        chunks = chunk_text(full_text, request.chunk_size, request.overlap)
        if not chunks:
            continue

        # Generate embeddings
        embeddings = embed_texts(chunks, "search_document")

        # Add to ChromaDB
        ids = [f"{pdf_name}_chunk_{i}" for i in range(len(chunks))]
        metadatas = [
            {"source": pdf_name, "chunk_index": i, "chunk_size": len(c)}
            for i, c in enumerate(chunks)
        ]

        collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=chunks,
            metadatas=metadatas,
        )

        for i, chunk in enumerate(chunks):
            all_chunks.append(
                {
                    "id": ids[i],
                    "text": chunk,
                    "source": pdf_name,
                    "chunk_index": i,
                    "char_count": len(chunk),
                }
            )

        total_docs += len(chunks)

    return {
        "status": "success",
        "total_pdfs": len(pdf_files),
        "total_chunks": total_docs,
        "chunks": all_chunks,
        "pages": all_pages,
        "chunk_size": request.chunk_size,
        "overlap": request.overlap,
    }


@app.get("/api/chunks")
async def get_chunks():
    """Get all chunks stored in ChromaDB."""
    try:
        collection = chroma_client.get_collection(COLLECTION_NAME)
        results = collection.get(include=["documents", "metadatas", "embeddings"])

        chunks = []
        for i in range(len(results["ids"])):
            chunk = {
                "id": results["ids"][i],
                "text": results["documents"][i],
                "metadata": results["metadatas"][i],
            }
            if results.get("embeddings") and results["embeddings"][i]:
                chunk["embedding_preview"] = results["embeddings"][i][:5]
                chunk["embedding_dim"] = len(results["embeddings"][i])
            chunks.append(chunk)

        return {"chunks": chunks, "total": len(chunks)}
    except Exception as e:
        return {"chunks": [], "total": 0, "error": str(e)}


@app.get("/api/db-info")
async def get_db_info():
    """Get ChromaDB database information."""
    try:
        collections = chroma_client.list_collections()
        info = {"path": CHROMA_DIR, "collections": []}
        for col in collections:
            # ChromaDB >=0.5 returns strings; older versions return Collection objects
            col_name = col if isinstance(col, str) else col.name
            collection = chroma_client.get_collection(col_name)
            info["collections"].append(
                {
                    "name": col_name,
                    "count": collection.count(),
                    "metadata": collection.metadata,
                }
            )
        return info
    except Exception as e:
        return {"error": str(e)}


@app.post("/api/query")
async def query_rag(request: QueryRequest):
    """Query the RAG pipeline: embed -> retrieve -> generate."""
    start_time = time.time()

    # Step 1: Embed the query
    query_embedding = embed_texts([request.question], "search_query")[0]
    embed_time = time.time() - start_time

    # Step 2: Retrieve from ChromaDB
    try:
        collection = chroma_client.get_collection(COLLECTION_NAME)
    except Exception:
        raise HTTPException(
            status_code=404,
            detail="No documents ingested yet. Please ingest PDFs first.",
        )

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=request.top_k,
        include=["documents", "metadatas", "distances"],
    )
    retrieve_time = time.time() - start_time - embed_time

    # Step 3: Build context from retrieved chunks
    retrieved_chunks = []
    context_parts = []
    for i in range(len(results["ids"][0])):
        chunk_data = {
            "id": results["ids"][0][i],
            "text": results["documents"][0][i],
            "metadata": results["metadatas"][0][i],
            "distance": results["distances"][0][i],
            "relevance_score": round(1 - results["distances"][0][i], 4),
        }
        retrieved_chunks.append(chunk_data)
        context_parts.append(f"[Chunk {i+1}]: {results['documents'][0][i]}")

    context = "\n\n".join(context_parts)

    # Step 4: Query Groq LLM
    prompt = f"""You are a helpful assistant answering questions about VWO product requirements.
Use ONLY the following context to answer the question. If the answer is not in the context, say so.

Context:
{context}

Question: {request.question}

Answer:"""

    llm_time = 0
    try:
        # Create Groq client without custom http client to avoid proxy argument issues
        client = Groq(api_key=request.api_key)
        
        completion = client.chat.completions.create(
            model=request.model,
            messages=[
                {
                    "role": "system",
                    "content": "You are a helpful assistant that answers questions based on provided context about VWO product requirements. Be concise and accurate.",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.3,
            max_tokens=1024,
        )
        answer = completion.choices[0].message.content
        llm_time = time.time() - start_time - embed_time - retrieve_time
    except Exception as e:
        answer = f"Error calling Groq API: {str(e)}"

    total_time = time.time() - start_time

    return {
        "question": request.question,
        "answer": answer,
        "retrieved_chunks": retrieved_chunks,
        "pipeline": {
            "embedding_time_ms": round(embed_time * 1000, 1),
            "retrieval_time_ms": round(retrieve_time * 1000, 1),
            "llm_time_ms": round(llm_time * 1000, 1),
            "total_time_ms": round(total_time * 1000, 1),
            "model": request.model,
            "top_k": request.top_k,
            "embedding_model": "nomic-ai/nomic-embed-text-v1.5",
        },
    }


# ─── Main ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
