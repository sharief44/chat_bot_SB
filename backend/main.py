import os
import json
import time
import hashlib
import logging
from typing import List
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Depends, Security, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import APIKeyHeader
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
import numpy as np
from openai import OpenAI

from dotenv import load_dotenv
load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ---------------------
# Environment Config
# ---------------------
API_KEY = os.getenv("RAG_API_KEY", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")

TOP_K = 3
MAX_TOKENS = 300
TEMPERATURE = 0.3

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent

EMBEDDINGS_PATH = str(REPO_ROOT / "backend" / "embeddings" / "embeddings.npy")
PAGES_PATH = str(REPO_ROOT / "backend" / "embeddings" / "pages.json")
META_PATH = str(REPO_ROOT / "backend" / "embeddings" / "pages_meta.json")

# ---------------------
# API Models
# ---------------------
class AskRequest(BaseModel):
    question: str = Field(...)

class Source(BaseModel):
    url: str
    title: str
    score: float

class AskResponse(BaseModel):
    answer: str
    sources: List[str]
    retrieved: List[Source]
    response_time_seconds: float
    cached: bool = False

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)

def verify_api_key(request: Request, api_key: str = Security(api_key_header)):
    if not API_KEY:
        return ""
    incoming = (api_key or "").strip()
    if not incoming:
        incoming = request.headers.get("Authorization", "").replace("Bearer ", "")
    if incoming != API_KEY:
        raise HTTPException(403, "Invalid API Key")
    return incoming

# ---------------------
# Cache
# ---------------------
cache = {}
def cache_key(q: str): 
    return hashlib.md5(q.lower().encode()).hexdigest()

# ---------------------
# Globals
# ---------------------
retriever = None

# ---------------------
# Lifespan
# ---------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    global retriever
    
    logger.info("🚀 Starting ScriptBees RAG Backend...")
    
    if not OPENAI_API_KEY:
        raise ValueError("❌ OPENAI_API_KEY not set in environment!")
    
    if not os.path.exists(EMBEDDINGS_PATH) or not os.path.exists(PAGES_PATH):
        raise FileNotFoundError(
            f"❌ Embeddings not found! Please run: python embeddings/embedder.py\n"
            f"   Expected: {EMBEDDINGS_PATH}"
        )

    class SimpleRetriever:
        """Lightweight retriever using NumPy cosine similarity (NO FAISS)"""
        
        def __init__(self):
            self.client = OpenAI(api_key=OPENAI_API_KEY)
            
            # Load embeddings
            logger.info(f"📂 Loading embeddings from {EMBEDDINGS_PATH}")
            self.embeddings = np.load(EMBEDDINGS_PATH)
            
            # Load pages
            with open(PAGES_PATH, "r") as f:
                self.pages = json.load(f)
            
            with open(META_PATH, "r") as f:
                self.meta = json.load(f)
            
            logger.info(f"✅ Loaded {len(self.pages)} pages with {self.embeddings.shape[1]}-dim embeddings")

        def _get_embedding(self, text: str) -> np.ndarray:
            """Get embedding for query text"""
            try:
                response = self.client.embeddings.create(
                    input=[text],
                    model=EMBEDDING_MODEL
                )
                emb = np.array(response.data[0].embedding, dtype=np.float32)
                # Normalize
                norm = np.linalg.norm(emb)
                if norm > 0:
                    emb = emb / norm
                return emb
            except Exception as e:
                logger.error(f"❌ Embedding error: {e}")
                raise

        def retrieve(self, query: str, top_k: int = TOP_K):
            """Retrieve top-k most similar documents using cosine similarity"""
            # Get query embedding
            query_emb = self._get_embedding(query)
            
            # Compute cosine similarity (dot product on normalized vectors)
            similarities = np.dot(self.embeddings, query_emb)
            
            # Get top-k indices
            top_indices = np.argsort(similarities)[::-1][:top_k]
            
            results = []
            for idx in top_indices:
                idx = int(idx)
                score = float(similarities[idx])
                
                results.append({
                    "id": idx,
                    "url": self.meta[idx]["url"],
                    "title": self.meta[idx]["title"],
                    "text": self.pages[idx]["text"][:1000],
                    "score": score
                })
            
            return results

    retriever = SimpleRetriever()
    logger.info("✅ Retriever ready!")
    
    yield
    
    logger.info("👋 Shutting down...")

app = FastAPI(
    title="ScriptBees RAG API",
    description="Lightweight RAG chatbot API using OpenAI",
    version="2.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------
# Prompt Builder
# ---------------------
def build_prompt(question: str, docs: List[dict]) -> str:
    """Build prompt with retrieved context"""
    context = "\n\n".join(
        f"[Source {i+1}] {d['title']}\n{d['text']}\nURL: {d['url']}"
        for i, d in enumerate(docs)
    )
    
    return f"""You are a helpful assistant for ScriptBees.com. Answer the question using ONLY the provided context.

CONTEXT:
{context}

QUESTION: {question}

INSTRUCTIONS:
- Answer concisely in 3-5 sentences
- Use information from the context above
- If the answer is not in the context, say "I don't have enough information about that."
- Be helpful and professional

ANSWER:"""

# ---------------------
# Ask Endpoint
# ---------------------
@app.post("/api/ask", response_model=AskResponse)
async def ask(req: AskRequest, api_key: str = Depends(verify_api_key)):
    """Main RAG endpoint"""
    question = req.question.strip()
    
    if not question:
        raise HTTPException(400, "Question cannot be empty")
    
    t0 = time.time()

    # Check cache
    ck = cache_key(question)
    if ck in cache:
        cached_response = cache[ck].copy()
        cached_response["cached"] = True
        cached_response["response_time_seconds"] = time.time() - t0
        return AskResponse(**cached_response)

    # Retrieve relevant documents
    try:
        docs = retriever.retrieve(question, top_k=TOP_K)
    except Exception as e:
        logger.error(f"❌ Retrieval error: {e}")
        raise HTTPException(500, f"Retrieval failed: {str(e)}")

    # Generate answer with OpenAI
    answer = ""
    if OPENAI_API_KEY:
        try:
            client = OpenAI(api_key=OPENAI_API_KEY)
            prompt = build_prompt(question, docs)

            response = client.chat.completions.create(
                model=OPENAI_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=TEMPERATURE,
                max_tokens=MAX_TOKENS,
            )
            answer = response.choices[0].message.content
            
        except Exception as e:
            logger.error(f"❌ OpenAI error: {e}")
            # Fallback to first document
            answer = f"Based on the available information: {docs[0]['text'][:300]}..."
    else:
        # No OpenAI key - return first doc
        answer = docs[0]["text"][:400] + "..."

    # Build response
    response_data = {
        "answer": answer,
        "sources": [d["url"] for d in docs],
        "retrieved": [
            Source(url=d["url"], title=d["title"], score=d["score"]) 
            for d in docs
        ],
        "response_time_seconds": time.time() - t0,
    }
    
    # Cache it
    cache[ck] = response_data
    
    return AskResponse(**response_data)


@app.get("/health")
def health():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "service": "ScriptBees RAG API",
        "embeddings_loaded": retriever is not None,
        "num_documents": len(retriever.pages) if retriever else 0
    }


@app.get("/")
def root():
    """Root endpoint"""
    return {
        "service": "ScriptBees RAG API",
        "version": "2.0.0",
        "endpoints": {
            "/api/ask": "POST - Ask a question",
            "/health": "GET - Health check"
        }
    }