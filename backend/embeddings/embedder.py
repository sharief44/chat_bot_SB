#!/usr/bin/env python3
"""
embeddings/embedder.py - OpenAI-only embedder for ScriptBees RAG
NO HEAVY DEPENDENCIES - Only OpenAI API

Usage:
  python embeddings/embedder.py --content-dir ./content --persist-dir ./backend/embeddings
"""

import os
import json
import argparse
from pathlib import Path
from typing import List, Dict
import numpy as np
from tqdm import tqdm
from openai import OpenAI

# -------------------------
# Utilities
# ------------------
# -------pip install python-dotenv
from dotenv import load_dotenv
load_dotenv()

def load_pages_json(path: Path) -> List[Dict]:
    """Load pages.json produced by scraper if present."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        pages = []
        for i, p in enumerate(data):
            pages.append({
                "id": int(p.get("id", i)),
                "url": p.get("url", ""),
                "title": p.get("title", "") or "",
                "text": (p.get("text") or "")[:20000]
            })
        return pages
    except Exception:
        return []


def gather_from_files(content_dir: Path, exts=None, min_len=50) -> List[Dict]:
    """Scan content_dir for files and extract text."""
    if exts is None:
        exts = {".html", ".htm", ".md", ".txt", ".json"}
    docs = []
    for p in sorted(content_dir.rglob("*")):
        if p.is_file() and p.suffix.lower() in exts:
            try:
                txt = p.read_text(encoding="utf-8", errors="ignore")
                txt = " ".join(txt.split())
                if len(txt) < min_len:
                    continue
                docs.append({
                    "id": len(docs),
                    "url": str(p),
                    "title": p.stem,
                    "text": txt[:20000]
                })
            except Exception:
                continue
    return docs


def embed_with_openai(texts: List[str], model_name: str = "text-embedding-3-small"):
    """Generate embeddings using OpenAI API (lightweight model)"""
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    
    embeddings = []
    batch_size = 100  # OpenAI allows up to 2048 texts per request
    
    for i in tqdm(range(0, len(texts), batch_size), desc="OpenAI embeddings"):
        batch = texts[i : i + batch_size]
        try:
            response = client.embeddings.create(
                input=batch,
                model=model_name
            )
            for item in response.data:
                embeddings.append(item.embedding)
        except Exception as e:
            print(f"Error in batch {i}: {e}")
            # Add zero embeddings as fallback
            dim = 1536 if "3-small" in model_name else 1536
            for _ in batch:
                embeddings.append([0.0] * dim)
    
    return np.asarray(embeddings, dtype=np.float32)


def normalize_embeddings(embeddings: np.ndarray) -> np.ndarray:
    """Normalize embeddings for cosine similarity"""
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1, norms)  # Avoid division by zero
    return embeddings / norms


# -------------------------
# Main
# -------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--content-dir", type=str, default="./content")
    parser.add_argument("--persist-dir", type=str, default="./backend/embeddings")
    parser.add_argument("--openai-model", type=str, default="text-embedding-3-small")
    parser.add_argument("--min-len", type=int, default=50)
    args = parser.parse_args()

    # Check for OpenAI API key
    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit("ERROR: OPENAI_API_KEY environment variable not set!")

    content_dir = Path(args.content_dir)
    persist_dir = Path(args.persist_dir)
    persist_dir.mkdir(parents=True, exist_ok=True)

    # Load pages
    scraper_pages_path = content_dir / "pages.json"
    if scraper_pages_path.exists():
        print(f"📄 Loading pages from {scraper_pages_path}")
        pages = load_pages_json(scraper_pages_path)
    else:
        print(f"📁 No pages.json found; scanning files under {content_dir}")
        pages = gather_from_files(content_dir, min_len=args.min_len)

    if not pages:
        raise SystemExit("❌ No documents found. Run scraper first or check content directory.")

    print(f"✅ Found {len(pages)} pages")

    # Generate embeddings
    texts = [p["text"] for p in pages]
    print(f"🤖 Generating embeddings with OpenAI ({args.openai_model})...")
    embeddings = embed_with_openai(texts, args.openai_model)
    
    # Normalize for cosine similarity
    embeddings = normalize_embeddings(embeddings)
    print(f"✅ Generated {len(embeddings)} embeddings (shape: {embeddings.shape})")

    # Prepare output
    pages_out = []
    meta_out = []
    for i, p in enumerate(pages):
        pid = int(p.get("id", i))
        url = p.get("url", "") or ""
        title = p.get("title", "") or ""
        text_preview = (p.get("text") or "")[:4000]
        pages_out.append({
            "id": pid,
            "url": url,
            "title": title,
            "text": text_preview
        })
        meta_out.append({"id": pid, "url": url, "title": title})

    # Save files
    pages_path = persist_dir / "pages.json"
    meta_path = persist_dir / "pages_meta.json"
    embeddings_path = persist_dir / "embeddings.npy"

    with open(pages_path, "w", encoding="utf-8") as f:
        json.dump(pages_out, f, ensure_ascii=False, indent=2)
    
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta_out, f, ensure_ascii=False, indent=2)
    
    # Save embeddings as numpy file
    np.save(str(embeddings_path), embeddings)

    print(f"\n✅ Saved {len(pages_out)} pages to {pages_path}")
    print(f"✅ Saved metadata to {meta_path}")
    print(f"✅ Saved embeddings to {embeddings_path}")
    print(f"📊 Total size: ~{embeddings.nbytes / (1024*1024):.2f} MB")
    print("\n🚀 Done! You can now run the backend server.")


if __name__ == "__main__":
    main()