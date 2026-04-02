from sentence_transformers import SentenceTransformer
import chromadb
import time
import os

# Initialize model
# Using all-MiniLM-L6-v2 as requested (small, fast)
model = SentenceTransformer("all-MiniLM-L6-v2")

# Initialize ChromaDB
# Try to use PersistentClient (modern API)
try:
    client = chromadb.PersistentClient(path="./chroma_db")
except AttributeError:
    # Fallback for older chromadb versions
    from chromadb.config import Settings
    client = chromadb.Client(Settings(chroma_db_impl="duckdb+parquet", persist_directory="chroma_db"))

# Create or get collection
collection = client.get_or_create_collection("edge_logs")

def upsert_events(events):
    if not events:
        return
        
    texts = []
    metadatas = []
    ids = []
    
    for e in events:
        # Generate a unique ID if not present, using timestamp
        ts = e.get("timestamp", str(time.time()))
        # simple ID strategy: timestamp + index or similar uniqueness if needed
        # For this MVP, using timestamp as ID might cause collisions if multiple events have same ms.
        # But we'll follow the recipe.
        ids.append(str(ts)) 
        
        # Text to embed
        texts.append(e.get("message", str(e)))
        
        # Metadata
        metadatas.append({
            "type": str(e.get("type", "unknown")),
            "rule": str(e.get("rule", "")),
            "track_id": str(e.get("track_id", ""))
        })
        
    # Generate embeddings
    embs = model.encode(texts).tolist()
    
    # Upsert to Chroma
    collection.upsert(
        ids=ids,
        metadatas=metadatas,
        documents=texts,
        embeddings=embs
    )

def retrieve_relevant(query, k=6):
    q_emb = model.encode([query]).tolist()[0]
    results = collection.query(query_embeddings=[q_emb], n_results=k)
    
    if not results or not results['documents']:
        return []

    docs = results["documents"][0]
    metas = results["metadatas"][0] if results["metadatas"] else [{}] * len(docs)
    
    return list(zip(docs, metas))

def build_prompt(query, results):
    header = "You are an on-device assistant for an Edge AI Surveillance system. Use ONLY the facts in the logs below to answer user query concisely.\n\n"
    context = "\n\n".join(f"[{m.get('type')}] {d}" for d,m in results)
    return header + "Logs:\n" + context + "\n\nUser question: " + query + "\nAnswer:"
