# data/vector_store.py
"""
Builds and queries a persistent ChromaDB vector store
from the free-form procedure/equipment/capability columns.
"""

# import chromadb
# from chromadb.utils import embedding_functions
# import pandas as pd
# from typing import List, Dict, Any
# import re

# CHROMA_PATH = "/tmp/vf_chroma_db"  # Persists within Databricks session
# COLLECTION_NAME = "facility_facts"
import chromadb
from chromadb.utils import embedding_functions
import pandas as pd
from typing import List, Dict, Any
import re
import os

# Save ChromaDB locally inside the backend folder
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHROMA_PATH = os.path.join(BASE_DIR, "chroma_db")
COLLECTION_NAME = "facility_facts"

# ... (Keep the rest of your _get_client, _get_embedding_fn, build_vector_store, and query_vector_store functions EXACTLY as they are) ...

def _get_client() -> chromadb.PersistentClient:
    return chromadb.PersistentClient(path=CHROMA_PATH)

# =======================================================================
# PERFORMANCE FIX: PRE-WARM EMBEDDING MODEL
# Load the model into RAM immediately when the server boots!
# =======================================================================
# print("[vector_store] Loading SentenceTransformer model into memory...")
# GLOBAL_EMB_FN = embedding_functions.SentenceTransformerEmbeddingFunction(
#     model_name="all-MiniLM-L6-v2"
# )
# print("[vector_store] 🚀 Embedding model loaded and ready!")

# def _get_embedding_fn():
#     return GLOBAL_EMB_FN
# =======================================================================
# PERFORMANCE FIX: OUTSOURCE EMBEDDINGS TO HUGGING FACE API
# =======================================================================
print("[vector_store] Connecting to Hugging Face Inference API...")
GLOBAL_EMB_FN = embedding_functions.HuggingFaceEmbeddingFunction(
    api_key=os.getenv("HF_TOKEN"),
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
print("[vector_store] 🚀 Remote Embedding API ready!")

def _get_embedding_fn():
    return GLOBAL_EMB_FN

def build_vector_store(df: pd.DataFrame) -> None:
    """
    Ingests procedure, equipment, capability text into ChromaDB.
    Each row becomes multiple documents (one per fact).
    """
    client = _get_client()
    emb_fn = _get_embedding_fn()

    # Delete and recreate for clean build
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=emb_fn,
        metadata={"hnsw:space": "cosine"}
    )

    documents = []
    metadatas = []
    ids = []
    doc_id = 0

    # Columns to vectorize — adjust these to match your actual CSV column names
    fact_columns = ["procedure", "equipment", "capability"]

    for _, row in df.iterrows():
        facility_name = str(row.get("name", "Unknown"))
        city = str(row.get("address_city", ""))
        region = str(row.get("address_stateorregion", ""))
        pk_id = str(row.get("pk_id", doc_id))

        for col in fact_columns:
            cell_value = str(row.get(col, ""))
            if not cell_value or cell_value == "nan":
                continue

            # Each fact string can be a list stored as text; split on newlines or semicolons

            facts = [
                f.strip() 
                for f in re.split(r"[;\n,]", cell_value) 
                if f.strip()
            ]

            for fact in facts:
                documents.append(fact)
                metadatas.append({
                    "facility_name": facility_name,
                    "city": city,
                    "region": region,
                    "pk_id": pk_id,
                    "fact_type": col,  # "procedure" / "equipment" / "capability"
                })
                ids.append(f"doc_{doc_id}")
                doc_id += 1

    # Batch upsert (ChromaDB handles duplicates)
    BATCH_SIZE = 100
    for i in range(0, len(documents), BATCH_SIZE):
        collection.upsert(
            documents=documents[i:i+BATCH_SIZE],
            metadatas=metadatas[i:i+BATCH_SIZE],
            ids=ids[i:i+BATCH_SIZE],
        )

    print(f"[vector_store] Indexed {doc_id} facts from {len(df)} facilities ✓")


def query_vector_store(
    query: str,
    fact_type: str = None,     # filter to "procedure", "equipment", "capability", or None
    region: str = None,        # optional region filter
    n_results: int = 10,
) -> List[Dict[str, Any]]:
    """
    Semantic search over facility facts.
    Returns list of {text, facility_name, city, region, fact_type, pk_id, distance}
    """
    client = _get_client()
    emb_fn = _get_embedding_fn()
    collection = client.get_collection(COLLECTION_NAME, embedding_function=emb_fn)

    # Build metadata filter
    where_clause = {}
    if fact_type and region:
        where_clause = {"$and": [{"fact_type": fact_type}, {"region": region}]}
    elif fact_type:
        where_clause = {"fact_type": fact_type}
    elif region:
        where_clause = {"region": region}

    query_kwargs = {
        "query_texts": [query],
        "n_results": min(n_results, collection.count()),
    }
    if where_clause:
        query_kwargs["where"] = where_clause

    results = collection.query(**query_kwargs)

    output = []
    for i, doc in enumerate(results["documents"][0]):
        output.append({
            "text": doc,
            "facility_name": results["metadatas"][0][i]["facility_name"],
            "city": results["metadatas"][0][i]["city"],
            "region": results["metadatas"][0][i]["region"],
            "fact_type": results["metadatas"][0][i]["fact_type"],
            "pk_id": results["metadatas"][0][i]["pk_id"],
            "distance": results["distances"][0][i],
        })

    return output