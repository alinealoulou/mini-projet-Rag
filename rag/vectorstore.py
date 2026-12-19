import chromadb
from chromadb.config import Settings
from rag.config import COLLECTION_NAME, EMBEDDING_MODEL, INDEX_DIR


def get_client():
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(INDEX_DIR), settings=Settings(anonymized_telemetry=False))


def index_exists():
    try:
        return get_client().get_collection(COLLECTION_NAME).count() > 0
    except Exception:  
        return False


def build_index(chunks, vectors):
    client = get_client()
    # Start from an empty collection so that no old chunk stays behind
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        embedding_function=None,  # we give our own e5 vectors
        metadata={"hnsw:space": "cosine", "embedding_model": EMBEDDING_MODEL},
    )
    collection.add(
        ids=[c["chunk_id"] for c in chunks],
        embeddings=[v.tolist() for v in vectors],
        documents=[c["text"] for c in chunks],
        metadatas=[{
            "doc_id": c["doc_id"],
            "source": c["source"],
            "title": c["title"],
            "url": c["url"],
            "page": c["page"],
            "chunk_index": c["chunk_index"],
        } for c in chunks],
    )
    return collection


def load_collection():
    return get_client().get_collection(COLLECTION_NAME)


def describe_index():
    collection = load_collection()
    sample = collection.get(limit=1, include=["embeddings", "metadatas"])
    return {
        "collection": collection.name,
        "vectors": collection.count(),
        "dimension": len(sample["embeddings"][0]),
        "distance": collection.metadata.get("hnsw:space"),
        "index_type": "HNSW (approximate nearest neighbours, built into Chroma)",
        "embedding_model": collection.metadata.get("embedding_model"),
        "path": str(INDEX_DIR),
        "example_id": sample["ids"][0],
        "example_metadata": sample["metadatas"][0],
    }
