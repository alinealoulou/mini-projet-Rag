from functools import lru_cache
from rag.config import EMBEDDING_MODEL, PASSAGE_PREFIX, QUERY_PREFIX
from sentence_transformers import SentenceTransformer  # noqa: E402


@lru_cache(maxsize=1)
def get_embedding_model():
    return SentenceTransformer(EMBEDDING_MODEL)


def chunk_to_passage(chunk):
    return f"{PASSAGE_PREFIX}{chunk['title']}\n{chunk['text']}"


def embed_chunks(chunks, batch_size=16):
    passages = [chunk_to_passage(c) for c in chunks]
    return get_embedding_model().encode(passages, batch_size=batch_size,normalize_embeddings=True, show_progress_bar=True)


def embed_query(question):
    return get_embedding_model().encode(QUERY_PREFIX + question, normalize_embeddings=True)


if __name__ == "__main__":
    import time
    import numpy as np
    from rag.chunker import build_chunks
    chunks = build_chunks()
    model = get_embedding_model()
    print(f"Model  : {EMBEDDING_MODEL}")
    print(f"Max input length: {model.max_seq_length} tokens")
    start = time.time()
    vectors = embed_chunks(chunks)
    print(f"Encoded {len(chunks)} chunks in {time.time() - start:.1f} s")
    print(f"Matrix shape : {vectors.shape} (chunks x dimensions)")
    print(f"Dimension: {vectors.shape[1]}")
    print(f"Vector norm : {np.linalg.norm(vectors[0]):.3f} (normalised)")
    print(f"First values of {chunks[0]['chunk_id']}: {np.round(vectors[0][:6], 4)}")
    print("\nSimilarity check (cosine, 1 = same meaning):")
    question_vector = embed_query("Combien d'argent donne le prêt universitaire ?")
    position = {c["chunk_id"]: i for i, c in enumerate(chunks)}
    for chunk_id in ("doc03_p1_c0", "doc05_p2_c0"):
        score = float(vectors[position[chunk_id]] @ question_vector)
        print(f"  question 'prêt universitaire' vs {chunk_id}: {score:.3f}")
