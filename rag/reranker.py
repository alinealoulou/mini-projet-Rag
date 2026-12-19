import sys
from functools import lru_cache
from operator import itemgetter
from rag.config import RERANK_CANDIDATES, RERANK_MODEL, TOP_K
from sentence_transformers import CrossEncoder  

@lru_cache(maxsize=1)
def get_reranker():
    return CrossEncoder(RERANK_MODEL, max_length=512)


def rerank(question, chunks, k=TOP_K):
    if not chunks:
        return []
    pairs = [(question, c["title"] + "\n" + c["text"]) for c in chunks]
    scores = get_reranker().predict(pairs)

    reranked = []
    for c, score in zip(chunks, scores):
        reranked.append({**c, "first_rank": c["rank"], "first_score": c["score"],
                         "score": round(float(score), 4)})
    reranked = sorted(reranked, key=itemgetter("score"), reverse=True)[:k]
    for rank, c in enumerate(reranked, start=1):
        c["rank"] = rank
    return reranked


if __name__ == "__main__":
    from rag.pipeline import get_retriever
    question = sys.argv[1] if len(sys.argv) >= 2 else "Quel est le montant du prêt universitaire ?"
    method = sys.argv[2] if len(sys.argv) >= 3 else "hybrid"
    candidates = get_retriever(method).retrieve(question, RERANK_CANDIDATES)
    print(f"Question: {question}")
    print(f"{len(candidates)} candidates from '{method}', reranked by {RERANK_MODEL}:")
    for c in rerank(question, candidates):
        print(f"  [{c['rank']}] rerank={c['score']:.3f}  (was #{c['first_rank']} in {method})  "
              f"{c['chunk_id']:<14} {c['source']} (page {c['page']})")
