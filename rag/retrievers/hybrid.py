import sys
from operator import itemgetter
from rag.config import TOP_K
from rag.retrievers.base import BaseRetriever
from rag.vectorstore import load_collection
K_RRF = 60


class HybridRetriever(BaseRetriever):
    name = "hybrid"

    def __init__(self, dense, bm25):
        self.dense = dense
        self.bm25 = bm25
        self.n_candidates = load_collection().count()

    def retrieve(self, question, k=TOP_K):
        fused = {}
        for method, retriever in (("dense", self.dense), ("bm25", self.bm25)):
            for c in retriever.retrieve(question, self.n_candidates):
                if c["chunk_id"] not in fused:
                    fused[c["chunk_id"]] = {**c, "score": 0.0, "dense_rank": None, "bm25_rank": None}
                fused[c["chunk_id"]]["score"] += 1 / (K_RRF + c["rank"])
                fused[c["chunk_id"]][method + "_rank"] = c["rank"]  # shown in the diagnostic mode

        best = sorted(fused.values(), key=itemgetter("score"), reverse=True)[:k]
        for rank, c in enumerate(best, start=1):
            c["rank"] = rank
            c["score"] = round(c["score"], 4)
        return best


if __name__ == "__main__":
    from rag.retrievers.bm25 import BM25Retriever
    from rag.retrievers.dense import DenseRetriever

    question = sys.argv[1] if len(sys.argv) >= 2 else "Quel est le montant du prêt universitaire ?"
    k = int(sys.argv[2]) if len(sys.argv) >= 3 else TOP_K
    hybrid = HybridRetriever(DenseRetriever(), BM25Retriever())
    print(f"Question: {question}")
    print(f"Top-{k} chunks (hybrid RRF, K={K_RRF}, full rankings of {hybrid.n_candidates} chunks):")
    for c in hybrid.retrieve(question, k):
        dense = f"#{c['dense_rank']}" if c["dense_rank"] else "-"
        bm25 = f"#{c['bm25_rank']}" if c["bm25_rank"] else "-"
        print(f"  [{c['rank']}] rrf={c['score']:.4f}  dense {dense:<4} bm25 {bm25:<4} "
              f"{c['chunk_id']:<14} {c['source']} (page {c['page']})")
