import copy
import re
import sys
import time
from rag.config import (LLM_MODEL, NOT_FOUND_MESSAGE, RERANK_CANDIDATES,
                        SIMILARITY_THRESHOLD, TOP_K)
from rag.generator import generate
from rag.prompts import build_prompt
# Each retriever is created once (loading the index and the models takes time)
retrievers = {}

# Same question + same settings gives the same answer (temperature 0),
# so answers are kept in memory until the app restarts
answer_cache = {}


def get_retriever(method="dense"):
    if method not in retrievers:
        if method == "dense":
            from rag.retrievers.dense import DenseRetriever
            retrievers[method] = DenseRetriever()
        elif method == "bm25":
            from rag.retrievers.bm25 import BM25Retriever
            retrievers[method] = BM25Retriever()
        elif method == "hybrid":
            from rag.retrievers.hybrid import HybridRetriever
            retrievers[method] = HybridRetriever(get_retriever("dense"), get_retriever("bm25"))
        else:
            raise ValueError(f"Unknown retrieval method: {method}")
    return retrievers[method]


def best_dense_score(question, chunks, method):
    if method == "dense":
        return chunks[0]["score"] if chunks else 0.0
    top = get_retriever("dense").retrieve(question, 1)
    return top[0]["score"] if top else 0.0


def cited_sources(text, chunks):
    numbers = []
    for group in re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", text):
        for n in group.split(","):
            n = int(n)
            if n not in numbers:
                numbers.append(n)

    sources = []
    for n in numbers:
        if 1 <= n <= len(chunks):  
            c = chunks[n - 1]
            sources.append({"ref": n, "chunk_id": c["chunk_id"], "source": c["source"],
                            "title": c["title"], "page": c["page"], "url": c["url"]})
    return sources


def answer(question, method="dense", k=TOP_K, threshold=SIMILARITY_THRESHOLD, use_rerank=False):
    start = time.time()
    question = question.strip()

    cache_key = (" ".join(question.lower().split()), method, k, threshold, use_rerank, LLM_MODEL)
    if cache_key in answer_cache:
        result = copy.deepcopy(answer_cache[cache_key]) 
        result.update(question=question, cached=True, seconds=round(time.time() - start, 2))
        return result

    if use_rerank:
        from rag.reranker import rerank
        candidates = get_retriever(method).retrieve(question, RERANK_CANDIDATES)
        chunks = rerank(question, candidates, k)
        best_score = best_dense_score(question, candidates, method)
    else:
        chunks = get_retriever(method).retrieve(question, k)
        best_score = best_dense_score(question, chunks, method)

    result = {"question": question, "chunks": chunks, "best_score": best_score,
              "method": method, "k": k, "rerank": use_rerank, "model": LLM_MODEL,
              "cached": False}


    if best_score < threshold:
        result.update(answer=NOT_FOUND_MESSAGE, sources=[], status="below_threshold")
    else:
        text = generate(build_prompt(question, chunks))
        # gpt-oss sometimes writes 【1】 instead of [1]
        text = text.replace("【", "[").replace("】", "]")
        sources = cited_sources(text, chunks)
        refused = NOT_FOUND_MESSAGE.split(".")[0] in text
        if refused and not sources:
            result.update(answer=NOT_FOUND_MESSAGE, sources=[], status="not_found")
        else:
            result.update(answer=text, sources=sources,
                          status="answered" if sources else "no_citation")

    result["seconds"] = round(time.time() - start, 2)
    answer_cache[cache_key] = result
    return result


def print_result(r):
    print(f"\nQuestion : {r['question']}")
    print(f"Status: {r['status']} (best score {r['best_score']:.3f}, "
          f"method={r['method']}, k={r['k']}, {r['seconds']} s)")
    print(f"\nRéponse :\n{r['answer']}\n")
    if r["sources"]:
        print("Sources citées :")
        for s in r["sources"]:
            print(f"  [{s['ref']}] {s['title']} - {s['source']}, page {s['page']}")
            print(f"       {s['url']}")
    else:
        print("Sources citées : aucune")


if __name__ == "__main__":
    question = sys.argv[1] if len(sys.argv) >= 2 else "Quel est le montant du prêt universitaire ?"
    print_result(answer(question))
