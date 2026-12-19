import re
import sys
import unicodedata
from rank_bm25 import BM25Okapi
from rag.config import TOP_K
from rag.retrievers.base import BaseRetriever
from rag.vectorstore import load_collection

# Common French words that say nothing about the topic of a question
STOPWORDS = set("""
a au aux avec ce ces cet cette d dans de des du elle en est et etre il ils je
l la le les leur lui m ma mais me meme mes mon n ne nos notre nous on ou par
pas pour qu que qui s sa se ses son sont sur t ta te tes ton tu un une vos
votre vous y c j quel quelle quels quelles quoi comment combien peut peuvent
faut si
""".split())


def tokenize(text):
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(ch for ch in text if not unicodedata.combining(ch))  # é -> e
    words = re.findall(r"[a-z0-9]+", text)
    return [w for w in words if w not in STOPWORDS and (len(w) > 1 or w.isdigit())]


class BM25Retriever(BaseRetriever):
    name = "bm25"

    def __init__(self):
       
        data = load_collection().get(include=["documents", "metadatas"])
        self.ids = data["ids"]
        self.texts = data["documents"]
        self.metas = data["metadatas"]
        # The title is added to each chunk, like for the embeddings
        corpus = []
        for text, meta in zip(self.texts, self.metas):
            corpus.append(tokenize(meta["title"] + " " + text))
        self.bm25 = BM25Okapi(corpus)

    def retrieve(self, question, k=TOP_K):
        scores = self.bm25.get_scores(tokenize(question))
        best = (-scores).argsort(kind="stable")[:k]
        chunks = []
        for rank, i in enumerate(best, start=1):
            chunks.append({
                "rank": rank,
                "score": round(float(scores[i]), 4),  
                "chunk_id": self.ids[i],
                "text": self.texts[i],
                **self.metas[i],
            })
        return chunks


if __name__ == "__main__":
    question = sys.argv[1] if len(sys.argv) >= 2 else "Quel est le montant du prêt universitaire ?"
    k = int(sys.argv[2]) if len(sys.argv) >= 3 else TOP_K
    print(f"Question       : {question}")
    print(f"Question tokens: {tokenize(question)}")
    print(f"Top-{k} chunks (BM25 score, higher = more shared rare words):")
    for c in BM25Retriever().retrieve(question, k):
        print(f"  [{c['rank']}] score={c['score']:.2f}  {c['chunk_id']:<14} "
              f"{c['source']} (page {c['page']})")
        print(f"      {c['text'][:200].replace(chr(10), ' ')}...")
