import sys
from rag.config import TOP_K
from rag.embeddings import embed_query
from rag.retrievers.base import BaseRetriever
from rag.vectorstore import load_collection
class DenseRetriever(BaseRetriever):
    name = "dense"

    def __init__(self):
        self.collection = load_collection()

    def retrieve(self, question, k=TOP_K):
        result = self.collection.query(
            query_embeddings=[embed_query(question).tolist()],
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )
        # One list per question in the result; we sent only one question
        ids = result["ids"][0]
        texts = result["documents"][0]
        metas = result["metadatas"][0]
        distances = result["distances"][0]

        chunks = []
        for i in range(len(ids)):
            chunks.append({
                "rank": i + 1,
                "score": round(1 - distances[i], 4),  
                "chunk_id": ids[i],
                "text": texts[i],
                **metas[i],
            })
        return chunks


def print_results(question, chunks, full_text=True):
    print(f"\nQuestion: {question}")
    print(f"Top-{len(chunks)} chunks (dense retrieval, cosine similarity):")
    for c in chunks:
        print(f"  [{c['rank']}] score={c['score']:.3f}  {c['chunk_id']:<14} "
              f"{c['source']} (page {c['page']})")
        if full_text:
            print(f"      {c['text'][:300].replace(chr(10), ' ')}...")


# Questions I used to choose the similarity threshold
CALIBRATION_QUESTIONS = [
    ("in corpus", "Quel est le montant du prêt universitaire ?"),
    ("in corpus", "Quels documents faut-il fournir pour une bourse quand on est nouveau bachelier ?"),
    ("in corpus", "Combien de bourses la Hongrie offre-t-elle aux étudiants tunisiens ?"),
    ("NOT in corpus", "Quel est le salaire moyen d'un ingénieur en Allemagne ?"),
    ("NOT in corpus", "Comment obtenir un visa étudiant pour le Canada ?"),
]


if __name__ == "__main__":
    retriever = DenseRetriever()

    if len(sys.argv) >= 2:
        k = int(sys.argv[2]) if len(sys.argv) >= 3 else TOP_K
        print_results(sys.argv[1], retriever.retrieve(sys.argv[1], k))
        sys.exit()

    print("Calibration of the similarity threshold (best score per question):")
    for label, question in CALIBRATION_QUESTIONS:
        top = retriever.retrieve(question, 3)
        print_results(question, top, full_text=False)
        print(f"  -> {label}: best score = {top[0]['score']:.3f}")
