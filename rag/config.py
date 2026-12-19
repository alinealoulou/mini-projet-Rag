import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
INDEX_DIR = BASE_DIR / "data" / "index"

load_dotenv(BASE_DIR / ".env")
DOCUMENTS = {
    "doc01_bourse_nouveau_bachelier.pdf": {
        "doc_id": "doc01",
        "title": "Obtention d'une bourse universitaire (nouveau bachelier)",
        "url": "https://www.idaraty.tn/public/fr/procedures/obtention-dune-bourse-universitaire-en-tunisie-nouveau-bachelier",
    },
    "doc02_bourse_ancien_etudiant.pdf": {
        "doc_id": "doc02",
        "title": "Obtention d'une bourse universitaire (ancien étudiant, 1re fois)",
        "url": "https://www.idaraty.tn/public/fr/procedures/obtention-dune-bourse-universitaire-en-tunisie-ancien-etudiant",
    },
    "doc03_pret_universitaire_oou.pdf": {
        "doc_id": "doc03",
        "title": "Obtention d'un prêt universitaire (OOU)",
        "url": "https://www.idaraty.tn/public/fr/procedures/obtention-pret-universitaire-oou",
    },
    "doc04_bourses_hongrie_2026_2027.pdf": {
        "doc_id": "doc04",
        "title": "Offre de bourses d'études en Hongrie 2026-2027 (MESRS)",
        "url": "https://isikef.rnu.tn/userfiles/files/AU2526/ANNONCE/BOURSE/Bourse%20%20d'etude%20hongrie.pdf",
    },
    "doc05_guide_lmd_isgis.pdf": {
        "doc_id": "doc05",
        "title": "Le Guide LMD de l'Étudiant ISGIS (2026)",
        "url": "https://isgis.rnu.tn/userfiles/files/GUIDE%20ETUDIANT%20ISGIS.pdf",
    },
}

CHUNK_SIZE = 800      # characters
CHUNK_OVERLAP = 120

# MiniLM was my first choice but it cuts the text at 128 tokens (~500 chars) shorter than my chunks. e5 reads up to 512 tokens.
EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
QUERY_PREFIX = "query: "      # e5 expects these prefixes
PASSAGE_PREFIX = "passage: "
COLLECTION_NAME = "admin_tn"
TOP_K = 5

# Best cosine score measured on my test questions:
# in the corpus 0.880 to 0.886, out of the corpus 0.813 to 0.843
SIMILARITY_THRESHOLD = 0.82

RERANK_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
RERANK_CANDIDATES = 20
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-120b")
TEMPERATURE = 0.0
REASONING_EFFORT = os.getenv("REASONING_EFFORT", "low")
NOT_FOUND_MESSAGE = (
    "Je ne trouve pas cette information dans les documents officiels "
    "dont je dispose. Je préfère ne pas répondre plutôt que de risquer "
    "une information fausse."
)


if __name__ == "__main__":
    print("BASE_DIR:", BASE_DIR)
    print("RAW_DIR exists:", RAW_DIR.exists())
    print("Documents listed:", len(DOCUMENTS))
    print("Chunking :", CHUNK_SIZE, "/", CHUNK_OVERLAP, "characters")
    print("Embedding model:", EMBEDDING_MODEL)
    print("LLM model:", LLM_MODEL)
    print("GROQ_API_KEY set:", bool(GROQ_API_KEY))
