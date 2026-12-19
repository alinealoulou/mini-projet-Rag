# Dalil: RAG assistant for Tunisian students

Dalil means "the guide" in Arabic. It answers questions about student paperwork in Tunisia: university grants, the university loan, grants to study in Hungary and the LMD study rules

It only answers from 5 official documents and it shows the source of each answer (document and page). If the answer is not in the documents, it says so and does not guess

Mini project RAG, module Prompt Engineering & Agentic IA, 5th year Génie Informatique DS, 2026/2027

## Corpus

5 public PDF files in French, all from Tunisian sources, 19 pages in total. The files are in `data/raw/`. The full list with links and dates is in `data/SOURCES.md`

| Document | Topic | Format | Pages | Source |
|---|---|---|---|---|
| doc01_bourse_nouveau_bachelier.pdf | University grant, new bachelor | Web page saved as PDF | 1 | idaraty.tn |
| doc02_bourse_ancien_etudiant.pdf | University grant, former student (first time) | Web page saved as PDF | 2 | idaraty.tn |
| doc03_pret_universitaire_oou.pdf | University loan (OOU) | Web page saved as PDF | 2 | idaraty.tn |
| doc04_bourses_hongrie_2026_2027.pdf | Grants to study in Hungary 2026-2027 | Scanned PDF with OCR text | 5 | MESRS, shared by ISI Kef |
| doc05_guide_lmd_isgis.pdf | LMD student guide of ISGIS Sfax | Text PDF | 9 | isgis.rnu.tn |

For doc01 to doc03, the useful text of the idaraty.tn page was copied into a PDF, without the site menus and footer. doc04 is a scan, so its text still has some OCR errors

## How it works

The pipeline has 8 steps. Each step is in its own file in the `rag/` folder

1. **Loading:** `rag/loader.py`, `load_documents()` finds the PDF files and their title and URL from `rag/config.py`
2. **Parsing and cleaning:** `rag/loader.py`, `parse_document()` reads the text page by page with PyMuPDF, then `clean_text()` removes noise lines (page numbers, site buttons, dates), fixes some OCR mistakes of doc04 and joins cut lines. Result: 18 non empty pages, 38,277 characters
3. **Chunking:** `rag/chunker.py`, `chunk_pages()` cuts each page with LangChain `RecursiveCharacterTextSplitter` (800 characters, overlap 120). Each chunk keeps its metadata: `chunk_id` (like `doc05_p4_c2`), document, title, URL and page. Result: 69 chunks
4. **Embeddings:** `rag/embeddings.py`, `embed_chunks()` and `embed_query()` use `intfloat/multilingual-e5-small` (384 dimensions, up to 512 tokens). The document title is added before each chunk
5. **Indexing:** `rag/vectorstore.py`, `build_index()` saves the 69 vectors in a ChromaDB collection on disk (`data/index/`), cosine distance, HNSW index
6. **Retrieval:** `rag/retrievers/` returns the top k chunks (k = 5 by default)
7. **Augmentation:** `rag/prompts.py`, `build_prompt()` puts the rules in the system message, then the numbered chunks [1] to [5] with their source and page, then the question
8. **Generation:** `rag/generator.py`, `generate()` calls the model `openai/gpt-oss-120b` on Groq with temperature 0

`rag/pipeline.py`, `answer()` runs steps 6 to 8 for one question and returns the answer with its sources

### Retrieval methods

The method can be chosen in the app

- **Dense** (default): `rag/retrievers/dense.py`, search by meaning with the e5 vectors in Chroma
- **BM25:** `rag/retrievers/bm25.py`, search by exact words with `rank_bm25`, good for numbers and precise terms
- **Hybrid:** `rag/retrievers/hybrid.py`, mixes the dense and BM25 rankings with Reciprocal Rank Fusion (score = sum of 1 / (60 + rank))
- **Reranking:** `rag/reranker.py`, the cross encoder `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` reads the 20 best candidates together with the question and keeps the 5 best
- **Cache:** `answer_cache` in `rag/pipeline.py`. The same question with the same settings gets its answer back at once, without a new call to the model

### When the answer is not in the documents

- **Similarity threshold:** if the best cosine similarity between the question and the chunks is under 0.82, the question is not sent to the model and the refusal message is shown. The value was chosen with tests: questions covered by the corpus gave 0.880 to 0.886, questions outside it gave 0.813 to 0.843
- **Prompt rule:** the model has to answer with an exact refusal sentence when the chunks do not contain the answer. In that case no source is shown
- **Citations:** a number [n] that does not match a chunk is ignored, so no fake source can be shown

## Installation

Python 3.13 was used (Windows)

```
git clone https://github.com/<user>/<repo>.git
cd <repo>
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On Linux or Mac, activate with `source .venv/bin/activate`

Then copy `.env.example` to `.env` and put a Groq API key in it (free key on console.groq.com)

```
GROQ_API_KEY=your_key_here
```

The `.env` file is in `.gitignore`, so the key is never pushed

## Run

Build the index once (about 1 minute):

```
python build_index.py
```

Use `python build_index.py --rebuild` to build it again after changing the documents or the chunking

Start the app:

```
streamlit run app.py
```

The first run downloads the embedding model and the reranker from Hugging Face, so it takes a few minutes. After that, one question takes a few seconds

In the app:

- the sidebar has the retrieval method, top k, reranking, diagnostic mode and a button to clear the cache
- each answer shows its sources as cards (document, page, link)
- the diagnostic mode shows the chunks really retrieved, with their score and their rank before reranking
- the session stats show the number of questions, answers with sources, refusals, mean time and cache hits

## Test each step in the terminal

```
python -m rag.loader                 # cleaning summary
python -m rag.loader doc04 1         # raw and cleaned text of one page
python -m rag.chunker                # chunk stats and two example chunks
python -m rag.embeddings             # dimension and a similarity check
python -m rag.retrievers.dense "Quel est le montant du prêt universitaire ?"
python -m rag.retrievers.bm25 "Quel est le montant du prêt universitaire ?"
python -m rag.retrievers.hybrid "Quel est le montant du prêt universitaire ?"
python -m rag.reranker "Quel est le montant du prêt universitaire ?" hybrid
python -m rag.prompts "Quel est le montant du prêt universitaire ?"
python -m rag.pipeline "Quel est le montant du prêt universitaire ?"
```

## Test results

Hybrid search with reranking, top 5

| Test | Question | Result |
|---|---|---|
| T1 | Quel est le montant du prêt universitaire ? | 600 TND then 800 TND, doc03 page 1 |
| T2 | Combien de bourses la Hongrie offre-t-elle pour le mastère ? | 130 grants, doc04 page 3 |
| T3 | Peut-on cumuler une bourse universitaire avec une autre aide ? | No, with 2 sources: doc02 and doc03 |
| T4 | Je n'ai pas eu la moyenne cette année, est-ce que je peux quand même monter en 2e année ? | Yes with at least 45 credits out of 60, doc05 page 4 |
| T5 | Quel est le montant mensuel de la bourse nationale en Tunisie ? | Refusal, no source shown |

## Limits

- doc04 is a scan, and some OCR errors end up in the answers (T2 says "Mastère 3")
- chunks are cut page by page, and a rule can be split between two chunks (T4)
- the 0.82 threshold is fixed, and a question in very familiar words can get close to it
- the chat history is shown in the app but it is not sent to the model, so each question is answered on its own
- the cache is kept in memory only, so it is empty again after a restart

## Project structure

```
app.py                  Streamlit app
build_index.py          builds the Chroma index (steps 1 to 5)
requirements.txt
.env.example            template for the Groq key
data/raw/               the 5 PDF files
data/SOURCES.md         list of sources with links
data/index/             Chroma index (created by build_index.py, not in git)
rag/config.py           all settings: paths, documents, models, k, threshold
rag/loader.py           loading, parsing, cleaning
rag/chunker.py          chunking and metadata
rag/embeddings.py       embeddings
rag/vectorstore.py      Chroma index
rag/retrievers/         dense, BM25 and hybrid search
rag/reranker.py         cross encoder reranking
rag/prompts.py          prompt template
rag/generator.py        Groq call
rag/pipeline.py         full pipeline, safeguards, cache
```
