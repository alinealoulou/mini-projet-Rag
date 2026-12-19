import html
import re
from operator import itemgetter
import streamlit as st
from rag.config import (DOCUMENTS, EMBEDDING_MODEL, LLM_MODEL, RERANK_CANDIDATES,
                        RERANK_MODEL, SIMILARITY_THRESHOLD, TOP_K)
from rag.embeddings import get_embedding_model
from rag.pipeline import answer, answer_cache, get_retriever

APP_NAME = "Dalil"                      
APP_SUBTITLE = ("Assistant administratif pour les étudiants tunisiens : bourses, prêt "
                "universitaire et régime LMD. Réponses fondées sur les documents officiels, "
                "avec leurs sources.")
METHODS = {
    "Dense (sémantique)": "dense",
    "BM25 (mots exacts)": "bm25",
    "Hybride (dense + BM25, RRF)": "hybrid",
}

EXAMPLES = [
    "Quel est le montant du prêt universitaire ?",
    "Quels documents faut-il fournir pour une bourse quand on est nouveau bachelier ?",
    "Combien de bourses la Hongrie offre-t-elle pour le mastère ?",
    "Comment est calculée la moyenne d'un élément en régime mixte ?",
]

st.set_page_config(page_title=f"{APP_NAME} · Assistant étudiant", page_icon=":material/smart_toy:",
                   layout="wide")

LOGO_SVG = """
<svg width="46" height="46" viewBox="0 0 46 46" xmlns="http://www.w3.org/2000/svg">
  <defs><linearGradient id="lg" x1="0" y1="0" x2="1" y2="1">
    <stop offset="0" stop-color="#E7A6C8"/><stop offset="1" stop-color="#8E80DB"/></linearGradient></defs>
  <rect width="46" height="46" rx="12" fill="url(#lg)"/>
  <line x1="23" y1="9" x2="23" y2="14" stroke="white" stroke-width="2" stroke-linecap="round"/>
  <circle cx="23" cy="8" r="2" fill="white"/>
  <rect x="11" y="14" width="24" height="19" rx="6" fill="white"/>
  <circle cx="18.5" cy="23" r="2.6" fill="#6D5BD0"/><circle cx="27.5" cy="23" r="2.6" fill="#6D5BD0"/>
  <rect x="18" y="28" width="10" height="1.8" rx="0.9" fill="#6D5BD0"/>
  <rect x="8" y="20" width="3" height="7" rx="1.5" fill="white"/><rect x="35" y="20" width="3" height="7" rx="1.5" fill="white"/>
</svg>"""

_ICON_PATHS = {
    "settings": '<line x1="21" y1="4" x2="14" y2="4"/><line x1="10" y1="4" x2="3" y2="4"/>'
                '<line x1="21" y1="12" x2="12" y2="12"/><line x1="8" y1="12" x2="3" y2="12"/>'
                '<line x1="21" y1="20" x2="16" y2="20"/><line x1="12" y1="20" x2="3" y2="20"/>'
                '<line x1="14" y1="2" x2="14" y2="6"/><line x1="8" y1="10" x2="8" y2="14"/>'
                '<line x1="16" y1="18" x2="16" y2="22"/>',
    "stats": '<line x1="6" y1="20" x2="6" y2="14"/><line x1="12" y1="20" x2="12" y2="9"/>'
             '<line x1="18" y1="20" x2="18" y2="4"/>',
    "corpus": '<path d="M2 4h6a4 4 0 0 1 4 4v13a3 3 0 0 0-3-3H2z"/>'
              '<path d="M22 4h-6a4 4 0 0 0-4 4v13a3 3 0 0 1 3-3h7z"/>',
    "models": '<path d="M12 3l1.9 5.1L19 10l-5.1 1.9L12 17l-1.9-5.1L5 10l5.1-1.9z"/>'
              '<path d="M19 15l.8 2.2L22 18l-2.2.8L19 21l-.8-2.2L16 18l2.2-.8z"/>',
}


def side_title(icon, text):
    svg = (f'<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="white" '
           f'stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">{_ICON_PATHS[icon]}</svg>')
    st.markdown(f'<div class="side-title"><span class="badge">{svg}</span>{text}</div>',
                unsafe_allow_html=True)


DOC_ICON = ('<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="#8A8799" '
            'stroke-width="2" style="vertical-align:-1px"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 '
            '0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6"/></svg>')

# White and grey surfaces, muted violet accent, pink -> violet only as a detail
st.markdown("""
<style>
:root { --accent:#6D5BD0; --text:#1F2333; --muted:#6B6880; --line:#E6E4EE; --soft:#F6F5FA; }

.dalil-header { display:flex; align-items:center; gap:16px; padding: 6px 0 14px;
  border-bottom: 1px solid var(--line); margin-bottom: 18px; position: relative; }
.dalil-header:after { content:""; position:absolute; left:0; bottom:-1px; width:140px; height:2px;
  background: linear-gradient(90deg, #E7A6C8, #8E80DB); }
.dalil-header h1 { margin:0; padding:0; font-size:1.75rem; font-weight:700; color:var(--text); }
.dalil-header p { margin:2px 0 0; color:var(--muted); font-size:0.95rem; }

/* Messenger-style bubbles (containers with key "umsg..." / "amsg...") */
[class*="st-key-umsg"] { background:#FDF0F6; border-radius:18px 18px 4px 18px;
  padding:10px 16px; width:fit-content; max-width:75%; margin-left:auto; margin-bottom:10px;
  color:var(--text); }
[class*="st-key-amsg"] {
  background: linear-gradient(#FFFFFF, #FFFFFF) padding-box,
              linear-gradient(120deg, #E7A6C8, #8E80DB) border-box;
  border:1.5px solid transparent; border-radius:18px 18px 18px 4px;
  padding:14px 18px 20px; max-width:88%; margin-bottom:16px;
  box-shadow: 0 1px 4px rgba(142,128,219,0.10); }

/* Sidebar titles with a gradient icon badge */
.side-title { display:flex; align-items:center; gap:9px; font-weight:600; color:var(--text);
  font-size:1rem; margin:14px 0 8px; }
.side-title .badge { width:26px; height:26px; border-radius:8px; display:inline-flex;
  align-items:center; justify-content:center;
  background: linear-gradient(135deg, #E7A6C8, #8E80DB); }

[data-testid="stSidebar"] { background: var(--soft); border-right: 1px solid var(--line); }

.stButton > button { border-radius:10px; border:1px solid var(--line); background:#FFFFFF;
  color:var(--text); font-size:0.88rem; }
.stButton > button:hover { border-color:var(--accent); color:var(--accent); background:#FAF9FE; }

.src-grid { display:grid; grid-template-columns:repeat(auto-fill, minmax(260px, 1fr));
  gap:10px; margin-top:6px; }
.src-card { background:#FFFFFF; border:1px solid var(--line); border-left:3px solid #8E80DB;
  border-radius:10px; padding:10px 14px; }
.src-card .refs { margin-bottom:4px; }
.src-card .ref { display:inline-block; background:#EFEDFB; color:var(--accent); font-weight:600;
  font-size:0.75rem; border-radius:6px; padding:0 7px; margin-right:4px; }
.src-card .title { font-weight:600; color:var(--text); font-size:0.9rem; line-height:1.3; }
.src-card .meta { color:var(--muted); font-size:0.8rem; margin-top:4px; }
.src-card a { color:var(--accent); text-decoration:none; font-size:0.8rem; }
.src-card a:hover { text-decoration:underline; }

.pills { margin-top:10px; }
.pill { display:inline-block; background:var(--soft); border:1px solid var(--line); color:var(--muted);
  border-radius:999px; padding:1px 10px; margin-right:6px; font-size:0.76rem; }

.nf-card { background:#FFF9EE; border:1px solid #F1DDB0; border-left:3px solid #E3B54F;
  border-radius:10px; padding:12px 16px; color:var(--text); }

.chunk-card { background:#FFFFFF; border:1px solid var(--line); border-radius:8px;
  padding:8px 12px; margin-bottom:8px; font-size:0.84rem; }
.chunk-card .head { color:var(--accent); font-weight:600; margin-bottom:4px; }
.chunk-card .body { color:var(--text); white-space:pre-wrap; }

.examples-title { color:var(--muted); font-size:0.85rem; margin:8px 0 4px; }
</style>
""", unsafe_allow_html=True)


# Heavy resources are loaded once and shared by every rerun of the script
@st.cache_resource(show_spinner="Chargement du modèle d'embeddings et de l'index…")
def warm_up(method):
    get_embedding_model()
    get_retriever(method)
    return True


# Session state: conversation history kept during the session
if "history" not in st.session_state:
    st.session_state.history = []      
if "pending" not in st.session_state:
    st.session_state.pending = None    # example question that was clicked

NOT_ANSWERED = ("below_threshold", "not_found")


# Sidebar: settings, statistics, corpus
with st.sidebar:
    side_title("settings", "Paramètres")
    method_label = st.selectbox(
        "Méthode de recherche", list(METHODS),
        help="Dense = recherche par le sens (embeddings). BM25 = recherche par mots exacts. "
             "Hybride = les deux, fusionnés par Reciprocal Rank Fusion.")
    method = METHODS[method_label]
    k = st.slider("Nombre d'extraits (top-k)", min_value=1, max_value=10, value=TOP_K,
                  help="Combien d'extraits sont donnés au LLM. 5 est un bon compromis.")
    use_rerank = st.toggle("Reranking (cross-encoder)", value=False,
                           help=f"Prend les {RERANK_CANDIDATES} meilleurs extraits de la méthode "
                                "choisie, puis un 2e modèle les relit avec la question et les "
                                "reclasse. Plus précis, un peu plus lent.")
    diagnostic = st.toggle("Mode diagnostic", value=False,
                           help="Affiche, sous chaque réponse, les extraits (chunks) retrouvés "
                                "avec leur score, leur document et leur page.")
    if st.button("Effacer l'historique", icon=":material/delete:", use_container_width=True):
        st.session_state.history = []
        st.rerun()

    side_title("stats", "Statistiques de la session")
    hist = st.session_state.history
    n_q = len(hist)
    avg_t = sum(r["seconds"] for r in hist) / n_q if n_q else 0.0
    c1, c2 = st.columns(2)
    c1.metric("Questions", n_q)
    c2.metric("Avec sources", sum(r["status"] == "answered" for r in hist))
    c1.metric("Sans réponse", sum(r["status"] in NOT_ANSWERED for r in hist))
    c2.metric("Temps moyen", f"{avg_t:.1f} s")
    c1.metric("Depuis le cache", sum(r.get("cached", False) for r in hist))
    if c2.button("Vider le cache", icon=":material/cached:", use_container_width=True,
                 help="Les réponses déjà calculées sont gardées en mémoire. "
                      "Ce bouton force un nouveau calcul."):
        answer_cache.clear()

    side_title("corpus", "Corpus")
    for meta in DOCUMENTS.values():
        st.markdown(f"- **{meta['doc_id']}** · [{meta['title']}]({meta['url']})")

    side_title("models", "Modèles")
    st.caption(f"LLM : {LLM_MODEL} (Groq)  \nEmbeddings : {EMBEDDING_MODEL}  \n"
               f"Reranker : {RERANK_MODEL}  \nSeuil de similarité : {SIMILARITY_THRESHOLD}")


# Display helpers
def show_sources(result):
    # One card per document page; excerpts from the same page share the card
    if not result["sources"]:
        return
    groups = {}
    for s in sorted(result["sources"], key=itemgetter("ref")):
        key = (s["source"], s["page"])
        groups.setdefault(key, {**s, "refs": []})["refs"].append(s["ref"])

    cards = []
    for g in groups.values():
        refs = "".join(f'<span class="ref">[{r}]</span>' for r in g["refs"])
        cards.append(
            '<div class="src-card">'
            f'<div class="refs">{refs}</div>'
            f'<div class="title">{html.escape(g["title"])}</div>'
            f'<div class="meta">{DOC_ICON} {html.escape(g["source"])} · page {g["page"]}</div>'
            f'<a href="{html.escape(g["url"])}" target="_blank">Ouvrir la source ↗</a>'
            '</div>')
    st.markdown("**Sources**")
    st.markdown(f'<div class="src-grid">{"".join(cards)}</div>', unsafe_allow_html=True)


def show_stats(result):
    pills = [f"{result['seconds']} s" + (" · depuis le cache" if result.get("cached") else ""),
             f"similarité max {result['best_score']:.3f}",
             f"{result['method']}{' + rerank' if result.get('rerank') else ''} · top-{result['k']}"]
    st.markdown('<div class="pills">' + "".join(f'<span class="pill">{p}</span>' for p in pills)
                + "</div>", unsafe_allow_html=True)


def show_diagnostic(result):
    with st.expander(f"Diagnostic : {len(result['chunks'])} extraits récupérés "
                     f"(statut « {result['status']} », seuil {SIMILARITY_THRESHOLD})",
                     icon=":material/search:"):
        names = {"dense": "cosinus", "bm25": "BM25", "hybrid": "RRF"}
        for c in result["chunks"]:
            extra = ""
            if "first_rank" in c:      # reranked: show the rank before reranking
                extra += f" (avant reranking : #{c['first_rank']} en {result['method']})"
            if "dense_rank" in c:      # hybrid: show the rank given by each method
                d = f"#{c['dense_rank']}" if c["dense_rank"] else "-"
                b = f"#{c['bm25_rank']}" if c["bm25_rank"] else "-"
                extra += f" (dense {d}, BM25 {b})"
            st.markdown(
                '<div class="chunk-card">'
                f'<div class="head">#{c["rank"]} · '
                f'{"rerank" if result.get("rerank") else names.get(result["method"], "score")} '
                f'{c["score"]:.4g}{extra} · {c["chunk_id"]} · '
                f'{html.escape(c["source"])} · page {c["page"]}</div>'
                f'<div class="body">{html.escape(c["text"])}</div></div>',
                unsafe_allow_html=True)


def render_math(text):
    # If the LLM still writes LaTeX (\[ \] or \( \)), convert it so Streamlit shows a formula
    text = re.sub(r"\\\[(.+?)\\\]", r"$$\1$$", text, flags=re.S)
    text = re.sub(r"\\\((.+?)\\\)", r"$\1$", text, flags=re.S)
    return text


def show_answer(result):
    if result["status"] in NOT_ANSWERED:
        st.markdown(f'<div class="nf-card">{html.escape(result["answer"])}</div>',
                    unsafe_allow_html=True)
    else:
        st.markdown(render_math(result["answer"]))
        if result["status"] == "no_citation":
            st.info("Le modèle n'a cité aucun extrait : réponse à vérifier.", icon=":material/info:")
        show_sources(result)
    show_stats(result)
    if diagnostic:
        show_diagnostic(result)


# Main area
st.markdown(
    f'<div class="dalil-header">{LOGO_SVG}'
    f'<div><h1>{APP_NAME}</h1><p>{html.escape(APP_SUBTITLE)}</p></div></div>',
    unsafe_allow_html=True)

warm_up(method)

# History of the session
for i, past in enumerate(st.session_state.history):
    with st.container(key=f"umsg{i}"):          # user bubble (right, light pink)
        st.markdown(past["question"])
    with st.container(key=f"amsg{i}"):          # assistant bubble (left, white)
        show_answer(past)

# Suggested questions: always visible, just above the input box
st.markdown('<div class="examples-title">Questions suggérées</div>', unsafe_allow_html=True)
cols = st.columns(2)
for i, ex in enumerate(EXAMPLES):
    if cols[i % 2].button(ex, key=f"ex{i}", use_container_width=True):
        st.session_state.pending = ex
        st.rerun()

question = st.chat_input("Pose ta question sur les bourses, le prêt ou les études…")
if st.session_state.pending:
    question, st.session_state.pending = st.session_state.pending, None

if question:
    n = len(st.session_state.history)
    with st.container(key=f"umsg{n}"):
        st.markdown(question)
    with st.container(key=f"amsg{n}"):
        try:
            with st.spinner("Recherche dans les documents officiels…"):
                result = answer(question, method=method, k=k, use_rerank=use_rerank)
        except Exception as e:   # e.g. Groq rate limit, missing API key
            st.error(f"Erreur : {e}")
        else:
            st.session_state.history.append(result)
            st.rerun()   
