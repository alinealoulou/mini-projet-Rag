import re
import sys
import unicodedata
import pymupdf
from rag.config import DOCUMENTS, RAW_DIR


def load_documents(raw_dir=RAW_DIR):
    documents = []
    for path in sorted(raw_dir.glob("*.pdf")):
        meta = DOCUMENTS.get(path.name)
        if meta is None:
            print(f"[WARN] {path.name} is not in config.DOCUMENTS, skipped")
            continue
        with pymupdf.open(path) as pdf:
            n_pages = pdf.page_count
        documents.append({
            "doc_id": meta["doc_id"],
            "source": path.name,
            "title": meta["title"],
            "url": meta["url"],
            "path": path,
            "n_pages": n_pages,
        })
    return documents


# Lines that come from the website or the page layout, not from the content
NOISE_LINE_PATTERNS = [
    r"^Page \d+ sur \d+$",
    r"^Voir le site web$",
    r"^Ces informations vous ont-elles été utiles ?.*$",
    r"^Faites parvenir votre voix$",
    r"^IMPORTANT$",
    r"^Source : idaraty\.tn.*$",
    r"^Page consultée le .*$",
    r"^https?://\S+$",
    r"^Dernière mise à jour: .*$",   
]

# OCR mistakes found in doc04 (scanned document)
OCR_FIXES = {
    r"-Of f r-e-de-B-olrrs-es-d'lçtudes-en-flongrie-*": "Offre de bourses d'études en Hongrie",
    r"\bREPUBLIOUE\b": "REPUBLIQUE",
    r"\bDÊ\b": "DE",
    r"\bENSÉIGNEMENT\b": "ENSEIGNEMENT",
    r"\bdô\b": "de",
    r"\blntemationale\b": "Internationale",
    r"\binfonne\b": "informe",
    r"\bEnseignernent\b": "Enseignement",
    r"\benseignernent\b": "enseignement",
    r"\bantées\b": "années",
    r"\bgouvemance\b": "gouvernance",
    r"\bpubiique\b": "publique",
    r"\bcomrne\b": "comme",
    r"\bdiplôrne\b": "diplôme",
    r"\bdiplôraes\b": "diplômes",
    r"\bdeuxièrne\b": "deuxième",
    r"\bfonnation\b": "formation",
    r"\bfonnule\b": "formule",
    r"\bconcemés\b": "concernés",
    r"\btenninale\b": "terminale",
    r"\bprograrnme\b": "programme",
    r"\bprogralrune\b": "programme",
    r"\brninistère\b": "ministère",
    r"\bexanten\b": "examen",
    r"\biuin\b": "juin",
    r"\bétigibilité\b": "éligibilité",
    r"\bDrcmier\b": "premier",
    r"\bcvcle\b": "cycle",
    r"\bOüota\b|\bOuotâ\b": "Quota",
    r"\bMoycnnc\b": "Moyenne",
    r"\bMoyenoe\b": "Moyenne",
    r"\bmoyenncs\b": "moyennes",
    r"\bIangue\b": "langue",
    r"universitaire(?=\d)": "universitaire ",           
    r"\bIa\b": "la",
    r"\bIe\b": "le",
    r"\bIes\b": "les",
    r"\bI'(?=\w)": "l'",
}


def clean_text(text):
   
    text = unicodedata.normalize("NFKC", text)

    lines = []
    for line in text.split("\n"):
        line = re.sub(r"[ \t]+", " ", line).strip()
        if any(re.match(pattern, line) for pattern in NOISE_LINE_PATTERNS):
            continue
        if len(line) <= 2 and line and not line.isalnum():
            continue
        if line in ("I", "l", "x") or (len(line) == 1 and line.isdigit()):
            continue
        lines.append(line)
    text = "\n".join(lines)

    for wrong, right in OCR_FIXES.items():
        text = re.sub(wrong, right, text)
    text = re.sub(r"([a-zà-ÿ])-\n([a-zà-ÿ])", r"\1\2", text)
    text = re.sub(r"(?<=[^\n.:;!?])\n(?=[a-zà-ÿ(])", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def parse_document(doc):
    pages = []
    with pymupdf.open(doc["path"]) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            raw = page.get_text("text")
            text = clean_text(raw)
            if not text:
                print(f"[INFO] {doc['source']} page {page_number}: empty after cleaning -> skipped")
                continue
            pages.append({
                "doc_id": doc["doc_id"],
                "source": doc["source"],
                "title": doc["title"],
                "url": doc["url"],
                "page": page_number,
                "text": text,
                "raw_text": raw,
            })
    return pages


def load_and_parse(raw_dir=RAW_DIR):
    pages = []
    for doc in load_documents(raw_dir):
        pages.extend(parse_document(doc))
    return pages


if __name__ == "__main__":
    pages = load_and_parse()

    if len(sys.argv) == 3:
        doc_id, page_number = sys.argv[1], int(sys.argv[2])
        for p in pages:
            if p["doc_id"] == doc_id and p["page"] == page_number:
                print(f"===== {p['source']} - page {p['page']} - RAW (first 1200 chars) =====")
                print(p["raw_text"][:1200])
                print(f"\n===== {p['source']} - page {p['page']} - CLEANED (first 1200 chars) =====")
                print(p["text"][:1200])
        sys.exit()

    print(f"{len(pages)} pages extracted\n")
    print(f"{'doc_id':<7} {'pages':>5} {'raw chars':>10} {'clean chars':>12}  file")
    for doc_id in sorted(set(p["doc_id"] for p in pages)):
        doc_pages = [p for p in pages if p["doc_id"] == doc_id]
        raw_chars = sum(len(p["raw_text"]) for p in doc_pages)
        clean_chars = sum(len(p["text"]) for p in doc_pages)
        print(f"{doc_id:<7} {len(doc_pages):>5} {raw_chars:>10} {clean_chars:>12}  {doc_pages[0]['source']}")
    total = sum(len(p["text"]) for p in pages)
    print(f"\nTotal: {len(pages)} pages, {total} characters after cleaning")
