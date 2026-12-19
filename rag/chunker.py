import sys
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rag.config import CHUNK_OVERLAP, CHUNK_SIZE
from rag.loader import load_and_parse


MIN_CHUNK_CHARS = 60


def make_splitter():
    # Cuts on paragraphs first, then lines, sentences and words
    return RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )


def chunk_pages(pages):
    splitter = make_splitter()
    chunks = []
    # Page by page, so each chunk has exactly one page number to cite
    for page in pages:
        pieces = [p.strip() for p in splitter.split_text(page["text"])]
        pieces = [p for p in pieces if len(p) >= MIN_CHUNK_CHARS]
        for index, text in enumerate(pieces):
            chunks.append({
                "chunk_id": f"{page['doc_id']}_p{page['page']}_c{index}",
                "doc_id": page["doc_id"],
                "source": page["source"],
                "title": page["title"],
                "url": page["url"],
                "page": page["page"],
                "chunk_index": index,
                "text": text,
            })
    return chunks


def build_chunks():
    return chunk_pages(load_and_parse())


def print_chunk(chunk):
    print(f"chunk_id: {chunk['chunk_id']}")
    print(f"doc_id: {chunk['doc_id']} | page: {chunk['page']} | "
          f"source: {chunk['source']} | {len(chunk['text'])} chars")
    print(f"title: {chunk['title']}")
    print(f"url: {chunk['url']}")
    print("text:")
    print("    " + chunk["text"].replace("\n", "\n"))
    print()


if __name__ == "__main__":
    chunks = build_chunks()
    by_id = {c["chunk_id"]: c for c in chunks}
    if len(sys.argv) == 2:
        if sys.argv[1] in by_id:
            print_chunk(by_id[sys.argv[1]])
        else:
            print(f"No chunk with id {sys.argv[1]}")
        sys.exit()

    lengths = [len(c["text"]) for c in chunks]
    print(f"chunk_size={CHUNK_SIZE}  chunk_overlap={CHUNK_OVERLAP}  unit=characters")
    print(f"Total chunks: {len(chunks)}")
    print(f"Length (chars): min={min(lengths)}  avg={sum(lengths) // len(lengths)}  max={max(lengths)}\n")

    print(f"{'doc_id':<7} {'chunks':>6}")
    for doc_id in sorted(set(c["doc_id"] for c in chunks)):
        count = len([c for c in chunks if c["doc_id"] == doc_id])
        print(f"{doc_id:<7} {count:>6}")
    print()

    for chunk_id in ("doc03_p1_c0", "doc05_p2_c0"):
        print_chunk(by_id[chunk_id])
