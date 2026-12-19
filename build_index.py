import argparse
import time
from rag.chunker import build_chunks
from rag.embeddings import embed_chunks
from rag.vectorstore import build_index, describe_index, index_exists


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild", action="store_true", help="delete and rebuild the index")
    args = parser.parse_args()

    if index_exists() and not args.rebuild:
        print("Index already exists -> nothing to do (use --rebuild to force).\n")
    else:
        start = time.time()
        print("[1-2] Loading + parsing + cleaning the PDFs ...")
        print("[3]   Chunking ...")
        chunks = build_chunks()
        print(f"      {len(chunks)} chunks")
        print("[4]   Computing embeddings ...")
        vectors = embed_chunks(chunks)
        print("[5]   Storing in Chroma ...")
        build_index(chunks, vectors)
        print(f"Done in {time.time() - start:.1f} s\n")

    print("===== Vector index =====")
    for key, value in describe_index().items():
        print(f"{key:<17}: {value}")


if __name__ == "__main__":
    main()
