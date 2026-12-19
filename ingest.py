"""Indexing phase: steps 1-4 (collect, chunk, embed, store)."""
import sys
from pypdf import PdfReader
import chromadb
from sentence_transformers import SentenceTransformer

import config


# Step 1: collect documents
def load_documents():
    docs = []
    for path in sorted(config.DATA_DIR.glob("*")):
        if path.suffix.lower() == ".pdf":
            reader = PdfReader(path)
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
        elif path.suffix.lower() in {".txt", ".md"}:
            text = path.read_text(encoding="utf-8")
        else:
            continue
        docs.append({"source": path.name, "text": text})
    return docs


# Step 2: clean and chunk
def chunk_text(text, size=config.CHUNK_SIZE, overlap=config.CHUNK_OVERLAP):
    text = " ".join(text.split())  # collapse whitespace
    chunks, start = [], 0
    while start < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap
    return chunks


def main():
    docs = load_documents()
    if not docs:
        sys.exit(f"No PDF/TXT/MD file found in {config.DATA_DIR}. Add your CV there first.")

    chunks, metas, ids = [], [], []
    for doc in docs:
        for i, chunk in enumerate(chunk_text(doc["text"])):
            chunks.append(chunk)
            metas.append({"source": doc["source"], "chunk": i})
            ids.append(f"{doc['source']}-{i}")
    print(f"[1-2] {len(docs)} document(s) -> {len(chunks)} chunks")

    # Step 3: embed
    model = SentenceTransformer(config.EMBED_MODEL)
    vectors = model.encode(chunks, show_progress_bar=True).tolist()
    print(f"[3] embedded: vector size = {len(vectors[0])}")

    # Step 4: store
    client = chromadb.PersistentClient(path=str(config.DB_DIR))
    try:
        client.delete_collection(config.COLLECTION)  # rebuild from scratch
    except Exception:
        pass
    col = client.create_collection(config.COLLECTION, metadata={"hnsw:space": "cosine"})
    col.add(ids=ids, documents=chunks, embeddings=vectors, metadatas=metas)
    print(f"[4] stored {col.count()} chunks in {config.DB_DIR}")


if __name__ == "__main__":
    main()
