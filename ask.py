"""Query phase: steps 5-11 (query, embed, retrieve, prompt, generate, cite)."""
import os
import sys
import chromadb
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

import config

load_dotenv()


# Steps 6-7: embed the query, retrieve top-k chunks
def retrieve(question, model, col, k=config.TOP_K):
    q_vec = model.encode([question]).tolist()
    res = col.query(query_embeddings=q_vec, n_results=k)
    return [
        {"text": t, "meta": m, "distance": d}
        for t, m, d in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
    ]


# Step 9: build the prompt
def build_prompt(question, hits):
    context = "\n\n".join(
        f"[{i + 1}] ({h['meta']['source']}, chunk {h['meta']['chunk']})\n{h['text']}"
        for i, h in enumerate(hits)
    )
    return (
        "Answer the question using ONLY the CV excerpts below. "
        "If the answer is not in them, say you don't know. "
        "Cite excerpts like [1], [2].\n\n"
        f"CV excerpts:\n{context}\n\nQuestion: {question}"
    )


# Step 10: generate
def generate(prompt):
    import requests
    r = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {os.getenv('GROQ_API_KEY')}"},
        json={
            "model": config.LLM_MODEL,
            "max_tokens": 600,
            "messages": [{"role": "user", "content": prompt}],
        },
        timeout=60,
    )
    if not r.ok:
        raise RuntimeError(f"Groq error {r.status_code}: {r.text}")
    return r.json()["choices"][0]["message"]["content"]


def main():
    if len(sys.argv) < 2:
        sys.exit('Usage: python ask.py "your question" [--no-llm]')
    question = sys.argv[1]
    no_llm = "--no-llm" in sys.argv or not os.getenv("GROQ_API_KEY")

    model = SentenceTransformer(config.EMBED_MODEL)
    col = chromadb.PersistentClient(path=str(config.DB_DIR)).get_collection(config.COLLECTION)

    hits = retrieve(question, model, col)
    print("\n=== Retrieved chunks (steps 6-7) ===")
    for i, h in enumerate(hits, 1):
        score = 1 - h["distance"]
        print(f"[{i}] score={score:.3f} chunk {h['meta']['chunk']}: {h['text'][:200]}...\n")

    if no_llm:
        print("(No GROQ_API_KEY set or --no-llm used: stopping after retrieval.)")
        return

    prompt = build_prompt(question, hits)           # step 9
    answer = generate(prompt)                       # step 10
    print("=== Answer ===")
    print(answer)
    print("\n=== Sources (step 11) ===")                 # step 11
    for i, h in enumerate(hits, 1):
        print(f"[{i}] {h['meta']['source']} (chunk {h['meta']['chunk']})")


if __name__ == "__main__":
    main()
