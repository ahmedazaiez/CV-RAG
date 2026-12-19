from pathlib import Path

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"          # put your CV here (PDF or .txt)
DB_DIR = BASE_DIR / "chroma_db"       # vector store lives here
COLLECTION = "cv_docs"

# Step 2: chunking (in characters, roughly 4 chars per token)
CHUNK_SIZE = 600
CHUNK_OVERLAP = 150

# Step 3: embedding model (runs locally, no API key needed)
EMBED_MODEL = "BAAI/bge-small-en-v1.5"

# Step 7: retrieval
TOP_K = 8

# Step 10: generation
LLM_MODEL = "qwen/qwen3.8-27b"
