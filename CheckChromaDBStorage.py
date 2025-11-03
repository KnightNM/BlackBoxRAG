import os
import chromadb

# Your path
CHROMA_DB_PATH = "./chroma_db"

def get_dir_size(path):
    total = 0
    if os.path.exists(path):
        for root, dirs, files in os.walk(path):
            for file in files:
                total += os.path.getsize(os.path.join(root, file))
    return total

# Check storage
storage_bytes = get_dir_size(CHROMA_DB_PATH)
storage_mb = storage_bytes / (1024 * 1024)

print(f"ChromaDB storage: {storage_bytes:,} bytes ({storage_mb:.2f} MB)")

# Check collection info
try:
    chroma_client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
    collection = chroma_client.get_collection("financial_data")
    doc_count = collection.count()
    print(f"Documents in collection: {doc_count:,}")
    print(f"Average size per document: {storage_bytes/doc_count if doc_count > 0 else 0:.0f} bytes")
except Exception as e:
    print(f"Collection check failed: {e}")