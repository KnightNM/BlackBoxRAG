from openai import OpenAI
from datetime import datetime, timedelta
import os
import glob
import sys
import time
import chromadb
from chromadb.config import Settings
import hashlib

# --- Configuration --- to be put into an environment file afterward hopefully maybe or maybe not who cares
LOCAL_TEXT_DIR = "/Users/knightnm/Downloads/"
EMBEDDING_MODEL = "text-embedding-3-small"
OPENAI_API_KEY = ""
LANGUAGE_MODEL = 'gpt-3.5-turbo'
CHROMA_DB_PATH = "./chroma_db"  # Persistent storage path


client = OpenAI(api_key=OPENAI_API_KEY)


# Initialize ChromaDB
try:
    chroma_client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
    print("ChromaDB client initialized successfully")
except Exception as e:
    print(f"Error initializing ChromaDB client: {e}")
    sys.exit(1)


# --- Helper Functions ---
def load_local_text_files(directory_path):
    if not os.path.isdir(directory_path):
        print(f"INFO: Directory not found: {directory_path}")
        return []
    return glob.glob(os.path.join(directory_path, "Global Fashion Industry Statistics.txt"))


def read_text_files(filepaths):
    texts = []
    for path in filepaths:
        try:
            with open(path, "r", encoding="utf-8") as file:
                texts.append(file.read())
        except:
            try:
                with open(path, "r", encoding="ISO-8859-1") as file:
                    texts.append(file.read())
            except Exception as e:
                print(f"Failed to read {path}: {e}")
    return texts


def chunk_text(text, chunk_size=500, overlap=50):
    words = text.split()
    return [" ".join(words[i:i + chunk_size]) for i in range(0, len(words), chunk_size - overlap)]


def generate_id(text):
    """Generate a unique ID for a text chunk"""
    return hashlib.md5(text.encode()).hexdigest()


def get_ollama_embedding(text):
    """Get embedding using Ollama"""
    try:
        response = client.embeddings.create(model=EMBEDDING_MODEL, input=[text])
        return response.data[0].embedding

    except Exception as e:
        print(f"Error generating embedding: {e}")
        return None


def build_vector_store(chunks, collection_name="financial_data"):
    """Build ChromaDB vector store"""
    try:
        # Try to get existing collection or create new one
        try:
            collection = chroma_client.get_collection(name=collection_name)
            print(f"Using existing collection: {collection_name}")
        except:
            collection = chroma_client.create_collection(
                name=collection_name,
                embedding_function=None  # We'll provide embeddings manually
            )
            print(f"Created new collection: {collection_name}")

        # Check if collection is empty or needs updating
        existing_count = collection.count()
        print(f"Existing documents in collection: {existing_count}")

        if existing_count == 0:
            print("Adding documents to collection...")
            # Prepare data for ChromaDB
            documents = []
            embeddings = []
            ids = []
            metadatas = []

            for i, chunk in enumerate(chunks):
                if chunk and chunk.strip():  # Skip empty chunks
                    embedding = get_ollama_embedding(chunk)
                    if embedding:
                        documents.append(chunk)
                        embeddings.append(embedding)
                        ids.append(generate_id(chunk))
                        metadatas.append({
                            "source": "initial_load",
                            "timestamp": datetime.now().isoformat(),
                            "chunk_id": i
                        })

            # Add to collection in batches
            batch_size = 100
            for i in range(0, len(documents), batch_size):
                batch_docs = documents[i:i + batch_size]
                batch_embeddings = embeddings[i:i + batch_size]
                batch_ids = ids[i:i + batch_size]
                batch_metadatas = metadatas[i:i + batch_size]

                collection.add(
                    documents=batch_docs,
                    embeddings=batch_embeddings,
                    ids=batch_ids,
                    metadatas=batch_metadatas
                )
                print(f"Added batch {i // batch_size + 1}/{(len(documents) - 1) // batch_size + 1}")

        return collection

    except Exception as e:
        print(f"Error building vector store: {e}")
        return None


def retrieve(collection, query, top_n=5):
    """Retrieve similar documents from ChromaDB"""
    try:
        query_embedding = get_ollama_embedding(query)
        if not query_embedding:
            return []

        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=top_n,
            include=['documents', 'distances', 'metadatas']
        )

        # Format results similar to original FAISS format
        retrieved_chunks = []
        if results['documents'] and results['documents'][0]:
            for i, (doc, distance) in enumerate(zip(results['documents'][0], results['distances'][0])):
                retrieved_chunks.append((doc, float(distance)))

        return retrieved_chunks

    except Exception as e:
        print(f"Error during retrieval: {e}")
        return []


# --- Main Pipeline ---
# Load local text files
print("Preparing data sources...")
dataset = []

local_paths = load_local_text_files(LOCAL_TEXT_DIR)
local_contents = read_text_files(local_paths)
for content in local_contents:
    dataset.extend(chunk_text(content))

print(f"Total dataset size: {len(dataset)} chunks from local files")

print("Building ChromaDB vector store...")
collection = build_vector_store(dataset)
if not collection:
    print("Failed to build vector store. Exiting...")
    sys.exit(1)

print("Vector store built successfully.")

# Continuous query loop
if __name__ == "__main__":
    while True:
        input_query = input("\nAsk about your documents (or type 'end' to quit): ").strip()
        if input_query.lower() == 'end':
            print("Exiting...")
            break

        # Retrieve relevant documents
        results = retrieve(collection, input_query, top_n=5)

        if not results:
            print("No relevant documents found.")
            continue

        context = "\n".join([f"- {chunk}" for chunk, _ in results])
        prompt = (
                "You are an AI assistant. Your task is to answer the user's question using only the information provided in these context snippets from their local documents. "
                "If the context is insufficient, say so clearly. Do not hallucinate. Be concise and accurate.\n\nContext:\n" + context
        )

        try:
            stream = client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": input_query},
                ],
                stream=True,
            )

            print("\n\nResponse:")
            for chunk in stream:
                content = chunk.choices[0].delta.content
                if content:
                    print(content, end='', flush=True)
            print("\n" + "-" * 40)


        except Exception as e:
            print(f"Error generating response: {e}")
