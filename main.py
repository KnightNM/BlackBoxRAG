import ollama
import os
import requests
from dotenv import load_dotenv
from langchain.text_splitter import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings

# Load API key from .env
load_dotenv()
FIRECRAWL_API_KEY = os.getenv("FIRECRAWL_API_KEY")
LANGUAGE_MODEL = os.getenv("LANGUAGE_MODEL")


# --- Step 1: Scrape the data ---
url = "https://finance.yahoo.com"
payload = {
    "url": url,
    "output": "markdown",
    "crawl": False
}

response = requests.post(
    "https://api.firecrawl.dev/v1/scrape",
    headers={"Authorization": f"Bearer {FIRECRAWL_API_KEY}"},
    json=payload
)
markdown_data = response.json()["content"]

# --- Step 2: Split and Embed ---
text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = text_splitter.split_text(markdown_data)

embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
vectors = embedding_model.encode(chunks)

chroma_client = chromadb.Client()
collection = chroma_client.create_collection("firecrawl_docs")

for i, (chunk, vector) in enumerate(zip(chunks, vectors)):
    collection.add(
        ids=[str(i)],
        documents=[chunk],
        embeddings=[vector.tolist()],
        metadatas=[{"source": url}]
    )

# --- Step 3: Accept context from user ---
user_context = input("Enter a single-word topic you'd like insights about (e.g., 'fashion'): ").strip()

# --- Step 4: Form the query ---
query = f"What is the current state of the {user_context} market based on the data?"

query_vector = embedding_model.encode([query])[0]

results = collection.query(
    query_embeddings=[query_vector.tolist()],
    n_results=3
)

relevant_docs = [doc for doc in results["documents"][0]]

# --- Step 5: Call Ollama with dynamic context ---
context_text = "\n\n".join(relevant_docs)

prompt = f"""Based on the following extracted content from {url}, provide a detailed update about the {user_context} market:

Context:
{context_text}

Query: What is happening in the {user_context} market right now?
Answer:"""

response = ollama.chat(
    model={LANGUAGE_MODEL},
    messages=[{"role": "user", "content": prompt}]
)

print("\nResponse:\n")
print(response['message']['content'])
