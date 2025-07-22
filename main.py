import ollama
import os
import requests
from dotenv import load_dotenv
from langchain.text_splitter import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
import re

# Load API key from .env
load_dotenv()
FIRECRAWL_API_KEY = os.getenv("FIRECRAWL_API_KEY")
LANGUAGE_MODEL = os.getenv("LANGUAGE_MODEL")


# --- Step 1: Scrape the data ---
url = "https://finance.yahoo.com"
payload = {
    "url": url,
}

headers = {
    "Authorization": f"Bearer {FIRECRAWL_API_KEY}",
    "Content-Type": "application/json"
}

response = requests.post(
    "https://api.firecrawl.dev/v1/scrape",
    headers=headers,
    json=payload
)
data = response.json()

if "content" not in data:
    print("Response:\n", data)
    exit(1)

if "text" in data["content"]:
    content_raw = data["content"]["text"]
elif "markdown" in data["content"]:
    content_raw = data["content"]["markdown"]
else:
    print("Unexpected content format:", data["content"].keys())
    exit(1)


########################################
# Remove boilerplate like navigation, disclaimers, etc.
# Clean the plain text instead of markdown links
cleaned_text = re.sub(r'\n{2,}', '\n', content_raw)
cleaned_text = re.sub(r'(?i)(cookies?|terms|privacy|sign in|subscribe).*', '', cleaned_text)

text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = text_splitter.split_text(cleaned_text)


embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
vectors = embedding_model.encode(chunks)

chroma_client = chromadb.Client()
collection = chroma_client.get_or_create_collection("firecrawl_docs")

for i, (chunk, vector) in enumerate(zip(chunks, vectors)):
    collection.add(
        ids=[str(i)],
        documents=[chunk],
        embeddings=[vector.tolist()],
        metadatas=[{"source": url}]
    )

user_context = input("Enter a single-word topic you'd like insights about (e.g., 'fashion'): ").strip()

query = f"What is the current state of the {user_context} market based on the data?"

query_vector = embedding_model.encode([query])[0]

results = collection.query(
    query_embeddings=[query_vector.tolist()],
    n_results=3
)

relevant_docs = [doc for doc in results["documents"][0]]

# --- Step 5: Call Ollama with dynamic context ---
context_text = "\n\n".join(relevant_docs)

prompt = f"""
You are a financial analyst assistant.

The following is scraped data from Yahoo Finance related to the topic: {user_context}.

Analyze the content and provide:
- A clear summary of what is currently happening in the {user_context} market
- Any key events, signals, or updates
- Your interpretation or warning signs
- A concise conclusion for investors

Scraped Content:
{context_text}

Your response:"""

response = ollama.chat(
    model=LANGUAGE_MODEL,
    messages=[{"role": "user", "content": prompt}]
)

print("\nResponse:\n")
print(response['message']['content'])
