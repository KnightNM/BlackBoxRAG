from openai import OpenAI
from datetime import datetime
import os
import sys
import chromadb
import hashlib
from firecrawl import FirecrawlApp
import json
import pandas as pd
import re
from dotenv import load_dotenv

load_dotenv()

# --- Configuration ---
EMBEDDING_MODEL = "text-embedding-3-small"
LANGUAGE_MODEL = os.environ.get("LANGUAGE_MODEL", 'gpt-3.5-turbo')
CHROMA_DB_PATH = "./chroma_db"
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
FIRECRAWL_API_KEY = os.environ.get("FIRECRAWL_API_KEY")

# --- Initialize Clients ---
if not OPENAI_API_KEY or not FIRECRAWL_API_KEY:
    raise ValueError("API keys for OpenAI and Firecrawl must be set in the environment.")

try:
    firecrawl_app = FirecrawlApp(api_key=FIRECRAWL_API_KEY)
    openai_client = OpenAI(api_key=OPENAI_API_KEY)
    chroma_client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
    print("Clients initialized successfully")
except Exception as e:
    print(f"Error initializing clients: {e}")
    sys.exit(1)


# --- Helper Functions ---
def chunk_text(text, chunk_size=500, overlap=50):
    words = text.split()
    return [" ".join(words[i:i + chunk_size]) for i in range(0, len(words), chunk_size - overlap)]

def generate_id(text):
    """Generate a unique ID for a text chunk"""
    return hashlib.md5(text.encode()).hexdigest()

def get_embedding(text):
    """Get embedding using OpenAI"""
    try:
        response = openai_client.embeddings.create(model=EMBEDDING_MODEL, input=[text])
        return response.data[0].embedding
    except Exception as e:
        print(f"Error generating embedding: {e}")
        return None

def build_vector_store(chunks, collection_name="financial_data"):
    """Build ChromaDB vector store"""
    try:
        try:
            collection = chroma_client.get_collection(name=collection_name)
            # If we want to start fresh each time, we can delete the collection
            # chroma_client.delete_collection(name=collection_name)
            # collection = chroma_client.create_collection(name=collection_name)
            print(f"Using existing collection: {collection_name}")
        except Exception:
            collection = chroma_client.create_collection(name=collection_name)
            print(f"Created new collection: {collection_name}")

        # Clear existing data to ensure a fresh start for the new research
        if collection.count() > 0:
            all_docs = collection.get()
            if all_docs and all_docs['ids']:
                collection.delete(ids=all_docs['ids'])
                print("Cleared existing documents from collection.")

        documents, embeddings, ids, metadatas = [], [], [], []
        for i, chunk in enumerate(chunks):
            if chunk and chunk.strip():
                embedding = get_embedding(chunk)
                if embedding:
                    documents.append(chunk)
                    embeddings.append(embedding)
                    ids.append(generate_id(chunk))
                    metadatas.append({"source": "web_scrape", "timestamp": datetime.now().isoformat(), "chunk_id": i})

        if documents:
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
        query_embedding = get_embedding(query)
        if not query_embedding:
            return []
        results = collection.query(query_embeddings=[query_embedding], n_results=top_n, include=['documents', 'distances', 'metadatas'])
        retrieved_chunks = []
        if results['documents'] and results['documents'][0]:
            for doc, distance in zip(results['documents'][0], results['distances'][0]):
                retrieved_chunks.append((doc, float(distance)))
        return retrieved_chunks
    except Exception as e:
        print(f"Error during retrieval: {e}")
        return []

def save_response_as_csv(response_text, query, filename=None):
    """Convert LLM response to CSV format"""
    if not filename:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_query = re.sub(r'[^\w\s-]', '', query).strip()[:30]
        filename = f"query_result_{safe_query}_{timestamp}.csv"

    # Ensure the downloads directory exists
    os.makedirs("downloads", exist_ok=True)
    filepath = os.path.join("downloads", filename)

    try:
        json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
        if json_match:
            data = json.loads(json_match.group())
            if 'data' in data and data['data']:
                df = pd.DataFrame(data['data'])
                df.to_csv(filepath, index=False)
                print(f"✅ Data saved to: {filepath}")
                return filename

        lines = response_text.strip().split('\n')
        csv_data = []
        for line in lines:
            if '|' in line and not line.strip().startswith('|---'):
                row = [cell.strip() for cell in line.split('|')[1:-1]]
                if row:
                    csv_data.append(row)

        if csv_data and len(csv_data) > 1:
            df = pd.DataFrame(csv_data[1:], columns=csv_data[0])
            df.to_csv(filepath, index=False)
            print(f"✅ Table data saved to: {filepath}")
            return filename

        # Fallback to text
        txt_filename = filename.replace('.csv', '.txt')
        txt_filepath = os.path.join("downloads", txt_filename)
        with open(txt_filepath, 'w', encoding='utf-8') as f:
            f.write(f"Query: {query}\n\n{response_text}")
        print(f"⚠️  Saved as text file: {txt_filepath}")
        return txt_filename
    except Exception as e:
        print(f"❌ Error saving CSV: {e}")
        return None

def research_and_scrape(query):
    """Combine discovery and scraping"""
    dataset = []
    search_query = f"{query} data analysis statistics reports"
    try:
        search_results = firecrawl_app.search(query=search_query, limit=5)

        results_data = []
        if isinstance(search_results, dict) and 'data' in search_results:
            results_data = search_results['data']
        elif isinstance(search_results, list):
            results_data = search_results

        for result in results_data[:5]:
            url = result.get('url')
            if not url: continue

            try:
                if 'markdown' in result and result['markdown']:
                    scraped_text = result['markdown']
                else:
                    scrape_result = firecrawl_app.scrape_url(url, {'pageOptions': {'onlyMainContent': True}})
                    scraped_text = scrape_result.get('markdown', '')

                if scraped_text:
                    chunks = chunk_text(scraped_text)
                    dataset.extend(chunks)
                    print(f"Added {len(chunks)} chunks from {url}")
            except Exception as e:
                print(f"Failed to scrape {url}: {e}")
    except Exception as e:
        print(f"Search failed: {e}")
    return dataset

def generate_response(query, collection_name="financial_data"):
    try:
        collection = chroma_client.get_collection(name=collection_name)
    except Exception as e:
        return {"error": f"Could not load data. Please do research first. Error: {e}"}

    results = retrieve(collection, query, top_n=5)
    if not results:
        return {"response": "No relevant information found in the researched data.", "file": None}

    context = "\n".join([f"- {chunk}" for chunk, _ in results])
    prompt = (
        f"""You are a data analysis AI assistant. Your task is to:

1. ANALYZE the provided context thoroughly
2. EXTRACT specific data points, facts, numbers, dates, names, categories, etc.
3. IDENTIFY patterns, relationships, and key insights
4. ORGANIZE the extracted information into structured data

STRICT REQUIREMENTS:
- Extract only numbers, percentages, dates, quantities, measurements
- Include only categorical labels (like names, types, categories)
- NO descriptive text, explanations, or sentences
- Focus on quantifiable data points

For the user's question: "{query}"

Please:
- Extract relevant data points from the context
- Analyze relationships between different pieces of information
- Identify key metrics, trends, or patterns
- Organize findings into columns that make sense for the data

If you find structured data, format as:
{{
"data": [
{{"metric": "value1", "category": "type1", "source": "web", "value": "123"}},
{{"metric": "value2", "category": "type2", "source": "web", "value": "456"}}
]
}}

If no clear structured data exists, provide analytical insights in organized bullet points.

Context from research:
{context}

Focus on extracting and analyzing actual data points, not just reformatting text."""
    )

    try:
        response = openai_client.chat.completions.create(
            model=LANGUAGE_MODEL,
            messages=[
                {"role": "system", "content": prompt},
                {"role": "user", "content": query},
            ],
            stream=False,
        )
        response_text = response.choices[0].message.content

        # Try to save the response and get a filename
        saved_file = save_response_as_csv(response_text, query)

        return {"response": response_text, "file": saved_file}
    except Exception as e:
        print(f"Error generating response: {e}")
        return {"error": "Failed to generate response from AI model."}
