from openai import OpenAI
from datetime import datetime, timedelta
import os
import glob
import sys
import time
import chromadb
from chromadb.config import Settings
import hashlib
from firecrawl import FirecrawlApp

import csv
import json
import pandas as pd
import re
import dotenv

# --- Configuration ---
EMBEDDING_MODEL = "text-embedding-3-small"
OPENAI_API_KEY = dotenv.get_key(".env", "OPENAI_API_KEY")
LANGUAGE_MODEL = 'gpt-3.5-turbo'
CHROMA_DB_PATH = "./chroma_db"
FIRECRAWL_API_KEY = dotenv.get_key(".env", "FIRECRAWL_API_KEY")
SIMILARITY_THRESHOLD = 0.3  # Lower = more similar

# Validate API keys
if not OPENAI_API_KEY:
    print("❌ ERROR: OPENAI_API_KEY not found in .env file")
    sys.exit(1)

if not FIRECRAWL_API_KEY:
    print("⚠️  WARNING: FIRECRAWL_API_KEY not found in .env file")
    print("Web scraping will not work. You can only query existing data.")
    print("Get your API key from: https://firecrawl.dev/")
    print("-" * 60)

############################################################FIRECRAWL##################################

app = FirecrawlApp(api_key=FIRECRAWL_API_KEY)

########################################################################################################

client = OpenAI(api_key=OPENAI_API_KEY)

# Initialize ChromaDB
try:
    chroma_client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
    print("ChromaDB client initialized successfully")
except Exception as e:
    print(f"Error initializing ChromaDB client: {e}")
    sys.exit(1)


# --- Helper Functions ---

def get_dir_size(path):
    """Calculate total directory size"""
    total = 0
    if os.path.exists(path):
        for root, dirs, files in os.walk(path):
            for file in files:
                total += os.path.getsize(os.path.join(root, file))
    return total


def check_chromadb_storage():
    """Check ChromaDB storage and collection info"""
    storage_bytes = get_dir_size(CHROMA_DB_PATH)
    storage_mb = storage_bytes / (1024 * 1024)

    print("\n" + "=" * 50)
    print("CHROMADB STORAGE INFO")
    print("=" * 50)
    print(f"Storage: {storage_bytes:,} bytes ({storage_mb:.2f} MB)")

    try:
        collection = chroma_client.get_collection("financial_data")
        doc_count = collection.count()
        print(f"Documents in collection: {doc_count:,}")
        if doc_count > 0:
            print(f"Average size per document: {storage_bytes / doc_count:.0f} bytes")
        print("=" * 50 + "\n")
        return collection, doc_count
    except Exception as e:
        print(f"Collection not found or error: {e}")
        print("=" * 50 + "\n")
        return None, 0


def chunk_text(text, chunk_size=500, overlap=50):
    words = text.split()
    return [" ".join(words[i:i + chunk_size]) for i in range(0, len(words), chunk_size - overlap)]


def generate_id(text):
    """Generate a unique ID for a text chunk"""
    return hashlib.md5(text.encode()).hexdigest()


def get_ollama_embedding(text):
    """Get embedding using OpenAI"""
    try:
        response = client.embeddings.create(model=EMBEDDING_MODEL, input=[text])
        return response.data[0].embedding
    except Exception as e:
        print(f"Error generating embedding: {e}")
        return None


def check_existing_relevance(collection, query, similarity_threshold=SIMILARITY_THRESHOLD):
    """Check if existing data is relevant enough for the query"""
    try:
        query_embedding = get_ollama_embedding(query)
        if not query_embedding:
            return False, []

        # Search existing collection
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=10,
            include=['documents', 'distances', 'metadatas']
        )

        if results['documents'] and results['documents'][0]:
            # Check if we have highly relevant content
            relevant_results = []
            for doc, distance in zip(results['documents'][0], results['distances'][0]):
                if distance < similarity_threshold:
                    relevant_results.append((doc, distance))

            if len(relevant_results) >= 3:
                print(f"✅ Found {len(relevant_results)} highly relevant existing documents")
                print(f"Best match distance: {min([d for _, d in relevant_results]):.3f}")
                return True, relevant_results

        print(
            f"⚠️  Only {len(relevant_results) if 'relevant_results' in locals() else 0} relevant documents found (need at least 3)")
        return False, []

    except Exception as e:
        print(f"Error checking existing relevance: {e}")
        return False, []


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
                embedding_function=None
            )
            print(f"Created new collection: {collection_name}")

        # Check if collection is empty or needs updating
        existing_count = collection.count()
        print(f"Existing documents in collection: {existing_count}")

        if existing_count == 0 or len(chunks) != existing_count:
            print("Adding documents to collection...")

            # Clear existing data properly
            if existing_count > 0:
                all_docs = collection.get()
                if all_docs['ids']:
                    collection.delete(ids=all_docs['ids'])
                    print("Cleared existing documents")

            # Prepare data for ChromaDB
            documents = []
            embeddings = []
            ids = []
            metadatas = []

            for i, chunk in enumerate(chunks):
                if chunk and chunk.strip():
                    embedding = get_ollama_embedding(chunk)
                    if embedding:
                        documents.append(chunk)
                        embeddings.append(embedding)
                        ids.append(generate_id(chunk))
                        metadatas.append({
                            "source": "research_scrape",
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

        retrieved_chunks = []
        if results['documents'] and results['documents'][0]:
            for i, (doc, distance) in enumerate(zip(results['documents'][0], results['distances'][0])):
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

    try:
        # Try to extract JSON from response
        json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
        if json_match:
            data = json.loads(json_match.group())
            if 'data' in data and data['data']:
                df = pd.DataFrame(data['data'])
                df.to_csv(filename, index=False)
                print(f"✅ Data saved to: {filename}")
                return filename

        # Fallback: try to parse as table-like text
        lines = response_text.strip().split('\n')
        csv_data = []
        for line in lines:
            if '|' in line and not line.strip().startswith('|---'):
                row = [cell.strip() for cell in line.split('|')[1:-1]]
                if row:
                    csv_data.append(row)

        if csv_data and len(csv_data) > 1:
            df = pd.DataFrame(csv_data[1:], columns=csv_data[0])
            df.to_csv(filename, index=False)
            print(f"✅ Table data saved to: {filename}")
            return filename

        # Last resort: save as text
        with open(filename.replace('.csv', '.txt'), 'w', encoding='utf-8') as f:
            f.write(f"Query: {query}\n")
            f.write("-" * 50 + "\n")
            f.write(response_text)
        print(f"⚠️  Saved as text file: {filename.replace('.csv', '.txt')}")
        return filename.replace('.csv', '.txt')

    except Exception as e:
        print(f"❌ Error saving CSV: {e}")
        return None


def research_and_scrape(query):
    """Combine discovery and scraping"""
    dataset = []
    search_query = f"{query} data analysis statistics reports"

    try:
        print(f"Searching with Firecrawl: '{search_query}'")
        search_results = app.search(
            query=search_query,
            limit=50
        )

        print(f"Search results type: {type(search_results)}")

        # Handle the response structure
        if hasattr(search_results, 'data'):
            results_data = search_results.data
        elif isinstance(search_results, dict) and 'data' in search_results:
            results_data = search_results['data']
        else:
            results_data = search_results if isinstance(search_results, list) else []

        # Scraping phase
        for result in results_data[:50]:
            if isinstance(result, dict):
                url = result.get('url', '')
                # If content is already scraped in search results
                if 'markdown' in result:
                    scraped_text = result['markdown']
                    if scraped_text:
                        chunks = chunk_text(scraped_text)
                        dataset.extend(chunks)
                        print(f"Added {len(chunks)} chunks from {url}")
                        continue

            # Fallback: scrape individually if not included in search
            try:
                scrape_result = app.scrape_url(url, formats=['markdown'])
                if scrape_result and hasattr(scrape_result, 'markdown') and scrape_result.markdown:
                    chunks = chunk_text(scrape_result.markdown)
                    dataset.extend(chunks)
                    print(f"Added {len(chunks)} chunks from {url}")
            except Exception as e:
                print(f"Failed to scrape {url}: {e}")

    except Exception as e:
        error_msg = str(e)
        print(f"\n❌ Firecrawl API Error: {error_msg}")

        if "Unauthorized" in error_msg or "Invalid token" in error_msg:
            print("\n⚠️  FIRECRAWL API KEY ISSUE DETECTED")
            print("=" * 60)
            print("Your Firecrawl API key is invalid, expired, or missing.")
            print("\nTo fix this:")
            print("1. Go to https://firecrawl.dev/")
            print("2. Sign up or log in to get your API key")
            print("3. Update your .env file with: FIRECRAWL_API_KEY=your_key_here")
            print("4. Make sure the .env file is in the same directory as this script")
            print("=" * 60)
        else:
            print(f"Unexpected error during search: {error_msg}")

        return []

    return dataset


def smart_research_pipeline(query):
    """Smart pipeline that checks existing data first"""

    # Check current storage status
    collection, existing_count = check_chromadb_storage()

    # Check if existing data is relevant
    if collection and existing_count > 0:
        is_relevant, existing_results = check_existing_relevance(collection, query)

        if is_relevant:
            print("📄 Using existing relevant data - no new scraping needed")
            return collection, existing_results, False

    # If no relevant existing data, proceed with scraping
    print("🔍 No relevant existing data found - proceeding with new research")
    dataset = research_and_scrape(query)

    if not dataset:
        print("\n⚠️  No new data could be scraped.")
        if collection and existing_count > 0:
            print("💡 Falling back to existing database. You can still query what's available.")
            return collection, None, False
        else:
            print("❌ No data available. Please fix the API issue and try again.")
            return None, None, False

    # Build/update vector store with new data
    collection = build_vector_store(dataset)
    print(f"✅ Added {len(dataset)} new chunks to database")
    # Check storage after update
    check_chromadb_storage()
    return collection, None, True


####################################################################################################
# MAIN EXECUTION
####################################################################################################

if __name__ == "__main__":
    initial_query = input("What topic do you want to research? ")

    # Use smart pipeline
    collection, existing_relevant, scraped_new = smart_research_pipeline(initial_query)

    if not collection:
        print("Failed to initialize collection. Exiting...")
        sys.exit(1)

    print("\n" + "=" * 50)
    if scraped_new:
        print("✅ Vector store built successfully with new data")
    else:
        print("✅ Using existing vector store")
    print("=" * 50 + "\n")

    # Interactive query loop
    while True:
        input_query = input("\nAsk about your research data (or type 'end' to quit): ").strip()
        if input_query.lower() == 'end':
            print("Exiting...")
            break

        # Use existing relevant results if available, otherwise retrieve normally
        if existing_relevant and not scraped_new:
            results = existing_relevant[:5]
            print(f"Using {len(results)} existing relevant results")
        else:
            results = retrieve(collection, input_query, top_n=5)
            print(f"Retrieved {len(results)} results for query: '{input_query}'")

        if not results:
            print("No relevant information found.")
            continue

        # Display results
        print("\n" + "-" * 50)
        for i, (chunk, distance) in enumerate(results):
            print(f"Result {i + 1} (similarity distance: {distance:.3f}):")
            print(f"  {chunk[:200]}...")
            print()
        print("-" * 50)

        # Prepare context and prompt
        context = "\n".join([f"- {chunk}" for chunk, _ in results])
        prompt = f"""You are a data analysis AI assistant. Your task is to:

1. ANALYZE the provided context thoroughly
2. EXTRACT specific data points, facts, numbers, dates, names, categories, etc.
3. IDENTIFY patterns, relationships, and key insights
4. ORGANIZE the extracted information into structured data

STRICT REQUIREMENTS:
- Extract only numbers, percentages, dates, quantities, measurements
- Use the contexts thats provided and try to extract the necessary numerical values from the texts 
- Include only categorical labels (like names, types, categories)
- NO descriptive text, explanations, or sentences
- Focus on quantifiable data points
- I want a properly filled up CSV file. Not just 5 different values.

For the user's question: "{input_query}"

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

        try:
            response = client.chat.completions.create(
                model=LANGUAGE_MODEL,
                messages=[
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": input_query},
                ],
                stream=False,
            )

            response_text = response.choices[0].message.content
            print("\n\nResponse:")
            print(response_text)
            print("\n" + "-" * 40)

            save_choice = input("\nSave as CSV? (y/n): ").strip().lower()
            if save_choice == 'y':
                saved_file = save_response_as_csv(response_text, input_query)
                if saved_file:
                    print(f"File saved: {saved_file}")

        except Exception as e:
            print(f"Error generating response: {e}")