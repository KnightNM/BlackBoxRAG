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



# --- Configuration --- to be put into an environment file afterward hopefully maybe or maybe not who cares
EMBEDDING_MODEL = "text-embedding-3-small"
OPENAI_API_KEY = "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"
LANGUAGE_MODEL = 'gpt-3.5-turbo'
CHROMA_DB_PATH = "./chroma_db"  # Persistent storage path
FIRECRAWL_API_KEY = "fc-7ae117ee9b144ce5bac1c252b3a329ea"

############################################################FIRECRAWL##################################


app = FirecrawlApp(api_key=FIRECRAWL_API_KEY)

# scrape_result = app.scrape_url('https://news.yahoo.com/', formats=['markdown', 'html'])
# print(scrape_result)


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

        # CHANGED: Always check if we need to add new chunks
        if existing_count == 0 or len(chunks) != existing_count:
            print("Adding documents to collection...")

            # FIXED: Clear existing data properly
            if existing_count > 0:
                # Get all document IDs first
                all_docs = collection.get()
                if all_docs['ids']:
                    collection.delete(ids=all_docs['ids'])  # <-- FIXED: Added ids parameter
                    print("Cleared existing documents")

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
        return


# --- Main Pipeline ---
# Load local text files
print("Preparing data sources...")
dataset = []


####################################################################################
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
####################################################################################
def research_and_scrape(query):
    """Combine discovery and scraping"""
    dataset = []

    # Discovery phase - find relevant URLs
    search_query = f"{query} data analysis statistics reports"

    try:
        # Correct Firecrawl search API call
        search_results = app.search(
            query=search_query,
            limit=5
        )

        # Check if search_results has the expected structure
        print(f"Search results type: {type(search_results)}")
        print(f"Search results: {search_results}")

        # Handle the response structure
        if hasattr(search_results, 'data'):
            results_data = search_results.data
        elif isinstance(search_results, dict) and 'data' in search_results:
            results_data = search_results['data']
        else:
            results_data = search_results if isinstance(search_results, list) else []

        # Scraping phase - get content from all URLs
        for result in results_data[:5]:  # Limit to 5 results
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
        print(f"Search failed: {e}")
        print("No fallback available - returning empty dataset")

    return dataset
####################################################################################################
initial_query = input("What topic do you want to research? ")
dataset = research_and_scrape(initial_query)

print(f"Total dataset size: {len(dataset)} chunks from research")

print("Building ChromaDB vector store...")
collection = build_vector_store(dataset)
############################################################################
if not collection:
    print("Failed to build vector store. Exiting...")
    sys.exit(1)

print("Vector store built successfully.")

#############################################################
if __name__ == "__main__":
    # First, let's see what's actually in our database
    print(f"\nDatabase contains {len(dataset)} total chunks")
    print("Sample chunks in database:")
    for i, chunk in enumerate(dataset[:3]):  # Show first 3 chunks
        print(f"Chunk {i + 1}: {chunk[:150]}...")
    print("-" * 50)

    while True:
        input_query = input("\nAsk about your research data (or type 'end' to quit): ").strip()
        if input_query.lower() == 'end':
            print("Exiting...")
            break

        # Retrieve relevant documents
        results = retrieve(collection, input_query, top_n=5)
        print(f"\nRetrieved {len(results)} results for query: '{input_query}'")

        for i, (chunk, distance) in enumerate(results):
            print(f"Result {i + 1} (similarity distance: {distance:.3f}):")
            print(f"  {chunk[:200]}...")
            print()

        if not results:
            print("No relevant information found.")
            continue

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
        )

        try:
            response = client.chat.completions.create(
                model="gpt-3.5-turbo",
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


