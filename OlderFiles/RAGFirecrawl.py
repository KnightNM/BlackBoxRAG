from openai import OpenAI
from datetime import datetime, timedelta
import os
import glob
import sys
import time
import chromadb
from chromadb.config import Settings
import hashlib
from firecrawl import Firecrawl

import csv
import json
import pandas as pd
import re
import dotenv
import requests
import fitz
import pdfplumber
from io import BytesIO

# --- Configuration ---
EMBEDDING_MODEL = "text-embedding-3-small"
OPENAI_API_KEY = dotenv.get_key("../.env", "OPENAI_API_KEY")
LANGUAGE_MODEL = 'gpt-3.5-turbo'
CHROMA_DB_PATH = "../chroma_db"
FIRECRAWL_API_KEY = dotenv.get_key("../.env", "FIRECRAWL_API_KEY")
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

app = Firecrawl(api_key=FIRECRAWL_API_KEY)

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


def save_paragraph_summary(summary_text, query, filename=None):
    """Save paragraph summary as text file"""
    if not filename:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_query = re.sub(r'[^\w\s-]', '', query).strip()[:30]
        filename = f"summary_{safe_query}_{timestamp}.txt"

    try:
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(f"Query: {query}\n")
            f.write("=" * 60 + "\n\n")
            f.write(summary_text)
            f.write("\n\n" + "=" * 60 + "\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        print(f"✅ Summary saved to: {filename}")
        return filename
    except Exception as e:
        print(f"❌ Error saving summary: {e}")
        return None


def get_urls_from_llm(query):
    """Use LLM to find relevant URLs for the query - NOW INCLUDES PDFs"""
    prompt = f"""Given the research topic: "{query}"

Generate a list of 10-15 **relevant** URLs that contain information, data, or analysis about the topic.

✅ PREFERRED SOURCES (include these):
- Research papers and whitepapers (PDF format)
- Government reports and official documents (PDF)
- NASA, ESA, NOAA, government space/science sites
- Major science news sites (Space.com, Phys.org, LiveScience, ScienceAlert, BBC Science)
- University research pages and technical reports
- Non-paywalled educational sites (.edu, .org, .gov)
- Technical documentation and specification documents (PDF)

✅ INCLUDE PDF FILES - These are valuable sources:
- Academic papers with .pdf extension
- Technical reports and whitepapers
- Government policy documents
- Research institution publications
- Conference proceedings

❌ STILL AVOID:
- Paywalled journal landing pages (but direct PDF links are OK)
- Sites requiring login or authentication
- Social media links
- Video links
- Abstract-only pages without full content

FORMAT STRICTLY AS RAW JSON ONLY:
{{"urls": ["https://example.com/page1", "https://example.com/report.pdf", "https://site.com/paper.pdf", ...]}}

Mix both web pages AND PDF documents for comprehensive research."""

    try:
        print("🤖 Asking LLM to find relevant URLs (including PDFs)...")
        response = client.chat.completions.create(
            model=LANGUAGE_MODEL,
            messages=[
                {"role": "system",
                 "content": "You are a research assistant that finds authoritative web sources and PDF documents. Return only valid JSON."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.7
        )

        response_text = response.choices[0].message.content.strip()

        # Extract JSON from response
        json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
        if json_match:
            data = json.loads(json_match.group())
            urls = data.get('urls', [])
            pdf_count = sum(1 for url in urls if url.lower().endswith('.pdf') or 'pdf' in url.lower())
            web_count = len(urls) - pdf_count
            print(f"✅ LLM suggested {len(urls)} URLs ({pdf_count} PDFs, {web_count} web pages)")
            return urls
        else:
            print("⚠️  Could not parse LLM response as JSON")
            return []

    except Exception as e:
        print(f"❌ Error getting URLs from LLM: {e}")
        return []


def extract_pdf_from_url(url):
    """Extract text from PDF URL using PyMuPDF and pdfplumber fallback"""
    try:
        print(f"  📄 Downloading PDF from URL: {url}")
        response = requests.get(url, timeout=30, headers={'User-Agent': 'Mozilla/5.0'})
        response.raise_for_status()
        pdf_document = fitz.open(stream=response.content, filetype="pdf")
        full_text = []
        for page_num in range(len(pdf_document)):
            page = pdf_document.load_page(page_num)
            text = page.get_text()
            if text.strip():
                full_text.append(text)
        pdf_document.close()
        return " ".join(full_text)
    except Exception as e:
        print(f"  ❌ PyMuPDF failed: {e}, trying pdfplumber.")
        try:
            with pdfplumber.open(BytesIO(response.content)) as pdf:
                full_text = []
                for page in pdf.pages:
                    text = page.extract_text()
                    if text:
                        full_text.append(text)
                return " ".join(full_text)
        except Exception as e2:
            print(f"  ❌ pdfplumber also failed: {e2}")
            return None


def research_and_scrape(query):
    """Get URLs from LLM then scrape them with Firecrawl (web) and PyMuPDF/pdfplumber (PDFs)"""
    dataset = []
    urls = get_urls_from_llm(query)
    if not urls:
        print("❌ No URLs received from LLM")
        return []
    print(f"\n🔍 Scraping {len(urls)} URLs with native PDF extraction and Firecrawl for web...")
    for idx, url in enumerate(urls, 1):
        try:
            is_pdf = url.lower().endswith('.pdf') or 'pdf' in url.lower()
            file_type = "PDF" if is_pdf else "Web Page"
            print(f"[{idx}/{len(urls)}] Scraping {file_type}: {url}")
            if is_pdf:
                pdf_text = extract_pdf_from_url(url)
                if pdf_text:
                    chunks = chunk_text(pdf_text)
                    dataset.extend(chunks)
                    print(f"  ✅ Added {len(chunks)} chunks from PDF")
                else:
                    print(f"  ⚠️  Could not extract text from PDF")
            else:
                scrape_result = app.scrape(url, formats=["markdown"], timeout=15)
                if scrape_result and 'markdown' in scrape_result:
                    chunks = chunk_text(scrape_result.markdown)
                    dataset.extend(chunks)
                    print(f"  ✅ Added {len(chunks)} chunks from web page")
                else:
                    print(f"  ⚠️  No content extracted from web page")
            time.sleep(0.5)
        except Exception as e:
            print(f"  ❌ Failed to process {file_type}: {str(e)}")
    print(f"\n✅ Total chunks collected: {len(dataset)}")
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


def generate_dual_response(context, input_query):
    """Generate BOTH paragraph summary AND structured CSV data"""

    # PROMPT 1: Generate human-readable paragraph summary
    summary_prompt = f"""You are an expert research analyst. Based on the provided context, write a comprehensive, well-structured paragraph summary that answers the user's question.

User's Question: "{input_query}"

Requirements:
- Write 2-4 paragraphs of natural, flowing text
- Include key findings, important data points, and insights
- Cite specific numbers, dates, and facts from the context
- Make it informative yet accessible
- Use proper grammar and professional tone

Context from research sources:
{context}

Write your summary below:"""

    # PROMPT 2: Extract structured data for CSV
    data_extraction_prompt = f"""You are a data extraction AI. Your task is to extract structured, quantifiable data from the context.

User's Question: "{input_query}"

STRICT REQUIREMENTS:
- Extract ONLY numbers, percentages, dates, quantities, measurements
- Include categorical labels (names, types, categories)
- NO descriptive text or explanations
- Focus on quantifiable data points
- Return AT LEAST 10-20 data rows if available in context
- Format as JSON with consistent column structure

Format your response as:
{{
"data": [
{{"metric": "value1", "category": "type1", "source": "source1", "value": "123", "unit": "unit1"}},
{{"metric": "value2", "category": "type2", "source": "source2", "value": "456", "unit": "unit2"}}
]
}}

Context from research sources:
{context}

Extract structured data below:"""

    try:
        # Generate paragraph summary
        print("\n📝 Generating paragraph summary...")
        summary_response = client.chat.completions.create(
            model=LANGUAGE_MODEL,
            messages=[
                {"role": "system",
                 "content": "You are an expert research analyst who writes clear, informative summaries."},
                {"role": "user", "content": summary_prompt}
            ],
            temperature=0.7,
            stream=False
        )
        summary_text = summary_response.choices[0].message.content

        # Generate structured data
        print("📊 Extracting structured data...")
        data_response = client.chat.completions.create(
            model=LANGUAGE_MODEL,
            messages=[
                {"role": "system",
                 "content": "You are a data extraction specialist. Return only valid JSON with structured data."},
                {"role": "user", "content": data_extraction_prompt}
            ],
            temperature=0.3,
            stream=False
        )
        data_text = data_response.choices[0].message.content

        return summary_text, data_text

    except Exception as e:
        print(f"❌ Error generating responses: {e}")
        return None, None


####################################################################################################
# MAIN EXECUTION
####################################################################################################

if __name__ == "__main__":
    print("🔥 RAG SYSTEM WITH DUAL OUTPUT (SUMMARY + CSV) 🔥")
    print("=" * 60)
    print("✅ Scrapes web pages AND PDF documents")
    print("✅ Generates paragraph summaries + structured CSV data")
    print("=" * 60)

    initial_query = input("What topic do you want to research? ")

    # Use smart pipeline
    collection, existing_relevant, scraped_new = smart_research_pipeline(initial_query)

    if not collection:
        print("Failed to initialize collection. Exiting...")
        sys.exit(1)

    print("\n" + "=" * 50)
    if scraped_new:
        print("✅ Vector store built successfully with new data (including PDFs)")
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

        # Prepare context
        context = "\n".join([f"- {chunk}" for chunk, _ in results])

        # Generate BOTH summary and structured data
        summary_text, data_text = generate_dual_response(context, input_query)

        if not summary_text or not data_text:
            print("Failed to generate responses. Please try again.")
            continue

        # Display paragraph summary
        print("\n" + "=" * 60)
        print("📝 PARAGRAPH SUMMARY:")
        print("=" * 60)
        print(summary_text)
        print("=" * 60)

        # Display structured data
        print("\n" + "=" * 60)
        print("📊 STRUCTURED DATA:")
        print("=" * 60)
        print(data_text)
        print("=" * 60)

        # Save options
        print("\n" + "-" * 40)
        save_choice = input("\nSave results? (y/n): ").strip().lower()
        if save_choice == 'y':
            # Save paragraph summary
            summary_file = save_paragraph_summary(summary_text, input_query)

            # Save CSV data
            csv_file = save_response_as_csv(data_text, input_query)

            if summary_file and csv_file:
                print(f"\n✅ Files saved successfully:")
                print(f"   📝 Summary: {summary_file}")
                print(f"   📊 Data: {csv_file}")
