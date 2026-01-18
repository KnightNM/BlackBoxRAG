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
OPENAI_API_KEY = dotenv.get_key(".env", "OPENAI_API_KEY")
LANGUAGE_MODEL = 'gpt-4-turbo'
CHROMA_DB_PATH = "./chroma_db"
FIRECRAWL_API_KEY = dotenv.get_key(".env", "FIRECRAWL_API_KEY")
SIMILARITY_THRESHOLD = 0.3

# Validate API keys
if not OPENAI_API_KEY:
    print("ERROR: OPENAI_API_KEY not found in .env file")
    sys.exit(1)

if not FIRECRAWL_API_KEY:
    print("WARNING: FIRECRAWL_API_KEY not found in .env file")
    print("Web scraping will not work. You can only query existing data.")

app = Firecrawl(api_key=FIRECRAWL_API_KEY)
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

        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=10,
            include=['documents', 'distances', 'metadatas']
        )

        if results['documents'] and results['documents'][0]:
            relevant_results = []
            for doc, distance in zip(results['documents'][0], results['distances'][0]):
                if distance < similarity_threshold:
                    relevant_results.append((doc, distance))

            if len(relevant_results) >= 3:
                print(f"Found {len(relevant_results)} highly relevant existing documents")
                print(f"Best match distance: {min([d for _, d in relevant_results]):.3f}")
                return True, relevant_results

        print(f"Only {len(relevant_results) if 'relevant_results' in locals() else 0} relevant documents found (need at least 3)")
        return False, []

    except Exception as e:
        print(f"Error checking existing relevance: {e}")
        return False, []


def build_vector_store(chunks, collection_name="financial_data"):
    """Build ChromaDB vector store"""
    try:
        try:
            collection = chroma_client.get_collection(name=collection_name)
            print(f"Using existing collection: {collection_name}")
        except:
            collection = chroma_client.create_collection(
                name=collection_name,
                embedding_function=None
            )
            print(f"Created new collection: {collection_name}")

        existing_count = collection.count()
        print(f"Existing documents in collection: {existing_count}")

        if existing_count == 0 or len(chunks) != existing_count:
            print("Adding documents to collection...")

            if existing_count > 0:
                all_docs = collection.get()
                if all_docs['ids']:
                    collection.delete(ids=all_docs['ids'])
                    print("Cleared existing documents")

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


def retrieve(collection, query, top_n=15):
    """Retrieve similar documents from ChromaDB - INCREASED to 15 for better context"""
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


def infer_csv_schema(query):
    """Use LLM to determine the best CSV schema based on the query"""
    prompt = f"""Given this research query: "{query}"

What would be the IDEAL CSV column structure to organize data for this query?

Think about:
- What metrics/measurements would be tracked?
- What categories or groupings exist?
- What time periods or dates are relevant?
- What entities or items are being compared?

Return ONLY a JSON object with column names and descriptions:
{{
  "columns": [
    {{"name": "column1", "type": "string", "description": "what this column contains"}},
    {{"name": "column2", "type": "number", "description": "what this measures"}},
    {{"name": "column3", "type": "date", "description": "time period"}}
  ]
}}

Be specific to the query domain. Return 5-10 relevant columns."""

    try:
        response = client.chat.completions.create(
            model=LANGUAGE_MODEL,
            messages=[
                {"role": "system", "content": "You are a data architect. Return only valid JSON."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.5
        )

        response_text = response.choices[0].message.content.strip()
        json_match = re.search(r'\{.*\}', response_text, re.DOTALL)

        if json_match:
            schema = json.loads(json_match.group())
            print(f"Inferred CSV schema with {len(schema['columns'])} columns")
            return schema
        else:
            print("Could not infer schema, using default")
            return None

    except Exception as e:
        print(f"Error inferring schema: {e}")
        return None


def extract_structured_data_with_schema(context, query, schema):
    """Extract data using the inferred schema"""

    if schema:
        columns_desc = "\n".join([f"- {col['name']} ({col['type']}): {col['description']}"
                                  for col in schema['columns']])
        schema_instruction = f"""
REQUIRED CSV COLUMNS:
{columns_desc}

You MUST extract data matching these exact columns."""
    else:
        schema_instruction = "Extract any relevant quantifiable data points you find."

    prompt = f"""You are a data extraction AI. Extract ALL quantifiable data from the context below.

User's Question: "{query}"

{schema_instruction}

CRITICAL REQUIREMENTS:
1. Extract AT LEAST 20-50 rows of data if available
2. Focus on numbers, percentages, measurements, dates, statistics
3. Include ALL entities mentioned (companies, countries, products, etc.)
4. Be exhaustive - don't skip data points
5. Each row must be unique and informative

Return ONLY valid JSON in this format:
{{
  "data": [
    {{"column1": "value1", "column2": 123, "column3": "value3"}},
    {{"column1": "value2", "column2": 456, "column3": "value4"}}
  ]
}}

NO explanations, NO markdown formatting, ONLY the JSON object.

Context from research sources:
{context}

Extract structured data:"""

    try:
        response = client.chat.completions.create(
            model=LANGUAGE_MODEL,
            messages=[
                {"role": "system",
                 "content": "You are a data extraction specialist. Return only valid JSON with maximum data rows."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.2,
            max_tokens=2000  # Increased for more data
        )

        return response.choices[0].message.content

    except Exception as e:
        print(f"Error extracting data: {e}")
        return None


def save_response_as_csv(response_text, query, filename=None):
    """Convert LLM response to CSV format with validation"""
    if not filename:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_query = re.sub(r'[^\w\s-]', '', query).strip()[:30]
        filename = f"query_result_{safe_query}_{timestamp}.csv"

    try:
        # Extract JSON from response
        json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
        if json_match:
            data = json.loads(json_match.group())

            if 'data' in data and data['data']:
                df = pd.DataFrame(data['data'])

                # Validation checks
                if len(df) < 5:
                    print(f"WARNING: Only {len(df)} rows extracted. Data may be insufficient.")

                if len(df.columns) < 3:
                    print(f"WARNING: Only {len(df.columns)} columns. Consider refining query.")

                # Save CSV
                df.to_csv(filename, index=False)

                # Print summary
                print(f"\nCSV SAVED: {filename}")
                print(f"   Rows: {len(df)}")
                print(f"   Columns: {list(df.columns)}")
                print(f"   Size: {os.path.getsize(filename)} bytes")

                # Show preview
                print("\nPreview (first 5 rows):")
                print(df.head().to_string())

                return filename
            else:
                print("No data array found in JSON")
                return None
        else:
            print("Could not extract JSON from response")
            print("Response was:", response_text[:500])
            return None

    except Exception as e:
        print(f"Error saving CSV: {e}")
        print(f"Response text: {response_text[:500]}")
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
        print(f"Summary saved to: {filename}")
        return filename
    except Exception as e:
        print(f"Error saving summary: {e}")
        return None


def extract_pdf_from_url(url):
    """Extract text from PDF URL with proper error handling"""
    response = None  # Initialize here for scope

    try:
        print(f"  Downloading PDF from URL: {url}")
        response = requests.get(
            url,
            timeout=30,
            headers={'User-Agent': 'Mozilla/5.0'},
            allow_redirects=True,  # Follow redirects
            verify=True  # SSL verification
        )
        response.raise_for_status()

        # Try PyMuPDF first
        try:
            pdf_document = fitz.open(stream=response.content, filetype="pdf")
            full_text = []

            for page_num in range(len(pdf_document)):
                page = pdf_document.load_page(page_num)
                text = page.get_text()
                if text.strip():
                    full_text.append(text)

            pdf_document.close()

            if full_text:
                return " ".join(full_text)
            else:
                print(f"  PyMuPDF extracted 0 text")

        except Exception as e:
            print(f"  PyMuPDF failed: {e}")

        # Try pdfplumber fallback
        try:
            with pdfplumber.open(BytesIO(response.content)) as pdf:
                full_text = []
                for page in pdf.pages:
                    text = page.extract_text()
                    if text:
                        full_text.append(text)

                if full_text:
                    return " ".join(full_text)
                else:
                    print(f"  pdfplumber extracted 0 text")

        except Exception as e2:
            print(f"  pdfplumber also failed: {e2}")

        return None

    except requests.exceptions.SSLError as e:
        print(f"  SSL Error: {e}")
        # Try without SSL verification as last resort
        try:
            response = requests.get(url, timeout=30, verify=False,
                                    headers={'User-Agent': 'Mozilla/5.0'})
            response.raise_for_status()

            pdf_document = fitz.open(stream=response.content, filetype="pdf")
            full_text = []
            for page_num in range(len(pdf_document)):
                page = pdf_document.load_page(page_num)
                text = page.get_text()
                if text.strip():
                    full_text.append(text)
            pdf_document.close()
            return " ".join(full_text) if full_text else None
        except:
            return None

    except Exception as e:
        print(f"  Download failed: {e}")
        return None


def get_urls_from_llm(query):
    """Use LLM to find relevant URLs - IMPROVED to avoid paywalls and bad PDFs"""
    prompt = f"""Given the research topic: "{query}"

Generate 15-20 URLs that are ACTUALLY ACCESSIBLE and contain useful information.

✅ PRIORITIZE THESE (they usually work):
- Wikipedia articles (very reliable)
- Government websites (.gov) - NOT old archived PDFs
- Educational institutions (.edu) - prefer web pages over PDFs
- Major news sites (BBC, Reuters, NPR, The Guardian)
- Open-access science sites (ScienceDaily, Phys.org, Space.com)
- Public organization sites (.org)

⚠️ AVOID THESE (they often fail):
- JSTOR, ScienceDirect, Taylor & Francis (paywalled)
- Old archived PDFs from .gov sites (often 404)
- PMC/PubMed PDFs (often 403 forbidden)
- Academic publisher PDFs (usually blocked)
- Sites requiring authentication

🎯 PREFERENCE ORDER:
1. Wikipedia (always works)
2. Government web pages (not PDFs)
3. News articles
4. Educational web pages
5. Open PDFs from arxiv.org or similar
6. Organization websites

Return ONLY valid JSON:
{{"urls": ["https://en.wikipedia.org/...", "https://example.gov/page", ...]}}

Focus on WEB PAGES over PDFs. Include maximum 3-4 PDFs, only from known open-access sources."""

    try:
        print("Asking LLM to find accessible URLs...")
        response = client.chat.completions.create(
            model=LANGUAGE_MODEL,
            messages=[
                {"role": "system",
                 "content": "You find ACCESSIBLE web sources. Prioritize Wikipedia and reliable web pages over PDFs. Return only valid JSON."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.6
        )

        response_text = response.choices[0].message.content.strip()
        json_match = re.search(r'\{.*\}', response_text, re.DOTALL)

        if json_match:
            data = json.loads(json_match.group())
            urls = data.get('urls', [])
            pdf_count = sum(1 for url in urls if url.lower().endswith('.pdf'))
            web_count = len(urls) - pdf_count
            print(f"LLM suggested {len(urls)} URLs ({web_count} web pages, {pdf_count} PDFs)")
            return urls
        else:
            print("Could not parse LLM response as JSON")
            return []

    except Exception as e:
        print(f"Error getting URLs from LLM: {e}")
        return []


FIRECRAWL_RATE_LIMIT_DELAY = 6  # seconds between requests
FIRECRAWL_MAX_RETRIES = 3
FIRECRAWL_RETRY_DELAY = 5  # seconds to wait on rate limit


def research_and_scrape(query):
    """Scrape with better error handling, retries, and rate limit handling"""
    dataset = []
    urls = get_urls_from_llm(query)

    if not urls:
        print("No URLs received from LLM")
        return []

    print(f"\nScraping {len(urls)} URLs...")
    successful_scrapes = 0
    rate_limit_hits = 0

    for idx, url in enumerate(urls, 1):
        retry_count = 0
        success = False

        while retry_count < FIRECRAWL_MAX_RETRIES and not success:
            try:
                is_pdf = url.lower().endswith('.pdf') or 'pdf' in url.lower()
                file_type = "PDF" if is_pdf else "Web Page"

                retry_suffix = f" (retry {retry_count + 1})" if retry_count > 0 else ""
                print(f"[{idx}/{len(urls)}] {file_type}: {url}{retry_suffix}")

                if is_pdf:
                    pdf_text = extract_pdf_from_url(url)
                    if pdf_text and len(pdf_text.strip()) > 100:
                        chunks = chunk_text(pdf_text)
                        dataset.extend(chunks)
                        successful_scrapes += 1
                        success = True
                        print(f"  ✓ Added {len(chunks)} chunks from PDF")
                    else:
                        print(f"  ✗ PDF extraction failed or insufficient content")
                        success = True  # Don't retry PDF failures
                else:
                    # Firecrawl scrape with timeout
                    scrape_result = app.scrape(url, formats=["markdown"], timeout=30)

                    if scrape_result and 'markdown' in scrape_result:
                        content = scrape_result.markdown
                        if len(content.strip()) > 100:
                            chunks = chunk_text(content)
                            dataset.extend(chunks)
                            successful_scrapes += 1
                            success = True
                            print(f"  ✓ Added {len(chunks)} chunks")
                        else:
                            print(f"  ✗ Insufficient content extracted")
                            success = True  # Don't retry empty content
                    else:
                        print(f"  ✗ No content extracted")
                        success = True  # Don't retry no content

                # Rate limit delay between successful requests
                if success:
                    time.sleep(FIRECRAWL_RATE_LIMIT_DELAY)

            except Exception as e:
                error_msg = str(e).lower()

                # Check if it's a rate limit error
                if 'rate limit' in error_msg or '429' in error_msg or 'too many requests' in error_msg:
                    rate_limit_hits += 1
                    retry_count += 1

                    if retry_count < FIRECRAWL_MAX_RETRIES:
                        wait_time = FIRECRAWL_RETRY_DELAY * retry_count  # Exponential backoff
                        print(f"  ⚠️  Rate limit hit! Waiting {wait_time}s before retry...")
                        time.sleep(wait_time)
                    else:
                        print(f"  ✗ Rate limit exceeded after {FIRECRAWL_MAX_RETRIES} retries")
                        success = True  # Stop retrying
                else:
                    # Non-rate-limit error
                    print(f"  ✗ Error: {str(e)[:100]}")
                    success = True  # Don't retry other errors

            # Early success check
            if successful_scrapes >= 5 and len(dataset) >= 100:
                print(f"\n✓ Sufficient data collected ({len(dataset)} chunks from {successful_scrapes} sources)")
                break

    print(f"\nScraping complete:")
    print(f"  Successful: {successful_scrapes}/{len(urls)}")
    print(f"  Rate limit hits: {rate_limit_hits}")
    print(f"  Total chunks: {len(dataset)}")

    if len(dataset) < 20:
        print(f"  ⚠️  WARNING: Only {len(dataset)} chunks collected - this may be insufficient")

    return dataset




def smart_research_pipeline(query):
    """Smart pipeline that checks existing data first - STRICT RAG ONLY"""
    collection, existing_count = check_chromadb_storage()

    if collection and existing_count > 0:
        is_relevant, existing_results = check_existing_relevance(collection, query)

        if is_relevant:
            print("✓ Using existing relevant data - no new scraping needed")
            return collection, existing_results, False
        else:
            print("✗ Existing data not relevant enough - will scrape new data")

    # Proceed with new research
    print("Starting new research and web scraping...")
    dataset = research_and_scrape(query)

    if not dataset:
        print("\n ERROR: No new data could be scraped.")
        print("Cannot proceed without relevant data.")
        # REMOVED: Fallback to existing database
        # This keeps it strictly RAG - no data = no response
        return None, None, False

    collection = build_vector_store(dataset)
    print(f"✓ Added {len(dataset)} new chunks to database")
    check_chromadb_storage()

    return collection, None, True


def generate_dual_response(context, input_query):
    """Generate BOTH paragraph summary AND structured CSV data with schema inference"""

    # First, infer the ideal CSV schema
    schema = infer_csv_schema(input_query)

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

    try:
        # Generate paragraph summary
        print("\nGenerating paragraph summary...")
        summary_response = client.chat.completions.create(
            model=LANGUAGE_MODEL,
            messages=[
                {"role": "system",
                 "content": "You are an expert research analyst who writes clear, informative summaries."},
                {"role": "user", "content": summary_prompt}
            ],
            temperature=0.7
        )
        summary_text = summary_response.choices[0].message.content

        # Generate structured data with schema
        print("Extracting structured data with inferred schema...")
        data_text = extract_structured_data_with_schema(context, input_query, schema)

        return summary_text, data_text

    except Exception as e:
        print(f"Error generating responses: {e}")
        return None, None


####################################################################################################
# MAIN EXECUTION
####################################################################################################

if __name__ == "__main__":
    print("IMPROVED RAG SYSTEM WITH BETTER CSV OUTPUT")
    print("=" * 60)
    print("Intelligent schema inference for CSVs")
    print("Retrieves more context (15 chunks instead of 5)")
    print("Better data extraction prompts")
    print("CSV validation and preview")
    print("=" * 60)

    initial_query = input("\nWhat topic do you want to research? ")

    collection, existing_relevant, scraped_new = smart_research_pipeline(initial_query)

    if not collection:
        print("Failed to initialize collection. Exiting...")
        sys.exit(1)

    print("\n" + "=" * 50)
    if scraped_new:
        print("Vector store built successfully with new data")
    else:
        print("Using existing vector store")
    print("=" * 50 + "\n")

    # Interactive query loop
    while True:
        input_query = input("\nAsk about your research data (or type 'end' to quit): ").strip()
        if input_query.lower() == 'end':
            print("Exiting...")
            break

        # Retrieve context
        if existing_relevant and not scraped_new:
            results = existing_relevant[:15]
            print(f"Using {len(results)} existing relevant results")
        else:
            results = retrieve(collection, input_query, top_n=15)
            print(f"Retrieved {len(results)} results for query: '{input_query}'")

        # STRICT: Check if we have relevant results
        if not results:
            print("\nERROR: No relevant information found in database.")
            print("This query cannot be answered with the current data.")
            print("Please research a related topic first.\n")
            continue

        # Check similarity threshold
        SIMILARITY_THRESHOLD = 0.5
        relevant_results = [r for r in results if r[1] < SIMILARITY_THRESHOLD]

        if len(relevant_results) < 3:
            print(f"\nERROR: Only {len(relevant_results)} relevant results found.")
            print(f"Need at least 3 relevant sources (similarity < {SIMILARITY_THRESHOLD}).")
            print("The database doesn't contain relevant information for this query.")
            print("Consider researching this topic first.\n")
            continue

        # Use only relevant results
        print(f"\n✓ Found {len(relevant_results)} relevant results (using top 15 for context)")

        # Display top results
        print("\n" + "-" * 50)
        print("Top 3 most relevant results:")
        for i, (chunk, distance) in enumerate(relevant_results[:3]):
            print(f"Result {i + 1} (similarity: {distance:.3f}):")
            print(f"  {chunk[:200]}...")
            print()
        print("-" * 50)

        # Prepare context from relevant results only
        context = "\n\n".join([
            f"Source {i + 1}:\n{chunk}"
            for i, (chunk, _) in enumerate(relevant_results[:15])
        ])

        # Generate responses
        summary_text, data_text = generate_dual_response(context, input_query)

        if not summary_text or not data_text:
            print("Failed to generate responses. Please try again.")
            continue

        # Display results
        print("\n" + "=" * 60)
        print("PARAGRAPH SUMMARY:")
        print("=" * 60)
        print(summary_text)
        print("=" * 60)

        # Save and display CSV
        print("\nAttempting to save structured data as CSV...")
        csv_file = save_response_as_csv(data_text, input_query)

        if not csv_file:
            print("\nCSV extraction failed. Raw data response:")
            print(data_text[:500])

        # Save summary
        print("\n" + "-" * 40)
        save_choice = input("\nSave summary as text file? (y/n): ").strip().lower()
        if save_choice == 'y':
            summary_file = save_paragraph_summary(summary_text, input_query)
            if summary_file:
                print(f"Summary saved: {summary_file}")
