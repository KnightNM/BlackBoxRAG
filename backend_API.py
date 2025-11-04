"""
api.py - FastAPI application that wraps the RAG pipeline
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List, Dict
import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import re
import pandas as pd

# Import your RAG functions - FIX: Remove the dot notation
import RAGFirecrawl2 as rag

# --- FastAPI App ---
app = FastAPI(title="RAG Research API", version="1.0.0")

# CORS Configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # FIX: Allow all origins for development
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Thread pool for blocking operations
executor = ThreadPoolExecutor(max_workers=3)

# --- Pydantic Models ---
class ResearchRequest(BaseModel):
    topic: str

class QueryRequest(BaseModel):
    query: str
    topic: Optional[str] = None

class ResearchResponse(BaseModel):
    success: bool
    message: str
    documents: int
    sizeMB: float
    collection_name: str

class QueryResponse(BaseModel):
    success: bool
    summary: str
    searchResults: List[Dict]
    csvData: List[List[str]]
    csvHeaders: List[str]

class StorageInfo(BaseModel):
    documents: int
    sizeMB: float
    collections: List[str]

# --- API Endpoints ---

@app.get("/")
async def root():
    """Health check"""
    return {
        "status": "online",
        "service": "RAG Research API",
        "version": "1.0.0"
    }

@app.get("/api/storage", response_model=StorageInfo)
async def get_storage_info():
    """Get ChromaDB storage information"""
    try:
        storage_bytes = rag.get_dir_size(rag.CHROMA_DB_PATH)
        storage_mb = storage_bytes / (1024 * 1024)

        collections = rag.chroma_client.list_collections()
        collection_names = [col.name for col in collections]

        doc_count = 0
        if collections:
            try:
                collection = rag.chroma_client.get_collection("financial_data")
                doc_count = collection.count()
            except:
                pass

        return StorageInfo(
            documents=doc_count,
            sizeMB=round(storage_mb, 2),
            collections=collection_names
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/research", response_model=ResearchResponse)
async def start_research(request: ResearchRequest):
    """Start research by scraping and building vector store"""
    try:
        topic = request.topic.strip()
        if not topic:
            raise HTTPException(status_code=400, detail="Topic cannot be empty")

        # Run blocking operation in thread pool
        loop = asyncio.get_event_loop()
        collection, existing_relevant, scraped_new = await loop.run_in_executor(
            executor,
            rag.smart_research_pipeline,
            topic
        )

        if not collection:
            raise HTTPException(status_code=500, detail="Failed to build vector store")

        storage_bytes = rag.get_dir_size(rag.CHROMA_DB_PATH)
        storage_mb = storage_bytes / (1024 * 1024)
        doc_count = collection.count()

        return ResearchResponse(
            success=True,
            message=f"Successfully researched: {topic}",
            documents=doc_count,
            sizeMB=round(storage_mb, 2),
            collection_name="financial_data"
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/query", response_model=QueryResponse)
async def execute_query(request: QueryRequest):
    """Execute query against vector store"""
    try:
        query = request.query.strip()
        if not query:
            raise HTTPException(status_code=400, detail="Query cannot be empty")

        # Get collection
        try:
            collection = rag.chroma_client.get_collection("financial_data")
        except:
            raise HTTPException(status_code=404, detail="No research data found")

        # Retrieve and generate in thread pool
        loop = asyncio.get_event_loop()

        results = await loop.run_in_executor(
            executor, rag.retrieve, collection, query, 15
        )

        if not results:
            raise HTTPException(status_code=404, detail="No relevant information found")

        context = "\n\n".join([f"Source {i+1}:\n{chunk}" for i, (chunk, _) in enumerate(results)])

        summary_text, data_text = await loop.run_in_executor(
            executor, rag.generate_dual_response, context, query
        )

        # Format results
        search_results = [
            {
                "text": chunk[:300] + "..." if len(chunk) > 300 else chunk,
                "similarity": round(float(distance), 3)
            }
            for chunk, distance in results[:5]
        ]

        # Parse CSV
        csv_headers, csv_data = [], []
        try:
            json_match = re.search(r'\{.*\}', data_text, re.DOTALL)
            if json_match:
                parsed = json.loads(json_match.group())
                if 'data' in parsed and parsed['data']:
                    df = pd.DataFrame(parsed['data'])
                    csv_headers = df.columns.tolist()
                    csv_data = [[str(cell) for cell in row] for row in df.values.tolist()]
        except:
            pass

        return QueryResponse(
            success=True,
            summary=summary_text,
            searchResults=search_results,
            csvData=csv_data,
            csvHeaders=csv_headers
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    print("🚀 Starting FastAPI server...")
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)