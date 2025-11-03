def check_existing_relevance(collection, query, similarity_threshold=0.3):
    """Check if existing data is relevant enough for the query"""
    try:
        query_embedding = get_ollama_embedding(query)
        if not query_embedding:
            return False, []

        # Search existing collection
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=10,  # Check more results
            include=['documents', 'distances', 'metadatas']
        )

        if results['documents'] and results['documents'][0]:
            # Check if we have highly relevant content
            relevant_results = []
            for doc, distance in zip(results['documents'][0], results['distances'][0]):
                if distance < similarity_threshold:  # Lower distance = higher similarity
                    relevant_results.append((doc, distance))

            if len(relevant_results) >= 3:  # Need at least 3 relevant chunks
                print(f"✅ Found {len(relevant_results)} highly relevant existing documents")
                print(f"Best match distance: {min([d for _, d in relevant_results]):.3f}")
                return True, relevant_results

        return False, []

    except Exception as e:
        print(f"Error checking existing relevance: {e}")
        return False, []


def smart_research_pipeline(query):
    """Smart pipeline that checks existing data first"""

    # Initialize collection
    try:
        collection = chroma_client.get_collection("financial_data")
        existing_count = collection.count()
        print(f"Existing documents: {existing_count}")
    except:
        collection = None
        existing_count = 0

    # Check if existing data is relevant
    if collection and existing_count > 0:
        is_relevant, existing_results = check_existing_relevance(collection, query)

        if is_relevant:
            print("🔄 Using existing relevant data - no new scraping needed")
            return collection, existing_results

    # If no relevant existing data, proceed with scraping
    print("🔍 No relevant existing data found - proceeding with new research")
    dataset = research_and_scrape(query)

    if dataset:
        # Build/update vector store with new data
        collection = build_vector_store(dataset)
        print(f"✅ Added {len(dataset)} new chunks to database")

    return collection, None


# Replace your existing pipeline with this:
if __name__ == "__main__":
    initial_query = input("What topic do you want to research? ")

    # Use smart pipeline
    collection, existing_relevant = smart_research_pipeline(initial_query)

    if not collection:
        print("Failed to initialize collection. Exiting...")
        sys.exit(1)

    # Continue with your existing query loop
    while True:
        input_query = input("\nAsk about your research data (or type 'end' to quit): ").strip()
        if input_query.lower() == 'end':
            break

        # Use existing relevant results if available, otherwise retrieve normally
        if existing_relevant:
            results = existing_relevant[:5]  # Use top 5 existing results
            print(f"Using {len(results)} existing relevant results")
        else:
            results = retrieve(collection, input_query, top_n=5)
            print(f"Retrieved {len(results)} new results")

        # Rest of your existing code...