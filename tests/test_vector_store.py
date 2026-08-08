import RAGFirecrawl2 as rag


class FakeCollection:
    def __init__(self, client, name):
        self.client = client
        self.name = name
        self.documents = []
        self.metadatas = []

    def add(self, *, documents, embeddings, ids, metadatas):
        assert len(documents) == len(embeddings) == len(ids) == len(metadatas)
        self.documents.extend(documents)
        self.metadatas.extend(metadatas)

    def modify(self, *, name):
        self.client.collections.pop(self.name)
        self.name = name
        self.client.collections[name] = self

    def count(self):
        return len(self.documents)


class FakeChromaClient:
    def __init__(self):
        self.collections = {}

    def create_collection(self, *, name, embedding_function):
        assert embedding_function is None
        collection = FakeCollection(self, name)
        self.collections[name] = collection
        return collection

    def get_collection(self, *, name):
        if name not in self.collections:
            raise KeyError(name)
        return self.collections[name]

    def delete_collection(self, *, name):
        self.collections.pop(name)


def test_build_vector_store_replaces_same_count_data_atomically(monkeypatch):
    client = FakeChromaClient()
    old = client.create_collection(name="research_topic", embedding_function=None)
    old.add(documents=["old"], embeddings=[[0.0]], ids=["old"], metadatas=[{}])
    monkeypatch.setattr(rag, "get_chroma_client", lambda: client)
    monkeypatch.setattr(rag, "get_openai_embeddings", lambda texts: [[1.0] for _ in texts])

    collection = rag.build_vector_store(
        [{"text": "new", "source_url": "https://example.com/new", "source_type": "web"}],
        collection_name="research_topic",
        topic="Topic",
    )

    assert collection.documents == ["new"]
    assert collection.metadatas[0]["source_url"] == "https://example.com/new"
    assert collection.metadatas[0]["topic"] == "Topic"
    assert set(client.collections) == {"research_topic"}
