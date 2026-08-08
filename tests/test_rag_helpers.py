from types import SimpleNamespace

import pytest

import RAGFirecrawl2 as rag


def test_collection_names_are_stable_and_topic_scoped():
    first = rag.collection_name_for_topic("Renewable Energy Trends")
    assert first == rag.collection_name_for_topic("renewable energy trends")
    assert first.startswith(f"{rag.collection_prefix()}renewable_energy_trends_")
    assert first != rag.collection_name_for_topic("AI Market Analysis")


def test_chunking_validates_overlap():
    with pytest.raises(ValueError):
        rag.chunk_text("hello world", chunk_size=10, overlap=10)


def test_chunk_ids_preserve_source_identity():
    assert rag.generate_id("same text", "https://one.example", 0) != rag.generate_id(
        "same text", "https://two.example", 0
    )


def test_json_parser_handles_fenced_json():
    assert rag.parse_json_object('```json\n{"data": [{"value": 1}]}\n```') == {
        "data": [{"value": 1}]
    }


def test_json_parser_rejects_invalid_content():
    assert rag.parse_json_object("not json") is None


def test_gemini_embeddings_preserve_batch_and_task_type(monkeypatch):
    observed = {}

    class FakeModels:
        def embed_content(self, *, model, contents, config):
            observed.update(model=model, contents=contents, task_type=config.task_type)
            return SimpleNamespace(
                embeddings=[
                    SimpleNamespace(values=[float(index)])
                    for index, _ in enumerate(contents)
                ]
            )

    monkeypatch.setattr(
        rag,
        "get_gemini_client",
        lambda: SimpleNamespace(models=FakeModels()),
    )

    vectors = rag.get_gemini_embeddings(["first", "second"])

    assert vectors == [[0.0], [1.0]]
    assert observed == {
        "model": rag.EMBEDDING_MODEL,
        "contents": ["first", "second"],
        "task_type": "RETRIEVAL_DOCUMENT",
    }


def test_gemini_embeddings_retry_rate_limits(monkeypatch):
    attempts = 0
    delays = []

    class FakeModels:
        def embed_content(self, **_options):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise RuntimeError("429 RESOURCE_EXHAUSTED. Please retry in 0.1s.")
            return SimpleNamespace(embeddings=[SimpleNamespace(values=[1.0])])

    monkeypatch.setattr(
        rag,
        "get_gemini_client",
        lambda: SimpleNamespace(models=FakeModels()),
    )
    monkeypatch.setattr(rag.time, "sleep", delays.append)

    assert rag.get_gemini_embeddings(["text"]) == [[1.0]]
    assert attempts == 2
    assert delays == [1.1]


def test_firecrawl_scrape_timeout_uses_milliseconds(monkeypatch):
    observed = {}

    class FakeDocument:
        markdown = "research evidence " * 100

    class FakeFirecrawl:
        def scrape(self, _url, **options):
            observed.update(options)
            return FakeDocument()

    monkeypatch.setattr(rag, "get_urls_from_llm", lambda _query: ["https://example.com"])
    monkeypatch.setattr(rag, "validate_public_http_url", lambda url: url)
    monkeypatch.setattr(rag, "get_firecrawl_client", FakeFirecrawl)
    monkeypatch.setattr(rag.time, "sleep", lambda _seconds: None)

    dataset = rag.research_and_scrape("topic")

    assert dataset
    assert observed["timeout"] == rag.settings.outbound_timeout_seconds * 1000


def test_research_caps_chunks_to_configured_limit(monkeypatch):
    class FakeDocument:
        markdown = " ".join(f"word-{index}" for index in range(2_000))

    class FakeFirecrawl:
        def scrape(self, _url, **_options):
            return FakeDocument()

    monkeypatch.setattr(rag, "get_urls_from_llm", lambda _query: ["https://example.com"])
    monkeypatch.setattr(rag, "validate_public_http_url", lambda url: url)
    monkeypatch.setattr(rag, "get_firecrawl_client", FakeFirecrawl)
    monkeypatch.setattr(rag.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(
        rag,
        "settings",
        SimpleNamespace(
            outbound_timeout_seconds=30,
            max_research_chunks=2,
            max_chunks_per_source=2,
            min_research_sources=1,
        ),
    )

    dataset = rag.research_and_scrape("topic")

    assert len(dataset) == 2


def test_research_fails_before_scraping_when_provider_is_unavailable(monkeypatch):
    monkeypatch.setattr(
        rag,
        "get_firecrawl_client",
        lambda: (_ for _ in ()).throw(RuntimeError("FIRECRAWL_API_KEY is not configured")),
    )
    scrape_called = False

    def record_scrape(_query):
        nonlocal scrape_called
        scrape_called = True
        return []

    monkeypatch.setattr(rag, "research_and_scrape", record_scrape)

    with pytest.raises(RuntimeError, match="FIRECRAWL_API_KEY"):
        rag.smart_research_pipeline("topic")

    assert scrape_called is False
