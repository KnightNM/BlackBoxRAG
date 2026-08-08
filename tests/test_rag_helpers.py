import pytest

import RAGFirecrawl2 as rag


def test_collection_names_are_stable_and_topic_scoped():
    first = rag.collection_name_for_topic("Renewable Energy Trends")
    assert first == rag.collection_name_for_topic("renewable energy trends")
    assert first.startswith("research_renewable_energy_trends_")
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
