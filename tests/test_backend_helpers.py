import backend_API


def test_rows_from_model_output_preserves_all_columns():
    headers, rows = backend_API._rows_from_model_output(
        '{"data": [{"name": "A", "value": 1}, {"name": "B", "date": "2026-01-01"}]}'
    )
    assert headers == ["name", "value", "date"]
    assert rows == [["A", "1", ""], ["B", "", "2026-01-01"]]


def test_rows_from_model_output_rejects_non_record_data():
    assert backend_API._rows_from_model_output('{"data": [1, 2]}') == ([], [])
