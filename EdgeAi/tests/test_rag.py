import pytest
from unittest.mock import patch, MagicMock
from pathlib import Path
import json
import app.core.ingest
from app.core.indexer import build_prompt

# Test Ingestion
def test_read_events(tmp_path):
    # Create a dummy events.jsonl
    d = tmp_path / "events.jsonl"
    d.write_text('{"timestamp": "2025-01-01T12:00:00", "msg": "Test Event", "type": "info"}\n{"msg": "Second Event"}', encoding="utf-8")
    
    # Patch the EVENT_FILE constant in the module
    with patch("app.core.ingest.EVENT_FILE", d):
        events = app.core.ingest.read_events()
        
        assert len(events) == 2
        assert events[0]["message"] == "Test Event"
        assert events[0]["timestamp"] == "2025-01-01T12:00:00"
        # Check normalization
        assert events[1]["message"] == "Second Event"
        assert "timestamp" in events[1] # Should be auto-added

# Test Prompt Building
def test_build_prompt():
    query = "Who entered?"
    results = [
        ("Person entered zone", {"type": "zone_intrusion"}),
        ("Person left", {"type": "line_crossing"})
    ]
    
    prompt = build_prompt(query, results)
    
    assert "You are an on-device assistant" in prompt
    assert "[zone_intrusion] Person entered zone" in prompt
    assert "[line_crossing] Person left" in prompt
    assert "User question: Who entered?" in prompt

# Test QA Endpoint Logic (Mocked)
@patch("app.core.llm_call.ask_llm")
@patch("app.core.indexer.retrieve_relevant")
@patch("app.core.indexer.upsert_events")
@patch("app.core.ingest.read_events")
def test_qa_endpoint_logic(mock_read, mock_upsert, mock_retrieve, mock_ask):
    from control_plane.api.qa import qa_endpoint, QueryIn
    
    # Setup Mocks
    mock_read.return_value = [{"msg": "test"}]
    mock_retrieve.return_value = [("doc1", {"type": "test"})]
    mock_ask.return_value = "The person is safe."
    
    # Run Function (async)
    import asyncio
    query = QueryIn(q="Is everyone safe?")
    response = asyncio.run(qa_endpoint(query))
    
    assert response.answer == "The person is safe."
    
    # Verify calls
    mock_read.assert_called()
    mock_upsert.assert_called()
    mock_retrieve.assert_called_with("Is everyone safe?", k=6)
    mock_ask.assert_called()
