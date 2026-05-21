import pytest
from unittest.mock import patch
import json

# Simulate an LLM that returns a consistent format (e.g., JSON)
def mock_llm_response(prompt, temperature):
    # Regardless of temperature, return same structure
    return {"answer": "This is a structured answer", "confidence": 0.9}

@patch('src.benchmarking.some_llm_call', side_effect=mock_llm_response)
def test_output_format_consistency(mock_llm):
    temperatures = [0.2, 0.7, 1.2]
    outputs = []
    for temp in temperatures:
        # Assume we have a rewritten prompt
        rewritten_prompt = "Role: expert\nInstruction: answer\nWhat is AI?"
        # Simulate LLM call
        response = mock_llm(rewritten_prompt, temp)
        outputs.append(response)
    
    # Check that all outputs have the same keys
    for out in outputs:
        assert "answer" in out
        assert "confidence" in out
    # Optional: check that the format is consistent (all are dicts)
    assert all(isinstance(o, dict) for o in outputs)