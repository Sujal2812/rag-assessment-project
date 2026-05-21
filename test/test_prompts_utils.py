import pytest
from src.prompt_utils import inject_role_context, prompt_auditor, count_tokens

def test_inject_role_context():
    result = inject_role_context("What is AI?", "Expert", "Tech domain")
    assert "Role: Expert" in result
    assert "Context: Tech domain" in result
    assert "User query: What is AI?" in result

def test_prompt_auditor():
    assert prompt_auditor("Instruction: do X, Example: Y")["has_instruction"] == True
    assert prompt_auditor("No keywords")["has_example"] == False

def test_count_tokens():
    assert count_tokens("Hello world") == 2