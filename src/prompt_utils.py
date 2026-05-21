import tiktoken

def inject_role_context(raw_text: str, role: str, context: str) -> str:
    """B1: Inject Role and Context using f-strings."""
    return f"Role: {role}\nContext: {context}\nUser query: {raw_text}"

def prompt_auditor(prompt: str) -> dict:
    """B2: Check for presence of keywords 'Instruction' and 'Example'."""
    return {
        "has_instruction": "instruction" in prompt.lower(),
        "has_example": "example" in prompt.lower()
    }

def count_tokens(text: str, model="gpt-3.5-turbo") -> int:
    """B3: Token count using tiktoken."""
    enc = tiktoken.encoding_for_model(model)
    return len(enc.encode(text))

def token_count_comparison(poor_prompt: str, structured_prompt: str) -> dict:
    """Compare token counts."""
    return {
        "poor_prompt_tokens": count_tokens(poor_prompt),
        "structured_prompt_tokens": count_tokens(structured_prompt)
    }