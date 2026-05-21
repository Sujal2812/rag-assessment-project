import pandas as pd
import os
import sys

# ====================== FIX: Proper path handling ======================
# Get the directory where this script is located
script_dir = os.path.dirname(os.path.abspath(__file__))

# Add parent directory to path (so it can find 'src' folder)
parent_dir = os.path.abspath(os.path.join(script_dir, '..'))
sys.path.insert(0, parent_dir)

# ====================== IMPORTS ======================
try:
    from src.prompt_utils import inject_role_context, token_count_comparison, prompt_auditor
    from src.benchmarking import PromptRewriter, benchmark_prompts
    # Removed unused hallucination_check import
except ImportError as e:
    print(f"❌ Import Error: {e}")
    print("Make sure the 'src' folder exists with the required modules.")
    # You can continue with dummy functions or create the missing files
    sys.exit(1)


def main():
    print("=== RAG Assessment ===\n")
    
    # --- Section B1: Inject role & context ---
    raw = "Explain quantum computing"
    structured = inject_role_context(raw, "Physics Professor", "University lecture")
    print("B1 - Structured prompt:\n", structured, "\n")
    
    # --- Section B2: Prompt Auditor ---
    sample_prompt = "Instruction: Summarize the text. Example: The text says..."
    audit = prompt_auditor(sample_prompt)
    print("B2 - Audit result:", audit, "\n")
    
    # --- Section B3: Token count comparison ---
    poor = "Tell me about ML"
    good = "Role: expert. Instruction: Define ML. Context: beginner level. Example: 'ML is...'"
    counts = token_count_comparison(poor, good)
    print("B3 - Token counts:", counts, "\n")
    
    # --- Section C: Mini Project ---
    os.makedirs("data", exist_ok=True)
    
    prompts_df = pd.DataFrame({
        "id": [1, 2],
        "raw_prompt": ["What is RAG?", "Explain transformers"]
    })
    
    ground_truth_df = pd.DataFrame({
        "prompt_id": [1, 2],
        "expected_answer": [
            "RAG is Retrieval-Augmented Generation, combining retrieval and generation.",
            "Transformers are neural networks using self-attention."
        ]
    })
    
    prompts_df.to_csv("data/raw_prompts.csv", index=False)
    ground_truth_df.to_csv("data/ground_truth.csv", index=False)
    
    rewriter = PromptRewriter(default_role="AI Researcher", default_context="NLP")
    comparison = benchmark_prompts(prompts_df, ground_truth_df, rewriter, "outputs/comparison.csv")
    
    print("C - Benchmark completed. DataFrame shape:", comparison.shape)
    print("\nFirst few rows:\n", comparison.head())


if __name__ == "__main__":
    main()