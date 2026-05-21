# src/benchmarking.py
import pandas as pd
import os
from src.prompt_utils import inject_role_context, count_tokens
from src.hallucination_check import hallucination_check

class PromptRewriter:
    """Automated prompt-rewriting script."""
    def __init__(self, default_role="AI Assistant", default_context="General knowledge"):
        self.default_role = default_role
        self.default_context = default_context

    def rewrite(self, raw_prompt: str, role=None, context=None) -> str:
        role = role or self.default_role
        context = context or self.default_context
        return inject_role_context(raw_prompt, role, context)

def benchmark_prompts(prompts_df, ground_truth_df, rewriter, output_csv="outputs/comparison.csv"):
    os.makedirs("outputs", exist_ok=True)
    results = []
    for idx, row in prompts_df.iterrows():
        raw = row['raw_prompt']
        rewritten = rewriter.rewrite(raw)
        gt = ground_truth_df[ground_truth_df['prompt_id'] == row['id']]['expected_answer'].values[0]

        # Simulate LLM answers (replace with real API if needed)
        fake_answer_raw = f"Answer to: {raw}"
        fake_answer_rewritten = f"Structured answer to: {rewritten}"

        h_raw = hallucination_check(fake_answer_raw, gt, threshold=0.7)
        h_rewritten = hallucination_check(fake_answer_rewritten, gt, threshold=0.7)

        results.append({
            "prompt_id": row['id'],
            "raw_prompt": raw,
            "rewritten_prompt": rewritten,
            "raw_tokens": count_tokens(raw),
            "rewritten_tokens": count_tokens(rewritten),
            "raw_similarity": h_raw['similarity'],
            "rewritten_similarity": h_rewritten['similarity'],
            "raw_hallucination": h_raw['is_hallucination'],
            "rewritten_hallucination": h_rewritten['is_hallucination']
        })

    df_out = pd.DataFrame(results)
    df_out.to_csv(output_csv, index=False)
    print(f"Benchmark saved to {output_csv}")
    return df_out