from sentence_transformers import SentenceTransformer, util

# Load once globally
model = SentenceTransformer('all-MiniLM-L6-v2')

def semantic_similarity(text1: str, text2: str) -> float:
    """Cosine similarity between two texts."""
    emb1 = model.encode(text1, convert_to_tensor=True)
    emb2 = model.encode(text2, convert_to_tensor=True)
    return util.cos_sim(emb1, emb2).item()

def hallucination_check(generated_answer: str, ground_truth: str, threshold: float = 0.7) -> dict:
    """
    Returns whether hallucination is detected (similarity < threshold)
    and the similarity score.
    """
    sim = semantic_similarity(generated_answer, ground_truth)
    is_hallucination = sim < threshold
    return {
        "similarity": sim,
        "is_hallucination": is_hallucination,
        "threshold": threshold
    }