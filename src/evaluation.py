import numpy as np
from typing import Set, List, Dict
from sklearn.metrics import ndcg_score

def recall_at_k(true_doc_ids: Set[str], predicted_doc_ids: List[str], k: int = 10) -> float:
    """
    Calculate Recall@K - proportion of relevant items found in top K results.
    """
    if not true_doc_ids:
        return 0.0

    top_k_predictions = set(predicted_doc_ids[:k])
    relevant_found = len(true_doc_ids.intersection(top_k_predictions))
    return relevant_found / len(true_doc_ids)


def mrr_at_k(true_doc_ids: Set[str], predicted_doc_ids: List[str], k: int = 10) -> float:
    """
    Calculate Mean Reciprocal Rank@K - inverse rank of first relevant item.
    """
    for rank, doc_id in enumerate(predicted_doc_ids[:k], 1):
        if doc_id in true_doc_ids:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(true_doc_ids: Set[str], predicted_doc_ids: List[str], k: int = 10) -> float:
    """
    Calculate Normalized Discounted Cumulative Gain@K.
    """
    if not true_doc_ids:
        return 0.0

    # Create binary relevance arrays
    true_relevance = np.zeros(k)
    predicted_relevance = np.zeros(k)
    
    for i, doc_id in enumerate(predicted_doc_ids[:k]):
        if doc_id in true_doc_ids:
            true_relevance[i] = 1
            predicted_relevance[i] = 1

    # Skip if no relevant documents in top-k
    if np.sum(true_relevance) == 0:
        return 0.0

    try:
        return ndcg_score([true_relevance], [predicted_relevance])
    except Exception:
        return 0.0


def evaluate_search_engine(search_engine, queries_with_positives: List, k: int = 10) -> Dict[str, float]:
    """
    Evaluate search engine performance on query-relevance pairs.
    
    Args:
        search_engine: Initialized SearchEngine instance
        queries_with_positives: List of (query_text, [relevant_doc_ids])
        k: Number of top results to evaluate
    
    Returns:
        Dictionary with average metric scores
    """
    recall_scores = []
    mrr_scores = []
    ndcg_scores = []

    for query_text, relevant_doc_ids in queries_with_positives:
        results = search_engine.search(query_text, top_k=k)
        retrieved_ids = [r["doc_id"] for r in results]
        relevant_set = set(relevant_doc_ids)

        # Calculate all metrics for this query
        recall_scores.append(recall_at_k(relevant_set, retrieved_ids, k))
        mrr_scores.append(mrr_at_k(relevant_set, retrieved_ids, k))
        ndcg_scores.append(ndcg_at_k(relevant_set, retrieved_ids, k))

    # Return average metrics
    return {
        'recall@k': np.mean(recall_scores),
        'mrr@k': np.mean(mrr_scores),
        'ndcg@k': np.mean(ndcg_scores)
    }