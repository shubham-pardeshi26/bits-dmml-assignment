"""
evaluate.py — Ranking evaluation metrics: Precision@K, Recall@K, NDCG@K.
"""

import math
from typing import List, Dict


def precision_at_k(actual: List, predicted: List, k: int) -> float:
    """
    Precision@K: fraction of top-K predicted items that are relevant.
    actual: list of relevant item IDs
    predicted: ordered list of predicted item IDs (most relevant first)
    """
    if k == 0:
        return 0.0
    top_k = predicted[:k]
    relevant_in_topk = len(set(top_k) & set(actual))
    return relevant_in_topk / k


def recall_at_k(actual: List, predicted: List, k: int) -> float:
    """
    Recall@K: fraction of relevant items found in top-K predictions.
    """
    if not actual:
        return 0.0
    top_k = predicted[:k]
    relevant_in_topk = len(set(top_k) & set(actual))
    return relevant_in_topk / len(actual)


def ndcg_at_k(actual: List, predicted: List, k: int) -> float:
    """
    NDCG@K: normalized discounted cumulative gain with binary relevance.
    """
    def dcg(rel_list: List[int], k: int) -> float:
        return sum(
            rel_list[i] / math.log2(i + 2)
            for i in range(min(k, len(rel_list)))
        )

    actual_set = set(actual)
    top_k = predicted[:k]
    relevances = [1 if item in actual_set else 0 for item in top_k]

    # Ideal DCG: sorted relevances (all 1s first, up to min(|actual|, k))
    ideal_relevances = [1] * min(len(actual_set), k)

    dcg_val = dcg(relevances, k)
    idcg_val = dcg(ideal_relevances, k)

    return dcg_val / idcg_val if idcg_val > 0 else 0.0


def evaluate_model(
    model,
    test_data: "pd.DataFrame",
    user_ids: List,
    all_item_ids: List,
    k_values: List[int] = None,
) -> Dict:
    """
    Evaluate a trained surprise SVD model using Precision@K, Recall@K, NDCG@K.

    test_data: DataFrame with columns [user_id, product_id, rating]
    model: trained surprise SVD model (has .predict method)
    user_ids: list of user IDs to evaluate
    all_item_ids: list of all possible item IDs
    k_values: list of K values to evaluate (default [5, 10])

    Returns: {k: {precision, recall, ndcg}} averaged over all users.
    """
    if k_values is None:
        k_values = [5, 10]

    # Build ground-truth: items rated >= 3.5 are "relevant"
    RELEVANCE_THRESHOLD = 3.5
    user_relevant = (
        test_data[test_data["rating"] >= RELEVANCE_THRESHOLD]
        .groupby("user_id")["product_id"]
        .apply(list)
        .to_dict()
    )

    # Items the user has already seen in test
    user_test_items = (
        test_data.groupby("user_id")["product_id"].apply(list).to_dict()
    )

    results = {k: {"precision": [], "recall": [], "ndcg": []} for k in k_values}

    for user_id in user_ids:
        relevant = user_relevant.get(user_id, [])
        if not relevant:
            continue

        # Generate predictions for all unseen items
        seen_items = set(user_test_items.get(user_id, []))
        candidates = [iid for iid in all_item_ids if iid not in seen_items]

        if not candidates:
            continue

        # Predict and sort
        preds = []
        for iid in candidates:
            try:
                pred = model.predict(str(user_id), str(iid))
                preds.append((iid, pred.est))
            except Exception:
                continue

        preds.sort(key=lambda x: x[1], reverse=True)
        predicted_items = [iid for iid, _ in preds]

        for k in k_values:
            results[k]["precision"].append(precision_at_k(relevant, predicted_items, k))
            results[k]["recall"].append(recall_at_k(relevant, predicted_items, k))
            results[k]["ndcg"].append(ndcg_at_k(relevant, predicted_items, k))

    # Average over users
    avg_results = {}
    for k in k_values:
        n = len(results[k]["precision"])
        if n == 0:
            avg_results[k] = {"precision": 0.0, "recall": 0.0, "ndcg": 0.0, "evaluated_users": 0}
        else:
            avg_results[k] = {
                "precision": round(sum(results[k]["precision"]) / n, 4),
                "recall": round(sum(results[k]["recall"]) / n, 4),
                "ndcg": round(sum(results[k]["ndcg"]) / n, 4),
                "evaluated_users": n,
            }

    return avg_results
