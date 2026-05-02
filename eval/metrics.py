"""Evaluation metrics for multi-hop RAG."""
import json
import re
from collections import Counter


def recall_at_k(predictions: list[dict], k: int, strict: bool = True) -> float:
    """Compute Recall@K.

    If strict=True: 1.0 only if ALL gold sentence IDs are in top-K, else 0.
    If strict=False: fraction of gold sentence IDs found in top-K.
    """
    scores = []
    for p in predictions:
        retrieved = set(p["retrieved_ids"][:k])
        gold = set(p["gold_sids"])
        if len(gold) == 0:
            continue
        hits = len(retrieved & gold)
        if strict:
            scores.append(1.0 if hits == len(gold) else 0.0)
        else:
            scores.append(hits / len(gold))
    return sum(scores) / len(scores) if scores else 0.0


def mrr(predictions: list[dict]) -> float:
    """Mean Reciprocal Rank of first gold sentence hit."""
    ranks = []
    for p in predictions:
        gold = set(p["gold_sids"])
        for rank, sid in enumerate(p["retrieved_ids"], 1):
            if sid in gold:
                ranks.append(1.0 / rank)
                break
        else:
            ranks.append(0.0)
    return sum(ranks) / len(ranks) if ranks else 0.0


def normalize(text: str) -> str:
    """Lowercase + strip punctuation + collapse whitespace."""
    text = text.lower().strip()
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def token_f1(pred: str, gold: str) -> float:
    """Token-level F1 score."""
    pred_tokens = normalize(pred).split()
    gold_tokens = normalize(gold).split()
    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0

    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_common = sum(common.values())
    precision = num_common / len(pred_tokens)
    recall = num_common / len(gold_tokens)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def exact_match(pred: str, gold: str) -> float:
    return 1.0 if normalize(pred) == normalize(gold) else 0.0


def evaluate_all(predictions_path: str):
    """Run all metrics and print results."""
    with open(predictions_path) as f:
        predictions = [json.loads(line) for line in f]

    em = sum(exact_match(p["generated_answer"], p["gold_answer"]) for p in predictions) / len(predictions)
    f1 = sum(token_f1(p["generated_answer"], p["gold_answer"]) for p in predictions) / len(predictions)

    print(f"Questions       : {len(predictions)}")
    print(f"--- Retrieval ---")
    for k in [5, 10, 20]:
        r_strict = recall_at_k(predictions, k, strict=True)
        r_partial = recall_at_k(predictions, k, strict=False)
        print(f"Recall@{k:>2}  strict: {r_strict:.4f}  partial: {r_partial:.4f}")
    print(f"MRR             : {mrr(predictions):.4f}")
    print(f"--- Generation ---")
    print(f"Exact Match     : {em:.4f}")
    print(f"Token F1        : {f1:.4f}")

    return predictions
