"""Entry point for MultiRAG experiments.

Usage:
    python main.py preprocess          # Download data & build corpus
    python main.py index               # Build FAISS + BM25 indices
    python main.py naive [--limit N]   # Run Baseline 1 (Naive RAG)
    python main.py ircot [--limit N]   # Run Baseline 2 (IRCoT)
    python main.py hybrid [--limit N]  # Run Option A (Hybrid + Rewrite + Reranker)
    python main.py hybrid_noX          # Ablation: remove one component
    python main.py eval <pred_file>    # Evaluate predictions
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.config import DATA_DIR
from src.retriever import HybridRetriever
from src.generator import generate
from src.pipeline import run_naive_rag, run_ircot, run_ircot_hybrid, run_hybrid, run_hyde, run_hyde_hybrid, run_hyde_iterative, run_iterative, rewrite_query


def run_hybrid_variant(questions_path, output_path, limit, with_rewrite, use_bm25, use_rerank):
    """Generic hybrid runner with ablation flags."""
    import json
    from tqdm import tqdm
    retriever = HybridRetriever()

    with open(questions_path) as f:
        questions = [json.loads(line) for line in f]
    if limit:
        questions = questions[:limit]

    predictions = []
    for q in tqdm(questions):
        rewrites = rewrite_query(q["question"]) if with_rewrite else None
        results = retriever.search(
            q["question"], rewrite_variants=rewrites, top_k=20,
            use_bm25=use_bm25, use_rerank=use_rerank,
        )
        answer = generate(results, q["question"])
        predictions.append({
            "id": q["id"],
            "question": q["question"],
            "rewrites": rewrites or [],
            "retrieved_ids": [r["id"] for r in results],
            "generated_answer": answer,
            "gold_sids": q["gold_sids"],
            "gold_answer": q["answer"],
        })

    with open(output_path, "w") as f:
        for p in predictions:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    print(f"Saved {len(predictions)} predictions to {output_path}")
    return predictions


def cmd_preprocess():
    from src.preprocess import main
    main()


def cmd_index():
    from src.indexer import main
    main()


def cmd_naive(args):
    output = DATA_DIR / "predictions_naive.jsonl"
    run_naive_rag(
        questions_path=DATA_DIR / "questions.jsonl",
        output_path=output,
        limit=args.limit,
    )


def cmd_ircot(args):
    output = DATA_DIR / "predictions_ircot.jsonl"
    run_ircot(
        questions_path=DATA_DIR / "questions.jsonl",
        output_path=output,
        limit=args.limit,
    )


def cmd_ircot_hybrid(args):
    output = DATA_DIR / "predictions_ircot_hybrid.jsonl"
    run_ircot_hybrid(
        questions_path=DATA_DIR / "questions.jsonl",
        output_path=output,
        limit=args.limit,
    )


def cmd_hybrid(args):
    output = DATA_DIR / "predictions_hybrid.jsonl"
    run_hybrid(
        questions_path=DATA_DIR / "questions.jsonl",
        output_path=output,
        limit=args.limit,
    )


def cmd_hyde(args):
    output = DATA_DIR / "predictions_hyde.jsonl"
    run_hyde(
        questions_path=DATA_DIR / "questions.jsonl",
        output_path=output,
        limit=args.limit,
    )


def cmd_hyde_hybrid(args):
    output = DATA_DIR / "predictions_hyde_hybrid.jsonl"
    run_hyde_hybrid(
        questions_path=DATA_DIR / "questions.jsonl",
        output_path=output,
        limit=args.limit,
    )


def cmd_iterative(args):
    output = DATA_DIR / "predictions_iterative.jsonl"
    run_iterative(
        questions_path=DATA_DIR / "questions.jsonl",
        output_path=output,
        limit=args.limit,
    )


def cmd_hyde_iterative(args):
    output = DATA_DIR / "predictions_hyde_iterative.jsonl"
    run_hyde_iterative(
        questions_path=DATA_DIR / "questions.jsonl",
        output_path=output,
        limit=args.limit,
    )


def cmd_hybrid_nobm25(args):
    output = DATA_DIR / "predictions_hybrid_nobm25.jsonl"
    run_hybrid_variant(
        questions_path=DATA_DIR / "questions.jsonl",
        output_path=output,
        limit=args.limit,
        with_rewrite=True, use_bm25=False, use_rerank=True,
    )


def cmd_hybrid_norewrite(args):
    output = DATA_DIR / "predictions_hybrid_norewrite.jsonl"
    run_hybrid_variant(
        questions_path=DATA_DIR / "questions.jsonl",
        output_path=output,
        limit=args.limit,
        with_rewrite=False, use_bm25=True, use_rerank=True,
    )


def cmd_hybrid_norerank(args):
    output = DATA_DIR / "predictions_hybrid_norerank.jsonl"
    run_hybrid_variant(
        questions_path=DATA_DIR / "questions.jsonl",
        output_path=output,
        limit=args.limit,
        with_rewrite=True, use_bm25=True, use_rerank=False,
    )


def cmd_eval(args):
    from eval.metrics import evaluate_all
    evaluate_all(args.pred_file)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd")

    sub.add_parser("preprocess")
    sub.add_parser("index")

    for name in ["naive", "ircot", "ircot_hybrid", "hyde", "hyde_hybrid", "hyde_iterative", "iterative", "hybrid",
                 "hybrid_nobm25", "hybrid_norewrite", "hybrid_norerank"]:
        p = sub.add_parser(name)
        p.add_argument("--limit", type=int, default=200)

    p_eval = sub.add_parser("eval")
    p_eval.add_argument("pred_file")

    cmds = {
        "preprocess": cmd_preprocess, "index": cmd_index,
        "naive": cmd_naive, "ircot": cmd_ircot, "ircot_hybrid": cmd_ircot_hybrid,
        "hyde": cmd_hyde,
        "hyde_hybrid": cmd_hyde_hybrid,
        "hyde_iterative": cmd_hyde_iterative,
        "iterative": cmd_iterative,
        "hybrid": cmd_hybrid,
        "hybrid_nobm25": cmd_hybrid_nobm25,
        "hybrid_norewrite": cmd_hybrid_norewrite,
        "hybrid_norerank": cmd_hybrid_norerank,
        "eval": cmd_eval,
    }

    args = parser.parse_args()
    fn = cmds.get(args.cmd)
    if fn:
        if args.cmd == "eval":
            fn(args)
        elif args.cmd in ("preprocess", "index"):
            fn()
        else:
            fn(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
