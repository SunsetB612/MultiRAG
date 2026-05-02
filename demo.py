"""Gradio demo for MultiRAG — interactive comparison of retrieval methods."""
import os
# suppress HF progress bars before any imports
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TQDM_DISABLE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

import json
import logging
import sys
import time
import traceback
import gradio as gr
from src.pipeline import (
    generate_hypothetical_doc, rewrite_query, identify_gap, generate,
)
from src.retriever import DenseRetriever, HybridRetriever

# ---- logging ----
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
    stream=sys.stdout,
)
log = logging.getLogger("multirage")

# suppress verbose logs from HF / sentence-transformers / transformers
for noisy in ["sentence_transformers", "transformers", "filelock", "huggingface_hub",
              "urllib3", "httpx", "openai", "faiss", "datasets", "PIL", "tqdm",
              "transformers.modeling_utils", "transformers.configuration_utils"]:
    logging.getLogger(noisy).setLevel(logging.ERROR)


# ---- shared state (loaded once at startup) ----
log.info("Loading DenseRetriever...")
dense = DenseRetriever()
log.info("Loading HybridRetriever...")
hybrid = HybridRetriever()

log.info("Loading questions...")
with open("data/hotpotqa/questions.jsonl") as f:
    ALL_QUESTIONS = [json.loads(line) for line in f]
    TEST_QUESTIONS = ALL_QUESTIONS[:200]  # 200 test questions (same as report)
    TEST_BY_ID = {q["id"]: q for q in ALL_QUESTIONS}
    TEST_BY_QUESTION = {q["question"]: q for q in TEST_QUESTIONS}
log.info(f"Loaded {len(TEST_QUESTIONS)} test questions, {len(TEST_BY_ID)} total")

QUESTION_CHOICES = [q["question"] for q in TEST_QUESTIONS]


def run_naive(question: str):
    log.info(f"[Naive] searching: {question[:80]}...")
    results = dense.search(question, top_k=20)
    log.info(f"[Naive] got {len(results)} results")
    return results


def run_hybrid_base(question: str):
    log.info(f"[Hybrid] rewriting: {question[:80]}...")
    rewrites = rewrite_query(question)
    log.info(f"[Hybrid] rewrites: {rewrites}")
    results = hybrid.search(question, rewrite_variants=rewrites, top_k=20)
    log.info(f"[Hybrid] got {len(results)} results")
    return results, rewrites


def run_hyde_hybrid(question: str):
    log.info(f"[+HyDE] generating hypothetical doc...")
    hypo = generate_hypothetical_doc(question)
    log.info(f"[+HyDE] hypo doc: {hypo[:120]}...")
    log.info(f"[+HyDE] rewriting...")
    rewrites = rewrite_query(question)
    log.info(f"[+HyDE] rewrites: {rewrites}")
    results = hybrid.search(question, rewrite_variants=rewrites + [hypo], top_k=20)
    log.info(f"[+HyDE] got {len(results)} results")
    return results, hypo, rewrites


def run_iterative(question: str):
    log.info(f"[+Iterative] round 1 rewriting...")
    rewrites = rewrite_query(question)
    r1 = hybrid.search(question, rewrite_variants=rewrites, top_k=20)
    log.info(f"[+Iterative] round 1: {len(r1)} results")
    ctx = "\n---\n".join([r["text"][:300] for r in r1[:5]])
    log.info(f"[+Iterative] identifying gap...")
    follow_up = identify_gap(question, ctx)
    log.info(f"[+Iterative] follow-up: {follow_up}")
    r2 = hybrid.search(follow_up, top_k=20) if follow_up else []
    log.info(f"[+Iterative] round 2: {len(r2)} results")
    merged = {}
    for r in r1 + r2:
        if r["id"] not in merged:
            merged[r["id"]] = r
    return list(merged.values())[:20], rewrites, follow_up


def run_hyde_iterative(question: str):
    log.info(f"[+HyDE+Iter] generating hypothetical doc...")
    hypo = generate_hypothetical_doc(question)
    log.info(f"[+HyDE+Iter] rewriting...")
    rewrites = rewrite_query(question)
    r1 = hybrid.search(question, rewrite_variants=rewrites + [hypo], top_k=20)
    log.info(f"[+HyDE+Iter] round 1: {len(r1)} results")
    ctx = "\n---\n".join([r["text"][:300] for r in r1[:5]])
    log.info(f"[+HyDE+Iter] identifying gap...")
    follow_up = identify_gap(question, ctx)
    log.info(f"[+HyDE+Iter] follow-up: {follow_up}")
    r2 = hybrid.search(follow_up, top_k=20) if follow_up else []
    log.info(f"[+HyDE+Iter] round 2: {len(r2)} results")
    merged = {}
    for r in r1 + r2:
        if r["id"] not in merged:
            merged[r["id"]] = r
    return list(merged.values())[:20], hypo, rewrites, follow_up


# ---- main search entry point ----
def search(question: str, method: str):
    if not question.strip():
        return "", "", "", [["-", "Enter a question and click Search", "-", "-"]], "", "Ready"

    log.info(f"=== SEARCH START [{method}] question={question[:100]}... ===")
    t0 = time.time()
    extra_info = {}

    try:
        if method == "Naive RAG":
            results = run_naive(question)
            extra_info["method_label"] = "Naive RAG"
        elif method == "Hybrid (base)":
            results, rewrites = run_hybrid_base(question)
            extra_info["rewrites"] = rewrites
            extra_info["method_label"] = "Hybrid (base)"
        elif method == "+ HyDE":
            results, hypo, rewrites = run_hyde_hybrid(question)
            extra_info["hypo"] = hypo
            extra_info["rewrites"] = rewrites
            extra_info["method_label"] = "+ HyDE"
        elif method == "+ Iterative":
            results, rewrites, follow_up = run_iterative(question)
            extra_info["rewrites"] = rewrites
            extra_info["follow_up"] = follow_up
            extra_info["method_label"] = "+ Iterative"
        elif method == "+ HyDE + Iterative":
            results, hypo, rewrites, follow_up = run_hyde_iterative(question)
            extra_info["hypo"] = hypo
            extra_info["rewrites"] = rewrites
            extra_info["follow_up"] = follow_up
            extra_info["method_label"] = "+ HyDE + Iterative"
        else:
            log.warning(f"Unknown method: {method}")
            return "", "", "", [["-", "Unknown method", "-", "-"]], "Error: unknown method", "Error"
    except Exception as e:
        log.error(f"Retrieval failed: {traceback.format_exc()}")
        return (
            f"Error: {e}",
            "",
            f"```\n{traceback.format_exc()}\n```",
            [["-", "Error during retrieval", str(e), "-"]],
            "Error — see debug panel",
            "Error",
        )

    elapsed = time.time() - t0
    log.info(f"Retrieval done in {elapsed:.2f}s, {len(results)} docs")

    # Build answer
    try:
        log.info("Generating answer...")
        answer = generate(results, question)
        log.info(f"Answer: {answer[:120]}")
    except Exception as e:
        log.error(f"Generation failed: {traceback.format_exc()}")
        answer = f"[Generation error: {e}]"

    # Build retrieval table
    table_data = []
    for i, r in enumerate(results, 1):
        text_preview = r["text"][:200] + ("..." if len(r["text"]) > 200 else "")
        table_data.append([i, r["title"], text_preview, f"{r['score']:.4f}"])

    # Check if this question is in the test set
    gold_info = ""
    gold_q = TEST_BY_QUESTION.get(question)
    if gold_q:
        gold_sids = set(gold_q["gold_sids"])
        retrieved_ids = [r["id"] for r in results]
        hits_20 = len(set(retrieved_ids[:20]) & gold_sids)
        hits_10 = len(set(retrieved_ids[:10]) & gold_sids)
        hits_5 = len(set(retrieved_ids[:5]) & gold_sids)
        strict_20 = "YES" if hits_20 == len(gold_sids) else "NO"
        strict_10 = "YES" if hits_10 == len(gold_sids) else "NO"
        strict_5 = "YES" if hits_5 == len(gold_sids) else "NO"
        gold_info = (
            f"**Ground Truth Answer:** {gold_q['answer']}  \n"
            f"**Supporting Sentences:** {len(gold_sids)} total  \n"
            f"**Recall:** R@5={hits_5}/{len(gold_sids)} (all={strict_5}), "
            f"R@10={hits_10}/{len(gold_sids)} (all={strict_10}), "
            f"R@20={hits_20}/{len(gold_sids)} (all={strict_20})"
        )

    # Build debug info panel
    debug_lines = [
        f"**Method:** {extra_info.get('method_label', method)}",
        f"**Time:** {elapsed:.2f}s  |  **Docs retrieved:** {len(results)}",
    ]
    if "rewrites" in extra_info and extra_info["rewrites"]:
        debug_lines.append("\n**Query Rewrites:**")
        for rw in extra_info["rewrites"]:
            debug_lines.append(f"- {rw}")
    if "hypo" in extra_info and extra_info["hypo"]:
        debug_lines.append(f"\n**HyDE Document:**\n{extra_info['hypo'][:300]}...")
    if "follow_up" in extra_info and extra_info["follow_up"]:
        debug_lines.append(f"\n**Follow-up Query:** {extra_info['follow_up']}")

    log.info(f"=== SEARCH DONE [{method}] {elapsed:.2f}s ===")
    return (
        answer,
        gold_info,
        "\n".join(debug_lines),
        table_data,
        f"{len(results)} docs in {elapsed:.2f}s",
        "Done" if answer else "No answer",
    )


# ---- Preload a question ----
def load_question(choice: str):
    return choice


# ---- UI ----
CSS = """
.gradio-container { max-width: 100% !important; }
.contain { max-width: 100% !important; padding: 0 20px !important; }
.gold-box { background: #f0fdf4; border: 1px solid #bbf7d0; border-radius: 8px; padding: 12px; }
.debug-box { background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 12px; font-size: 12px; }
footer { visibility: hidden; }
"""

with gr.Blocks(title="MultiRAG Demo") as demo:
    gr.Markdown("""
    # MultiRAG: Multi-hop RAG Retrieval Optimization
    Compare retrieval methods on the **HotpotQA dev set** (35K sentences, 200 test questions).
    """)

    with gr.Row(equal_height=False):
        with gr.Column(scale=2, min_width=300):
            method = gr.Radio(
                choices=["Naive RAG", "Hybrid (base)", "+ HyDE", "+ Iterative", "+ HyDE + Iterative"],
                value="Hybrid (base)",
                label="Retrieval Method",
            )
            question_dropdown = gr.Dropdown(
                choices=QUESTION_CHOICES,
                label="Select from test set (200 questions)",
            )
            question_input = gr.Textbox(
                label="Or type your own question",
                placeholder="e.g. Who directed the 2003 film which has scenes shot at the Quality Cafe?",
                lines=2,
            )
            with gr.Row():
                search_btn = gr.Button("Search", variant="primary")
                loading_label = gr.Label("", label="Status", show_label=False)

        with gr.Column(scale=5, min_width=400):
            answer_box = gr.Textbox(label="Generated Answer", lines=3, interactive=False)
            gold_box = gr.Markdown("", elem_classes="gold-box")

    gr.Markdown("---")
    with gr.Row(equal_height=False):
        with gr.Column(scale=4, min_width=300):
            gr.Markdown("#### Debug Info")
            debug_box = gr.Markdown("Click **Search** to see retrieval details.", elem_classes="debug-box")
        with gr.Column(scale=1, min_width=200):
            gr.Markdown("#### Stats")
            stat_box = gr.Markdown("")

    gr.Markdown("### Retrieved Documents")
    ret_table = gr.Dataframe(
        headers=["#", "Title", "Text Preview", "Score"],
        datatype=["number", "str", "str", "str"],
        label="",
        interactive=False,
        max_height=500,
        value=[["-", "Enter a question and click Search", "-", "-"]],
    )

    # ---- events ----
    question_dropdown.change(
        fn=load_question,
        inputs=[question_dropdown],
        outputs=[question_input],
    )

    search_btn.click(
        fn=search,
        inputs=[question_input, method],
        outputs=[answer_box, gold_box, debug_box, ret_table, stat_box, loading_label],
    )


if __name__ == "__main__":
    log.info("Starting Gradio demo on http://127.0.0.1:7860")
    demo.queue(max_size=20).launch(
        server_name="127.0.0.1", server_port=7860, share=False,
        css=CSS, theme=gr.themes.Soft(),
    )
