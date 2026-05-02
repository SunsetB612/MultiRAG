"""RAG pipelines: Naive RAG, IRCoT, Hybrid."""
import json
from tqdm import tqdm
from src.retriever import DenseRetriever, HybridRetriever
from src.generator import generate, get_client


# --- Naive RAG ---

def run_naive_rag(questions_path, output_path, top_k=20, limit=None):
    retriever = DenseRetriever()

    with open(questions_path) as f:
        questions = [json.loads(line) for line in f]
    if limit:
        questions = questions[:limit]

    predictions = []
    for q in tqdm(questions, desc="Naive RAG"):
        results = retriever.search(q["question"], top_k=top_k)
        answer = generate(results, q["question"])
        predictions.append({
            "id": q["id"],
            "question": q["question"],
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


# --- IRCoT + Hybrid: Query decomposition with Hybrid retrieval ---

DECOMPOSE_PROMPT = """Break down the following question into simple fact-lookup sub-questions. Each sub-question must ask about a concrete entity (person, film, book, place, etc.). Do NOT ask abstract definition questions. Each sub-question should be directly searchable.

Example:
Question: "The director of the 2003 film which has scenes in it filmed at the Quality Cafe in Los Angeles is also a director of what other film?"
Sub-questions:
1. What 2003 film was filmed at the Quality Cafe in Los Angeles?
2. Who directed this film?
3. What other films did this director make?

Now break down:
Question: "{question}"
Sub-questions:"""


def decompose_query(question: str) -> list[str]:
    client = get_client()
    prompt = DECOMPOSE_PROMPT.format(question=question)
    resp = client.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=256,
    )
    text = resp.choices[0].message.content.strip()
    subs = []
    for line in text.split("\n"):
        line = line.strip()
        if line and line[0].isdigit() and ". " in line[:4]:
            subs.append(line.split(". ", 1)[1])
        elif line and line.startswith("- "):
            subs.append(line[2:])
    return subs if subs else [question]


def run_ircot_hybrid(questions_path, output_path, limit=None, max_subs=4, top_k=20):
    """IRCoT decomposition + Hybrid retrieval for each sub-question."""
    retriever = HybridRetriever()

    with open(questions_path) as f:
        questions = [json.loads(line) for line in f]
    if limit:
        questions = questions[:limit]

    predictions = []
    for q in tqdm(questions, desc="IRCoT+Hybrid"):
        sub_questions = decompose_query(q["question"])
        if len(sub_questions) > max_subs:
            sub_questions = sub_questions[:max_subs]

        # Hybrid retrieval per sub-question
        all_results = {}
        for sub_q in sub_questions:
            results = retriever.search(sub_q, top_k=top_k // 2)
            for r in results:
                if r["id"] not in all_results:
                    all_results[r["id"]] = r

        # Also search with original query
        for r in retriever.search(q["question"], top_k=top_k // 2):
            if r["id"] not in all_results:
                all_results[r["id"]] = r

        answer = generate(list(all_results.values()), q["question"])
        predictions.append({
            "id": q["id"],
            "question": q["question"],
            "sub_questions": sub_questions,
            "retrieved_ids": [r["id"] for r in all_results.values()],
            "generated_answer": answer,
            "gold_sids": q["gold_sids"],
            "gold_answer": q["answer"],
        })

    with open(output_path, "w") as f:
        for p in predictions:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    print(f"Saved {len(predictions)} predictions to {output_path}")
    return predictions


# --- IRCoT v2: Faithful to official (CoT sentences as retrieval queries) ---

IRCoT_SYSTEM = """You are answering a multi-hop question by reasoning step-by-step. Each reasoning step should mention specific entities. After each step, more information will be retrieved to help with the next step."""


def remove_wh_words(text: str) -> str:
    """Remove question words to make a better search query from a sentence."""
    wh = {"who", "what", "when", "where", "why", "which", "how", "does", "is", "are", "was", "were", "do", "did", "the", "a", "an", "to", "of", "in", "for", "on", "that", "this", "i", "we", "need", "find", "look", "search"}
    words = [w for w in text.lower().split() if w not in wh]
    return " ".join(words)


def run_ircot(questions_path, output_path, top_k=10, limit=None, max_steps=4):
    """IRCoT: LLM generates CoT one sentence at a time. Each sentence = retrieval query."""
    retriever = DenseRetriever()
    client = get_client()

    with open(questions_path) as f:
        questions = [json.loads(line) for line in f]
    if limit:
        questions = questions[:limit]

    predictions = []
    for q in tqdm(questions, desc="IRCoT v2"):
        all_results = {}
        cot_sentences = []
        answer = None

        for step in range(max_steps):
            # Build context from all retrieved paragraphs
            if all_results:
                ctx_lines = []
                for r in list(all_results.values())[:10]:
                    ctx_lines.append(f"Wikipedia Title: {r['title']}\n{r['text']}")
                context = "\n\n".join(ctx_lines)
            else:
                context = "(no information retrieved yet)"

            # Generate next CoT sentence (or answer)
            cot_so_far = " ".join(cot_sentences)
            user_prompt = f"""{context}

Q: Answer the following question by reasoning step-by-step.
{q['question']}
A: {cot_so_far}"""

            resp = client.chat.completions.create(
                model="deepseek-chat",
                messages=[
                    {"role": "system", "content": IRCoT_SYSTEM},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0,
                max_tokens=128,
                stop=["\n\n"],  # stop at paragraph break
            )
            new_text = resp.choices[0].message.content.strip()

            # Check if this contains the answer
            if "the answer is" in new_text.lower() or "answer:" in new_text.lower():
                # Extract answer
                for delim in ["the answer is", "answer:", "ANSWER:"]:
                    if delim in new_text:
                        answer = new_text.split(delim, 1)[-1].strip().rstrip(".")
                        break
                if answer:
                    cot_sentences.append(new_text)
                    break

            cot_sentences.append(new_text)

            # Use the new CoT sentence as a search query
            query = remove_wh_words(new_text)
            if not query.strip():
                query = new_text  # fallback if all words removed

            results = retriever.search(query, top_k=top_k)
            for r in results:
                if r["id"] not in all_results:
                    all_results[r["id"]] = r

        # If no answer extracted, use all results
        if answer is None:
            answer = generate(list(all_results.values()), q["question"])

        predictions.append({
            "id": q["id"],
            "question": q["question"],
            "cot_sentences": cot_sentences,
            "retrieved_ids": [r["id"] for r in all_results.values()],
            "generated_answer": answer,
            "gold_sids": q["gold_sids"],
            "gold_answer": q["answer"],
        })

    with open(output_path, "w") as f:
        for p in predictions:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    print(f"Saved {len(predictions)} predictions to {output_path}")
    return predictions


# --- HyDE: Hypothetical Document Embeddings ---

HYDE_PROMPT = """Write a short Wikipedia passage that answers the following question. Include specific names, dates, and facts. Write in an objective, factual style.

Question: {question}
Passage:"""


def generate_hypothetical_doc(question: str) -> str:
    """Use LLM to generate a hypothetical document that answers the question."""
    client = get_client()
    prompt = HYDE_PROMPT.format(question=question)
    resp = client.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
        max_tokens=256,
    )
    return resp.choices[0].message.content.strip()


def run_hyde(questions_path, output_path, top_k=20, limit=None):
    """HyDE: generate hypothetical doc, embed it, use as query for dense retrieval."""
    retriever = DenseRetriever()

    with open(questions_path) as f:
        questions = [json.loads(line) for line in f]
    if limit:
        questions = questions[:limit]

    predictions = []
    for q in tqdm(questions, desc="HyDE"):
        hypo_doc = generate_hypothetical_doc(q["question"])
        results = retriever.search(hypo_doc, top_k=top_k)
        answer = generate(results, q["question"])
        predictions.append({
            "id": q["id"],
            "question": q["question"],
            "hypothetical_doc": hypo_doc,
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


# --- HyDE + Hybrid ---

def run_hyde_hybrid(questions_path, output_path, top_k=20, limit=None):
    """HyDE + Hybrid: hypothetical doc as an extra query variant in the Hybrid pipeline."""
    retriever = HybridRetriever()

    with open(questions_path) as f:
        questions = [json.loads(line) for line in f]
    if limit:
        questions = questions[:limit]

    predictions = []
    for q in tqdm(questions, desc="HyDE+Hybrid"):
        hypo_doc = generate_hypothetical_doc(q["question"])
        rewrites = rewrite_query(q["question"])
        results = retriever.search(
            q["question"], rewrite_variants=rewrites + [hypo_doc], top_k=top_k,
        )
        answer = generate(results, q["question"])
        predictions.append({
            "id": q["id"],
            "question": q["question"],
            "hypothetical_doc": hypo_doc,
            "rewrites": rewrites,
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


# --- Iterative Retrieval ---

GAP_PROMPT = """You are answering a question using search results. Review the information found so far and identify what key fact or entity is still missing to fully answer the question. Output a single search query (like typing into Wikipedia) that would find the missing piece.

Question: {question}

Information found so far:
{context}

Missing information query:"""


def identify_gap(question: str, context: str) -> str | None:
    """LLM reads current results and generates a follow-up query for the missing piece."""
    client = get_client()
    prompt = GAP_PROMPT.format(question=question, context=context)
    resp = client.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=128,
    )
    text = resp.choices[0].message.content.strip()
    # Guard against verbose responses
    if len(text) > 200 or "\n" in text:
        text = text.split("\n")[0]
    return text if text else None


def run_iterative(questions_path, output_path, top_k=20, limit=None):
    """Iterative retrieval: search → identify gap → search again → answer."""
    retriever = HybridRetriever()

    with open(questions_path) as f:
        questions = [json.loads(line) for line in f]
    if limit:
        questions = questions[:limit]

    predictions = []
    for q in tqdm(questions, desc="Iterative"):
        # Round 1: Hybrid retrieval
        rewrites = rewrite_query(q["question"])
        results1 = retriever.search(q["question"], rewrite_variants=rewrites, top_k=top_k)

        # Build context from round 1
        ctx_lines = [r["text"][:300] for r in results1[:5]]
        context = "\n---\n".join(ctx_lines) if ctx_lines else "(none)"

        # Identify gap and search again
        follow_up = identify_gap(q["question"], context)
        follow_up_queries = []
        if follow_up:
            follow_up_queries.append(follow_up)
            results2 = retriever.search(follow_up, top_k=top_k)
        else:
            results2 = []

        # Merge and deduplicate
        all_results = {}
        for r in results1 + results2:
            if r["id"] not in all_results:
                all_results[r["id"]] = r

        answer = generate(list(all_results.values()), q["question"])
        predictions.append({
            "id": q["id"],
            "question": q["question"],
            "follow_up_queries": follow_up_queries,
            "retrieved_ids": [r["id"] for r in all_results.values()],
            "generated_answer": answer,
            "gold_sids": q["gold_sids"],
            "gold_answer": q["answer"],
        })

    with open(output_path, "w") as f:
        for p in predictions:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    print(f"Saved {len(predictions)} predictions to {output_path}")
    return predictions


# --- HyDE + Iterative: HyDE+Hybrid round 1 + gap-filling round 2 ---

def run_hyde_iterative(questions_path, output_path, top_k=20, limit=None):
    """HyDE+Hybrid for round 1, gap-filling Hybrid for round 2."""
    retriever = HybridRetriever()

    with open(questions_path) as f:
        questions = [json.loads(line) for line in f]
    if limit:
        questions = questions[:limit]

    predictions = []
    for q in tqdm(questions, desc="HyDE+Iterative"):
        # Round 1: HyDE + Hybrid
        hypo_doc = generate_hypothetical_doc(q["question"])
        rewrites = rewrite_query(q["question"])
        results1 = retriever.search(
            q["question"], rewrite_variants=rewrites + [hypo_doc], top_k=top_k,
        )

        # Build context from round 1
        ctx_lines = [r["text"][:300] for r in results1[:5]]
        context = "\n---\n".join(ctx_lines) if ctx_lines else "(none)"

        # Identify gap and search again
        follow_up = identify_gap(q["question"], context)
        follow_up_queries = []
        if follow_up:
            follow_up_queries.append(follow_up)
            results2 = retriever.search(follow_up, top_k=top_k)
        else:
            results2 = []

        # Merge and deduplicate
        all_results = {}
        for r in results1 + results2:
            if r["id"] not in all_results:
                all_results[r["id"]] = r

        answer = generate(list(all_results.values()), q["question"])
        predictions.append({
            "id": q["id"],
            "question": q["question"],
            "hypothetical_doc": hypo_doc,
            "rewrites": rewrites,
            "follow_up_queries": follow_up_queries,
            "retrieved_ids": [r["id"] for r in all_results.values()],
            "generated_answer": answer,
            "gold_sids": q["gold_sids"],
            "gold_answer": q["answer"],
        })

    with open(output_path, "w") as f:
        for p in predictions:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    print(f"Saved {len(predictions)} predictions to {output_path}")
    return predictions


# --- Query Rewriting ---

REWRITE_PROMPT = """Rephrase the following question in 2 different ways. Each version asks for the same information but uses different words. Output exactly 2 lines, with no numbering or prefix.

Question: "{question}"
Rewrites:
1."""


def rewrite_query(question: str) -> list[str]:
    client = get_client()
    prompt = REWRITE_PROMPT.format(question=question)
    resp = client.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7,
        max_tokens=256,
    )
    text = resp.choices[0].message.content.strip()
    rewrites = []
    for line in text.split("\n"):
        line = line.strip()
        if line and len(line) > 2 and line[0].isdigit() and line[1] in ". )":
            rewrites.append(line.split(". ", 1)[-1].split(") ", 1)[-1])
        elif line and not line.startswith("Rewrites"):
            rewrites.append(line)
    return rewrites[:2]


# --- Hybrid RAG ---

def run_hybrid(questions_path, output_path, top_k=20, limit=None, with_rewrite=True):
    """Hybrid RAG: Dense (with rewrite) + Sparse (BM25), merged and reranked."""
    retriever = HybridRetriever()

    with open(questions_path) as f:
        questions = [json.loads(line) for line in f]
    if limit:
        questions = questions[:limit]

    predictions = []
    for q in tqdm(questions, desc="Hybrid"):
        rewrites = rewrite_query(q["question"]) if with_rewrite else None
        results = retriever.search(q["question"], rewrite_variants=rewrites, top_k=top_k)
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
