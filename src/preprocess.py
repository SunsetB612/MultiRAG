"""Build sentence-level corpus from HotpotQA dev set."""
import json
from datasets import load_dataset
from src.config import DATA_DIR


def sentence_id(title: str, sent_idx: int) -> str:
    return f"{title}::{sent_idx}"


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    data = load_dataset("hotpot_qa", "distractor", split="validation")
    questions = []
    for item in data:
        questions.append({
            "id": item["id"],
            "question": item["question"],
            "answer": item["answer"],
            "type": item.get("type", ""),
            "level": item.get("level", ""),
            "ctx_titles": item["context"]["title"],
            "ctx_sentences": item["context"]["sentences"],
            "gold_sids": [
                f"{t}::{s}"
                for t, s in zip(item["supporting_facts"]["title"], item["supporting_facts"]["sent_id"])
            ],
        })

    # Deduplicated sentence corpus
    seen = set()
    corpus = []
    for q in questions:
        for title, sents in zip(q["ctx_titles"], q["ctx_sentences"]):
            for i, sent in enumerate(sents):
                sid = sentence_id(title, i)
                if sid not in seen:
                    seen.add(sid)
                    corpus.append({"id": sid, "text": sent, "title": title})

    with open(DATA_DIR / "corpus.jsonl", "w") as f:
        for entry in corpus:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    with open(DATA_DIR / "questions.jsonl", "w") as f:
        for q in questions:
            f.write(json.dumps({
                "id": q["id"],
                "question": q["question"],
                "answer": q["answer"],
                "type": q["type"],
                "level": q["level"],
                "gold_sids": q["gold_sids"],
            }, ensure_ascii=False) + "\n")

    hop_counts = [len(q["gold_sids"]) for q in questions]
    print(f"Questions       : {len(questions)}")
    print(f"Unique sentences: {len(corpus)}")
    print(f"Avg supporting facts: {sum(hop_counts)/len(hop_counts):.1f}")
    print(f"Saved to {DATA_DIR}")


if __name__ == "__main__":
    main()
