# MultiRAG

Multi-hop Multi-document RAG Retrieval Optimization. A unified Hybrid retrieval framework (Dense + BM25 + Query Rewrite + CrossEncoder Reranker) for multi-hop QA.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # edit .env with your DEEPSEEK_API_KEY
```

## Data preparation

```bash
python main.py preprocess   # download HotpotQA dev, build corpus (~35K sentences)
python main.py index        # build FAISS IVF index + BM25
```

## Run experiments

```bash
python main.py naive             # Baseline: Naive RAG
python main.py hybrid            # Hybrid (Dense + BM25 + Rewrite + Reranker)
python main.py hyde              # HyDE standalone (dense only)
python main.py hyde_hybrid       # HyDE integrated into Hybrid
python main.py iterative         # Two-round iterative gap-filling
python main.py hyde_iterative    # HyDE + Iterative combined

# Ablation
python main.py hybrid_nobm25
python main.py hybrid_norewrite
python main.py hybrid_norerank

# Evaluation
python main.py eval data/hotpotqa/predictions_hybrid.jsonl
```

All commands accept `--limit N` to run on the first N questions (default 200).

## Launch demo

```bash
python demo.py
# Open http://127.0.0.1:7860
```

## Project structure

```
├── main.py              # CLI entry point
├── demo.py              # Gradio web demo
├── src/
│   ├── config.py        # Paths, model names
│   ├── preprocess.py    # Data download & corpus construction
│   ├── indexer.py       # FAISS IVF + BM25 indexing
│   ├── retriever.py     # DenseRetriever, SparseRetriever, HybridRetriever
│   ├── pipeline.py      # All RAG pipelines + LLM prompts
│   └── generator.py     # DeepSeek-Chat answer generation
├── eval/
│   └── metrics.py       # Recall@K, MRR, EM, Token F1
├── data/hotpotqa/       # Corpus, questions, indices, predictions (gitignored)
```
