"""LLM answer generator using DeepSeek API."""
import os
from dotenv import load_dotenv
from openai import OpenAI
from src.config import LLM_MODEL, LLM_BASE_URL

load_dotenv()


SYSTEM_PROMPT = (
    "You are a precise question-answering assistant. "
    "Answer the question based ONLY on the provided context. "
    "If the context does not contain enough information to answer, say 'I don't know'. "
    "Keep your answer concise — a few words or a short phrase."
)

PROMPT_TEMPLATE = """Context:
{context}

Question: {question}
Answer:"""


def build_context(sentences: list[dict]) -> str:
    """Join retrieved sentences into a context string."""
    lines = []
    for i, s in enumerate(sentences, 1):
        lines.append(f"[{i}] ({s['title']}) {s['text']}")
    return "\n".join(lines)


def get_client() -> OpenAI:
    return OpenAI(
        api_key=os.getenv("DEEPSEEK_API_KEY", "sk-xxx"),
        base_url=LLM_BASE_URL,
    )


def generate(context_sentences: list[dict], question: str, client: OpenAI | None = None) -> str:
    """Generate answer given retrieved context sentences and a question."""
    if client is None:
        client = get_client()
    ctx = build_context(context_sentences)
    prompt = PROMPT_TEMPLATE.format(context=ctx, question=question)
    resp = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        temperature=0,
        max_tokens=64,
    )
    return resp.choices[0].message.content.strip()
