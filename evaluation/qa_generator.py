import os
import time
from typing import List, Dict, Callable, Any

from dotenv import load_dotenv
from llm.simple_gemini import generate_answer

load_dotenv()

def build_question_prompt(chunk: str, num_questions: int = 1) -> str:
    return (
        "You are a helpful assistant. Read the provided context and write "
        f"{num_questions} question(s) a user might ask about it. Keep questions concise.\n\n"
        f"Context:\n{chunk}\n\nQuestions:"
    )

def generate_questions_for_chunk(chunk: str, num_questions: int = 1) -> List[str]:
    prompt = build_question_prompt(chunk, num_questions=num_questions)
    # Reuse Gemini via simple wrapper (it expects query + context list). We'll pass prompt as query
    # and no extra context documents.
    resp = generate_answer(prompt, [])
    # Simple split; users can refine later based on model formatting
    questions = [q.strip("- ") for q in resp.splitlines() if q.strip()]
    return questions[:num_questions]

def answer_question_from_context(question: str, chunk: str) -> str:
    context_documents = [{"rank": 1, "content": chunk, "similarity": 1.0, "metadata": {}}]
    return generate_answer(question, context_documents)


def _call_with_retry(fn: Callable[[], Any], retry_max: int = 3, base_backoff_s: float = 5.0) -> Any:
    """
    Call a function with simple exponential backoff on transient errors.
    Assumes errors raise Exceptions with a string containing 'rate' or 'exceed' for rate limits.
    """
    attempt = 0
    while True:
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 - broad for robustness against SDK error types
            msg = str(e).lower()
            attempt += 1
            if attempt > retry_max or ("rate" not in msg and "exceed" not in msg and "quota" not in msg):
                raise
            sleep_for = base_backoff_s * (2 ** (attempt - 1))
            time.sleep(sleep_for)

def generate_qa_from_chunks(
    chunks: List[str],
    questions_per_chunk: int = 1,
    max_questions_total: int = 50,
    delay_s: float = 2.2,
    rpm: int = 30,
    retry_max: int = 3,
    retry_backoff_s: float = 5.0,
) -> List[Dict[str, str]]:
    dataset: List[Dict[str, str]] = []
    total_generated = 0
    # Enforce inter-request delay based on RPM (seconds per request)
    min_delay = max(delay_s, 60.0 / max(1, rpm))
    for chunk in chunks:
        if total_generated >= max_questions_total:
            break
        remaining_budget = max_questions_total - total_generated
        per_chunk = min(questions_per_chunk, remaining_budget)
        qs = _call_with_retry(lambda: generate_questions_for_chunk(chunk, num_questions=per_chunk), retry_max=retry_max, base_backoff_s=retry_backoff_s)
        if min_delay > 0:
            time.sleep(min_delay)
        for q in qs:
            if total_generated >= max_questions_total:
                break
            a = _call_with_retry(lambda: answer_question_from_context(q, chunk), retry_max=retry_max, base_backoff_s=retry_backoff_s)
            dataset.append({
                "question": q,
                "answer": a,
                "context": chunk,
            })
            total_generated += 1
            if min_delay > 0:
                time.sleep(min_delay)
    return dataset


