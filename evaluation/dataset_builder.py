from typing import List
import pandas as pd

from ingestion.pdf_loader import load_pdf
from ingestion.cleaner import clean_text
from ingestion.splitter import chunk_text
from .qa_generator import generate_qa_from_chunks

def build_dataset_from_pdf(
    pdf_path: str,
    output_excel_path: str,
    questions_per_chunk: int = 1,
    max_chunks: int | None = 50,
    max_questions_total: int = 50,
    delay_s: float = 2.2,
    rpm: int = 30,
    retry_max: int = 3,
    retry_backoff_s: float = 5.0,
) -> str:
    documents = load_pdf(pdf_path)
    full_text = "\n".join(doc.page_content for doc in documents)
    cleaned = clean_text(full_text)
    chunks = chunk_text(cleaned)
    if max_chunks is not None:
        chunks = chunks[:max_chunks]

    qa_rows = generate_qa_from_chunks(
        chunks,
        questions_per_chunk=questions_per_chunk,
        max_questions_total=max_questions_total,
        delay_s=delay_s,
        rpm=rpm,
        retry_max=retry_max,
        retry_backoff_s=retry_backoff_s,
    )
    df = pd.DataFrame(qa_rows, columns=["question", "answer", "context"])
    df.to_excel(output_excel_path, index=False)
    return output_excel_path


