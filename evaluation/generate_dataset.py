import argparse
import os

from dotenv import load_dotenv
from .dataset_builder import build_dataset_from_pdf

def main():
    load_dotenv()
    parser = argparse.ArgumentParser(description="Generate Q&A dataset from a PDF for RAGAS evaluation.")
    parser.add_argument("pdf", help="./ingestion/IT_policies.pdf")
    parser.add_argument("output", help="./evaluation/IT_policies_dataset.xlsx")
    parser.add_argument("--questions-per-chunk", type=int, default=1)
    parser.add_argument("--max-chunks", type=int, default=50)
    parser.add_argument("--max-questions-total", type=int, default=50)
    parser.add_argument("--delay-s", type=float, default=2.2, help="Base delay seconds between requests (min enforced by RPM)")
    parser.add_argument("--rpm", type=int, default=30, help="Requests per minute cap")
    parser.add_argument("--retry-max", type=int, default=3)
    parser.add_argument("--retry-backoff-s", type=float, default=5.0)
    args = parser.parse_args()

    out = build_dataset_from_pdf(
        args.pdf,
        args.output,
        questions_per_chunk=args.questions_per_chunk,
        max_chunks=args.max_chunks,
        max_questions_total=args.max_questions_total,
        delay_s=args.delay_s,
        rpm=args.rpm,
        retry_max=args.retry_max,
        retry_backoff_s=args.retry_backoff_s,
    )
    print(f"Dataset saved to: {out}")

if __name__ == "__main__":
    main()


