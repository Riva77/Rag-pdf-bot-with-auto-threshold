import os
import sys
import pathlib
import json
import random
from typing import List, Dict, Tuple

import numpy as np
import pandas as pd

_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from embeddings.query_embedder import embed_query


RESULTS_DIR = "threshold_results"
EMBEDS_DIR = os.path.join(RESULTS_DIR, "embeddings")


def ensure_dirs() -> None:
    if not os.path.exists(RESULTS_DIR):
        os.makedirs(RESULTS_DIR)
    if not os.path.exists(EMBEDS_DIR):
        os.makedirs(EMBEDS_DIR)


def load_dataset(excel_path: str) -> pd.DataFrame:
    df = pd.read_excel(excel_path)
    # expected columns: question, answer
    df = df[[c for c in df.columns if c in ("question", "answer", "context")]]
    df = df.rename(columns={"question": "q", "answer": "a"})
    df = df.dropna(subset=["q"]).reset_index(drop=True)
    return df


def embed_questions(questions: List[str], cache_path: str) -> np.ndarray:
    if os.path.exists(cache_path):
        return np.load(cache_path)
    vecs = [embed_query(q) for q in questions]
    arr = np.vstack(vecs).astype(np.float32)
    np.save(cache_path, arr)
    return arr


def cosine_sim_matrix(X: np.ndarray) -> np.ndarray:
    # Normalize rows
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    Xn = X / norms
    # cosine similarity = dot on normalized
    return Xn @ Xn.T


def simulate_faiss_thresholds(questions: List[str], embeddings: np.ndarray, thresholds: List[float]) -> pd.DataFrame:
    sim = cosine_sim_matrix(embeddings)
    np.fill_diagonal(sim, -1.0)  # exclude self

    rows = []
    for th in thresholds:
        # For synthetic scoring, treat questions as relevant to themselves only (strict)
        # A returned doc is correct if it is the same index (which we excluded), so here correctness=0; instead
        # approximate relevance by expecting that top neighbor rarely should be considered correct unless very close.
        # We'll count false positives as any neighbor >= th.
        total = len(questions)
        false_pos = int((sim >= th).sum())  # all off-diagonal above threshold
        correct = 0  # strict self-match disallowed by design; use context if available later
        false_neg = total - correct
        rows.append({
            "threshold": th,
            "faiss_correct": correct,
            "faiss_false_pos": false_pos,
            "faiss_false_neg": false_neg,
        })
    return pd.DataFrame(rows)


def simulate_cache_thresholds(questions: List[str], embeddings: np.ndarray, thresholds: List[float], cache_ratio: float = 0.5, seed: int = 42) -> pd.DataFrame:
    rng = random.Random(seed)
    n = len(questions)
    indices = list(range(n))
    rng.shuffle(indices)
    split = int(n * cache_ratio)
    cached_idx = indices[:split]
    new_idx = indices[split:]

    cached_emb = embeddings[cached_idx]
    new_emb = embeddings[new_idx]

    # Precompute similarity between each new and all cached
    # sim = new_emb • cached_emb (cosine)
    def normalize(E: np.ndarray) -> np.ndarray:
        nr = np.linalg.norm(E, axis=1, keepdims=True)
        nr[nr == 0] = 1.0
        return E / nr

    new_n = normalize(new_emb)
    cached_n = normalize(cached_emb)
    sim = new_n @ cached_n.T

    rows = []
    for th in thresholds:
        hits_per_query = (sim >= th).any(axis=1)
        hits = int(hits_per_query.sum())
        misses = len(new_idx) - hits
        rows.append({
            "threshold": th,
            "cache_hits": hits,
            "cache_misses": misses,
            "cache_total_queries": len(new_idx),
        })
    return pd.DataFrame(rows)


def run(excel_path: str = "evaluation/IT_policies_dataset.xlsx", thresholds: List[float] | None = None) -> None:
    ensure_dirs()
    if thresholds is None:
        thresholds = [round(x, 2) for x in np.arange(0.6, 0.91, 0.05)]

    df = load_dataset(excel_path)
    questions = df["q"].tolist()

    emb_path = os.path.join(EMBEDS_DIR, "synthetic_question_embeddings.npy")
    E = embed_questions(questions, emb_path)

    faiss_df = simulate_faiss_thresholds(questions, E, thresholds)
    cache_df = simulate_cache_thresholds(questions, E, thresholds, cache_ratio=0.5)

    # Merge for a single table output
    merged = pd.merge(faiss_df, cache_df, on="threshold", how="inner")
    merged_csv = os.path.join(RESULTS_DIR, "synthetic_thresholds.csv")
    merged.to_csv(merged_csv, index=False)

    # Identify "best" thresholds
    # For FAISS: minimize false positives (and false negatives); use highest threshold with minimum fp
    faiss_best = faiss_df.sort_values(by=["faiss_false_pos", "faiss_false_neg", "threshold"], ascending=[True, True, False]).iloc[0]
    # For cache: maximize hits, tie-breaker use higher threshold
    cache_best = cache_df.sort_values(by=["cache_hits", "threshold"], ascending=[False, False]).iloc[0]

    summary = {
        "faiss": {
            "best_threshold": float(faiss_best["threshold"]),
            "false_pos": int(faiss_best["faiss_false_pos"]),
            "false_neg": int(faiss_best["faiss_false_neg"]),
        },
        "cache": {
            "best_threshold": float(cache_best["threshold"]),
            "hits": int(cache_best["cache_hits"]),
            "total": int(cache_best["cache_total_queries"]),
        },
    }
    with open(os.path.join(RESULTS_DIR, "synthetic_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("Saved synthetic simulation results:")
    print(f" - {merged_csv}")
    print(f" - {os.path.join(RESULTS_DIR, 'synthetic_summary.json')}")


if __name__ == "__main__":
    run()


