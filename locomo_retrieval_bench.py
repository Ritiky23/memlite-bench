#!/usr/bin/env python3
"""
LoCoMo Retrieval-Only Benchmark (Zero-LLM) for MemLite.

Uses the official Snap Research LoCoMo dataset (locomo10.json) and its exact
ground-truth `evidence` dialogue IDs (`dia_id`, e.g. "D1:3").

Compares three retrieval modes on the EXACT same indexed turns:
  1. BM25-only      (SQLite FTS5 keyword search)
  2. Vector-only    (FastEmbed bge-small-en-v1.5 cosine similarity)
  3. MemLite Full   (Hybrid + Graph spreading activation + lifecycle scoring, reranker OFF)

Metrics (evidence-hit: at least one ground-truth `dia_id` in top-k):
  - Recall@1, Recall@5, Recall@10, MRR@10, plus full-evidence Recall@10 (ALL evidence IDs)
  - Breakdown by LoCoMo category (1=multi-hop, 2=temporal, 3=open-domain, 4=single-hop)
  - Category 5 (adversarial / unanswerable) excluded from Recall@k and counted honestly.

Note: This is retrieval-only (zero-LLM). It is NOT directly comparable to
end-to-end QA F1 / LLM-judge scores published by Mem0 or Zep.

Usage:
  python locomo_retrieval_bench.py --conversations 2
  python locomo_retrieval_bench.py --conversations 10
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import statistics
import tempfile
import time
from typing import Any, Dict, List, Set, Tuple

import numpy as np

from memlite import Memory, MemLiteConfig


CAT_NAMES = {
    1: "multi-hop",
    2: "temporal",
    3: "open-domain",
    4: "single-hop",
    5: "adversarial",
}


def extract_turns(conv_obj: Dict[str, Any]) -> List[Dict[str, Any]]:
    conv = conv_obj["conversation"]
    session_nums = sorted(
        int(m.group(1))
        for k in conv.keys()
        if (m := re.fullmatch(r"session_(\d+)", k))
    )
    items: List[Dict[str, Any]] = []
    for s_num in session_nums:
        dt = conv.get(f"session_{s_num}_date_time", "")
        turns = conv.get(f"session_{s_num}", []) or []
        for t in turns:
            dia_id = str(t.get("dia_id", "")).strip()
            speaker = str(t.get("speaker", "")).strip()
            text = str(t.get("text", "")).strip()
            if not dia_id or not text:
                continue
            prefix = f"[{dt}] " if dt else ""
            content = f"{prefix}{speaker}: {text}"
            items.append({
                "content": content,
                "category": "EpisodicChat",
                "session_id": f"session_{s_num}",
                "metadata": {
                    "dia_id": dia_id,
                    "speaker": speaker,
                    "session_num": s_num,
                    "date_time": dt,
                },
            })
    return items


def clean_evidence(ev_list: Any) -> Set[str]:
    out: Set[str] = set()
    for e in ev_list or []:
        # Some LoCoMo evidence entries pack multiple IDs separated by ';'
        for part in str(e).split(";"):
            p = part.strip()
            if p:
                out.add(p)
    return out


def eval_ranking(ranked_ids: List[str], gold: Set[str]) -> Dict[str, float]:
    r1 = 1.0 if any(x in gold for x in ranked_ids[:1]) else 0.0
    r5 = 1.0 if any(x in gold for x in ranked_ids[:5]) else 0.0
    r10 = 1.0 if any(x in gold for x in ranked_ids[:10]) else 0.0
    all10 = 1.0 if gold and gold.issubset(set(ranked_ids[:10])) else 0.0
    mrr10 = 0.0
    for idx, rid in enumerate(ranked_ids[:10], start=1):
        if rid in gold:
            mrr10 = 1.0 / idx
            break
    return {"r1": r1, "r5": r5, "r10": r10, "all10": all10, "mrr10": mrr10}


def aggregate(rows: List[Dict[str, float]]) -> Dict[str, float]:
    if not rows:
        return {"n": 0, "r1": 0.0, "r5": 0.0, "r10": 0.0, "all10": 0.0, "mrr10": 0.0}
    n = len(rows)
    return {
        "n": n,
        "r1": sum(r["r1"] for r in rows) / n,
        "r5": sum(r["r5"] for r in rows) / n,
        "r10": sum(r["r10"] for r in rows) / n,
        "all10": sum(r["all10"] for r in rows) / n,
        "mrr10": sum(r["mrr10"] for r in rows) / n,
    }


def run_bench(data_path: str, max_convs: int, max_q_per_conv: int = 0) -> None:
    with open(data_path, "r", encoding="utf-8") as fh:
        dataset = json.load(fh)

    convs = dataset[:max_convs]
    modes = ("bm25", "vector", "memlite")
    all_rows: Dict[str, List[Dict[str, float]]] = {m: [] for m in modes}
    cat_rows: Dict[str, Dict[int, List[Dict[str, float]]]] = {m: {} for m in modes}
    lat_ms: Dict[str, List[float]] = {m: [] for m in modes}
    skipped_cat5 = 0
    skipped_empty_ev = 0
    total_turns = 0

    for ci, conv_obj in enumerate(convs, start=1):
        sample_id = conv_obj.get("sample_id", f"conv_{ci}")
        turns = extract_turns(conv_obj)
        total_turns += len(turns)

        qa_items = []
        for qa in conv_obj.get("qa", []):
            cat = int(qa.get("category", 0))
            if cat == 5:
                skipped_cat5 += 1
                continue
            gold = clean_evidence(qa.get("evidence"))
            if not gold:
                skipped_empty_ev += 1
                continue
            qa_items.append((qa["question"], gold, cat))
        if max_q_per_conv > 0:
            qa_items = qa_items[:max_q_per_conv]

        tmp = tempfile.mkdtemp(prefix=f"memlite_locomo_{ci}_")
        db_path = os.path.join(tmp, "locomo.db")
        try:
            t_ing = time.perf_counter()
            cfg = MemLiteConfig(db_path=db_path, embedding_provider="fastembed", reranker_enabled=False)
            mem = Memory(config=cfg, user_id=sample_id)
            mem.add_batch(turns, user_id=sample_id)
            ing_s = time.perf_counter() - t_ing

            # Precompute vectors once for neutral Vector-only baseline
            stored = mem.storage.get_all_memories(user_id=sample_id, include_archived=False)
            id_to_dia = {m.id: str(m.metadata.get("dia_id", "")) for m in stored}
            valid_mems = [m for m in stored if m.embedding is not None]
            mat = np.array([m.embedding for m in valid_mems], dtype=np.float32)
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            mat_norm = mat / norms
            dia_list = [str(m.metadata.get("dia_id", "")) for m in valid_mems]

            print(f"[{ci}/{len(convs)}] {sample_id}: {len(turns)} turns ingested in {ing_s:.1f}s | evaluating {len(qa_items)} Qs...")

            for q, gold, cat in qa_items:
                # 1. BM25-only
                t0 = time.perf_counter()
                fts = mem.storage.search_keyword(query=q, user_id=sample_id, k=10)
                lat_ms["bm25"].append((time.perf_counter() - t0) * 1000.0)
                bm25_ids = [id_to_dia.get(it.id, "") for it, _ in fts]
                m_bm25 = eval_ranking(bm25_ids, gold)
                all_rows["bm25"].append(m_bm25)
                cat_rows["bm25"].setdefault(cat, []).append(m_bm25)

                # 2. Vector-only
                t0 = time.perf_counter()
                qv = np.array(mem.embedder.embed_text(q), dtype=np.float32)
                qn = float(np.linalg.norm(qv)) or 1.0
                sims = mat_norm @ (qv / qn)
                top_idx = np.argsort(-sims)[:10]
                lat_ms["vector"].append((time.perf_counter() - t0) * 1000.0)
                vec_ids = [dia_list[int(idx)] for idx in top_idx]
                m_vec = eval_ranking(vec_ids, gold)
                all_rows["vector"].append(m_vec)
                cat_rows["vector"].setdefault(cat, []).append(m_vec)

                # 3. MemLite Full
                t0 = time.perf_counter()
                res = mem.search(q, user_id=sample_id, k=10, reinforce_hebbian=False)
                lat_ms["memlite"].append((time.perf_counter() - t0) * 1000.0)
                ml_ids = [str(d["metadata"].get("dia_id", "")) for d in res.get("details", [])]
                m_ml = eval_ranking(ml_ids, gold)
                all_rows["memlite"].append(m_ml)
                cat_rows["memlite"].setdefault(cat, []).append(m_ml)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    print("\n" + "=" * 78)
    print(f"LoCoMo Retrieval-Only Benchmark (zero-LLM) | convs={len(convs)} | turns={total_turns}")
    print(f"Evaluated Qs={len(all_rows['memlite'])} | skipped cat-5 (adversarial)={skipped_cat5} | empty_ev={skipped_empty_ev}")
    print("=" * 78)
    print(f"{'Mode':14s} | {'R@1':>6s} | {'R@5':>6s} | {'R@10':>6s} | {'All@10':>6s} | {'MRR@10':>6s} | {'p50 ms':>7s}")
    print("-" * 78)
    for mode in modes:
        ag = aggregate(all_rows[mode])
        p50 = statistics.median(lat_ms[mode]) if lat_ms[mode] else 0.0
        print(
            f"{mode:14s} | {ag['r1']*100:5.1f}% | {ag['r5']*100:5.1f}% | "
            f"{ag['r10']*100:5.1f}% | {ag['all10']*100:5.1f}% | {ag['mrr10']:6.3f} | {p50:6.1f}"
        )

    print("\nCategory breakdown (Recall@5 / MRR@10):")
    print(f"{'Category':14s} | {'n':>4s} | {'BM25':>13s} | {'Vector':>13s} | {'MemLite':>13s}")
    print("-" * 70)
    for cat in sorted(cat_rows["memlite"].keys()):
        name = CAT_NAMES.get(cat, f"cat-{cat}")
        n = len(cat_rows["memlite"][cat])
        b = aggregate(cat_rows["bm25"][cat])
        v = aggregate(cat_rows["vector"][cat])
        m = aggregate(cat_rows["memlite"][cat])
        print(
            f"{name:14s} | {n:4d} | {b['r5']*100:5.1f}%/{b['mrr10']:.3f} | "
            f"{v['r5']*100:5.1f}%/{v['mrr10']:.3f} | {m['r5']*100:5.1f}%/{m['mrr10']:.3f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="LoCoMo Retrieval-Only Benchmark (Zero-LLM)")
    parser.add_argument(
        "--data",
        default=os.path.join(os.path.dirname(__file__), "data", "locomo10.json"),
        help="Path to locomo10.json",
    )
    parser.add_argument("--conversations", type=int, default=2, help="Number of conversations (1..10)")
    parser.add_argument("--max-q", type=int, default=0, help="Optional max Qs per conversation (0=all)")
    args = parser.parse_args()
    run_bench(args.data, max_convs=args.conversations, max_q_per_conv=args.max_q)


if __name__ == "__main__":
    main()
