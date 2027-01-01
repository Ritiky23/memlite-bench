#!/usr/bin/env python3
"""
LongMemEval-S Retrieval-Only Benchmark (Zero-LLM) for MemLite.

Uses the official cleaned LongMemEval-S dataset (`longmemeval_s_cleaned.json`
from huggingface.co/datasets/xiaowu0162/longmemeval-cleaned) and its exact
ground-truth `answer_session_ids`.

Indexes each haystack session as a memory record (standard session-level
LongMemEval retrieval protocol) and compares three neutral modes on the EXACT
same indexed sessions:
  1. BM25-only      (SQLite FTS5 keyword search)
  2. Vector-only    (FastEmbed bge-small-en-v1.5 cosine similarity)
  3. MemLite Full   (Hybrid + Graph spreading activation + lifecycle scoring, reranker OFF)

Note: This is retrieval-only (zero-LLM). It is NOT directly comparable to
end-to-end LLM-extracted / LLM-judged QA scores published by Mem0 or Zep.

Usage:
  python longmemeval_retrieval_bench.py --limit 50 --seed 20270101
  python longmemeval_retrieval_bench.py --limit 200 --seed 20270101
  python longmemeval_retrieval_bench.py --limit 0
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import statistics
import tempfile
import time
from typing import Any, Dict, List, Set

import numpy as np

from memlite import Memory, MemLiteConfig


def session_to_text(date_str: str, turns: List[Dict[str, Any]], max_chars: int = 2400) -> str:
    """Format a LongMemEval haystack session concisely for embedding + FTS5."""
    lines: List[str] = []
    if date_str:
        lines.append(f"[{date_str}]")
    total = sum(len(x) for x in lines)
    for t in turns or []:
        role = str(t.get("role", "user")).strip().capitalize()
        content = str(t.get("content", "")).strip()
        if not content:
            continue
        piece = f"{role}: {content}"
        if total + len(piece) > max_chars and lines:
            remaining = max_chars - total
            if remaining > 40:
                lines.append(piece[:remaining])
            break
        lines.append(piece)
        total += len(piece) + 1
    return "\n".join(lines)


def dedupe_rank(session_ids: List[str], k: int = 10) -> List[str]:
    out: List[str] = []
    seen: Set[str] = set()
    for sid in session_ids:
        if sid and sid not in seen:
            seen.add(sid)
            out.append(sid)
            if len(out) >= k:
                break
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


def stratified_sample(items: List[Dict[str, Any]], limit: int, seed: int) -> List[Dict[str, Any]]:
    if limit <= 0 or limit >= len(items):
        return items
    rng = random.Random(seed)
    by_type: Dict[str, List[Dict[str, Any]]] = {}
    for it in items:
        by_type.setdefault(str(it.get("question_type", "unknown")), []).append(it)
    for grp in by_type.values():
        rng.shuffle(grp)

    selected: List[Dict[str, Any]] = []
    types = sorted(by_type.keys())
    idx = 0
    while len(selected) < limit:
        added = False
        for t in types:
            if idx < len(by_type[t]) and len(selected) < limit:
                selected.append(by_type[t][idx])
                added = True
        if not added:
            break
        idx += 1
    return selected


def run_bench(data_path: str, limit: int, seed: int, max_chars: int = 2400) -> None:
    print(f"Loading {data_path}...")
    with open(data_path, "r", encoding="utf-8") as fh:
        dataset = json.load(fh)

    answerable = [
        it for it in dataset
        if not str(it.get("question_id", "")).endswith("_abs")
        and it.get("answer_session_ids")
    ]
    skipped_abs = len(dataset) - len(answerable)
    sample = stratified_sample(answerable, limit=limit, seed=seed)

    modes = ("bm25", "vector", "memlite")
    all_rows: Dict[str, List[Dict[str, float]]] = {m: [] for m in modes}
    type_rows: Dict[str, Dict[str, List[Dict[str, float]]]] = {m: {} for m in modes}
    lat_ms: Dict[str, List[float]] = {m: [] for m in modes}
    total_sessions = 0
    t_start = time.perf_counter()

    # Reuse one embedder across all questions to avoid reloading the ONNX model 50 times
    tmp_root = tempfile.mkdtemp(prefix="memlite_lme_")
    try:
        shared_cfg = MemLiteConfig(
            db_path=os.path.join(tmp_root, "dummy.db"),
            embedding_provider="fastembed",
            reranker_enabled=False,
        )
        shared_mem = Memory(config=shared_cfg, user_id="shared")
        shared_embedder = shared_mem.embedder

        for qi, entry in enumerate(sample, start=1):
            qid = str(entry.get("question_id", f"q{qi}"))
            qtype = str(entry.get("question_type", "unknown"))
            question = str(entry.get("question", "")).strip()
            gold = {str(s).strip() for s in entry.get("answer_session_ids", []) if str(s).strip()}
            s_ids = entry.get("haystack_session_ids", []) or []
            s_dates = entry.get("haystack_dates", []) or []
            s_turns = entry.get("haystack_sessions", []) or []

            batch_items: List[Dict[str, Any]] = []
            for idx, (sid, turns) in enumerate(zip(s_ids, s_turns)):
                dt = str(s_dates[idx]) if idx < len(s_dates) else ""
                text = session_to_text(dt, turns, max_chars=max_chars)
                if not text:
                    continue
                batch_items.append({
                    "content": text,
                    "category": "EpisodicChat",
                    "session_id": str(sid),
                    "metadata": {"session_id": str(sid), "date": dt},
                })
            total_sessions += len(batch_items)

            db_path = os.path.join(tmp_root, f"q_{qi}.db")
            cfg = MemLiteConfig(db_path=db_path, embedding_provider="fastembed", reranker_enabled=False)
            mem = Memory(config=cfg, user_id=qid)
            # Swap in shared ONNX embedder to avoid reload overhead
            mem.embedder = shared_embedder
            mem.retriever.embedder = shared_embedder

            mem.add_batch(batch_items, user_id=qid)

            stored = mem.storage.get_all_memories(user_id=qid, include_archived=False)
            id_to_sid = {m.id: str(m.metadata.get("session_id", "")) for m in stored}
            valid = [m for m in stored if m.embedding is not None]
            mat = np.array([m.embedding for m in valid], dtype=np.float32)
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            mat_norm = mat / norms
            sid_list = [str(m.metadata.get("session_id", "")) for m in valid]

            # 1. BM25-only
            t0 = time.perf_counter()
            fts = mem.storage.search_keyword(query=question, user_id=qid, k=10)
            lat_ms["bm25"].append((time.perf_counter() - t0) * 1000.0)
            bm25_ids = dedupe_rank([id_to_sid.get(it.id, "") for it, _ in fts], k=10)
            mb = eval_ranking(bm25_ids, gold)
            all_rows["bm25"].append(mb)
            type_rows["bm25"].setdefault(qtype, []).append(mb)

            # 2. Vector-only
            t0 = time.perf_counter()
            qv = np.array(shared_embedder.embed_text(question), dtype=np.float32)
            qn = float(np.linalg.norm(qv)) or 1.0
            sims = mat_norm @ (qv / qn)
            top_idx = np.argsort(-sims)[:10]
            lat_ms["vector"].append((time.perf_counter() - t0) * 1000.0)
            vec_ids = dedupe_rank([sid_list[int(i)] for i in top_idx], k=10)
            mv = eval_ranking(vec_ids, gold)
            all_rows["vector"].append(mv)
            type_rows["vector"].setdefault(qtype, []).append(mv)

            # 3. MemLite Full
            t0 = time.perf_counter()
            res = mem.search(question, user_id=qid, k=10, reinforce_hebbian=False)
            lat_ms["memlite"].append((time.perf_counter() - t0) * 1000.0)
            ml_ids = dedupe_rank([str(d["metadata"].get("session_id", "")) for d in res.get("details", [])], k=10)
            mm = eval_ranking(ml_ids, gold)
            all_rows["memlite"].append(mm)
            type_rows["memlite"].setdefault(qtype, []).append(mm)

            # Delete per-question DB immediately to keep disk clean
            try:
                os.remove(db_path)
            except OSError:
                pass

            if qi % 10 == 0 or qi == len(sample):
                elapsed = time.perf_counter() - t_start
                print(f"  [{qi}/{len(sample)}] elapsed={elapsed:.1f}s | MemLite R@5={aggregate(all_rows['memlite'])['r5']*100:.1f}%", flush=True)
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    total_sec = time.perf_counter() - t_start
    print("\n" + "=" * 82)
    print(f"LongMemEval-S Retrieval-Only Benchmark (zero-LLM, session-level) | elapsed={total_sec:.1f}s")
    print(f"Evaluated Qs={len(sample)} (seed={seed}) | sessions_indexed={total_sessions} | skipped_abs={skipped_abs}")
    print("=" * 82)
    print(f"{'Mode':14s} | {'R@1':>6s} | {'R@5':>6s} | {'R@10':>6s} | {'All@10':>6s} | {'MRR@10':>6s} | {'p50 ms':>7s}")
    print("-" * 82)
    for mode in modes:
        ag = aggregate(all_rows[mode])
        p50 = statistics.median(lat_ms[mode]) if lat_ms[mode] else 0.0
        print(
            f"{mode:14s} | {ag['r1']*100:5.1f}% | {ag['r5']*100:5.1f}% | "
            f"{ag['r10']*100:5.1f}% | {ag['all10']*100:5.1f}% | {ag['mrr10']:6.3f} | {p50:6.1f}"
        )

    print("\nQuestion-type breakdown (Recall@5 / MRR@10):")
    print(f"{'Question Type':26s} | {'n':>3s} | {'BM25':>13s} | {'Vector':>13s} | {'MemLite':>13s}")
    print("-" * 80)
    for qt in sorted(type_rows["memlite"].keys()):
        n = len(type_rows["memlite"][qt])
        b = aggregate(type_rows["bm25"][qt])
        v = aggregate(type_rows["vector"][qt])
        m = aggregate(type_rows["memlite"][qt])
        print(
            f"{qt:26s} | {n:3d} | {b['r5']*100:5.1f}%/{b['mrr10']:.3f} | "
            f"{v['r5']*100:5.1f}%/{v['mrr10']:.3f} | {m['r5']*100:5.1f}%/{m['mrr10']:.3f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="LongMemEval-S Retrieval-Only Benchmark (Zero-LLM)")
    parser.add_argument(
        "--data",
        default=os.path.join(os.path.dirname(__file__), "data", "longmemeval_s_cleaned.json"),
        help="Path to longmemeval_s_cleaned.json",
    )
    parser.add_argument("--limit", type=int, default=50, help="Stratified sample size (0=all)")
    parser.add_argument("--seed", type=int, default=20270101, help="Random seed for sampling")
    parser.add_argument("--max-chars", type=int, default=2400, help="Max chars per formatted session")
    args = parser.parse_args()
    run_bench(args.data, limit=args.limit, seed=args.seed, max_chars=args.max_chars)


if __name__ == "__main__":
    main()
