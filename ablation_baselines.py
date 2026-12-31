"""Neutral ablation benchmark: BM25-only vs Vector-only vs Hybrid (no graph) vs MemLite (Full).

Runs apples-to-apples on the exact same records and questions using local SQLite FTS5
and fastembed (bge-small). No LLM calls, no reranker, zero domain hardcoding.
"""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path
from typing import Callable, List, Set, Tuple

import numpy as np

from memlite import Memory
import memlite_blind_multirecord_test as bmt
import memlite_reliability_test as rel


def _vector_only_order(mem: Memory, query: str, all_items: list) -> List[str]:
    q_emb = np.array(mem.embedder.embed_text(query), dtype=np.float32)
    scored: List[Tuple[float, str]] = []
    for item in all_items:
        if item.embedding is None:
            scored.append((0.0, item.content))
            continue
        d_emb = np.array(item.embedding, dtype=np.float32)
        denom = float(np.linalg.norm(q_emb) * np.linalg.norm(d_emb)) or 1.0
        sim = float(np.dot(q_emb, d_emb) / denom)
        scored.append((sim, item.content))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [text for _, text in scored]


def _bm25_only_order(mem: Memory, query: str, all_items: list) -> List[str]:
    hits = mem.storage.search_keyword(query=query, user_id=mem.default_user_id, k=len(all_items) + 10)
    ordered = [item.content for item, _ in hits]
    seen = set(ordered)
    for item in all_items:
        if item.content not in seen:
            ordered.append(item.content)
    return ordered


def _eval_suite(
    label: str,
    records: List[str],
    qa_pairs: List[Tuple[str, Set[str]]],
    name_fn: Callable[[str], str],
    k: int = 2,
) -> dict:
    with tempfile.TemporaryDirectory() as folder:
        mem = Memory(
            user_id="ablation",
            db_path=str(Path(folder) / "ablation.db"),
            embedding_provider="fastembed",
        )
        for text in records:
            mem.add(text, update_existing=False)
        all_items = mem.storage.get_all_memories(user_id="ablation", include_archived=False)

        methods = {
            "BM25-only": lambda q: _bm25_only_order(mem, q, all_items),
            "Vector-only (bge-small)": lambda q: _vector_only_order(mem, q, all_items),
            "Hybrid (no graph)": lambda q: mem.search(q, k=len(records), graph_hops=0, reinforce_hebbian=False)["memories"],
            "MemLite (Full)": lambda q: mem.search(q, k=len(records), graph_hops=1, reinforce_hebbian=False)["memories"],
        }

        print(f"\n=== {label} ({len(records)} records, {len(qa_pairs)} questions, k={k}) ===")
        print(f"{'Method':26s} {'#1 Hit':>10s} {'Both in Top-2':>15s} {'Time':>8s}")
        print("-" * 64)
        summary = {}
        for m_name, search_fn in methods.items():
            t0 = time.perf_counter()
            first_ok = 0
            pair_ok = 0
            for q, needed in qa_pairs:
                order = [name_fn(t) for t in search_fn(q)]
                if order and order[0] in needed:
                    first_ok += 1
                if needed <= set(order[:k]):
                    pair_ok += 1
            dt = time.perf_counter() - t0
            summary[m_name] = (first_ok, pair_ok, len(qa_pairs), dt)
            print(f"{m_name:26s} {f'{first_ok}/{len(qa_pairs)}':>10s} {f'{pair_ok}/{len(qa_pairs)}':>15s} {f'{dt:.2f}s':>8s}")
        return summary


def main() -> None:
    # 1. Blind Multi-Record Suite (42 records, 20 questions)
    blind_records = [bmt.encode(r) for case in bmt.CASES for r in case["records"]]
    blind_qas = [
        (q, {case["decision"], case["approval"]})
        for case in bmt.CASES
        for q in case["questions"]
    ]
    _eval_suite("Blind Multi-Record", blind_records, blind_qas, bmt.record_name, k=2)

    # 2. Reliability Suite (20 records, 5 questions)
    rel_records = [rel.as_text(r) for r in rel.RECORDS]
    rel_qas = [(case["query"], set(case["needed"])) for case in rel.CASES]
    _eval_suite("Reliability", rel_records, rel_qas, lambda t: json.loads(t)["test_id"], k=2)


if __name__ == "__main__":
    main()
