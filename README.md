# memlite-bench

Reproducible synthetic benchmarks for **[MemLite](https://github.com/Ritiky23/memlite)** — focused on retrieval accuracy under look-alikes, `update_existing` lifecycle correctness, cross-environment isolation, and concurrent SQLite reliability.

> **Disclaimer:** These are synthetic regression benchmarks (v1). Passing them does not prove universal reliability on arbitrary real-world repositories. Research notes & methodology live at **[memlite.dev/research](https://www.memlite.dev/research)**.

## Latest Recorded Scorecard

Measured on **`Ritiky23/memlite` commit [`a103c71`](https://github.com/Ritiky23/memlite/commit/a103c71)** with `python 3.13.2`, `fastembed 0.8.0` (`bge-small`), `networkx 3.6.1`, `numpy 2.3.2` (default `reranker_enabled=False`):

| Suite | File | Result |
| --- | --- | --- |
| **Reliability (`k=2`)** | `memlite_reliability_test.py` | **5/5** retrieval, **20/20** update idempotency |
| **Lifecycle (7 adversarial cases)** | `memlite_lifecycle_test.py` | **7/7** passed |
| **Adversarial Stress (8 scenarios)** | `memlite_adversarial_stress_test.py` | **66/66** passed (`22/22` retrieval, `36/36` lifecycle, `8/8` operational) |
| **Unknown-Domain Eval (mixed formats)** | `memlite_unknown_eval.py` | **4/5** retrieval, **5/5** `update_existing` (**9/10** overall) |
| **Blind Multi-Record (42 records, 4 domains)** | `memlite_blind_multirecord_test.py` | **18/20** both in top 2, **42/42** active |

## Neutral Ablation Baselines (`ablation_baselines.py`)

Apples-to-apples comparison on the exact same records and questions (`python ablation_baselines.py`):

### Blind Multi-Record (42 records, 20 questions, `k=2`)

| Method | `#1` Hit | Both in Top 2 | Total Time |
| --- | --- | --- | --- |
| **BM25-only** | `9/20` | **`1/20`** (5%) | `0.09s` |
| **Vector-only (`bge-small`)** | `8/20` | **`1/20`** (5%) | `0.23s` |
| **Hybrid (BM25 + Vector, no graph)** | `15/20` | **`4/20`** (20%) | `7.52s` |
| **MemLite (Full: Hybrid + Typed Graph + Status + Companion)** | **`18/20`** | **`18/20`** (90%) | `7.97s` |

### Reliability (20 records, 5 questions, `k=2`)

| Method | `#1` Hit | Both in Top 2 | Total Time |
| --- | --- | --- | --- |
| **BM25-only** | `5/5` | `5/5` | `0.02s` |
| **Vector-only (`bge-small`)** | `5/5` | `3/5` | `0.05s` |
| **Hybrid (no graph)** | `5/5` | `5/5` | `0.88s` |
| **MemLite (Full)** | `5/5` | `5/5` | `1.07s` |

## Known Open Failure Modes

Publishing what *still breaks* matters more than cherry-picking green checks:

1. **Multi-record companion ranking (`9/20` blind):** MemLite frequently finds the primary `#1` record (`16/20`), but look-alikes or unapproved proposals without explicit `status` fields can crowd out the companion approval/blocking-gate record in `#2`.
2. **Implicit prose status:** `_infer_record_status()` reads explicit metadata/JSON `"status"` fields; unapproved proposals written only in free-form prose compete equally with verified decisions.
3. **Heuristic supersede guards:** `memory.py` still uses English transition/scope heuristics as a fallback when callers omit explicit write-time contracts (`identity_keys`, `status`, `supersedes_id`).

## Reproduce Locally

```bash
git clone https://github.com/Ritiky23/memlite.git
git clone https://github.com/Ritiky23/memlite-bench.git
pip install "./memlite[fastembed]"

cd memlite-bench
python run_all.py
```

Or run any single suite:

```bash
python memlite_reliability_test.py 2
python memlite_lifecycle_test.py
python memlite_adversarial_stress_test.py
python memlite_unknown_eval.py
python memlite_blind_multirecord_test.py
```

All tests run inside `tempfile.TemporaryDirectory()` and clean up automatically.

## Roadmap

- Add neutral baselines (**No Memory**, **Naive Vector Search**, **BM25-only**) side by side with MemLite.
- Add a reproducible public evaluation slice (e.g., `LongMemEval` coding/temporal subset).
- Track score progression automatically across releases.

## License

MIT
