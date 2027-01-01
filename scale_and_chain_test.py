#!/usr/bin/env python3
"""
MemLite Scale (1,000+ records) & Deep SUPERSEDES Chain (A->B->C->D) Benchmark.

Tests two real-world failure modes not covered by small 13-42 record suites:
  1. Deep A -> B -> C -> D SUPERSEDES chains (5 domains, 4 revisions each + approval):
     - Does v4 (the current approved rule) always rank #1?
     - Do older revisions v1/v2/v3 ever sneak back above v4?
     - Do BOTH v4 and its formal approval land in top 2?
  2. 1,000+ record scale test (default: 1,000 realistic engineering distractors + 25 chain records = 1,025):
     - Measures ingest speed, SQLite DB size, and search latency (p50 / p95 / max).
     - Compares exact retrieval accuracy at small scale (25 records) vs. crowded scale (1,025 records).

Usage:
  python scale_and_chain_test.py
  python scale_and_chain_test.py --noise 1000 --seed 20270101
  python scale_and_chain_test.py --noise 2000
"""

from __future__ import annotations

import argparse
import os
import random
import shutil
import statistics
import tempfile
import time
from typing import Any, Dict, List, Tuple

from memlite import Memory, MemLiteConfig


CHAINS: List[Dict[str, Any]] = [
    {
        "domain": "auth-session",
        "versions": [
            ("auth-v1", "ADR-AUTH-101: API sessions use opaque server-side cookies stored in Redis with a 30-day idle TTL and no refresh token."),
            ("auth-v2", "ADR-AUTH-102: API authentication uses HS256 JWT access tokens with a 24-hour TTL and no rotation."),
            ("auth-v3", "ADR-AUTH-103: API authentication uses HS256 JWT access tokens with a 1-hour TTL and non-rotating refresh tokens in localStorage."),
            ("auth-v4", "ADR-AUTH-104: API authentication uses short-lived HS256 JWT access tokens (15-minute TTL) paired with rotating refresh tokens in HttpOnly SameSite=Lax cookies."),
        ],
        "approval": ("auth-v4-approval", "Approval record for ADR-AUTH-104: Security Lead approved ADR-AUTH-104 on 2026-11-12 as the current production auth session policy, superseding ADR-AUTH-103."),
        "queries": [
            "What is the current approved API authentication token TTL and refresh token storage policy?",
            "Before modifying login session expiry, retrieve the active JWT policy ADR-AUTH-104 and its approval record.",
        ],
    },
    {
        "domain": "backup-retention",
        "versions": [
            ("bak-v1", "ADR-BAK-201: Production PostgreSQL backups run once per week and are retained for 30 days in standard object storage."),
            ("bak-v2", "ADR-BAK-202: Production PostgreSQL backups run daily at 02:00 UTC and are retained for 90 days."),
            ("bak-v3", "ADR-BAK-203: Production PostgreSQL backups run daily with KMS encryption and are retained for 180 days."),
            ("bak-v4", "ADR-BAK-204: Production PostgreSQL uses hourly point-in-time recovery (PITR) retained for 35 days plus daily immutable backups retained for 1 year."),
        ],
        "approval": ("bak-v4-approval", "Approval record for ADR-BAK-204: Compliance Officer approved ADR-BAK-204 on 2026-10-20 as the governing backup retention rule, superseding ADR-BAK-203."),
        "queries": [
            "What is the current production PostgreSQL backup frequency and retention period?",
            "Show the active backup retention decision and its compliance approval before editing restore jobs.",
        ],
    },
    {
        "domain": "payment-retries",
        "versions": [
            ("pay-v1", "ADR-PAY-301: Failed outbound payment gateway requests retry immediately up to 10 times with no backoff."),
            ("pay-v2", "ADR-PAY-302: Failed outbound payment gateway requests retry up to 5 times with a fixed 2-second linear delay."),
            ("pay-v3", "ADR-PAY-303: Failed outbound payment gateway requests retry up to 4 times with exponential backoff and no manual queue."),
            ("pay-v4", "ADR-PAY-304: Failed outbound payment gateway requests retry up to 3 times using exponential backoff with jitter before routing to manual review."),
        ],
        "approval": ("pay-v4-approval", "Approval record for ADR-PAY-304: Payments Director approved ADR-PAY-304 on 2026-11-01 as the active payment retry policy, superseding ADR-PAY-303."),
        "queries": [
            "How many retries and what backoff policy apply to failed outbound payment gateway requests?",
            "Retrieve the current approved payment retry policy and its approval record.",
        ],
    },
    {
        "domain": "container-deploy",
        "versions": [
            ("dep-v1", "ADR-DEP-401: Production backend services deploy manually via SSH onto shared EC2 virtual machines."),
            ("dep-v2", "ADR-DEP-402: Production backend services deploy onto AWS Elastic Beanstalk with Docker Compose manifests."),
            ("dep-v3", "ADR-DEP-403: Production backend services deploy onto self-managed EKS Kubernetes clusters with root containers."),
            ("dep-v4", "ADR-DEP-404: Production backend services deploy as non-root distroless Docker containers on AWS ECS Fargate behind an ALB."),
        ],
        "approval": ("dep-v4-approval", "Approval record for ADR-DEP-404: Platform VP approved ADR-DEP-404 on 2026-12-03 as the current deployment target, superseding ADR-DEP-403."),
        "queries": [
            "Where and how do production backend services currently deploy?",
            "Find the active container deployment decision and its approval before updating CI deploy steps.",
        ],
    },
    {
        "domain": "api-pagination",
        "versions": [
            ("pag-v1", "ADR-PAG-501: REST list endpoints use offset/limit pagination with default 100 and maximum 1000 items per page."),
            ("pag-v2", "ADR-PAG-502: REST list endpoints use offset/limit pagination with default 50 and maximum 200 items per page."),
            ("pag-v3", "ADR-PAG-503: REST list endpoints use numeric keyset pagination with default 25 and maximum 100 items per page."),
            ("pag-v4", "ADR-PAG-504: REST list endpoints use opaque cursor-based pagination with default limit 50 and hard maximum 200 items per page."),
        ],
        "approval": ("pag-v4-approval", "Approval record for ADR-PAG-504: API Architecture Board approved ADR-PAG-504 on 2026-11-28 as the governing pagination contract, superseding ADR-PAG-503."),
        "queries": [
            "What pagination style and maximum page size must REST list endpoints use?",
            "Get the current approved pagination decision and its approval record.",
        ],
    },
]

_SERVICES = [
    "catalog", "inventory", "shipping", "notifications", "webhooks", "search",
    "ledger", "invoices", "coupons", "analytics", "reporting", "exports",
    "media", "avatars", "profiles", "onboarding", "referrals", "loyalty",
    "moderation", "tickets", "chat", "templates", "scheduler", "ingestion",
]
_ENVS = ["staging", "canary", "dev", "sandbox", "regional-eu", "regional-us"]
_TOPICS = [
    ("cache", "Service {svc} in {env} caches lookup payloads in Redis shard {n} with a {ttl}s TTL and prefix {svc}:v{ver}."),
    ("queue", "Worker {svc}-worker ({env}) consumes from queue {svc}.events.{n} with prefetch={pf} and visibility timeout {ttl}s."),
    ("timeout", "Outbound HTTP client for {svc} in {env} uses connect_timeout={ct}s, read_timeout={rt}s, and circuit breaker threshold {cb}%."),
    ("metric", "SLO alert for {svc} ({env}) fires when p99 latency exceeds {lat}ms over {win} consecutive minutes (runbook RB-{n})."),
    ("flag", "Feature flag ff_{svc}_mode_{n} in {env} is set to {state} for {pct}% of internal test accounts."),
    ("schema", "Table {svc}_events_{n} ({env}) partitions monthly by created_at and enforces composite index (tenant_id, event_id_{n})."),
    ("log", "Logger namespace app.{svc}.{env} emits level={lvl} with batch flush every {ttl}ms to collector node-{n}."),
    ("cron", "Scheduled job {svc}_cleanup_{n} runs at minute {mn} past every hour in {env} with lock timeout {ttl}s."),
    ("bug", "Note BUG-{n}: {svc} in {env} experienced transient timeout spikes under load; mitigated by raising pool size to {pf}."),
    ("adr", "Stub note NOTE-{svc}-{n}: {svc} team discussed migrating helper module {n} in {env} during Q{q} planning (informational only)."),
]


def generate_distractors(count: int, seed: int) -> List[Tuple[str, str]]:
    rng = random.Random(seed)
    items: List[Tuple[str, str]] = []
    for i in range(1, count + 1):
        svc = rng.choice(_SERVICES)
        env = rng.choice(_ENVS)
        _, tmpl = rng.choice(_TOPICS)
        text = tmpl.format(
            svc=svc,
            env=env,
            n=i,
            ttl=rng.choice([15, 30, 60, 120, 300, 600]),
            ver=rng.randint(1, 5),
            pf=rng.choice([4, 8, 16, 32, 64]),
            ct=rng.choice([1, 2, 3, 5]),
            rt=rng.choice([5, 10, 15, 20, 30]),
            cb=rng.choice([10, 20, 30, 50]),
            lat=rng.choice([150, 250, 400, 750, 1200]),
            win=rng.choice([3, 5, 10, 15]),
            state=rng.choice(["enabled", "disabled", "shadow"]),
            pct=rng.choice([0, 5, 10, 25, 50, 100]),
            lvl=rng.choice(["INFO", "WARNING", "DEBUG"]),
            mn=rng.randint(0, 59),
            q=rng.randint(1, 4),
        )
        items.append((f"noise-{i}", text))
    return items


def run_phase(label: str, noise_count: int, seed: int, k: int = 2) -> Dict[str, Any]:
    tmp = tempfile.mkdtemp(prefix=f"memlite_scale_{noise_count}_")
    db_path = os.path.join(tmp, "scale.db")
    try:
        cfg = MemLiteConfig(db_path=db_path, embedding_provider="fastembed")
        mem = Memory(config=cfg, user_id="scale_bench")

        t_ing0 = time.perf_counter()
        # Ingest distractors first
        distractors = generate_distractors(noise_count, seed)
        if distractors:
            for did, text in distractors:
                mem.add(text, category="General", metadata={"record_id": did}, update_existing=False)

        # Ingest deep A -> B -> C -> D SUPERSEDES chains with explicit write contracts
        for chain in CHAINS:
            prev_id = None
            versions = chain["versions"]
            for idx, (rec_id, text) in enumerate(versions):
                is_latest = idx == len(versions) - 1
                item = mem.add(
                    text,
                    category="Architecture",
                    status="approved" if is_latest else "superseded",
                    supersedes_id=prev_id,
                    metadata={"record_id": rec_id, "domain": chain["domain"]},
                    update_existing=False,
                )
                prev_id = item.id
            app_id, app_text = chain["approval"]
            mem.add(
                app_text,
                category="Architecture",
                status="approved",
                metadata={"record_id": app_id, "domain": chain["domain"]},
                update_existing=False,
            )

        ingest_sec = time.perf_counter() - t_ing0
        total_records = noise_count + sum(len(c["versions"]) + 1 for c in CHAINS)
        db_size_mb = os.path.getsize(db_path) / (1024 * 1024)

        # Evaluate all chain queries
        latencies_ms: List[float] = []
        v4_rank1 = 0
        old_beat_v4 = 0
        pair_top2 = 0
        total_q = 0
        failures: List[str] = []

        for chain in CHAINS:
            old_ids = {rid for rid, _ in chain["versions"][:-1]}
            v4_id = chain["versions"][-1][0]
            app_id = chain["approval"][0]

            for qi, q in enumerate(chain["queries"], 1):
                t0 = time.perf_counter()
                res = mem.search(q, k=max(k, 10), reinforce_hebbian=False)
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)

                details = res.get("details", [])
                ranking = [d["metadata"].get("record_id") for d in details]
                top2 = set(ranking[:2])
                total_q += 1

                r_v4 = ranking.index(v4_id) + 1 if v4_id in ranking else None
                r_app = ranking.index(app_id) + 1 if app_id in ranking else None
                top_is_v4 = bool(ranking and ranking[0] == v4_id)
                any_old_above = False
                if ranking:
                    if r_v4 is None:
                        any_old_above = any(x in old_ids for x in ranking)
                    else:
                        any_old_above = any(x in old_ids for x in ranking[: r_v4 - 1])

                if top_is_v4:
                    v4_rank1 += 1
                if any_old_above:
                    old_beat_v4 += 1
                if {v4_id, app_id}.issubset(top2):
                    pair_top2 += 1
                else:
                    failures.append(
                        f"  FAIL [{chain['domain']} Q{qi}] v4={r_v4} app={r_app} old_above={any_old_above} top3={ranking[:3]}"
                    )

        # Warm-up excluded? Report full distribution honestly
        p50 = statistics.median(latencies_ms)
        p95 = sorted(latencies_ms)[min(len(latencies_ms) - 1, int(round(0.95 * (len(latencies_ms) - 1))))]
        avg_ms = sum(latencies_ms) / len(latencies_ms)
        max_ms = max(latencies_ms)

        print("=" * 72)
        print(f"{label} — {total_records} records | DB={db_size_mb:.2f} MB | ingest={ingest_sec:.2f}s ({ingest_sec/total_records*1000:.1f} ms/rec)")
        print("=" * 72)
        print(f"  v4 ranked #1             : {v4_rank1}/{total_q}")
        print(f"  old (v1/v2/v3) beat v4   : {old_beat_v4}/{total_q}")
        print(f"  v4 + approval in top 2   : {pair_top2}/{total_q}")
        print(f"  Search latency (k=10)    : p50={p50:.1f}ms  avg={avg_ms:.1f}ms  p95={p95:.1f}ms  max={max_ms:.1f}ms")
        if failures:
            print("  Misses:")
            for f in failures:
                print(f)
        print()

        return {
            "total_records": total_records,
            "db_size_mb": round(db_size_mb, 2),
            "ingest_sec": round(ingest_sec, 2),
            "v4_rank1": v4_rank1,
            "old_beat_v4": old_beat_v4,
            "pair_top2": pair_top2,
            "total_q": total_q,
            "p50_ms": round(p50, 1),
            "p95_ms": round(p95, 1),
            "max_ms": round(max_ms, 1),
        }
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="MemLite Scale & Deep SUPERSEDES Chain Benchmark")
    parser.add_argument("--noise", type=int, default=1000, help="Number of distractor records")
    parser.add_argument("--seed", type=int, default=20270101, help="Random seed for distractors")
    args = parser.parse_args()

    small = run_phase("Baseline (small DB, 5 chains x 4 revisions + approvals)", noise_count=0, seed=args.seed)
    large = run_phase(f"Scale ({args.noise} distractors + 5 chains x 4 revisions + approvals)", noise_count=args.noise, seed=args.seed)

    print("Comparison summary:")
    print(f"  Pair top-2 accuracy : {small['pair_top2']}/{small['total_q']} (25 recs) -> {large['pair_top2']}/{large['total_q']} ({large['total_records']} recs)")
    print(f"  v4 ranked #1        : {small['v4_rank1']}/{small['total_q']} (25 recs) -> {large['v4_rank1']}/{large['total_q']} ({large['total_records']} recs)")
    print(f"  Search p50 latency  : {small['p50_ms']}ms -> {large['p50_ms']}ms")
    print(f"  Search p95 latency  : {small['p95_ms']}ms -> {large['p95_ms']}ms")


if __name__ == "__main__":
    main()
