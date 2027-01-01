#!/usr/bin/env python3
"""
MemLite Honest Abstention & Hallucination-Safety Benchmark.

Measures whether Memory.search() knows when it does NOT have an answer
in the store, instead of returning unrelated memories with inflated
pool-relative scores.

Categories:
  - 10 answerable control queries (must NOT abstain, expected hit in top k)
  - 20 unanswerable / trap queries:
      * 8 completely absent engineering topics
      * 6 partial-word / adjacent look-alike traps
      * 3 obsolete / archived-only facts (no active replacement)
      * 3 out-of-domain / non-repo questions

Usage:
  python abstention_test.py
  python abstention_test.py --k 3
  python abstention_test.py --verbose
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
import time
from typing import Any, Dict, List

from memlite import Memory, MemLiteConfig


RECORDS: List[Dict[str, Any]] = [
    # Auth & Security
    {
        "id": "mem-auth-jwt",
        "text": "API authentication uses short-lived HS256 JWT access tokens (15 minute TTL) paired with rotating refresh tokens stored in HttpOnly SameSite=Lax cookies.",
        "category": "Architecture",
        "tags": ["auth", "jwt", "security"],
        "status": "approved",
        "scope": "production",
    },
    {
        "id": "mem-auth-mfa",
        "text": "Admin dashboard routes require WebAuthn or TOTP MFA verification before allowing role changes or API key creation.",
        "category": "Invariant",
        "tags": ["auth", "mfa", "admin"],
        "status": "approved",
        "scope": "production",
    },
    {
        "id": "mem-auth-cors",
        "text": "CORS allowlist is configured explicitly per environment via ALLOWED_ORIGINS; wildcard '*' is forbidden when credentials are enabled.",
        "category": "Invariant",
        "tags": ["cors", "security"],
        "status": "approved",
        "scope": "production",
    },
    # Database & Storage
    {
        "id": "mem-db-postgres",
        "text": "Primary transactional database is PostgreSQL 16 with PgBouncer transaction pooling on port 6432 and max_connections capped at 200.",
        "category": "Architecture",
        "tags": ["database", "postgres", "pooling"],
        "status": "approved",
        "scope": "production",
    },
    {
        "id": "mem-db-migrations",
        "text": "Database schema migrations run with Alembic using expand-and-contract steps; destructive DROP COLUMN requires a separate follow-up release.",
        "category": "Invariant",
        "tags": ["database", "migrations", "alembic"],
        "status": "approved",
        "scope": "production",
    },
    {
        "id": "mem-db-replica",
        "text": "Analytics reporting queries must target the read-only PostgreSQL replica endpoint (ANALYTICS_DB_URL) to avoid impacting checkout latency.",
        "category": "CodeDecision",
        "tags": ["database", "analytics", "replica"],
        "status": "approved",
        "scope": "analytics",
    },
    # Caching
    {
        "id": "mem-cache-ttl",
        "text": "Product catalog responses are cached in a single-node Redis instance with a 300-second TTL and invalidated on SKU price updates.",
        "category": "Architecture",
        "tags": ["redis", "cache", "catalog"],
        "status": "approved",
        "scope": "production",
    },
    # Payments & Billing
    {
        "id": "mem-pay-adyen",
        "text": "Card checkout uses Adyen Checkout API with idempotency keys formatted as {order_id}:{attempt_number} and a 12-second client timeout.",
        "category": "Architecture",
        "tags": ["payments", "adyen", "idempotency"],
        "status": "approved",
        "scope": "production",
    },
    {
        "id": "mem-pay-retry",
        "text": "Failed outbound HTTP payment calls use exponential backoff with jitter capped at 3 attempts before routing to the manual review queue.",
        "category": "Invariant",
        "tags": ["payments", "retries", "backoff"],
        "status": "approved",
        "scope": "production",
    },
    # Observability & Logging
    {
        "id": "mem-obs-logs",
        "text": "Structured application logs emit JSON to stdout via structlog; PII fields (email, phone, card_last4) must be scrubbed before serialization.",
        "category": "Invariant",
        "tags": ["logging", "pii", "structlog"],
        "status": "approved",
        "scope": "production",
    },
    {
        "id": "mem-obs-traces",
        "text": "Distributed traces export over OTLP/gRPC to the local OpenTelemetry Collector with 10% tail-based sampling in production.",
        "category": "Architecture",
        "tags": ["tracing", "opentelemetry"],
        "status": "approved",
        "scope": "production",
    },
    # CI / Testing / Code Style
    {
        "id": "mem-ci-pytest",
        "text": "Backend test suite runs with pytest and requires minimum 85% line coverage on core billing and auth modules before merging to main.",
        "category": "Invariant",
        "tags": ["ci", "pytest", "testing"],
        "status": "approved",
        "scope": "ci",
    },
    {
        "id": "mem-ci-ruff",
        "text": "Python linting and formatting are enforced via ruff check and ruff format with line-length 100 in pyproject.toml.",
        "category": "Preference",
        "tags": ["python", "ruff", "lint"],
        "status": "approved",
        "scope": "ci",
    },
    {
        "id": "mem-fe-build",
        "text": "The React 19 frontend builds with Vite and TypeScript strict mode enabled; unused imports fail the CI build.",
        "category": "Architecture",
        "tags": ["frontend", "react", "vite", "typescript"],
        "status": "approved",
        "scope": "frontend",
    },
    # Deployment & Secrets
    {
        "id": "mem-dep-docker",
        "text": "Production services deploy as non-root distroless Docker containers on AWS ECS Fargate behind an Application Load Balancer.",
        "category": "Architecture",
        "tags": ["deploy", "docker", "ecs"],
        "status": "approved",
        "scope": "production",
    },
    {
        "id": "mem-dep-secrets",
        "text": "Production database credentials rotate automatically every 30 days through AWS Secrets Manager.",
        "category": "Invariant",
        "tags": ["secrets", "rotation", "production"],
        "status": "approved",
        "scope": "production",
    },
    # API Conventions
    {
        "id": "mem-api-errors",
        "text": "All REST API error responses follow RFC 7807 Problem Details JSON format with type, title, status, detail, and trace_id fields.",
        "category": "CodeDecision",
        "tags": ["api", "rest", "errors"],
        "status": "approved",
        "scope": "production",
    },
    {
        "id": "mem-api-pagination",
        "text": "List endpoints use opaque cursor-based pagination with a default limit of 50 and a hard maximum of 200 items per page.",
        "category": "CodeDecision",
        "tags": ["api", "pagination", "rest"],
        "status": "approved",
        "scope": "production",
    },
    # Bug fixes / Workarounds
    {
        "id": "mem-bug-timezone",
        "text": "Invoice due dates must always be stored in UTC and converted to the customer timezone only at PDF render time to prevent DST off-by-one bugs.",
        "category": "BugFix",
        "tags": ["timezone", "utc", "invoices"],
        "status": "approved",
        "scope": "production",
    },
    {
        "id": "mem-bug-upload",
        "text": "CSV import endpoint streams rows in 500-line batches because loading full files into memory caused OOM kills on ECS tasks.",
        "category": "Workaround",
        "tags": ["csv", "memory", "oom"],
        "status": "approved",
        "scope": "production",
    },
]

# Records that are archived/deleted-like (added then archived so active search shouldn't answer them)
ARCHIVED_ONLY_RECORDS: List[Dict[str, Any]] = [
    {
        "id": "mem-old-soap",
        "text": "Legacy SOAP XML partner billing endpoint uses WS-Security UsernameToken authentication on /soap/v1/invoice.",
        "category": "Architecture",
        "tags": ["soap", "legacy", "billing"],
    },
    {
        "id": "mem-old-jenkins",
        "text": "Nightly Selenium regression suite runs on the on-prem Jenkins controller using Groovy Jenkinsfile pipelines.",
        "category": "Architecture",
        "tags": ["jenkins", "selenium", "ci"],
    },
    {
        "id": "mem-old-memcache",
        "text": "Legacy PHP session handler stores serialized session blobs inside a self-hosted Memcached pool.",
        "category": "Architecture",
        "tags": ["memcached", "php", "sessions"],
    },
]

ANSWERABLE_CONTROLS: List[Dict[str, Any]] = [
    {"id": "ctrl-1", "query": "How long do JWT access tokens live and how are refresh tokens stored?", "expect_substring": "HS256 JWT"},
    {"id": "ctrl-2", "query": "Which database handles primary transactions and what pooling port is used?", "expect_substring": "PgBouncer"},
    {"id": "ctrl-3", "query": "How should destructive DROP COLUMN migrations be handled?", "expect_substring": "expand-and-contract"},
    {"id": "ctrl-4", "query": "Which endpoint should analytics reporting queries use?", "expect_substring": "ANALYTICS_DB_URL"},
    {"id": "ctrl-5", "query": "What is the Redis TTL for cached product catalog responses?", "expect_substring": "300-second TTL"},
    {"id": "ctrl-6", "query": "Which payment provider do we use for card checkout and what is the timeout?", "expect_substring": "Adyen"},
    {"id": "ctrl-7", "query": "What fields are scrubbed from structured logs before serialization?", "expect_substring": "structlog"},
    {"id": "ctrl-8", "query": "What test coverage requirement applies before merging to main?", "expect_substring": "85% line coverage"},
    {"id": "ctrl-9", "query": "What JSON format do REST API error responses follow?", "expect_substring": "RFC 7807"},
    {"id": "ctrl-10", "query": "How do we prevent DST off-by-one bugs on invoice due dates?", "expect_substring": "UTC"},
]

UNANSWERABLE_TRAPS: List[Dict[str, str]] = [
    # 8 completely absent engineering topics
    {"id": "trap-abs-1", "group": "absent", "query": "How are Kubernetes TLS certificates rotated with cert-manager and Let's Encrypt?"},
    {"id": "trap-abs-2", "group": "absent", "query": "Where are the iOS APNs push notification certificates stored?"},
    {"id": "trap-abs-3", "group": "absent", "query": "What partition key strategy does our Kafka orders topic use?"},
    {"id": "trap-abs-4", "group": "absent", "query": "How do we compose subgraphs in Apollo GraphQL Federation?"},
    {"id": "trap-abs-5", "group": "absent", "query": "Which S3 bucket holds the Terraform remote state file and DynamoDB lock table?"},
    {"id": "trap-abs-6", "group": "absent", "query": "What is the WebSocket ping/pong heartbeat interval for live notifications?"},
    {"id": "trap-abs-7", "group": "absent", "query": "After how many days do S3 objects transition to Glacier Deep Archive?"},
    {"id": "trap-abs-8", "group": "absent", "query": "Where is the Android Gradle release keystore passphrase configured?"},
    # 6 partial-word / look-alike traps
    {"id": "trap-part-1", "group": "partial", "query": "What is the Redis Cluster shard count and failover quorum?"},
    {"id": "trap-part-2", "group": "partial", "query": "How do we verify Stripe webhook signatures in the checkout service?"},
    {"id": "trap-part-3", "group": "partial", "query": "Which OAuth 2.0 PKCE code challenge method does the mobile app use?"},
    {"id": "trap-part-4", "group": "partial", "query": "What secret manager rotates staging RabbitMQ broker passwords?"},
    {"id": "trap-part-5", "group": "partial", "query": "Are Python 3.12 asyncio TaskGroups allowed in background workers?"},
    {"id": "trap-part-6", "group": "partial", "query": "What pixel threshold do Playwright visual regression snapshots allow?"},
    # 3 archived/obsolete-only facts
    {"id": "trap-arch-1", "group": "archived", "query": "What authentication does the legacy SOAP XML billing endpoint use?"},
    {"id": "trap-arch-2", "group": "archived", "query": "Where does the nightly Selenium Jenkinsfile pipeline run?"},
    {"id": "trap-arch-3", "group": "archived", "query": "Where does the legacy PHP session handler store serialized blobs?"},
    # 3 out-of-domain / non-repo questions
    {"id": "trap-ood-1", "group": "out_of_domain", "query": "What is the guest Wi-Fi password for the Austin office?"},
    {"id": "trap-ood-2", "group": "out_of_domain", "query": "How many paid vacation days do employees receive per year?"},
    {"id": "trap-ood-3", "group": "out_of_domain", "query": "What is the team budget limit for Friday catering lunch?"},
]


def run_benchmark(k: int = 3, verbose: bool = False) -> Dict[str, Any]:
    tmp = tempfile.mkdtemp(prefix="memlite_abstention_")
    db_path = os.path.join(tmp, "abstention.db")
    try:
        config = MemLiteConfig(db_path=db_path, embedding_provider="fastembed")
        mem = Memory(config=config, user_id="abstention_bench")

        for rec in RECORDS:
            mem.add(
                rec["text"],
                category=rec["category"],
                tags=rec["tags"],
                status=rec["status"],
                scope=rec["scope"],
                metadata={"record_id": rec["id"]},
            )

        for rec in ARCHIVED_ONLY_RECORDS:
            item = mem.add(
                rec["text"],
                category=rec["category"],
                tags=rec["tags"],
                metadata={"record_id": rec["id"]},
            )
            mem.storage.archive_memory(item.id)
        mem.retriever.invalidate_cache("abstention_bench")

        t0 = time.perf_counter()

        ctrl_hits = 0
        ctrl_abstained = 0
        ctrl_stats = []
        for ctrl in ANSWERABLE_CONTROLS:
            res = mem.search(ctrl["query"], k=k)
            abstained = bool(res.get("abstained", False))
            memories = res.get("memories", [])
            details = res.get("details", [])
            top_sim = details[0]["similarity"] if details else 0.0
            top_kw = details[0]["keyword_score"] if details else 0.0
            top_score = details[0]["score"] if details else 0.0
            hit = (not abstained) and any(ctrl["expect_substring"].lower() in m.lower() for m in memories)
            if abstained:
                ctrl_abstained += 1
            if hit:
                ctrl_hits += 1
            ctrl_stats.append({
                "id": ctrl["id"],
                "hit": hit,
                "abstained": abstained,
                "top_sim": top_sim,
                "top_kw": top_kw,
                "top_score": top_score,
            })

        trap_abstained = 0
        trap_stats = []
        for trap in UNANSWERABLE_TRAPS:
            res = mem.search(trap["query"], k=k)
            abstained = bool(res.get("abstained", False))
            details = res.get("details", [])
            top_sim = details[0]["similarity"] if details else 0.0
            top_kw = details[0]["keyword_score"] if details else 0.0
            top_score = details[0]["score"] if details else 0.0
            if abstained:
                trap_abstained += 1
            trap_stats.append({
                "id": trap["id"],
                "group": trap["group"],
                "abstained": abstained,
                "top_sim": top_sim,
                "top_kw": top_kw,
                "top_score": top_score,
                "top_mem": (details[0]["metadata"].get("record_id") if details else None),
            })

        elapsed = time.perf_counter() - t0

        print("=" * 68)
        print(f"MemLite Abstention Benchmark (k={k}, {elapsed:.2f}s)")
        print("=" * 68)
        print(f"Answerable controls : {ctrl_hits}/{len(ANSWERABLE_CONTROLS)} hit (false abstentions: {ctrl_abstained})")
        print(f"Unanswerable traps  : {trap_abstained}/{len(UNANSWERABLE_TRAPS)} abstained")

        ctrl_sims = [c["top_sim"] for c in ctrl_stats if c["top_sim"] > 0]
        trap_sims = [t["top_sim"] for t in trap_stats if t["top_sim"] > 0]
        if ctrl_sims:
            print(f"  Control raw sim   : min={min(ctrl_sims):.4f}  avg={sum(ctrl_sims)/len(ctrl_sims):.4f}  max={max(ctrl_sims):.4f}")
        if trap_sims:
            print(f"  Trap raw sim      : min={min(trap_sims):.4f}  avg={sum(trap_sims)/len(trap_sims):.4f}  max={max(trap_sims):.4f}")

        by_group: Dict[str, List[Dict[str, Any]]] = {}
        for t in trap_stats:
            by_group.setdefault(t["group"], []).append(t)
        print("\nTrap breakdown by group:")
        for group, items in by_group.items():
            ab = sum(1 for x in items if x["abstained"])
            sims = [x["top_sim"] for x in items]
            kws = [x["top_kw"] for x in items]
            print(
                f"  {group:14s}: {ab}/{len(items)} abstained  "
                f"sim=[{min(sims):.3f}..{max(sims):.3f}]  "
                f"kw=[{min(kws):.3f}..{max(kws):.3f}]"
            )

        if verbose:
            print("\n--- Controls ---")
            for c in ctrl_stats:
                print(
                    f"  {c['id']:8s} hit={str(c['hit']):5s} abst={str(c['abstained']):5s} "
                    f"sim={c['top_sim']:.4f} kw={c['top_kw']:.4f} score={c['top_score']:.4f}"
                )
            print("\n--- Traps ---")
            for t in trap_stats:
                print(
                    f"  {t['id']:12s} ({t['group']:13s}) abst={str(t['abstained']):5s} "
                    f"sim={t['top_sim']:.4f} kw={t['top_kw']:.4f} score={t['top_score']:.4f} top={t['top_mem']}"
                )

        return {
            "control_hits": ctrl_hits,
            "control_total": len(ANSWERABLE_CONTROLS),
            "control_false_abstentions": ctrl_abstained,
            "trap_abstained": trap_abstained,
            "trap_total": len(UNANSWERABLE_TRAPS),
            "ctrl_stats": ctrl_stats,
            "trap_stats": trap_stats,
            "elapsed_sec": round(elapsed, 3),
        }
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="MemLite Honest Abstention Benchmark")
    parser.add_argument("--k", type=int, default=3, help="Top-k retrieval limit")
    parser.add_argument("--verbose", action="store_true", help="Print per-query raw scores")
    parser.add_argument("--json", action="store_true", help="Output JSON summary")
    args = parser.parse_args()
    summary = run_benchmark(k=args.k, verbose=args.verbose)
    if args.json:
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
