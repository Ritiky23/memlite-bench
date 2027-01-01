#!/usr/bin/env python3
"""
MemLite Abstention Stress Test: Real-World Paraphrases vs. Same-Domain Traps.

Tests the exact question:
  "Could real-world paraphrased queries in other repos fall below 0.64
   raw cosine similarity and get falsely abstained?"

Includes:
  - 15 heavily paraphrased natural-language queries (low word overlap)
  - 10 casual / messy developer shorthand queries
  - 10 indirect debugging / "what breaks if..." queries
  - 15 hard same-domain unanswerable traps (coding/infra jargon, no record)

Also sweeps raw similarity thresholds (0.50..0.72) so we can see the exact
recall vs. trap-rejection trade-off without guessing.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from typing import Any, Dict, List

from memlite import Memory, MemLiteConfig


# Realistic multi-repo records (mixing plain prose, ADR style, JSON-like, and short notes)
CORPUS: List[Dict[str, str]] = [
    {"id": "auth-jwt", "text": "API authentication uses short-lived HS256 JWT access tokens (15 minute TTL) paired with rotating refresh tokens stored in HttpOnly SameSite=Lax cookies."},
    {"id": "auth-mfa", "text": "Admin dashboard routes require WebAuthn or TOTP MFA verification before allowing role changes or API key creation."},
    {"id": "auth-cors", "text": "CORS allowlist is configured explicitly per environment via ALLOWED_ORIGINS; wildcard '*' is forbidden when credentials are enabled."},
    {"id": "db-pg", "text": "Primary transactional database is PostgreSQL 16 with PgBouncer transaction pooling on port 6432 and max_connections capped at 200."},
    {"id": "db-mig", "text": "Database schema migrations run with Alembic using expand-and-contract steps; destructive DROP COLUMN requires a separate follow-up release."},
    {"id": "db-rep", "text": "Analytics reporting queries must target the read-only PostgreSQL replica endpoint (ANALYTICS_DB_URL) to avoid impacting checkout latency."},
    {"id": "cache-redis", "text": "Product catalog responses are cached in a single-node Redis instance with a 300-second TTL and invalidated on SKU price updates."},
    {"id": "pay-adyen", "text": "Card checkout uses Adyen Checkout API with idempotency keys formatted as {order_id}:{attempt_number} and a 12-second client timeout."},
    {"id": "pay-retry", "text": "Failed outbound HTTP payment calls use exponential backoff with jitter capped at 3 attempts before routing to the manual review queue."},
    {"id": "obs-logs", "text": "Structured application logs emit JSON to stdout via structlog; PII fields (email, phone, card_last4) must be scrubbed before serialization."},
    {"id": "obs-trace", "text": "Distributed traces export over OTLP/gRPC to the local OpenTelemetry Collector with 10% tail-based sampling in production."},
    {"id": "ci-pytest", "text": "Backend test suite runs with pytest and requires minimum 85% line coverage on core billing and auth modules before merging to main."},
    {"id": "ci-ruff", "text": "Python linting and formatting are enforced via ruff check and ruff format with line-length 100 in pyproject.toml."},
    {"id": "fe-build", "text": "The React 19 frontend builds with Vite and TypeScript strict mode enabled; unused imports fail the CI build."},
    {"id": "dep-ecs", "text": "Production services deploy as non-root distroless Docker containers on AWS ECS Fargate behind an Application Load Balancer."},
    {"id": "dep-sec", "text": "Production database credentials rotate automatically every 30 days through AWS Secrets Manager."},
    {"id": "api-err", "text": "All REST API error responses follow RFC 7807 Problem Details JSON format with type, title, status, detail, and trace_id fields."},
    {"id": "api-page", "text": "List endpoints use opaque cursor-based pagination with a default limit of 50 and a hard maximum of 200 items per page."},
    {"id": "bug-tz", "text": "Invoice due dates must always be stored in UTC and converted to the customer timezone only at PDF render time to prevent DST off-by-one bugs."},
    {"id": "bug-csv", "text": "CSV import endpoint streams rows in 500-line batches because loading full files into memory caused OOM kills on ECS tasks."},
    # Extra unrelated-repo-style notes to simulate mixed real repos
    {"id": "mobile-offline", "text": "iOS and Android clients queue draft expense reports locally in SQLite and sync them in chronological order once connectivity returns."},
    {"id": "search-es", "text": "Customer support ticket search uses Elasticsearch with a nightly reindex alias swap to prevent downtime during analyzer changes."},
    {"id": "email-ses", "text": "Transactional receipts send through AWS SES in us-east-1 with SPF, DKIM, and DMARC configured for receipts.example.com."},
    {"id": "rate-limit", "text": "Public API routes enforce a sliding-window rate limit of 120 requests per minute per API key at the gateway."},
]


ANSWERABLE_PARAPHRASES: List[Dict[str, str]] = [
    # 15 heavily paraphrased natural-language queries
    {"id": "p-01", "group": "paraphrase", "expect": "pay-adyen", "q": "How do we make sure a customer is not charged twice if the network drops?"},
    {"id": "p-02", "group": "paraphrase", "expect": "bug-csv", "q": "Why don't we just read the entire uploaded spreadsheet into RAM?"},
    {"id": "p-03", "group": "paraphrase", "expect": "bug-tz", "q": "How should we persist billing deadlines so daylight saving time doesn't break them?"},
    {"id": "p-04", "group": "paraphrase", "expect": "db-mig", "q": "Can I remove an unused SQL column in the same PR as the code change?"},
    {"id": "p-05", "group": "paraphrase", "expect": "obs-logs", "q": "Is it safe to print a user's email address inside diagnostic output?"},
    {"id": "p-06", "group": "paraphrase", "expect": "api-page", "q": "What is the largest number of records a caller can ask for in a single list call?"},
    {"id": "p-07", "group": "paraphrase", "expect": "auth-jwt", "q": "Where do browsers keep the session renewal credential?"},
    {"id": "p-08", "group": "paraphrase", "expect": "auth-mfa", "q": "Do staff need a second factor before generating a new access key?"},
    {"id": "p-09", "group": "paraphrase", "expect": "auth-cors", "q": "Can we allow every origin with a star when cookies are sent cross-domain?"},
    {"id": "p-10", "group": "paraphrase", "expect": "dep-sec", "q": "How frequently do live DB passwords get renewed automatically?"},
    {"id": "p-11", "group": "paraphrase", "expect": "mobile-offline", "q": "What happens when a user fills out an expense report on an airplane with no Wi-Fi?"},
    {"id": "p-12", "group": "paraphrase", "expect": "search-es", "q": "How do we change text tokenization on support tickets without taking search offline?"},
    {"id": "p-13", "group": "paraphrase", "expect": "rate-limit", "q": "How many calls per minute can a single external consumer make before being throttled?"},
    {"id": "p-14", "group": "paraphrase", "expect": "email-ses", "q": "Which cloud mail service delivers purchase confirmation emails?"},
    {"id": "p-15", "group": "paraphrase", "expect": "pay-retry", "q": "What happens after a third failed charge attempt?"},

    # 10 casual / messy developer shorthand queries
    {"id": "s-01", "group": "shorthand", "expect": "pay-adyen", "q": "avoid double charge"},
    {"id": "s-02", "group": "shorthand", "expect": "dep-sec", "q": "prod db creds rotate how often"},
    {"id": "s-03", "group": "shorthand", "expect": "obs-logs", "q": "logs strip emails?"},
    {"id": "s-04", "group": "shorthand", "expect": "db-mig", "q": "drop col safely"},
    {"id": "s-05", "group": "shorthand", "expect": "fe-build", "q": "frontend unused imports"},
    {"id": "s-06", "group": "shorthand", "expect": "bug-tz", "q": "dst bug invoices"},
    {"id": "s-07", "group": "shorthand", "expect": "cache-redis", "q": "catalog cache expiry"},
    {"id": "s-08", "group": "shorthand", "expect": "ci-ruff", "q": "max line length python"},
    {"id": "s-09", "group": "shorthand", "expect": "ci-pytest", "q": "min coverage billing"},
    {"id": "s-10", "group": "shorthand", "expect": "dep-ecs", "q": "run container as root?"},

    # 10 indirect debugging / "what breaks if..." queries
    {"id": "d-01", "group": "debug", "expect": "db-rep", "q": "My heavy BI dashboard SQL is slowing down live orders, which DB should it hit?"},
    {"id": "d-02", "group": "debug", "expect": "fe-build", "q": "My React PR failed CI even though TypeScript compiles locally — what should I check?"},
    {"id": "d-03", "group": "debug", "expect": "bug-csv", "q": "Our worker container keeps crashing with exit code 137 during large imports."},
    {"id": "d-04", "group": "debug", "expect": "bug-tz", "q": "Customers in Europe see bills due a day early after the clocks change."},
    {"id": "d-05", "group": "debug", "expect": "api-err", "q": "The mobile team complained my 400 JSON payload is missing trace_id and title."},
    {"id": "d-06", "group": "debug", "expect": "obs-trace", "q": "Why do I only see roughly one in ten production request spans?"},
    {"id": "d-07", "group": "debug", "expect": "cache-redis", "q": "I updated a product price in SQL but the storefront still shows the old value."},
    {"id": "d-08", "group": "debug", "expect": "db-pg", "q": "Which port should my service connect to for pooled connections?"},
    {"id": "d-09", "group": "debug", "expect": "auth-jwt", "q": "Why do users have to re-authenticate every quarter hour if their cookie is blocked?"},
    {"id": "d-10", "group": "debug", "expect": "pay-retry", "q": "Why did a timed-out card request end up waiting for a human operator?"},
]


HARD_TRAPS: List[Dict[str, str]] = [
    {"id": "t-01", "q": "How do we handle GraphQL query depth limiting?"},
    {"id": "t-02", "q": "What is our Celery dead-letter queue retry delay?"},
    {"id": "t-03", "q": "Do we allow force-pushing to release branches in Git?"},
    {"id": "t-04", "q": "Which CDN caches user profile avatar images?"},
    {"id": "t-05", "q": "How long do password reset email links stay valid?"},
    {"id": "t-06", "q": "What Terraform version is pinned for staging VPC modules?"},
    {"id": "t-07", "q": "How do we rotate SSH bastion host keys?"},
    {"id": "t-08", "q": "What is the minimum Node.js LTS version for CLI tooling?"},
    {"id": "t-09", "q": "Are database read-after-write locks stored in DynamoDB?"},
    {"id": "t-10", "q": "How do we configure Prometheus Alertmanager Slack routing?"},
    {"id": "t-11", "q": "Which feature flag provider controls dark mode rollouts?"},
    {"id": "t-12", "q": "What is the maximum WebSocket payload size for chat messages?"},
    {"id": "t-13", "q": "How do we anonymize S3 access logs for GDPR right-to-be-forgotten?"},
    {"id": "t-14", "q": "Do we use gRPC reflection in the inventory microservice?"},
    {"id": "t-15", "q": "How many hours before expiry do we alert on TLS certificate renewal?"},
]


def main() -> None:
    tmp = tempfile.mkdtemp(prefix="memlite_abstain_para_")
    db_path = os.path.join(tmp, "para.db")
    try:
        cfg = MemLiteConfig(db_path=db_path, embedding_provider="fastembed", abstention_enabled=False)
        mem = Memory(config=cfg, user_id="para_bench")
        for rec in CORPUS:
            mem.add(rec["text"], metadata={"record_id": rec["id"]})

        # Measure raw scores WITHOUT abstention first
        ans_rows = []
        for item in ANSWERABLE_PARAPHRASES:
            res = mem.search(item["q"], k=3, reinforce_hebbian=False)
            details = res.get("details", [])
            max_raw = max((d["similarity"] for d in details), default=0.0)
            top_id = details[0]["metadata"].get("record_id") if details else None
            in_top3 = any(d["metadata"].get("record_id") == item["expect"] for d in details)
            # Check whether abstention WOULD fire at default config
            would_abstain_at = {}
            for th in (0.50, 0.55, 0.58, 0.60, 0.62, 0.64, 0.66, 0.68, 0.70, 0.72):
                mem.config.abstain_min_similarity = th
                ab, _ = mem._should_abstain(item["q"], [
                    mem._dict_to_result(d) if False else _to_obj(d) for d in details
                ])
                would_abstain_at[th] = ab
            ans_rows.append({**item, "max_raw": max_raw, "top_id": top_id, "in_top3": in_top3, "ab": would_abstain_at})

        trap_rows = []
        for item in HARD_TRAPS:
            res = mem.search(item["q"], k=3, reinforce_hebbian=False)
            details = res.get("details", [])
            max_raw = max((d["similarity"] for d in details), default=0.0)
            would_abstain_at = {}
            for th in (0.50, 0.55, 0.58, 0.60, 0.62, 0.64, 0.66, 0.68, 0.70, 0.72):
                mem.config.abstain_min_similarity = th
                ab, _ = mem._should_abstain(item["q"], [_to_obj(d) for d in details])
                would_abstain_at[th] = ab
            trap_rows.append({**item, "max_raw": max_raw, "ab": would_abstain_at})

        # Print per-group raw sim summary
        print("=" * 78)
        print("Paraphrase & Same-Domain Trap Abstention Stress Test (k=3, 24 records)")
        print("=" * 78)
        for grp in ("paraphrase", "shorthand", "debug"):
            rows = [r for r in ans_rows if r["group"] == grp]
            sims = [r["max_raw"] for r in rows]
            hits = sum(1 for r in rows if r["in_top3"])
            print(f"  {grp:12s} ({len(rows):2d}): top3_hit={hits}/{len(rows)}  raw_sim=[{min(sims):.3f}..{max(sims):.3f}]  avg={sum(sims)/len(sims):.3f}")
        tsims = [r["max_raw"] for r in trap_rows]
        print(f"  {'hard_traps':12s} ({len(trap_rows):2d}): raw_sim=[{min(tsims):.3f}..{max(tsims):.3f}]  avg={sum(tsims)/len(tsims):.3f}")

        print("\nThreshold sweep (answerable kept | hard traps blocked | false abstentions by group):")
        print("  th    | kept (of 35) | traps blocked (of 15) | para_drop | short_drop | debug_drop")
        print("  " + "-" * 78)
        for th in (0.50, 0.55, 0.58, 0.60, 0.62, 0.64, 0.66, 0.68, 0.70, 0.72):
            kept = sum(1 for r in ans_rows if not r["ab"][th])
            blocked = sum(1 for r in trap_rows if r["ab"][th])
            p_drop = sum(1 for r in ans_rows if r["group"] == "paraphrase" and r["ab"][th])
            s_drop = sum(1 for r in ans_rows if r["group"] == "shorthand" and r["ab"][th])
            d_drop = sum(1 for r in ans_rows if r["group"] == "debug" and r["ab"][th])
            marker = "  <-- current default" if th == 0.64 else ""
            print(f"  {th:.2f}  | {kept:2d}/35 ({kept/35*100:5.1f}%) | {blocked:2d}/15 ({blocked/15*100:5.1f}%)       | {p_drop:2d}/15     | {s_drop:2d}/10      | {d_drop:2d}/10{marker}")

        print("\nAnswerable queries that DROP at 0.64 (real failure modes!):")
        dropped_64 = [r for r in ans_rows if r["ab"][0.64]]
        if not dropped_64:
            print("  (none)")
        for r in dropped_64:
            print(f"  [{r['id']} {r['group']:10s}] sim={r['max_raw']:.4f} in_top3={str(r['in_top3']):5s} expect={r['expect']:14s} q={r['q']}")

        print("\nLowest 5 answerable queries overall (even if saved by keyword coverage):")
        for r in sorted(ans_rows, key=lambda x: x["max_raw"])[:5]:
            print(f"  [{r['id']} {r['group']:10s}] sim={r['max_raw']:.4f} drop@64={str(r['ab'][0.64]):5s} q={r['q']}")

        print("\nHighest 5 hard traps that SLIPPED past 0.64:")
        slipped = [r for r in trap_rows if not r["ab"][0.64]]
        for r in sorted(slipped, key=lambda x: x["max_raw"], reverse=True)[:5]:
            print(f"  [{r['id']}] sim={r['max_raw']:.4f} q={r['q']}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _to_obj(d: Dict[str, Any]):
    from memlite.models import MemorySearchResult
    return MemorySearchResult(**d)


if __name__ == "__main__":
    main()
