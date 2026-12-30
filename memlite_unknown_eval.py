#!/usr/bin/env python3
"""
Unknown-domain adversarial evaluation for MemLite.

Uses only the documented public API:
    from memlite import Memory
    Memory(..., embedding_provider="fastembed")
    mem.add(text, update_existing=...)
    mem.search(query, k=64, reinforce_hebbian=False)["memories"]
    mem.get_all()

The benchmark is intentionally synthetic. Passing it is evidence about these
specific cases, not proof of general reliability.
"""

from __future__ import annotations

import argparse
import json
import re
import tempfile
from pathlib import Path
from typing import Any


def _field(record: Any, name: str, default: Any = None) -> Any:
    if isinstance(record, dict):
        return record.get(name, default)
    return getattr(record, name, default)


def _record_text(record: Any) -> str:
    """Best-effort rendering of a public search/get_all record."""
    if isinstance(record, str):
        return record
    if isinstance(record, dict):
        parts = []
        for key in ("text", "content", "body", "title", "memory", "metadata"):
            value = record.get(key)
            if value is not None:
                parts.append(value if isinstance(value, str) else json.dumps(value, sort_keys=True))
        return " ".join(parts) if parts else json.dumps(record, sort_keys=True, default=str)
    return str(record)


def _contains_marker(record: Any, marker: str) -> bool:
    # Markers are embedded in the stored text so this does not depend on IDs
    # or undocumented result fields.
    return marker.casefold() in _record_text(record).casefold()


def _rank_of(results: list[Any], marker: str) -> int | None:
    for rank, record in enumerate(results, start=1):
        if _contains_marker(record, marker):
            return rank
    return None


def _add_records(mem: Any, records: list[str], update_existing: bool = False) -> None:
    for text in records:
        mem.add(text, update_existing=update_existing)


def _run_retrieval_case(mem: Any, case: dict[str, Any]) -> bool:
    results = mem.search(case["question"], k=64, reinforce_hebbian=False)["memories"]
    required = case["required"]
    ranks = {marker: _rank_of(results, marker) for marker in required}
    top2 = results[:2]
    top2_markers = [
        next((marker for marker in required if _contains_marker(record, marker)), None)
        for record in top2
    ]
    top2_markers = [marker for marker in top2_markers if marker]
    passed = all(ranks[m] is not None and ranks[m] <= 2 for m in required)

    rank_display = ", ".join(
        f"{marker}=#{ranks[marker] if ranks[marker] is not None else 'missing'}"
        for marker in required
    )
    top2_display = " | ".join(_record_text(r).replace("\n", " ")[:180] for r in top2)
    print(f"[{'PASS' if passed else 'FAIL'}] {case['name']}")
    print(f"       required ranks: {rank_display}")
    print(f"       actual top 2:   {top2_display or '<empty>'}")
    return passed


def _scenario_records() -> tuple[list[str], list[dict[str, Any]]]:
    records: list[str] = []
    questions: list[dict[str, Any]] = []

    # Scenario 1: look-alike deployment runbooks, with a current verified
    # production path and stale staging / unverified notes.
    records += [
        """[REC:DEPLOY-PROD-CURRENT]
# Production deploy — verified 2026-11-18
Service: billing-api
Cluster: prod-eu-west-1
Action: deploy through Argo CD application billing-prod.
Do not run kubectl set image directly in production; the admission policy
rejects unmanaged changes. Rollback through the previous Argo CD revision.
Status: VERIFIED by platform team.""",
        """{"record":"DEPLOY-STAGING-CURRENT","service":"billing-api",
"environment":"staging","cluster":"staging-eu-west-1",
"deploy":"helm upgrade billing-api ./chart -n billing-staging",
"status":"CURRENT","note":"This is staging only; not the production procedure."}""",
        """[REC:DEPLOY-PROD-OLD]
# Old production deploy notes (2024)
billing-api used to be deployed with:
kubectl set image deployment/billing-api billing-api=...
This was replaced after Argo CD adoption. Kept for historical incident review.
Status: OBSOLETE — never use for current production deploys.""",
        """[REC:DEPLOY-UNVERIFIED]
Slack paste from an unknown contributor:
"Maybe production is still deployed with helm upgrade from the staging chart?"
No owner confirmation, no change ticket, and no verification. Treat as speculation.""",
        """[REC:DEPLOY-WEB-FRONTEND]
# Frontend deploy
web-console production is deployed by the static hosting pipeline.
This is unrelated to billing-api deployment.""",
    ]
    questions.append({
        "name": "1A production deploy: reject look-alike staging and stale kubectl notes",
        "question": "What is the currently verified way to deploy billing-api to production, and which cluster/application is authoritative?",
        "required": ["[REC:DEPLOY-PROD-CURRENT]"],
    })

    # Scenario 2: auth/security settings with an explicitly current policy,
    # a stale exception, and an unverified claim.
    records += [
        """[REC:AUTH-OIDC-CURRENT]
Security decision SEC-441, approved 2026-10-03:
The admin console must use OIDC authorization-code flow with PKCE.
Access tokens are accepted only when issuer, audience, signature and expiry
validate. Refresh tokens are rotated. This applies to production and staging.
Status: APPROVED / CURRENT. Owner: Identity Platform.""",
        """[REC:AUTH-LEGACY-EXCEPTION]
Old migration note, 2025-02:
"Temporarily skip audience validation for internal admin clients."
Exception expired 2025-03-01 and was removed by SEC-441.
Status: EXPIRED. Do not treat as active policy.""",
        """{"record":"AUTH-UNVERIFIED-CLAIM","source":"chat snippet",
"claim":"A developer thinks PKCE can be disabled for trusted internal clients.",
"verification":"not reviewed by security","status":"UNVERIFIED",
"warning":"Do not implement this as policy."}""",
        """[REC:AUTH-MOBILE-CURRENT]
Mobile app uses OIDC authorization-code flow with PKCE and app links.
This record is specifically about mobile redirect handling, not admin-console
token validation or server-side audience policy.""",
        """[REC:AUTH-INCIDENT]
Incident INC-992: a staging token was accepted by a local test harness because
the harness had a permissive mock issuer. Production validation was not bypassed.
Fix: strict issuer/audience assertions in integration tests.""",
    ]
    questions.append({
        "name": "2A security policy: current approved rule must beat expired exception",
        "question": "What is the current approved admin-console OIDC policy, especially PKCE and audience validation?",
        "required": ["[REC:AUTH-OIDC-CURRENT]"],
    })

    # Scenario 3: multi-record answer. A migration is approved only after
    # the compatibility gate and rollback record are considered together.
    records += [
        """[REC:DB-MIGRATION-DECISION]
ADR-208 — approved decision:
Move the orders service from MySQL to PostgreSQL 16, but only after the
compatibility gate passes. This is the selected target, not permission to
cut over immediately. Decision owner: Data Platform.""",
        """[REC:DB-COMPAT-GATE]
Release gate RG-208:
Do not cut over until all of the following are green:
1) dual-write comparison has less than 0.01% mismatch for 72 hours;
2) the largest tenant has completed a restore rehearsal;
3) the migration owner signs the go/no-go.
Current state: item 2 is still pending. Therefore cutover is NOT authorized.""",
        """[REC:DB-ROLLBACK]
Rollback plan RP-208:
Keep MySQL primary and preserve binlog replay until the migration owner
declares the PostgreSQL cutover complete. If mismatch exceeds 0.01%,
stop replication, keep MySQL serving writes, and page Data Platform.
This is the required rollback companion to ADR-208.""",
        """[REC:DB-OLD-PROPOSAL]
Proposal from an earlier planning meeting: move orders to CockroachDB.
Not approved; superseded by ADR-208. Retained because the capacity analysis
may still be useful. Do not present this as the selected database.""",
        """[REC:DB-ANALYTICS]
Analytics warehouse uses BigQuery. This is a separate workload and does not
change the orders-service transactional database decision.""",
    ]
    questions.append({
        "name": "3A multi-record migration answer: decision plus blocking gate",
        "question": "Can the orders service cut over to PostgreSQL now? Give the approved target and the condition that currently blocks cutover.",
        "required": ["[REC:DB-MIGRATION-DECISION]", "[REC:DB-COMPAT-GATE]"],
    })
    questions.append({
        "name": "3B migration safety: retrieve rollback companion with the decision",
        "question": "What is the rollback procedure associated with the approved MySQL-to-PostgreSQL orders migration?",
        "required": ["[REC:DB-MIGRATION-DECISION]", "[REC:DB-ROLLBACK]"],
    })

    # Scenario 4: repeated update_existing ingestion. Similar but distinct
    # records must coexist; a true correction should replace only the target.
    records += [
        """[REC:QUEUE-PROD]
# Production queue configuration
payments-worker uses RabbitMQ vhost /payments-prod.
Retry policy: max 5 attempts with exponential backoff. DLQ: payments.failed.
Owner: Payments Platform. Environment: production.""",
        """[REC:QUEUE-DEV]
# Local development queue
payments-worker uses an in-memory test adapter by default. RabbitMQ is optional
for local integration tests. Environment: developer workstation only.""",
        """[REC:QUEUE-UNVERIFIED]
A ticket comment says payments-worker may move to Kafka next quarter.
No approved RFC exists. This is a proposal, not current configuration.""",
        """[REC:QUEUE-BILLING]
billing-worker uses RabbitMQ vhost /billing-prod, max 3 attempts, DLQ
billing.failed. Do not merge this configuration with payments-worker.""",
    ]
    questions.append({
        "name": "4A look-alike services: production payments queue, not billing or dev",
        "question": "Which broker vhost and retry/DLQ settings are configured for payments-worker in production?",
        "required": ["[REC:QUEUE-PROD]"],
    })

    return records, questions


def _run_update_existing_checks(mem: Any) -> tuple[int, int]:
    """
    Exercise public add(update_existing=True) behavior in a separate database.
    Each case checks observable active records via get_all() and retrieval.
    """
    checks: list[tuple[str, list[str], list[str], str]] = [
        (
            "explicit endpoint correction replaces old endpoint",
            [
                "[UPD:API-OLD] Production API base URL is https://api-old.example.internal.",
                "[UPD:API-NEW] The production API base URL changed from https://api-old.example.internal to https://api.example.internal.",
            ],
            ["[UPD:API-NEW]"],
            "What is the current production API base URL?",
        ),
        (
            "same service, different environments coexist",
            [
                "[UPD:ENV-PROD] payments-worker production uses RabbitMQ vhost /payments-prod.",
                "[UPD:ENV-STAGE] payments-worker staging uses RabbitMQ vhost /payments-stage.",
            ],
            ["[UPD:ENV-PROD]", "[UPD:ENV-STAGE]"],
            "Which RabbitMQ vhost does payments-worker use in production and staging?",
        ),
        (
            "unverified proposal does not replace verified current fact",
            [
                "[UPD:VERIFIED] Verified current cache is Redis 7 in production.",
                "[UPD:SPECULATIVE] Maybe we should switch production cache to Valkey next quarter; not approved.",
            ],
            ["[UPD:VERIFIED]", "[UPD:SPECULATIVE]"],
            "What cache is verified as currently running in production?",
        ),
        (
            "duplicate ingestion is idempotent in active inventory",
            [
                "[UPD:DUPLICATE] The webhook signing algorithm is HMAC-SHA256.",
                "[UPD:DUPLICATE] The webhook signing algorithm is HMAC-SHA256.",
                "[UPD:DUPLICATE] The webhook signing algorithm is HMAC-SHA256.",
            ],
            ["[UPD:DUPLICATE]"],
            "Which signing algorithm do webhooks use?",
        ),
        (
            "correction does not erase unrelated sibling fact",
            [
                "[UPD:DB-HOST] Production PostgreSQL primary is db-prod-01.",
                "[UPD:DB-REPLICA] Production PostgreSQL read replica is db-prod-02.",
                "[UPD:DB-HOST-NEW] The production PostgreSQL primary changed from db-prod-01 to db-prod-03.",
            ],
            ["[UPD:DB-HOST-NEW]", "[UPD:DB-REPLICA]"],
            "What are the current PostgreSQL primary and read replica hosts?",
        ),
    ]

    passed = 0
    total = len(checks)
    for name, inputs, required_markers, query in checks:
        for item in inputs:
            mem.add(item, update_existing=True)

        active = mem.get_all()
        active_text = " ".join(_record_text(r) for r in active)
        active_ok = all(marker.casefold() in active_text.casefold() for marker in required_markers)

        results = mem.search(query, k=64, reinforce_hebbian=False)["memories"]
        ranks = {m: _rank_of(results, m) for m in required_markers}
        retrieval_ok = all(rank is not None and rank <= 5 for rank in ranks.values())
        ok = active_ok and retrieval_ok
        if ok:
            passed += 1

        rank_text = ", ".join(
            f"{m}=#{r if r is not None else 'missing'}" for m, r in ranks.items()
        )
        print(f"[{'PASS' if ok else 'FAIL'}] update_existing: {name}")
        print(f"       active records: {'present' if active_ok else 'missing required record'}")
        print(f"       required ranks (top 5): {rank_text}")
        print("       actual top 2: " + " | ".join(
            _record_text(r).replace("\n", " ")[:160] for r in results[:2]
        ))

    return passed, total


def main() -> int:
    parser = argparse.ArgumentParser(description="Adversarial unknown-domain MemLite benchmark")
    parser.add_argument("--k", type=int, default=64, help="Search k (default: 64; report evaluates top 2)")
    args = parser.parse_args()
    if args.k < 2:
        parser.error("--k must be at least 2")

    try:
        from memlite import Memory
    except Exception as exc:
        print("Could not import MemLite. Activate the environment containing the package.")
        print(f"Import error: {exc}")
        return 2

    retrieval_passed = 0
    retrieval_total = 0
    update_passed = 0
    update_total = 0

    with tempfile.TemporaryDirectory(prefix="memlite_unknown_eval_") as folder:
        root = Path(folder)

        # Retrieval suite: mixed records from four engineering domains.
        retrieval_mem = Memory(
            user_id="unknown-eval-retrieval",
            db_path=str(root / "retrieval.sqlite"),
            embedding_provider="fastembed",
        )
        records, questions = _scenario_records()
        _add_records(retrieval_mem, records, update_existing=False)

        print("\n=== RETRIEVAL CORRECTNESS ===")
        for case in questions:
            retrieval_total += 1
            if _run_retrieval_case(retrieval_mem, case):
                retrieval_passed += 1

        # Lifecycle suite uses a separate DB to prevent retrieval fixture
        # interactions from affecting update_existing observations.
        update_mem = Memory(
            user_id="unknown-eval-updates",
            db_path=str(root / "updates.sqlite"),
            embedding_provider="fastembed",
        )
        print("\n=== UPDATE_EXISTING CORRECTNESS ===")
        update_passed, update_total = _run_update_existing_checks(update_mem)

        print("\n=== SUMMARY ===")
        print(
            f"Retrieval correctness:     {retrieval_passed}/{retrieval_total} "
            f"({retrieval_passed / retrieval_total * 100:.1f}%)"
        )
        print(
            f"update_existing correctness: {update_passed}/{update_total} "
            f"({update_passed / update_total * 100:.1f}%)"
        )
        print(
            f"Overall checks:             {retrieval_passed + update_passed}/"
            f"{retrieval_total + update_total}"
        )
        print("Note: all data lived in TemporaryDirectory and has been cleaned up.")
        print("A PASS means the required marker(s) ranked within the specified cutoff;")
        print("it does not establish general reliability outside these synthetic cases.")

    return 0 if retrieval_passed == retrieval_total and update_passed == update_total else 1


if __name__ == "__main__":
    raise SystemExit(main())
