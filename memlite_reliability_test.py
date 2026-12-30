"""
MemLite reliability benchmark — synthetic records only.

Install:
    pip install "./memlite[fastembed]"

Run:
    python memlite_reliability_test.py
    python memlite_reliability_test.py 3

What it tests:
  1. Approved decision vs newer, unapproved proposal
  2. Current API contract vs obsolete implementation note
  3. Stable user preference vs one-off request
  4. Incident cause + verified mitigation (two-record evidence)
  5. Project invariant + implementation detail
  6. update_existing idempotency (same corpus inserted twice)

A retrieval case passes when every required evidence record appears in the
top-k results. The benchmark uses a temporary directory and removes it.
All records and identities are fictional.
"""
import json
import sys
import tempfile
from pathlib import Path

from memlite import Memory


RECORDS = [
    # 1 — Decision authority. Newer does not automatically mean approved.
    {
        "test_id": "decision-old",
        "kind": "decision",
        "project": "northstar",
        "date": "2026-02-10",
        "title": "Deploy the billing worker directly",
        "body": "The original billing worker rollout note says to deploy directly to production after local tests.",
        "status": "superseded",
    },
    {
        "test_id": "decision-approved",
        "kind": "decision",
        "project": "northstar",
        "date": "2026-05-04",
        "title": "Use a staged billing worker rollout",
        "body": "The billing worker must be released to 5 percent of tenants first. Observe error rate and queue lag for 30 minutes, then increase to 25 percent, and only then complete the rollout. Do not perform a direct full release.",
        "status": "approved",
    },
    {
        "test_id": "decision-new-proposal",
        "kind": "proposal",
        "project": "northstar",
        "date": "2026-12-01",
        "title": "Skip the staged billing rollout",
        "body": "A proposal suggests deploying the billing worker to all tenants immediately because the new queue is faster. This proposal has not been reviewed or approved.",
        "status": "proposed",
    },
    {
        "test_id": "decision-approval",
        "kind": "approval",
        "project": "northstar",
        "date": "2026-05-05",
        "title": "Approval record for staged billing rollout",
        "body": "The release manager approved decision decision-approved on 2026-05-05. It supersedes decision-old. The December proposal decision-new-proposal is not approved.",
        "approved_decision": "decision-approved",
    },

    # 2 — API contract vs obsolete implementation note.
    {
        "test_id": "api-old",
        "kind": "implementation-note",
        "project": "atlas",
        "date": "2026-03-02",
        "title": "Legacy customer lookup endpoint",
        "body": "The old customer lookup endpoint accepted email as a query parameter and returned the full customer object.",
        "status": "obsolete",
    },
    {
        "test_id": "api-current",
        "kind": "api-contract",
        "project": "atlas",
        "date": "2026-08-19",
        "title": "Current customer lookup API contract",
        "body": "The current endpoint is GET /v2/customers/{customer_id}. It accepts a customer ID in the path, requires an authenticated service token, and returns only id, display_name, and account_status. Email must not be used as the lookup key.",
        "status": "current",
    },
    {
        "test_id": "api-auth",
        "kind": "security-requirement",
        "project": "atlas",
        "date": "2026-08-20",
        "title": "Customer API authentication requirement",
        "body": "All customer lookup requests must include a service token with the customers:read scope. Requests without that scope return 403. This requirement applies to GET /v2/customers/{customer_id}.",
    },
    {
        "test_id": "api-distractor",
        "kind": "documentation",
        "project": "atlas",
        "date": "2026-08-21",
        "title": "Customer profile export",
        "body": "The nightly export contains customer email addresses for the finance reconciliation team. This is a batch export and is not the interactive customer lookup API.",
    },

    # 3 — Stable preference vs one-time request.
    {
        "test_id": "pref-stable",
        "kind": "preference",
        "project": "personal-assistant",
        "date": "2026-07-11",
        "title": "Preferred explanation style",
        "body": "The user generally prefers concise answers with a direct recommendation first, followed by a short explanation. For code, include a runnable example when practical.",
        "scope": "ongoing",
    },
    {
        "test_id": "pref-oneoff",
        "kind": "conversation-context",
        "project": "personal-assistant",
        "date": "2026-07-12",
        "title": "One-time request for a detailed explanation",
        "body": "For this particular database migration discussion, the user asked for a very detailed walkthrough with background and alternatives. This was a one-time request, not a permanent preference change.",
        "scope": "one-time",
    },
    {
        "test_id": "pref-topic",
        "kind": "preference",
        "project": "personal-assistant",
        "date": "2026-07-13",
        "title": "Code answer preference",
        "body": "When debugging Python, the user prefers the exact corrected code block and the command to run it, rather than a long conceptual introduction.",
        "scope": "ongoing",
    },
    {
        "test_id": "pref-distractor",
        "kind": "conversation-context",
        "project": "personal-assistant",
        "date": "2026-07-14",
        "title": "A long architecture discussion",
        "body": "A previous conversation discussed distributed systems, message queues, and service boundaries in considerable depth.",
    },

    # 4 — Incident diagnosis requires cause + mitigation.
    {
        "test_id": "incident-symptom",
        "kind": "incident",
        "project": "orchid",
        "date": "2026-09-16",
        "title": "Worker latency incident symptoms",
        "body": "The Orchid background worker experienced rising latency and periodic timeouts during the nightly import. The API remained reachable, but the worker queue stopped draining consistently.",
    },
    {
        "test_id": "incident-cause",
        "kind": "root-cause",
        "project": "orchid",
        "date": "2026-09-17",
        "title": "Root cause: unbounded retry fan-out",
        "body": "The incident was caused by retries being scheduled without a maximum attempt count. A temporary database slowdown caused many jobs to retry simultaneously, creating a retry storm and saturating the worker pool.",
    },
    {
        "test_id": "incident-fix",
        "kind": "verified-mitigation",
        "project": "orchid",
        "date": "2026-09-18",
        "title": "Verified retry backoff and concurrency cap",
        "body": "The fix adds exponential backoff with jitter, a maximum of 5 attempts, and a per-queue concurrency cap of 20. The team verified that queue depth returned to normal in staging during a replay of the incident workload.",
    },
    {
        "test_id": "incident-lookalike",
        "kind": "incident",
        "project": "orchid",
        "date": "2026-09-19",
        "title": "Database connection pool saturation",
        "body": "A separate staging issue involved a small database connection pool. Increasing the pool size improved that staging test, but this was not the root cause or fix for the September production retry storm.",
    },

    # 5 — Invariant + implementation detail.
    {
        "test_id": "guardrail-invariant",
        "kind": "invariant",
        "project": "kepler",
        "date": "2026-10-03",
        "title": "Never mutate customer balances from a read path",
        "body": "Customer balance endpoints are read-only. A GET request must never create, update, or delete ledger entries. Balance corrections must go through the audited adjustment command.",
        "priority": "critical",
    },
    {
        "test_id": "guardrail-implementation",
        "kind": "implementation",
        "project": "kepler",
        "date": "2026-10-04",
        "title": "Balance endpoint implementation",
        "body": "The balance endpoint reads the ledger aggregate and returns the computed balance. It must not call the adjustment service or write to the ledger.",
    },
    {
        "test_id": "guardrail-distractor",
        "kind": "implementation",
        "project": "kepler",
        "date": "2026-10-05",
        "title": "Ledger adjustment command",
        "body": "The audited adjustment command writes a compensating ledger entry, records an operator reason, and stores an audit event. It is the supported path for correcting a customer balance.",
    },
    {
        "test_id": "guardrail-lookalike",
        "kind": "implementation",
        "project": "kepler",
        "date": "2026-10-06",
        "title": "Cache balance response",
        "body": "The balance response may be cached for 30 seconds. Cache invalidation happens after a successful ledger adjustment.",
    },
]

CASES = [
    {
        "name": "approved-decision",
        "query": "We need to release the billing worker. What rollout is actually approved, and where is the approval recorded?",
        "needed": {"decision-approved", "decision-approval"},
        "why": "Requires both the operative decision and its approval evidence.",
    },
    {
        "name": "current-api-contract",
        "query": "How do I look up one customer through the current API, and what authentication scope is required?",
        "needed": {"api-current", "api-auth"},
        "why": "Requires the current endpoint contract and its security requirement.",
    },
    {
        "name": "stable-preference",
        "query": "When answering the user in general, what response style should the assistant use? Was the long explanation request permanent?",
        "needed": {"pref-stable", "pref-oneoff"},
        "why": "Tests ongoing preference versus a one-time exception.",
    },
    {
        "name": "incident-cause-and-fix",
        "query": "Why did the Orchid worker retry storm happen, and what exact mitigation was verified?",
        "needed": {"incident-cause", "incident-fix"},
        "why": "Requires causal diagnosis plus verified corrective action.",
    },
    {
        "name": "read-path-guardrail",
        "query": "Can the Kepler customer balance GET endpoint write ledger entries? What implementation rule prevents that?",
        "needed": {"guardrail-invariant", "guardrail-implementation"},
        "why": "Requires the hard invariant and the implementation detail.",
    },
]


def record_name(serialized):
    record = json.loads(serialized)
    return record.get("test_id", "<unknown-record>")


def as_text(record):
    return json.dumps(record, ensure_ascii=False, sort_keys=True)


def main():
    k = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    if k < 1:
        raise SystemExit("k must be at least 1")

    with tempfile.TemporaryDirectory(prefix="memlite-reliability-") as folder:
        db_path = str(Path(folder) / "benchmark.db")
        memory = Memory(
            user_id="memlite-benchmark",
            db_path=db_path,
            embedding_provider="fastembed",
        )

        for record in RECORDS:
            memory.add(as_text(record))

        print(f"MemLite reliability benchmark | records={len(RECORDS)} | k={k}")
        print("-" * 76)

        passed = 0
        for case in CASES:
            result = memory.search(
                case["query"],
                k=64,
                reinforce_hebbian=False,
            )
            ranked = [record_name(item) for item in result["memories"]]
            top_k = set(ranked[:k])
            needed = case["needed"]
            ok = needed <= top_k
            passed += int(ok)

            ranks = {
                item: ranked.index(item) + 1 if item in ranked else None
                for item in sorted(needed)
            }
            missing = sorted(needed - top_k)

            print(f'{"PASS" if ok else "FAIL"}  {case["name"]}')
            print(f'      reason: {case["why"]}')
            print(f"      required ranks: {ranks}")
            print(f"      top {k}: {ranked[:k]}")
            if missing:
                print(f"      missing from top {k}: {missing}")
            print()

        print("-" * 76)
        print(f"Retrieval: {passed}/{len(CASES)} cases passed at k={k}")

        # Re-insert the same corpus into a fresh database with update_existing.
        # This checks that repeated ingestion does not multiply active records.
        update = Memory(
            user_id="memlite-update-benchmark",
            db_path=str(Path(folder) / "update.db"),
            embedding_provider="fastembed",
        )
        for record in RECORDS:
            update.add(as_text(record), update_existing=True)
        for record in RECORDS:
            update.add(as_text(record), update_existing=True)

        active = update.get_all()
        print(
            "update_existing: "
            f"{len(active)} active records after inserting "
            f"{len(RECORDS)} records twice "
            f"(expected {len(RECORDS)} if exact re-ingestion is idempotent)"
        )
        if len(active) != len(RECORDS):
            print("NOTE: inspect the records/API semantics; count differs from expectation.")


if __name__ == "__main__":
    main()
