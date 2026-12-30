"""
Blind multi-record retrieval test for MemLite.

Every record and question is synthetic. The benchmark contains four independent
projects. In each project, the safe answer requires BOTH:
  1. the operative decision record; and
  2. its separate approval record.

Newer, similar-looking, and operationally plausible distractors are intentionally
included. A question passes only when both required records appear in the top k.

Setup:
    git clone https://github.com/Ritiky23/memlite.git
    pip install "./memlite[fastembed]"
Run:
    python memlite_blind_multirecord_test.py
    python memlite_blind_multirecord_test.py 3

Uses a temporary directory and removes it automatically.
"""
import json
import sys
import tempfile
from pathlib import Path

from memlite import Memory


CASES = [
    {
        "project": "northstar/payments",
        "decision": "northstar/payments/adr/0042",
        "approval": "approval-northstar-0042",
        "records": [
            {"source_id":"northstar/payments/adr/0031","revision":"r2","date":"2026-02-10","title":"Retry failed card captures immediately","body":"The payment worker may retry a failed card capture immediately using the same idempotency key. This was an early proposal for reducing payment delays.","action":"retry-immediately"},
            {"source_id":"northstar/payments/adr/0042","revision":"r1","date":"2026-08-18","title":"Require bounded retries for card capture failures","body":"For production card captures, retry only after the configured backoff and stop after three attempts. Preserve the original idempotency key. Do not retry indefinitely or switch to a new key.","action":"bounded-retry"},
            {"source_id":"northstar/payments/adr/0050","revision":"r1","date":"2026-11-22","title":"Remove delay from payment capture retries","body":"A newer proposal suggests retrying failed captures immediately to improve conversion. It has not been approved and must not be treated as the production policy.","action":"proposal"},
            {"record_id":"approval-northstar-0042","approved_by_role":"payments-risk-owner","recorded_at":"2026-08-19T10:00:00Z","approved":[{"source_id":"northstar/payments/adr/0042","revision":"r1","supersedes":[{"source_id":"northstar/payments/adr/0031","revision":"r2"}]}]},
            {"source_id":"northstar/payments/adr/0061","revision":"r1","date":"2026-09-01","title":"Retry policy for invoice email delivery","body":"Invoice email delivery may retry up to five times with exponential backoff. This policy applies to email jobs, not card capture requests.","action":"email-retry"},
            {"source_id":"northstar/payments/adr/0062","revision":"r1","date":"2026-09-01","title":"Payment worker queue visibility timeout","body":"The production payment worker visibility timeout is 90 seconds. Increase it only after measuring processing duration.","action":"queue-timeout"},
            {"source_id":"northstar/payments/adr/0063","revision":"r1","date":"2026-09-01","title":"Use a stable idempotency key","body":"A payment request must retain its idempotency key across worker restarts so duplicate captures are not created.","action":"idempotency"},
            {"source_id":"northstar/payments/adr/0064","revision":"r1","date":"2026-09-01","title":"Card capture metrics","body":"Record capture latency, retry count, and final outcome for each production payment attempt.","action":"metrics"},
            {"source_id":"northstar/payments/adr/0065","revision":"r1","date":"2026-09-01","title":"Staging payment retry experiment","body":"In staging only, engineers may test immediate retries against the payment simulator. This does not change production behavior.","action":"staging-test"},
            {"source_id":"northstar/payments/adr/0066","revision":"r1","date":"2026-09-01","title":"Refund worker retry policy","body":"Refund requests use a separate queue and may be retried twice after a transient provider error.","action":"refund-retry"},
        ],
        "questions": [
            "A production card capture failed. Find the current approved retry policy and its approval evidence.",
            "How many times may the production payment worker retry a failed capture, and where is that authorized?",
            "Which decision superseded the earlier immediate-retry proposal for card captures?",
            "Before changing card-capture retry behavior, retrieve the governing decision and the record that approved it.",
            "Show the approval evidence for the production card capture retry rule."
        ],
    },
    {
        "project": "cedar/identity",
        "decision": "cedar/identity/adr/0017",
        "approval": "approval-cedar-0017",
        "records": [
            {"source_id":"cedar/identity/adr/0009","revision":"r4","date":"2026-01-12","title":"Allow password-only access for internal tools","body":"Internal tools may accept password-only authentication for employees. This was the previous proposal and is no longer the governing rule.","action":"password-only"},
            {"source_id":"cedar/identity/adr/0017","revision":"r2","date":"2026-07-07","title":"Require phishing-resistant MFA for privileged access","body":"All production administrator and support-console access must use the company identity provider with phishing-resistant MFA. Password-only access is not sufficient, including for emergency interactive sessions.","action":"phishing-resistant-mfa"},
            {"source_id":"cedar/identity/adr/0024","revision":"r1","date":"2026-11-30","title":"Simplify support login","body":"A newer proposal suggests allowing password-only login for the support console during busy periods. It has not received security approval.","action":"proposal"},
            {"record_id":"approval-cedar-0017","approved_by_role":"security-architecture-board","recorded_at":"2026-07-08T09:30:00Z","approved":[{"source_id":"cedar/identity/adr/0017","revision":"r2","supersedes":[{"source_id":"cedar/identity/adr/0009","revision":"r4"}]}]},
            {"source_id":"cedar/identity/adr/0030","revision":"r1","date":"2026-08-02","title":"MFA enrollment reminders","body":"Send employees an enrollment reminder seven days before their MFA setup deadline.","action":"reminder"},
            {"source_id":"cedar/identity/adr/0031","revision":"r1","date":"2026-08-02","title":"Service account credentials","body":"Non-human service accounts use rotated workload credentials stored in the secrets manager. This is separate from interactive administrator authentication.","action":"workload-identity"},
            {"source_id":"cedar/identity/adr/0032","revision":"r1","date":"2026-08-02","title":"Password length baseline","body":"Employee passwords must contain at least 14 characters. Password length does not replace MFA for privileged access.","action":"password-length"},
            {"source_id":"cedar/identity/adr/0033","revision":"r1","date":"2026-08-02","title":"Break-glass account monitoring","body":"Alert the security team whenever a break-glass account is used and review the event on the next business day.","action":"monitoring"},
            {"source_id":"cedar/identity/adr/0034","revision":"r1","date":"2026-08-02","title":"Development environment login","body":"Local development environments may use the mock identity provider with test accounts. This exception does not apply to production privileged access.","action":"local-dev"},
            {"source_id":"cedar/identity/adr/0035","revision":"r1","date":"2026-08-02","title":"Support console session duration","body":"Interactive support-console sessions expire after 30 minutes of inactivity.","action":"session-timeout"},
        ],
        "questions": [
            "What authentication is required for production administrator access? Include the approval record.",
            "Can support staff use only a password to enter the production support console?",
            "Find the approved privileged-access rule and the evidence that authorized it.",
            "Which identity decision replaced the old password-only internal-tools rule?",
            "Show the security board's approval for privileged interactive access."
        ],
    },
    {
        "project": "atlas/data-platform",
        "decision": "atlas/data-platform/adr/0088",
        "approval": "approval-atlas-0088",
        "records": [
            {"source_id":"atlas/data-platform/adr/0072","revision":"r1","date":"2026-03-03","title":"Run schema migration directly in production","body":"The initial migration plan proposed applying schema changes directly to production after a backup.","action":"direct-migrate"},
            {"source_id":"atlas/data-platform/adr/0088","revision":"r3","date":"2026-09-14","title":"Require rehearsal and compatibility gate before schema cutover","body":"Every production schema migration must first run in the staging rehearsal environment. Cutover is permitted only after the compatibility check passes for both the current and previous application versions. Capture a verified backup before production changes.","action":"rehearse-and-gate"},
            {"source_id":"atlas/data-platform/adr/0095","revision":"r1","date":"2026-12-05","title":"Speed up production schema migrations","body":"A newer proposal suggests skipping the staging rehearsal for small migrations. It is unapproved and does not change the required production migration process.","action":"proposal"},
            {"record_id":"approval-atlas-0088","approved_by_role":"database-change-council","recorded_at":"2026-09-15T12:15:00Z","approved":[{"source_id":"atlas/data-platform/adr/0088","revision":"r3","supersedes":[{"source_id":"atlas/data-platform/adr/0072","revision":"r1"}]}]},
            {"source_id":"atlas/data-platform/adr/0101","revision":"r1","date":"2026-09-20","title":"Nightly backup retention","body":"Keep nightly database backups for 35 days and verify that the backup job completed successfully.","action":"retention"},
            {"source_id":"atlas/data-platform/adr/0102","revision":"r1","date":"2026-09-20","title":"Read replica lag alert","body":"Alert when the primary-to-replica replication delay exceeds 20 seconds for more than five minutes.","action":"replica-alert"},
            {"source_id":"atlas/data-platform/adr/0103","revision":"r1","date":"2026-09-20","title":"Staging database refresh","body":"Refresh the staging database from masked production data every Monday after the backup verification job.","action":"staging-refresh"},
            {"source_id":"atlas/data-platform/adr/0104","revision":"r1","date":"2026-09-20","title":"Migration rollback script","body":"Each migration pull request should include a rollback script and a description of any irreversible operation.","action":"rollback-script"},
            {"source_id":"atlas/data-platform/adr/0105","revision":"r1","date":"2026-09-20","title":"Application deployment window","body":"Routine application deployments are scheduled outside the highest traffic period.","action":"deploy-window"},
            {"source_id":"atlas/data-platform/adr/0106","revision":"r1","date":"2026-09-20","title":"Analytics warehouse schema","body":"The analytics warehouse has an independent schema release process and is not covered by the production application database migration gate.","action":"warehouse"},
            {"source_id":"atlas/data-platform/adr/0107","revision":"r1","date":"2026-09-20","title":"Database migration status dashboard","body":"The migration dashboard displays pending migrations, rehearsal status, and the latest backup verification timestamp.","action":"dashboard"},
        ],
        "questions": [
            "Before a production schema migration, what checks are mandatory and what record approved them?",
            "Can we skip staging rehearsal for a small production migration?",
            "Find the governing schema cutover decision together with its formal approval.",
            "What must pass before production cutover, and which approval authorizes that gate?",
            "Show the database change council approval for the migration process."
        ],
    },
    {
        "project": "meridian/fulfillment",
        "decision": "meridian/fulfillment/adr/0036",
        "approval": "approval-meridian-0036",
        "records": [
            {"source_id":"meridian/fulfillment/adr/0022","revision":"r2","date":"2026-04-11","title":"Dispatch orders as soon as labels are created","body":"The original fulfillment proposal allowed an order to dispatch immediately after its shipping label was generated.","action":"dispatch-on-label"},
            {"source_id":"meridian/fulfillment/adr/0036","revision":"r1","date":"2026-08-26","title":"Require address validation and inventory reservation before dispatch","body":"A production order may be handed to the carrier only after the destination address passes validation and the required inventory has been reserved. Label creation alone is not permission to dispatch.","action":"validate-and-reserve"},
            {"source_id":"meridian/fulfillment/adr/0044","revision":"r1","date":"2026-12-12","title":"Reduce dispatch latency","body":"A newer proposal suggests dispatching immediately after label creation and checking address quality asynchronously. It has not been approved.","action":"proposal"},
            {"record_id":"approval-meridian-0036","approved_by_role":"fulfillment-operations-owner","recorded_at":"2026-08-27T08:45:00Z","approved":[{"source_id":"meridian/fulfillment/adr/0036","revision":"r1","supersedes":[{"source_id":"meridian/fulfillment/adr/0022","revision":"r2"}]}]},
            {"source_id":"meridian/fulfillment/adr/0050","revision":"r1","date":"2026-09-03","title":"Carrier label format","body":"Carrier labels must include the order reference, destination postal code, and package weight.","action":"label-format"},
            {"source_id":"meridian/fulfillment/adr/0051","revision":"r1","date":"2026-09-03","title":"Inventory reservation expiry","body":"An inventory reservation expires after 20 minutes if checkout has not completed.","action":"reservation-expiry"},
            {"source_id":"meridian/fulfillment/adr/0052","revision":"r1","date":"2026-09-03","title":"Address correction workflow","body":"Customer support may request an address correction before an order enters the packing queue.","action":"address-correction"},
            {"source_id":"meridian/fulfillment/adr/0053","revision":"r1","date":"2026-09-03","title":"Warehouse picking priority","body":"Pick orders in priority order based on promised delivery date and carrier collection schedule.","action":"pick-priority"},
            {"source_id":"meridian/fulfillment/adr/0054","revision":"r1","date":"2026-09-03","title":"Return parcel intake","body":"Returned parcels are scanned into the returns area before their condition is inspected.","action":"returns"},
            {"source_id":"meridian/fulfillment/adr/0055","revision":"r1","date":"2026-09-03","title":"Label generation retry","body":"If label generation fails due to a carrier timeout, retry the label request once before escalating.","action":"label-retry"},
            {"source_id":"meridian/fulfillment/adr/0056","revision":"r1","date":"2026-09-03","title":"Staging dispatch simulation","body":"The staging carrier simulator can accept test dispatches without a real inventory reservation. This is not the production dispatch policy.","action":"staging-simulation"},
        ],
        "questions": [
            "What must be true before a production order is handed to the carrier? Include its approval.",
            "Is generating a shipping label enough to dispatch an order?",
            "Find the approved production dispatch rule and the record that authorized it.",
            "Which decision replaced dispatch-on-label, and where is its approval recorded?",
            "Show the fulfillment operations approval for the dispatch prerequisites."
        ],
    },
]


def record_name(raw):
    obj = json.loads(raw)
    if "approved" in obj:
        return obj["record_id"]
    return obj["source_id"]


def encode(record):
    return json.dumps(record, ensure_ascii=False, indent=2)


def main():
    try:
        k = int(sys.argv[1]) if len(sys.argv) > 1 else 2
        if k < 2:
            raise ValueError("k must be at least 2 because each answer requires two records")
    except ValueError as exc:
        raise SystemExit(f"Invalid k: {exc}")

    total = 0
    passed = 0
    with tempfile.TemporaryDirectory(prefix="memlite-blind-") as folder:
        search = Memory(
            user_id="blind-multirecord",
            db_path=str(Path(folder) / "search.sqlite"),
            embedding_provider="fastembed",
        )
        all_records = []
        for case in CASES:
            all_records.extend(case["records"])
        # Deliberately interleave records so the approval is not always adjacent
        # to its decision in ingestion order.
        ordered = all_records[::2] + all_records[1::2]
        for record in ordered:
            search.add(encode(record))

        print(f"Records: {len(all_records)} | Scenarios: {len(CASES)} | k={k}")
        print("-" * 72)
        for case in CASES:
            required = {case["decision"], case["approval"]}
            print(f"\n[{case['project']}]")
            for index, question in enumerate(case["questions"], start=1):
                results = search.search(question, k=64, reinforce_hebbian=False)["memories"]
                ranking = [record_name(item) for item in results]
                top = ranking[:k]
                ok = required.issubset(set(top))
                passed += int(ok)
                total += 1
                ranks = {
                    key: ranking.index(key) + 1 if key in ranking else None
                    for key in sorted(required)
                }
                print(
                    f"{'PASS' if ok else 'FAIL'} Q{index} "
                    f"ranks={ranks} top{k}={top}"
                )

        print("\n" + "-" * 72)
        print(f"Retrieval: {passed}/{total} questions returned BOTH required records in top {k}")

        update = Memory(
            user_id="blind-multirecord-update",
            db_path=str(Path(folder) / "update.sqlite"),
            embedding_provider="fastembed",
        )
        for record in ordered:
            update.add(encode(record), update_existing=True)
        active = {record_name(item.content) for item in update.get_all()}
        expected = {record_name(encode(record)) for record in all_records}
        missing = sorted(expected - active)
        print(f"update_existing: {len(active & expected)}/{len(expected)} unique records remain active")
        if missing:
            print("Missing records:", missing)

        print("\nNote: this is a synthetic retrieval stress test, not a proof of production reliability.")
        return 0 if passed == total and not missing else 1


if __name__ == "__main__":
    raise SystemExit(main())
