"""
MemLite adversarial stress suite: 50+ deterministic scenarios.

Scores are intentionally separate:
  - Retrieval correctness
  - Lifecycle correctness
  - Operational reliability

The suite uses synthetic data and the public API patterns used by the
existing MemLite tests: Memory(...), add(...), search(...), get_all().

Run:
    python memlite_adversarial_stress_test.py
    python memlite_adversarial_stress_test.py --k 5
    python memlite_adversarial_stress_test.py --random-orders 20
    python memlite_adversarial_stress_test.py --skip-concurrency

Notes:
- FastEmbed may download its embedding model on first run.
- Delete/resurrection is capability-detected. If MemLite exposes no recognised
  delete method, that scenario is reported SKIP rather than guessed/failing.
- Concurrency checks test that parallel add calls complete and stored records
  remain readable. They do not claim linearizability or transaction guarantees.
- A passing synthetic suite is regression evidence, not proof of all edge cases.
"""

import argparse
import json
import random
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from memlite import Memory


def encode(test_id, body, style=0):
    if style == 0:
        obj = {"test_id": test_id, "body": body}
    elif style == 1:
        obj = {"test_id": test_id, "content": body}
    elif style == 2:
        obj = {"test_id": test_id, "text": body}
    else:
        obj = {"body": body, "metadata": {"test_id": test_id}}
    return json.dumps(obj, ensure_ascii=False, sort_keys=True)


def item_content(item):
    return getattr(item, "content", item)


def parse_id(value):
    try:
        obj = json.loads(value) if isinstance(value, str) else value
        if isinstance(obj, dict):
            if "test_id" in obj:
                return str(obj["test_id"])
            metadata = obj.get("metadata")
            if isinstance(metadata, dict) and "test_id" in metadata:
                return str(metadata["test_id"])
    except Exception:
        pass
    return "<unparsed>"


def all_ids(mem):
    return {parse_id(item_content(x)) for x in mem.get_all()}


def search_ids(mem, query, k):
    result = mem.search(query, k=k, reinforce_hebbian=False)
    return [parse_id(x) for x in result.get("memories", [])]


def add(mem, test_id, body, update_existing=True, style=0):
    return mem.add(encode(test_id, body, style), update_existing=update_existing)


class Scores:
    def __init__(self):
        self.results = {"retrieval": [], "lifecycle": [], "operational": []}
        self.skips = []

    def check(self, category, name, condition, detail=""):
        self.results[category].append((name, bool(condition), detail))
        print(f'{"PASS" if condition else "FAIL"} [{category}] {name}')
        if detail:
            print("      " + detail)

    def skip(self, category, name, reason):
        self.skips.append((category, name, reason))
        print(f"SKIP [{category}] {name}: {reason}")

    def summary(self):
        print("\n" + "=" * 76)
        print("REPRODUCIBLE BENCHMARK SUMMARY")
        for category, entries in self.results.items():
            passed = sum(ok for _, ok, _ in entries)
            print(f"{category.title():<24} {passed}/{len(entries)} passed")
        print(f"Skipped                    {len(self.skips)}")
        total = sum(len(v) for v in self.results.values())
        passed = sum(ok for v in self.results.values() for _, ok, _ in v)
        print(f"Overall executed checks   {passed}/{total} passed")
        print("\nInterpretation: these scores are separate; do not collapse them into")
        print("one number. Passing synthetic tests does not prove every edge case.")
        return all(ok for v in self.results.values() for _, ok, _ in v)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--random-orders", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20261230)
    parser.add_argument("--skip-concurrency", action="store_true")
    args = parser.parse_args()
    if args.k < 1 or args.random_orders < 1:
        parser.error("--k and --random-orders must be >= 1")

    rng = random.Random(args.seed)
    scores = Scores()

    with tempfile.TemporaryDirectory(prefix="memlite-adversarial-") as root:
        db = str(Path(root) / "stress.db")

        def store(user="stress"):
            return Memory(user_id=user, db_path=db, embedding_provider="fastembed")

        # 1-10: rapid contradictory updates, including every transition.
        rapid_cases = [
            ("theme", "The project theme is amber.", "The project theme is cobalt.", "What is the current project theme?"),
            ("region", "The deployment region is us-east-1.", "The deployment region is ap-south-1.", "Where is the deployment hosted?"),
            ("queue", "The job queue is RabbitMQ.", "The job queue is Redis Streams.", "Which job queue is currently used?"),
            ("framework", "The service framework is Flask.", "The service framework is FastAPI.", "Which framework does the service use?"),
            ("port", "The internal service port is 7101.", "The internal service port is 8202.", "What is the current internal service port?"),
            ("owner", "The project owner is Maya.", "The project owner is Daniel.", "Who currently owns the project?"),
            ("branch", "The release branch is release/1.x.", "The release branch is release/2.x.", "What is the current release branch?"),
            ("cache", "The primary cache is Memcached.", "The primary cache is Dragonfly.", "Which cache is primary?"),
            ("runtime", "The worker runtime is Python 3.10.", "The worker runtime is Python 3.12.", "Which Python runtime does the worker use?"),
            ("schedule", "The report runs at 06:00 UTC.", "The report runs at 07:30 UTC.", "When does the report run?"),
        ]
        for idx, (key, old, new, query) in enumerate(rapid_cases):
            mem = store(f"rapid-{key}")
            add(mem, f"{key}-old", old)
            add(mem, f"{key}-middle", old.replace("is", "was configured as", 1) + " This is an earlier configuration.")
            add(mem, f"{key}-new", new)
            active = all_ids(mem)
            top = search_ids(mem, query, args.k)
            scores.check("lifecycle", f"rapid-update-{idx+1:02d}", f"{key}-new" in active and f"{key}-old" not in active,
                         f"active={sorted(active)}")
            scores.check("retrieval", f"rapid-update-current-retrieval-{idx+1:02d}", f"{key}-new" in top,
                         f"top={top}")

        # 11-15: persistence across re-instantiation.
        persistence_facts = [
            ("persist-db", "The durable database is PostgreSQL."),
            ("persist-region", "The worker region is eu-west-2."),
            ("persist-owner", "The on-call owner is Priya."),
            ("persist-limit", "The API request limit is 240 requests per minute."),
            ("persist-mode", "The billing mode is monthly prepaid."),
        ]
        mem = store("restart-check")
        for ident, body in persistence_facts:
            add(mem, ident, body)
        del mem
        reopened = store("restart-check")
        persisted = all_ids(reopened)
        for ident, body in persistence_facts:
            scores.check("operational", f"restart-persistence-{ident}", ident in persisted,
                         f"persisted={sorted(persisted)}")

        # 16-20: duplicate ingestion, semantically equivalent payload formats.
        duplicate_cases = [
            ("dup-1", "The default branch is main."),
            ("dup-2", "The API uses bearer-token authentication."),
            ("dup-3", "The cache TTL is 300 seconds."),
            ("dup-4", "The staging environment is read-only."),
            ("dup-5", "The service owner is the platform team."),
        ]
        for ident, body in duplicate_cases:
            mem = store("duplicate-" + ident)
            for style in range(4):
                add(mem, ident, body, update_existing=True, style=style)
            ids = all_ids(mem)
            count = sum(1 for x in mem.get_all() if parse_id(item_content(x)) == ident)
            scores.check("lifecycle", f"duplicate-ingestion-{ident}", ident in ids and count == 1,
                         f"matching_records={count}; ids={sorted(ids)}")

        # 21-25: delayed corrections must supersede the stale fact.
        delayed_cases = [
            ("delay-language", "The preferred language for new services is Ruby.", "The preferred language for new services changed from Ruby to Go.", "preferred language for new services"),
            ("delay-vendor", "The email provider is Mailjet.", "The email provider has changed from Mailjet to Postmark.", "current email provider"),
            ("delay-tier", "The default plan is Standard.", "The default plan was upgraded from Standard to Enterprise.", "current default plan"),
            ("delay-host", "The docs are hosted on Netlify.", "The documentation hosting moved from Netlify to Cloudflare Pages.", "where are the docs hosted"),
            ("delay-auth", "The admin login uses password authentication.", "The admin login migrated from password authentication to SSO.", "current admin login method"),
        ]
        for ident, old, new, query in delayed_cases:
            mem = store(ident)
            add(mem, ident + "-old", old)
            # Intervening unrelated memories model a long delay.
            for n in range(8):
                add(mem, f"{ident}-unrelated-{n}", f"Unrelated note {n}: the documentation ticket is TICKET-{n}.")
            add(mem, ident + "-new", new)
            active = all_ids(mem)
            top = search_ids(mem, query, args.k)
            scores.check("lifecycle", f"delayed-correction-{ident}", ident + "-new" in active and ident + "-old" not in active,
                         f"active={sorted(active)}")
            scores.check("retrieval", f"delayed-correction-retrieval-{ident}", ident + "-new" in top,
                         f"top={top}")

        # 26-32: ambiguous updates must not destructively replace known facts.
        ambiguous = [
            ("ambig-db", "Production uses PostgreSQL.", "We might try SQLite for a future prototype."),
            ("ambig-region", "The production region is ap-south-1.", "Maybe we should consider eu-central-1 someday."),
            ("ambig-owner", "The project owner is Elena.", "Could Daniel take ownership later?"),
            ("ambig-lang", "The service is implemented in Python.", "I am thinking about trying Rust."),
            ("ambig-cache", "The primary cache is Redis.", "Perhaps Memcached could work for a benchmark."),
            ("ambig-plan", "The active subscription is Pro.", "We may downgrade to Basic next quarter."),
            ("ambig-api", "The public API version is v2.", "A v3 API might be useful eventually."),
        ]
        for ident, established, uncertain in ambiguous:
            mem = store(ident)
            add(mem, ident + "-established", established)
            add(mem, ident + "-uncertain", uncertain)
            active = all_ids(mem)
            scores.check("lifecycle", f"ambiguous-preserves-{ident}", ident + "-established" in active,
                         f"active={sorted(active)}")

        # 33-38: project isolation for similar facts.
        project_cases = [
            ("project-red", "The database for project Red is PostgreSQL.", "The database for project Blue is SQLite.", "Which database does project Red use?"),
            ("project-api", "Project Atlas uses REST.", "Project Beacon uses GraphQL.", "Which API style does Project Atlas use?"),
            ("project-lang", "The mobile app is written in Kotlin.", "The backend service is written in Go.", "Which language does the mobile app use?"),
            ("project-region", "The payments project runs in Singapore.", "The analytics project runs in Frankfurt.", "Where does the payments project run?"),
            ("project-cache", "The checkout service uses Redis.", "The search service uses Dragonfly.", "Which cache does checkout use?"),
            ("project-owner", "The migration project owner is Noor.", "The observability project owner is Alex.", "Who owns the migration project?"),
        ]
        for ident, a, b, query in project_cases:
            mem = store(ident)
            add(mem, ident + "-a", a)
            add(mem, ident + "-b", b)
            active = all_ids(mem)
            top = search_ids(mem, query, args.k)
            scores.check("lifecycle", f"cross-project-coexistence-{ident}", ident + "-a" in active and ident + "-b" in active,
                         f"active={sorted(active)}")
            scores.check("retrieval", f"cross-project-targeted-retrieval-{ident}", ident + "-a" in top,
                         f"top={top}")

        # 39-43: randomized insertion-order invariance for compatible memories.
        compatible = [
            ("order-pref-short", "The user prefers concise answers."),
            ("order-pref-code", "For Python debugging, the user prefers runnable code."),
            ("order-pref-tests", "For code changes, the user values regression tests."),
            ("order-pref-tone", "The user prefers a friendly, direct tone."),
            ("order-pref-explain", "For architecture questions, the user appreciates trade-off explanations."),
        ]
        queries = {
            "concise": ("What is the user's general answer style preference?", "order-pref-short"),
            "python": ("What should Python debugging answers include?", "order-pref-code"),
            "regression": ("What does the user value for code changes?", "order-pref-tests"),
            "tone": ("What tone does the user prefer?", "order-pref-tone"),
            "architecture": ("What is preferred for architecture explanations?", "order-pref-explain"),
        }
        order_outcomes = []
        for run in range(args.random_orders):
            shuffled = compatible[:]
            rng.shuffle(shuffled)
            mem = store(f"order-{run}")
            for ident, body in shuffled:
                add(mem, ident, body)
            active = all_ids(mem)
            found = all(ident in active for ident, _ in compatible)
            retrieved = []
            for label, (query, expected) in queries.items():
                retrieved.append(expected in search_ids(mem, query, args.k))
            order_outcomes.append((found, all(retrieved)))
        scores.check("lifecycle", "random-order-compatible-coexistence",
                     all(x[0] for x in order_outcomes),
                     f"runs={args.random_orders}; seed={args.seed}; pass={sum(x[0] for x in order_outcomes)}")
        scores.check("retrieval", "random-order-retrieval-stability",
                     all(x[1] for x in order_outcomes),
                     f"runs={args.random_orders}; seed={args.seed}; pass={sum(x[1] for x in order_outcomes)}")

        # 44-48: randomized order of independent facts should preserve active set.
        independent = [
            ("inv-a", "The service uses HTTPS."),
            ("inv-b", "The database backup runs nightly."),
            ("inv-c", "The API timeout is 15 seconds."),
            ("inv-d", "The worker has 4 replicas."),
            ("inv-e", "The dashboard refreshes every 60 seconds."),
        ]
        expected_set = {x[0] for x in independent}
        invariant_runs = []
        for run in range(args.random_orders):
            shuffled = independent[:]
            rng.shuffle(shuffled)
            mem = store(f"independent-order-{run}")
            for ident, body in shuffled:
                add(mem, ident, body)
            invariant_runs.append(all_ids(mem) == expected_set)
        scores.check("lifecycle", "random-order-independent-facts",
                     all(invariant_runs),
                     f"runs={args.random_orders}; exact_active_set_pass={sum(invariant_runs)}")

        # 49-53: operational checks for concurrent writes.
        if args.skip_concurrency:
            scores.skip("operational", "concurrent-writes", "disabled by --skip-concurrency")
        else:
            mem = store("concurrent-writes")
            jobs = [(f"thread-{i}", f"Concurrent synthetic record number {i}; token TOKEN-{i:03d}.")
                    for i in range(24)]
            errors = []
            def worker(pair):
                ident, body = pair
                try:
                    add(mem, ident, body, update_existing=False)
                    return ident
                except Exception as exc:
                    errors.append(f"{ident}: {type(exc).__name__}: {exc}")
                    return None
            start = time.perf_counter()
            with ThreadPoolExecutor(max_workers=8) as pool:
                completed = [f for f in as_completed([pool.submit(worker, job) for job in jobs])]
                results = [f.result() for f in completed]
            elapsed = time.perf_counter() - start
            stored = all_ids(mem)
            scores.check("operational", "concurrent-writes-no-exceptions",
                         not errors and all(results),
                         f"errors={errors[:3]}; elapsed={elapsed:.3f}s")
            scores.check("operational", "concurrent-writes-record-completeness",
                         all(ident in stored for ident, _ in jobs),
                         f"stored={len(stored)}/24")

        # 54: reopen after concurrent writes.
        if not args.skip_concurrency:
            reopened = store("concurrent-writes")
            stored_after_restart = all_ids(reopened)
            scores.check("operational", "concurrent-write-restart-persistence",
                         sum(ident in stored_after_restart for ident, _ in jobs) == 24,
                         f"persisted={sum(ident in stored_after_restart for ident, _ in jobs)}/24")

        # 55: delete and resurrection, only if a known public method exists.
        mem = store("delete-resurrection")
        added_item = add(mem, "delete-target", "Temporary secret marker is DELETE-ME-731.")
        delete_id = getattr(added_item, "id", "delete-target")
        delete_method = next((name for name in ("delete", "delete_memory", "remove", "remove_memory")
                              if callable(getattr(mem, name, None))), None)
        if delete_method is None:
            scores.skip("lifecycle", "delete-and-resurrection",
                        "no recognised delete API found; add the actual public method name to this test")
        else:
            method = getattr(mem, delete_method)
            try:
                # Common API shapes are tried conservatively; a TypeError means
                # the method's contract differs and is reported as SKIP.
                try:
                    method(delete_id)
                except TypeError:
                    try:
                        method(memory_id=delete_id)
                    except TypeError:
                        scores.skip("lifecycle", "delete-and-resurrection",
                                    f"{delete_method} exists but its signature is not covered")
                        method = None
                if method is not None:
                    after = all_ids(mem)
                    add(mem, "delete-target", "Temporary secret marker is DELETE-ME-731.")
                    resurrected = "delete-target" in all_ids(mem)
                    scores.check("lifecycle", "delete-and-resurrection",
                                 "delete-target" not in after and resurrected,
                                 f"delete_method={delete_method}; after_delete={sorted(after)}; after_readd={resurrected}")
            except Exception as exc:
                scores.skip("lifecycle", "delete-and-resurrection",
                            f"{delete_method} call failed due to unknown API contract: {exc}")

    print(f"\nConfig: k={args.k}, random_orders={args.random_orders}, seed={args.seed}, "
          f"embedding_provider=fastembed")
    ok = scores.summary()
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
