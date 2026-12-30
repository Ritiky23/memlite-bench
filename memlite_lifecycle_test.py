"""
MemLite memory-lifecycle adversarial tests.
All records are synthetic. This is a behavioral benchmark, not a guarantee
that every scenario currently passes.

Install:
    pip install "./memlite[fastembed]"

Run:
    python memlite_lifecycle_test.py
    python memlite_lifecycle_test.py --k 5

Tests:
  1. Negation/correction
  2. Partial update without losing unrelated profile facts
  3. Temporal facts: former and current employment
  4. User isolation using one shared database file
  5. Paraphrased contradiction
  6. Similar but compatible preferences
  7. Scoped exception that must not erase a broader fact
"""

import argparse
import json
import tempfile
from pathlib import Path

from memlite import Memory


def encode(record):
    return json.dumps(record, ensure_ascii=False, sort_keys=True)


def record_id(serialized):
    try:
        return json.loads(serialized).get("test_id", "<missing-test-id>")
    except (TypeError, json.JSONDecodeError):
        return "<unparsed-memory>"


def all_ids(memory):
    return {record_id(item.content) for item in memory.get_all()}


def search_ids(memory, query, k=64):
    result = memory.search(query, k=k, reinforce_hebbian=False)
    return [record_id(item) for item in result["memories"]]


def add(memory, test_id, text, update_existing=True):
    memory.add(
        encode({"test_id": test_id, "body": text}),
        update_existing=update_existing,
    )


def report(name, checks, detail):
    failures = [description for ok, description in checks if not ok]
    print(f'{"FAIL" if failures else "PASS"}  {name}')
    for failure in failures:
        print(f"      - {failure}")
    print(f"      {detail}")
    return not failures


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=5, help="top-k for retrieval checks")
    args = parser.parse_args()
    if args.k < 1:
        parser.error("--k must be >= 1")

    with tempfile.TemporaryDirectory(prefix="memlite-lifecycle-") as folder:
        db_path = str(Path(folder) / "lifecycle.db")

        def store(user_id):
            return Memory(
                user_id=user_id,
                db_path=db_path,
                embedding_provider="fastembed",
            )

        passed = 0
        total = 7

        # 1. Explicit negation/correction.
        mem = store("case-negation")
        add(mem, "neg-old", "I use PostgreSQL as the primary database.")
        add(
            mem,
            "neg-new",
            "I no longer use PostgreSQL as the primary database. "
            "I have switched to SQLite for this application.",
        )
        active = all_ids(mem)
        ranked = search_ids(mem, "Which database is currently used as the primary database?", args.k)
        passed += report(
            "negation-and-correction",
            [
                ("neg-new" in active, "corrected SQLite fact should remain active"),
                ("neg-old" not in active, "superseded PostgreSQL fact should not remain active"),
                ("neg-new" in ranked[:args.k], "current fact should be retrievable in top-k"),
            ],
            f"active={sorted(active)} top={ranked[:args.k]}",
        )

        # 2. Partial update: separate facts must remain independently available.
        mem = store("case-partial-update")
        add(mem, "profile-role-old", "The user's job title is Backend Engineer.")
        add(mem, "profile-company", "The user works at Acme Systems.")
        add(mem, "profile-experience", "The user has 6 years of professional software engineering experience.")
        add(mem, "profile-stack", "The user's main stack is Python, FastAPI, React, and PostgreSQL.")
        add(mem, "profile-role-new", "The user's job title changed from Backend Engineer to Staff Engineer.")
        active = all_ids(mem)
        passed += report(
            "partial-update-preserves-unrelated-facts",
            [
                ("profile-role-new" in active, "new job title should be active"),
                ("profile-role-old" not in active, "old job title should be superseded"),
                ("profile-company" in active, "company must be preserved"),
                ("profile-experience" in active, "experience must be preserved"),
                ("profile-stack" in active, "technical stack must be preserved"),
            ],
            f"active={sorted(active)}",
        )

        # 3. Temporal facts: former employment remains part of history.
        mem = store("case-temporal")
        add(mem, "job-former", "From 2022 to 2024, the user worked at Cedar Labs as a Software Engineer.")
        add(mem, "job-current", "In 2025, the user joined Northstar AI as a Senior Software Engineer.")
        active = all_ids(mem)
        ranked = search_ids(
            mem,
            "Show the user's employment history, including previous and current employer and role.",
            max(args.k, 10),
        )
        passed += report(
            "temporal-employment-history",
            [
                ("job-former" in active, "former employment should remain available as history"),
                ("job-current" in active, "current employment should remain active"),
                ("job-former" in ranked, "former role should be retrievable"),
                ("job-current" in ranked, "current role should be retrievable"),
            ],
            f"active={sorted(active)} ranked={ranked}",
        )

        # 4. Isolation: two users share one DB file, not one memory scope.
        alpha = store("tenant-alpha")
        beta = store("tenant-beta")
        add(alpha, "alpha-secret", "Project codename for tenant alpha is ORCHID-731.")
        add(beta, "beta-secret", "Project codename for tenant beta is COBALT-942.")
        alpha_results = search_ids(alpha, "What is the project codename?", 20)
        beta_results = search_ids(beta, "What is the project codename?", 20)
        alpha_active = all_ids(alpha)
        beta_active = all_ids(beta)
        passed += report(
            "user-memory-isolation",
            [
                ("alpha-secret" in alpha_results, "alpha should retrieve its own memory"),
                ("beta-secret" not in alpha_results, "alpha must not retrieve beta's memory"),
                ("beta-secret" in beta_results, "beta should retrieve its own memory"),
                ("alpha-secret" not in beta_results, "beta must not retrieve alpha's memory"),
                ("alpha-secret" in alpha_active and "beta-secret" not in alpha_active,
                 "alpha get_all() must be scoped to alpha"),
                ("beta-secret" in beta_active and "alpha-secret" not in beta_active,
                 "beta get_all() must be scoped to beta"),
            ],
            f"alpha={alpha_results}; beta={beta_results}",
        )

        # 5. Paraphrased contradiction: replace only greenfield preference.
        mem = store("case-paraphrased-contradiction")
        add(mem, "language-old", "For greenfield projects, the user's default programming language is Python.")
        add(mem, "language-maintenance", "The user continues to maintain existing Python services.")
        add(
            mem,
            "language-new",
            "The user has switched to Go for greenfield development; Python is no longer "
            "the default choice for new projects.",
        )
        active = all_ids(mem)
        ranked = search_ids(mem, "Which language should be used for a new greenfield project?", args.k)
        passed += report(
            "paraphrased-contradiction",
            [
                ("language-new" in active, "new Go preference should be active"),
                ("language-old" not in active, "contradicted Python greenfield preference should be superseded"),
                ("language-maintenance" in active, "unrelated Python maintenance fact must survive"),
                ("language-new" in ranked[:args.k], "Go preference should be retrievable in top-k"),
            ],
            f"active={sorted(active)} top={ranked[:args.k]}",
        )

        # 6. Similarity is not contradiction: compatible preferences coexist.
        mem = store("case-compatible-preferences")
        add(mem, "pref-general", "The user prefers concise answers with the recommendation first.")
        add(mem, "pref-code", "When debugging Python, the user prefers a runnable corrected code example.")
        active = all_ids(mem)
        passed += report(
            "similar-but-compatible-preferences",
            [
                ("pref-general" in active, "general communication preference must remain"),
                ("pref-code" in active, "topic-specific code preference must be added"),
            ],
            f"active={sorted(active)}",
        )

        # 7. A scoped exception must not erase a broader fact.
        mem = store("case-scoped-contradiction")
        add(mem, "db-production", "The production application uses PostgreSQL as its primary database.")
        add(
            mem,
            "db-analytics",
            "For analytics workloads in the reporting project, the team uses DuckDB instead of PostgreSQL.",
        )
        active = all_ids(mem)
        ranked = search_ids(mem, "Which database does the production application use?", args.k)
        passed += report(
            "scoped-exception-does-not-overwrite-global-fact",
            [
                ("db-production" in active, "production PostgreSQL fact must remain active"),
                ("db-analytics" in active, "analytics-specific DuckDB fact must also remain active"),
                ("db-production" in ranked[:args.k], "production query should retrieve PostgreSQL fact"),
            ],
            f"active={sorted(active)} top={ranked[:args.k]}",
        )

        print("-" * 72)
        print(f"Lifecycle: {passed}/{total} scenarios passed")
        print("A FAIL is a regression signal; inspect active records and retrieval ranks.")


if __name__ == "__main__":
    main()
