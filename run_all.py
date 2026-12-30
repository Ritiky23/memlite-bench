"""Run all MemLite synthetic benchmark suites sequentially and print a summary."""

from __future__ import annotations

import importlib.metadata
import subprocess
import sys
import time
from pathlib import Path

SUITES = [
    ("Reliability (k=2)", ["memlite_reliability_test.py", "2"]),
    ("Lifecycle (7 scenarios)", ["memlite_lifecycle_test.py"]),
    ("Adversarial Stress (66 checks)", ["memlite_adversarial_stress_test.py"]),
    ("Unknown-Domain Eval (mixed formats)", ["memlite_unknown_eval.py"]),
    ("Blind Multi-Record (42 records, 20 Qs)", ["memlite_blind_multirecord_test.py"]),
]


def _pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def main() -> int:
    root = Path(__file__).resolve().parent
    print("MemLite Benchmark Suite Runner")
    print(f"python={sys.version.split()[0]} | memlite={_pkg_version('memlite')} | fastembed={_pkg_version('fastembed')} | networkx={_pkg_version('networkx')}")
    print("=" * 72)

    results = []
    for label, args in SUITES:
        script = root / args[0]
        if not script.is_file():
            print(f"[SKIP] {label}: missing {args[0]}")
            results.append((label, "SKIP", 0.0))
            continue

        print(f"\n>>> Running: {label} ({' '.join(args)})")
        t0 = time.perf_counter()
        proc = subprocess.run([sys.executable, *args], cwd=str(root))
        dt = time.perf_counter() - t0
        status = "PASS" if proc.returncode == 0 else f"EXIT {proc.returncode}"
        results.append((label, status, dt))

    print("\n" + "=" * 72)
    print("SUMMARY")
    for label, status, dt in results:
        print(f"  {status:7s}  {label:42s} ({dt:.1f}s)")
    print("=" * 72)
    print("Note: synthetic benchmarks are regression signals, not universal proof.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
