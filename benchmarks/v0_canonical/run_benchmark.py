"""
One-command entrypoint to run the Memory Benchmark V0.
Usage:
    python bemchmarkV0/run_benchmark.py
    python bemchmarkV0/run_benchmark.py --regenerate-data --top-k 5
"""

import argparse
import sys
from pathlib import Path

# Ensure repo root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bemchmarkV0.config import MEMORIES_FILE, GROUND_TRUTH_PROBES_FILE, DEFAULT_TOP_K
from bemchmarkV0.data.generator import save_generated_data
from bemchmarkV0.harness.runner import run_benchmark
from bemchmarkV0.harness.reporter import save_and_report

def main():
    parser = argparse.ArgumentParser(description="Memory Benchmark V0 Runner")
    parser.add_argument("--regenerate-data", action="store_true", help="Force regenerate synthetic memories and probes")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help=f"Top-K memories to retrieve (default: {DEFAULT_TOP_K})")
    parser.add_argument("--quiet", action="store_true", help="Suppress progress bars")
    args = parser.parse_args()

    # 1. Check or generate dataset
    if args.regenerate_data or not MEMORIES_FILE.exists() or not GROUND_TRUTH_PROBES_FILE.exists():
        print("[1/3] Generating synthetic memory dataset and ground-truth probes...")
        save_generated_data()
    else:
        print(f"[1/3] Using existing synthetic dataset ({MEMORIES_FILE.name}).")

    # 2. Run Benchmark
    print(f"[2/3] Running benchmark against Naive Baseline Memory System (top-K={args.top_k})...")
    report = run_benchmark(top_k=args.top_k, show_progress=not args.quiet)

    # 3. Save Scorecard and Report
    print("[3/3] Compiling baseline scorecard...")
    save_and_report(report)
    print("\nBenchmark completed successfully.")

if __name__ == "__main__":
    main()
