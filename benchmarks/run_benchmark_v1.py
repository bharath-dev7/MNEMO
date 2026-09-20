"""
Master Benchmark Execution Script for Local Memory Engine V1 (LOCMEM V1).
Runs the full 120-probe benchmark, compiles the V1 scorecard, computes deltas
against Baseline V0, and runs the full ablation suite.

Usage:
    python run_benchmark_v1.py
    python run_benchmark_v1.py --skip-ablations
"""

import sys
import argparse
from pathlib import Path

# Add root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from benchmarkV1.runner import run_v1_benchmark
from benchmarkV1.reporter import compile_v1_scorecard, compile_comparison_report
from benchmarkV1.ablate import run_all_ablations

def main():
    parser = argparse.ArgumentParser(description="Run LOCMEM V1 Benchmark Suite")
    parser.add_argument("--skip-ablations", action="store_true", help="Skip running the ablation suite")
    parser.add_argument("--top-k", type=int, default=5, help="Top-K candidates to consider")
    parser.add_argument("--no-progress", action="store_true", help="Disable progress bars")
    args = parser.parse_args()

    show_progress = not args.no_progress

    print("=" * 60)
    print("      LOCMEM V1: Local Memory Engine Evaluation Suite      ")
    print("=" * 60)

    # 1. Run V1 Benchmark
    print("\n[Phase 1/3] Executing LOCMEM V1 on 120 Ground-Truth Probes...")
    v1_report = run_v1_benchmark(top_k=args.top_k, show_progress=show_progress)

    # 2. Compile Scorecards and Comparison Report
    print("\n[Phase 2/3] Compiling V1 Scorecard & V0 vs V1 Comparison Report...")
    compile_v1_scorecard(v1_report)
    compile_comparison_report(v1_report)

    # 3. Run Ablations
    if not args.skip_ablations:
        print("\n[Phase 3/3] Running Feature Ablation Experiments (6 Conditions)...")
        run_all_ablations(show_progress=show_progress)
    else:
        print("\n[Phase 3/3] Skipping Ablation Experiments as requested.")

    # 4. Display Executive Summary
    s = v1_report["summary"]
    print("\n" + "=" * 60)
    print("               LOCMEM V1 BENCHMARK SUMMARY                 ")
    print("=" * 60)
    print(f"Overall Answer Accuracy:        {s['overall_answer_correctness']*100:.1f}%")
    print(f"Overall Recall@K:               {s['overall_recall_at_k']*100:.1f}%")
    print(f"Overall Precision@K:            {s['overall_precision_at_k']*100:.1f}%")
    print(f"Outdated Memory Rate:           {s['overall_outdated_rate']*100:.1f}%")
    print(f"Contradiction Injection Rate:   {s['contradiction_injected_rate']*100:.1f}%")
    print(f"Irrelevant Memory Rate:         {s['overall_irrelevant_rate']*100:.1f}%")
    print(f"Avg Total Context Tokens:       {s['avg_total_context_tokens']:.0f} tokens/query")
    print(f"Avg Retrieval Latency:          {s['avg_retrieval_latency_ms']:.2f} ms")
    print("=" * 60)
    print("Reports Generated:")
    print("  - reports/v1_scorecard.json")
    print("  - reports/v1_scorecard.md")
    print("  - reports/comparison_v0_v1.md")
    if not args.skip_ablations:
        print("  - reports/ablation_results.md")
    print("=" * 60)

if __name__ == "__main__":
    main()
