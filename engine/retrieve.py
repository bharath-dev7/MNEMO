"""
CLI Tool for retrieving memories and inspecting provenance in LOCMEM V1.
Usage:
    python -m engine.retrieve --query "What is my primary programming language?"
"""

import argparse
from engine.manager import MemoryManager
from bemchmarkV0.baseline.embedder import get_default_embedder

def main():
    parser = argparse.ArgumentParser(description="Query LOCMEM V1 Memory Engine")
    parser.add_argument("--query", type=str, required=True, help="User question or retrieval query")
    parser.add_argument("--top-k", type=int, default=5, help="Candidate top-k limit")
    args = parser.parse_args()

    embedder = get_default_embedder()
    manager = MemoryManager(embedder=embedder)

    res = manager.retrieve(args.query, top_k=args.top_k)

    print(f"\n--- LOCMEM V1 Retrieval Result ---")
    print(f"Query: {res.query}")
    print(f"Query Type: {res.query_type.value}")
    print(f"No Memory Required: {res.is_no_memory_required}")
    print(f"Latency: {res.latency_ms:.2f} ms")
    print(f"\nRecalled Memories ({len(res.memories)}):")

    if not res.memories:
        print("  (No relevant active memories recalled)")

    for i, mem in enumerate(res.memories, 1):
        print(f"\n[{i}] ID: {mem.id} | Status: {mem.status.value} | Type: {mem.memory_type.value}")
        print(f"    Content: {mem.content}")
        print(f"    Created: {mem.created_at} | Valid Until: {mem.valid_until}")
        if mem.supersedes:
            print(f"    Supersedes: {mem.supersedes}")
        if mem.conflicts_with:
            print(f"    Conflicts With: {mem.conflicts_with}")

    print("\n--- Provenance Breakdown ---")
    for prov in res.provenance:
        print(f"- Memory {prov.memory_id}: Rank {prov.retrieval_rank} | Final Score: {prov.final_score:.4f} (Sim: {prov.similarity_score:.4f})")
        print(f"  Breakdown: {prov.breakdown}")

if __name__ == "__main__":
    main()
