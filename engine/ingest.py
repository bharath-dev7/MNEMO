"""
CLI Tool for ingesting memories into LOCMEM V1.
Usage:
    python -m engine.ingest --text "My primary programming language is Python."
    python -m engine.ingest --file path/to/memories.json
"""

import sys
import json
import argparse
from pathlib import Path
from engine.manager import MemoryManager
from bemchmarkV0.baseline.embedder import get_default_embedder

def main():
    parser = argparse.ArgumentParser(description="Ingest memory into LOCMEM V1")
    parser.add_argument("--text", type=str, help="Single utterance or text to ingest")
    parser.add_argument("--file", type=str, help="JSON file containing list of memories to ingest")
    parser.add_argument("--category", type=str, default=None, help="Optional category tag")
    parser.add_argument("--fact-key", type=str, default=None, help="Optional entity/fact key")
    args = parser.parse_args()

    embedder = get_default_embedder()
    manager = MemoryManager(embedder=embedder)

    if args.text:
        mem = manager.ingest(
            content=args.text,
            declared_category=args.category,
            fact_key=args.fact_key
        )
        print(f"Ingested Memory: {mem.id}")
        print(f"  Status: {mem.status}")
        print(f"  Type: {mem.memory_type}")
        print(f"  Confidence: {mem.confidence:.2f}")
        print(f"  Importance: {mem.importance:.2f}")
        print(f"  Reason: {mem.metadata.get('gate_reason')}")

    elif args.file:
        file_path = Path(args.file)
        if not file_path.exists():
            print(f"File not found: {file_path}")
            sys.exit(1)
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        count = 0
        for item in data:
            manager.ingest(
                content=item["content"],
                timestamp=item.get("timestamp"),
                record_id=item.get("id"),
                declared_category=item.get("category"),
                fact_key=item.get("fact_key"),
                explicit_supersedes_id=item.get("supersedes_id"),
                explicit_expires_at=item.get("expires_at"),
                explicit_conflicts_with_id=item.get("conflicts_with_id"),
                session_id=item.get("session_id")
            )
            count += 1
        print(f"Successfully ingested {count} memories from {file_path}")
        print("Status Counts:", manager.get_status_counts())
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
