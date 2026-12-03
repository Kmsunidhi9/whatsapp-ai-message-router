from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

from config import DATASET_DIR
from data_loader import Dataset
from retriever import Retriever
from router import route_message


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=DATASET_DIR)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    sample_path = args.dataset / "sample_messages.csv"
    samples = list(csv.DictReader(sample_path.open(encoding="utf-8")))
    if args.limit:
        samples = samples[: args.limit]

    ds = Dataset.load(args.dataset)
    retriever = Retriever(ds)

    action_match = 0
    type_match = 0
    action_dist: Counter = Counter()
    expected_action: Counter = Counter()

    for row in samples:
        msg = {k: row[k] for k in row if k not in ("action", "message_type", "reason", "confidence", "evidence_message_ids")}
        expected_action[row["action"]] += 1
        result = route_message(ds, retriever, msg)
        action_dist[result.action] += 1
        if result.action == row["action"]:
            action_match += 1
        if result.message_type == row["message_type"]:
            type_match += 1
        mark_a = "OK" if result.action == row["action"] else "MISS"
        mark_t = "OK" if result.message_type == row["message_type"] else "MISS"
        print(
            f"{row['message_id']}: action {result.action} (exp {row['action']}) [{mark_a}] | "
            f"type {result.message_type} (exp {row['message_type']}) [{mark_t}]"
        )

    n = len(samples)
    print(f"\nAction accuracy: {action_match}/{n} ({100*action_match/n:.1f}%)")
    print(f"Type accuracy:   {type_match}/{n} ({100*type_match/n:.1f}%)")
    print(f"Predicted actions: {dict(action_dist)}")
    print(f"Expected actions:  {dict(expected_action)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
