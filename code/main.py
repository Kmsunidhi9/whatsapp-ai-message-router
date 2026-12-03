from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

from config import OUTPUT_PATH
from data_loader import Dataset
from retriever import Retriever
from router import route_message


def write_output(path: Path, rows: list[dict]) -> None:
    fieldnames = [
        "message_id",
        "action",
        "message_type",
        "reason",
        "confidence",
        "evidence_message_ids",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Route WhatsApp messages")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Path to dataset directory (default: ../dataset)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_PATH,
        help="Output CSV path (default: dataset/output.csv)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Process only first N messages (0 = all)",
    )
    parser.add_argument(
        "--message-id",
        action="append",
        dest="message_ids",
        help="Process specific message_id(s) only; repeatable",
    )
    args = parser.parse_args()

    ds = Dataset.load(args.dataset)
    retriever = Retriever(ds)

    messages = ds.messages
    if args.message_ids:
        wanted = set(args.message_ids)
        messages = [m for m in messages if m["message_id"] in wanted]
    elif args.limit > 0:
        messages = messages[: args.limit]

    total = len(messages)
    print(f"Routing {total} message(s)...")

    results: list[dict] = []
    start = time.time()
    for i, msg in enumerate(messages, 1):
        mid = msg["message_id"]
        print(f"[{i}/{total}] {mid} ...", flush=True)
        try:
            result = route_message(ds, retriever, msg)
        except Exception as exc:
            print(f"  Warning: failed ({exc}), using fallback", flush=True)
            result = type(
                "R",
                (),
                {
                    "message_id": mid,
                    "action": "digest",
                    "message_type": "unknown",
                    "reason": f"Routing error: {exc}",
                    "confidence": 0.5,
                    "evidence_message_ids": "none",
                },
            )()

        results.append(
            {
                "message_id": result.message_id,
                "action": result.action,
                "message_type": result.message_type,
                "reason": result.reason,
                "confidence": result.confidence,
                "evidence_message_ids": result.evidence_message_ids,
            }
        )

    write_output(args.output, results)
    elapsed = time.time() - start
    print(f"Wrote {len(results)} rows to {args.output} in {elapsed:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
