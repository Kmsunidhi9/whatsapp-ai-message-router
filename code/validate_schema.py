"""Validate that code-referenced CSV columns exist in the dataset."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

from config import DATASET_DIR

# Columns explicitly read via .get("column") in application code (not via _fmt_row dump).
EXPLICIT_COLUMNS: dict[str, set[str]] = {
    "messages.csv": {
        "message_id", "user_id", "conversation_type", "group_id", "business_id",
        "sender_user_id", "created_at", "message_text", "media_type", "media_id", "forwarded_count",
    },
    "message_history.csv": {
        "message_id", "user_id", "conversation_type", "group_id", "business_id",
        "sender_user_id", "created_at", "message_text", "media_type", "media_id", "forwarded_count",
    },
    "message_events.csv": {
        "user_id", "message_id", "message_opened", "message_replied", "reaction_time_minutes",
        "notification_dismissed", "muted_after_message", "message_reported",
    },
    "daily_notification_summary.csv": {
        "user_id", "date", "notifications_sent", "notifications_dismissed",
    },
    "images.csv": {"image_id", "file_path"},
    "voice_notes.csv": {"voice_note_id", "file_path"},
    "group_members.csv": {"group_id", "user_id"},
    "user_business_history.csv": {"user_id", "business_id"},
}


def validate_dataset(dataset_dir: Path | None = None) -> list[str]:
    root = dataset_dir or DATASET_DIR
    errors: list[str] = []
    for filename, expected_cols in EXPLICIT_COLUMNS.items():
        path = root / filename
        if not path.is_file():
            errors.append(f"Missing file: {path}")
            continue
        with path.open(newline="", encoding="utf-8") as f:
            actual = set(next(csv.reader(f)))
        missing = expected_cols - actual
        if missing:
            errors.append(f"{filename}: code references missing columns {sorted(missing)}")
    return errors


def main() -> int:
    errors = validate_dataset()
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1
    print("All explicitly referenced CSV columns exist.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
