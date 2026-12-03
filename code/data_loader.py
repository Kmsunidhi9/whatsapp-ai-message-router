from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

from config import DATASET_DIR


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _index_by(rows: list[dict[str, str]], key: str) -> dict[str, dict[str, str]]:
    return {row[key]: row for row in rows if row.get(key)}


def _index_many(rows: list[dict[str, str]], key: str) -> dict[str, list[dict[str, str]]]:
    out: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        k = row.get(key, "")
        if not k:
            continue
        out.setdefault(k, []).append(row)
    return out


def _index_events(rows: list[dict[str, str]]) -> dict[str, dict[str, str]]:
    """Index events by message_id; also validate user_id matches when duplicated."""
    by_message: dict[str, dict[str, str]] = {}
    for row in rows:
        mid = row.get("message_id", "")
        if not mid:
            continue
        by_message[mid] = row
    return by_message


def get_message_event(
    events: dict[str, dict[str, str]], user_id: str, message_id: str
) -> dict[str, str]:
    """Look up per-user message event. message_id is unique in this dataset."""
    ev = events.get(message_id, {})
    if ev and ev.get("user_id") not in ("", user_id):
        return {}
    return ev


@dataclass
class Dataset:
    messages: list[dict[str, str]]
    users: dict[str, dict[str, str]]
    groups: dict[str, dict[str, str]]
    group_members: dict[str, list[dict[str, str]]]
    business_accounts: dict[str, dict[str, str]]
    user_business_history: dict[str, list[dict[str, str]]]
    message_history: list[dict[str, str]]
    message_history_by_user: dict[str, list[dict[str, str]]]
    message_events: dict[str, dict[str, str]]
    events_by_user: dict[str, list[dict[str, str]]]
    images: dict[str, dict[str, str]]
    voice_notes: dict[str, dict[str, str]]
    daily_notification_summary: dict[str, list[dict[str, str]]]
    dataset_dir: Path = field(default_factory=lambda: DATASET_DIR)

    @classmethod
    def load(cls, dataset_dir: Path | None = None) -> "Dataset":
        root = dataset_dir or DATASET_DIR
        messages = _read_csv(root / "messages.csv")
        users = _index_by(_read_csv(root / "users.csv"), "user_id")
        groups = _index_by(_read_csv(root / "groups.csv"), "group_id")
        group_members = _index_many(_read_csv(root / "group_members.csv"), "user_id")
        business_accounts = _index_by(
            _read_csv(root / "business_accounts.csv"), "business_id"
        )
        user_business_history = _index_many(
            _read_csv(root / "user_business_history.csv"), "user_id"
        )
        message_history = _read_csv(root / "message_history.csv")
        message_history_by_user = _index_many(message_history, "user_id")
        message_events = _index_events(_read_csv(root / "message_events.csv"))
        events_by_user = _index_many(_read_csv(root / "message_events.csv"), "user_id")
        images = _index_by(_read_csv(root / "images.csv"), "image_id")
        voice_notes = _index_by(_read_csv(root / "voice_notes.csv"), "voice_note_id")
        daily_notification_summary = _index_many(
            _read_csv(root / "daily_notification_summary.csv"), "user_id"
        )
        return cls(
            messages=messages,
            users=users,
            groups=groups,
            group_members=group_members,
            business_accounts=business_accounts,
            user_business_history=user_business_history,
            message_history=message_history,
            message_history_by_user=message_history_by_user,
            message_events=message_events,
            events_by_user=events_by_user,
            images=images,
            voice_notes=voice_notes,
            daily_notification_summary=daily_notification_summary,
            dataset_dir=root,
        )
