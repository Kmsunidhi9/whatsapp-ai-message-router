from __future__ import annotations


def format_message_event(ev: dict[str, str] | None) -> str:
    if not ev:
        return "no event data"
    parts = [
        f"opened={ev.get('message_opened', '?')}",
        f"replied={ev.get('message_replied', '?')}",
        f"dismissed={ev.get('notification_dismissed', '?')}",
        f"muted_after={ev.get('muted_after_message', '?')}",
        f"reported={ev.get('message_reported', '?')}",
    ]
    rt = ev.get("reaction_time_minutes", "").strip()
    if rt:
        parts.append(f"reaction_time_min={rt}")
    return ", ".join(parts)
