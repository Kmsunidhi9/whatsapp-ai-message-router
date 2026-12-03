from __future__ import annotations

from data_loader import Dataset, get_message_event
from event_format import format_message_event


def _fmt_row(label: str, row: dict[str, str] | None) -> str:
    if not row:
        return f"{label}: (none)"
    parts = [f"{k}={v}" for k, v in row.items() if v]
    return f"{label}: " + ", ".join(parts)


def _group_membership(ds: Dataset, user_id: str, group_id: str) -> dict[str, str] | None:
    for gm in ds.group_members.get(user_id, []):
        if gm.get("group_id") == group_id:
            return gm
    return None


def _business_history(ds: Dataset, user_id: str, business_id: str) -> dict[str, str] | None:
    for row in ds.user_business_history.get(user_id, []):
        if row.get("business_id") == business_id:
            return row
    return None


def _recent_notification_load(ds: Dataset, user_id: str) -> str:
    rows = ds.daily_notification_summary.get(user_id, [])
    if not rows:
        return "Recent notification load: unknown"
    recent = sorted(rows, key=lambda r: r.get("date", ""), reverse=True)[:3]
    bits = []
    for r in recent:
        sent = r.get("notifications_sent", "0")
        dismissed = r.get("notifications_dismissed", "0")
        bits.append(f"{r.get('date')}: sent={sent}, dismissed={dismissed}")
    return "Recent notification load: " + "; ".join(bits)


def build_context(ds: Dataset, msg: dict[str, str], media_description: str = "") -> str:
    user_id = msg["user_id"]
    sections: list[str] = []

    sections.append("=== INCOMING MESSAGE ===")
    sections.append(_fmt_row("message", msg))
    if media_description:
        sections.append(f"Media analysis: {media_description}")

    sections.append("\n=== RECEIVING USER ===")
    sections.append(_fmt_row("user", ds.users.get(user_id)))
    sections.append(_recent_notification_load(ds, user_id))

    conv = msg.get("conversation_type", "")
    group_id = msg.get("group_id", "")
    business_id = msg.get("business_id", "")
    sender_id = msg.get("sender_user_id", "")

    if conv == "group" and group_id:
        sections.append("\n=== GROUP ===")
        sections.append(_fmt_row("group", ds.groups.get(group_id)))
        sections.append(_fmt_row("membership", _group_membership(ds, user_id, group_id)))

    if conv == "business" and business_id:
        sections.append("\n=== BUSINESS SENDER ===")
        sections.append(_fmt_row("business", ds.business_accounts.get(business_id)))
        sections.append(
            _fmt_row("user_business_history", _business_history(ds, user_id, business_id))
        )

    if sender_id:
        sections.append("\n=== SENDER USER ===")
        sections.append(f"sender_user_id={sender_id}")

    return "\n".join(sections)


def history_to_text(h: dict[str, str]) -> str:
    text = h.get("message_text", "").strip()
    media = h.get("media_type", "")
    media_id = h.get("media_id", "")
    if text:
        body = text
    elif media:
        body = f"[{media} message: {media_id}]"
    else:
        body = "[empty message]"
    return (
        f"id={h.get('message_id')} "
        f"at={h.get('created_at', '')} "
        f"conv={h.get('conversation_type')} "
        f"group={h.get('group_id')} "
        f"business={h.get('business_id')} "
        f"sender={h.get('sender_user_id')} "
        f"forwarded={h.get('forwarded_count')} "
        f"text={body[:400]}"
    )


def format_evidence_block(
    ds: Dataset,
    history_rows: list[dict[str, str]],
) -> str:
    if not history_rows:
        return "No historical evidence retrieved."

    lines = ["=== RELEVANT MESSAGE HISTORY (with user reactions) ==="]
    for h in history_rows:
        ev = get_message_event(ds.message_events, h["user_id"], h["message_id"])
        lines.append(history_to_text(h))
        lines.append(f"  user_reactions: {format_message_event(ev)}")
    return "\n".join(lines)
