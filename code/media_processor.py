from __future__ import annotations

from pathlib import Path

from config import WHISPER_COMPUTE_TYPE, WHISPER_DEVICE, WHISPER_MODEL_SIZE
from data_loader import Dataset, get_message_event
from event_format import format_message_event

IMAGE_PROMPT = """Describe this WhatsApp image message in detail for a notification router.
Include: visible text (OCR), promotional vs informational vs scam signals, urgency cues,
payment/OTP requests, event/school/society notices, product listings, and safety red flags.
Be concise but complete."""


# Used when a real transcript was produced by local Whisper.
VOICE_PROMPT_TRANSCRIPT = """You are analyzing a WhatsApp voice note for a notification router.
A speech-to-text transcript of the audio is provided below (it may contain minor
transcription errors — read past small mistakes). Use the transcript together with the
metadata and historical patterns below to determine:
1) likely content and intent
2) urgency level
3) routing hint (notify / digest / mute)

Be specific about why, referencing sender relationship, message content, and past user
reactions when available. Return 3-5 sentences."""


# Fallback used only if the audio file is missing or transcription fails.
VOICE_PROMPT = """You are analyzing a WhatsApp voice note for a notification router.
No audio transcript is available. Use the metadata and historical patterns below to infer:
1) likely content (personal check-in, urgent request, business promo, spam, etc.)
2) urgency level
3) routing hint (notify / digest / mute)

Be specific about why, referencing sender relationship and past user reactions when available.
Return 3-5 sentences."""


_whisper_model = None


def _get_whisper_model():
    """Lazily load the local faster-whisper model (loaded once, reused for all voice notes)."""
    global _whisper_model
    if _whisper_model is None:
        from faster_whisper import WhisperModel  # local import: optional dependency

        _whisper_model = WhisperModel(
            WHISPER_MODEL_SIZE, device=WHISPER_DEVICE, compute_type=WHISPER_COMPUTE_TYPE
        )
    return _whisper_model


def transcribe_audio(path: Path) -> str:
    """Transcribe an audio file locally with faster-whisper. Returns '' on any failure."""
    try:
        model = _get_whisper_model()
        segments, _info = model.transcribe(str(path), beam_size=5)
        return " ".join(seg.text.strip() for seg in segments).strip()
    except Exception:
        return ""


def _resolve_media_path(ds: Dataset, rel_path: str) -> Path | None:
    path = ds.dataset_dir / rel_path
    return path if path.is_file() else None


def describe_image(ds: Dataset, media_id: str, caption: str = "") -> str:
    row = ds.images.get(media_id)
    if not row:
        return f"Unknown image id {media_id}"

    path = _resolve_media_path(ds, row["file_path"])
    if not path:
        return (
            f"Image file missing at {row['file_path']}. "
            f"Caption from sender: {caption or '(none)'}"
        )

    user = IMAGE_PROMPT
    if caption:
        user += f"\n\nSender caption: {caption}"

    try:
        return ""
    except Exception as exc:
        return f"Vision analysis failed ({exc}). Caption: {caption or '(none)'}"


def _format_event(ev: dict[str, str]) -> str:
    return format_message_event(ev)


def _voice_history_for_media(ds: Dataset, media_id: str) -> str:
    """Find other users who received the same voice file and how they reacted."""
    matches = [h for h in ds.message_history if h.get("media_id") == media_id]
    if not matches:
        return ""

    lines = [f"Same voice file ({media_id}) seen in history:"]
    for h in matches[:5]:
        ev = get_message_event(ds.message_events, h["user_id"], h["message_id"])
        reactions = _format_event(ev) if ev else "no event data"
        lines.append(
            f"  {h['message_id']} user={h['user_id']} conv={h.get('conversation_type')} "
            f"sender={h.get('sender_user_id')} group={h.get('group_id')} "
            f"business={h.get('business_id')} reactions: {reactions}"
        )
    return "\n".join(lines)


def _voice_history_for_user(ds: Dataset, msg: dict[str, str]) -> str:
    """Past voice notes this user received, with reactions."""
    user_id = msg["user_id"]
    sender = msg.get("sender_user_id", "")
    group_id = msg.get("group_id", "")
    business_id = msg.get("business_id", "")

    voice_rows = [
        h for h in ds.message_history_by_user.get(user_id, [])
        if h.get("media_type") == "voice"
    ]
    if not voice_rows:
        return "This user has no prior voice note history."

    lines = ["Past voice notes for this user:"]
    for h in voice_rows[:6]:
        ev = get_message_event(ds.message_events, user_id, h["message_id"])
        reactions = _format_event(ev) if ev else "no event data"
        tag = []
        if sender and h.get("sender_user_id") == sender:
            tag.append("same_sender")
        if group_id and h.get("group_id") == group_id:
            tag.append("same_group")
        if business_id and h.get("business_id") == business_id:
            tag.append("same_business")
        tag_str = f" [{', '.join(tag)}]" if tag else ""
        lines.append(
            f"  {h['message_id']} media={h.get('media_id')} sender={h.get('sender_user_id')}"
            f"{tag_str} reactions: {reactions}"
        )
    return "\n".join(lines)


def _sender_text_patterns(ds: Dataset, msg: dict[str, str]) -> str:
    """Recent text messages from same sender to this user (voice context clues)."""
    user_id = msg["user_id"]
    sender = msg.get("sender_user_id", "")
    business_id = msg.get("business_id", "")
    if not sender and not business_id:
        return ""

    matches: list[dict[str, str]] = []
    for h in ds.message_history_by_user.get(user_id, []):
        if h.get("media_type") == "voice":
            continue
        if sender and h.get("sender_user_id") == sender:
            matches.append(h)
        elif business_id and h.get("business_id") == business_id:
            matches.append(h)

    if not matches:
        return ""

    lines = ["Recent text messages from same sender/business to this user:"]
    for h in matches[:4]:
        text = (h.get("message_text") or "")[:200].replace("\n", " ")
        ev = get_message_event(ds.message_events, user_id, h["message_id"])
        dismissed = ev.get("notification_dismissed", "?") if ev else "?"
        lines.append(f"  {h['message_id']}: {text!r} (dismissed={dismissed})")
    return "\n".join(lines)


def describe_voice(
    ds: Dataset,
    media_id: str,
    context_hint: str = "",
    msg: dict[str, str] | None = None,
) -> str:
    row = ds.voice_notes.get(media_id)
    if not row:
        return f"Unknown voice note id {media_id}"

    path = _resolve_media_path(ds, row["file_path"])
    transcript = transcribe_audio(path) if path else ""

    if transcript:
        audio_status = f'Audio file present at {row["file_path"]}. Transcript: "{transcript}"'
        prompt = VOICE_PROMPT_TRANSCRIPT
    elif path:
        audio_status = (
            f"Audio file present at {row['file_path']} but transcription failed or "
            "produced no speech; falling back to metadata-only inference."
        )
        prompt = VOICE_PROMPT
    else:
        audio_status = f"Audio file missing at {row['file_path']}"
        prompt = VOICE_PROMPT

    hint_parts = [context_hint or f"Voice note {media_id}", audio_status]
    if msg:
        hint_parts.append(_voice_history_for_media(ds, media_id))
        hint_parts.append(_voice_history_for_user(ds, msg))
        hint_parts.append(_sender_text_patterns(ds, msg))

    hint = "\n\n".join(p for p in hint_parts if p)
    return ""


def process_media(ds: Dataset, msg: dict[str, str]) -> str:
    media_type = msg.get("media_type", "")
    media_id = msg.get("media_id", "")
    caption = msg.get("message_text", "")

    if media_type == "image" and media_id:
        return describe_image(ds, media_id, caption)
    if media_type == "voice" and media_id:
        from context_builder import build_context

        ctx = build_context(ds, msg)
        return describe_voice(ds, media_id, ctx, msg=msg)
    return ""
