from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

from config import DATASET_DIR
from data_loader import Dataset
from router import (
    RouteResult,
    _apply_safety_override,
    _apply_verified_business_override,
    _find_cross_user_reported_history,
    _find_forward_chain_history,
    _find_reported_history,
    _personal_sender_restore,
    _find_promo_optout,
    _verified_business_restore,
)


def _load_samples(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    return list(csv.DictReader(path.open(encoding="utf-8")))


def main() -> int:
    ds = Dataset.load(DATASET_DIR)
    samples = _load_samples(DATASET_DIR / "sample_messages.csv")
    sample_by_text: dict[tuple[str, str, str], dict[str, str]] = {}
    for s in samples:
        key = (
            s.get("user_id", ""),
            s.get("sender_user_id", "") or s.get("business_id", ""),
            (s.get("message_text") or "")[:120],
        )
        sample_by_text[key] = s

    reported_hits: list[str] = []
    forward_hits: list[str] = []
    verified_restore: list[str] = []
    notify_would_mute: list[tuple[str, str, str | None]] = []
    business_false_mute_fix: list[str] = []
    mute_label_fixes: list[str] = []

    for msg in ds.messages:
        mid = msg["message_id"]

        rep = _find_reported_history(msg, ds)
        if rep:
            reported_hits.append(mid)

        fwd = _find_forward_chain_history(msg, ds)
        if fwd:
            forward_hits.append(mid)

        ok, _ = _verified_business_restore(msg, ds)
        if ok:
            verified_restore.append(mid)

        # Worst case: LLM always says notify
        notify_result = RouteResult(mid, "notify", "unknown", "audit", 0.5, "none")
        after_safety = _apply_safety_override(notify_result, msg, ds)
        if after_safety.action == "mute":
            trigger = rep["message_id"] if rep else (fwd["message_id"] if fwd else None)
            notify_would_mute.append((mid, after_safety.message_type, trigger))

        # Worst case: LLM false-mutes verified business (any message_type label)
        if msg.get("business_id"):
            mute_result = RouteResult(mid, "mute", "promotion", "audit", 0.5, "none")
            after_biz = _apply_verified_business_override(
                _apply_safety_override(mute_result, msg, ds), msg, ds
            )
            if after_biz.action == "notify":
                business_false_mute_fix.append(mid)

        # LLM says mute but wrong type/evidence for a deterministic signal
        if rep or fwd:
            wrong = RouteResult(
                mid,
                "mute",
                "promotion",
                "audit",
                0.5,
                "none" if not fwd else fwd["message_id"],
            )
            refined = _apply_safety_override(wrong, msg, ds)
            if refined.message_type != "promotion" or (
                (rep and rep["message_id"] in refined.evidence_message_ids)
                != (rep is not None)
            ):
                if refined.message_type != "promotion":
                    mute_label_fixes.append(
                        f"{mid}: promotion -> {refined.message_type}"
                    )

    # Cross-check sample labels where we can match by text
    sample_conflicts: list[str] = []
    for msg in ds.messages:
        key = (
            msg.get("user_id", ""),
            msg.get("sender_user_id", "") or msg.get("business_id", ""),
            (msg.get("message_text") or "")[:120],
        )
        sample = sample_by_text.get(key)
        if not sample:
            continue
        exp = sample.get("action", "")
        notify_result = RouteResult(msg["message_id"], "notify", "unknown", "audit", 0.5, "none")
        forced = _apply_safety_override(notify_result, msg, ds)
        if exp == "notify" and forced.action == "mute":
            sample_conflicts.append(
                f"{msg['message_id']} (sample {sample['message_id']} expects notify, "
                f"report/forward guardrail would mute via {forced.message_type})"
            )

    print("=== Guardrail audit (all 110 messages) ===\n")
    print(f"Reported-sender/business history (force mute if LLM says notify): {len(reported_hits)}")
    print(f"  {', '.join(reported_hits)}\n")
    print(f"Repeat forward-chain history (force mute if LLM says notify): {len(forward_hits)}")
    print(f"  {', '.join(forward_hits)}\n")
    overlap = set(reported_hits) & set(forward_hits)
    print(f"Overlap (both signals): {len(overlap)}")
    if overlap:
        print(f"  {', '.join(sorted(overlap))}\n")
    else:
        print()

    print(f"Verified-business restore candidates (fix false mute/spam): {len(verified_restore)}")
    print(f"  {', '.join(verified_restore)}\n")

    personal_restore = [m["message_id"] for m in ds.messages if _personal_sender_restore(m, ds)[0]]
    print(f"Personal-sender restore candidates (fix false mute on clean personal history): {len(personal_restore)}")
    print(f"  {', '.join(personal_restore)}\n")

    promo_optout = [m["message_id"] for m in ds.messages if _find_promo_optout(m, ds)]
    print(f"Promo opt-out downgrade candidates (force mute if LLM says notify): {len(promo_optout)}")
    print(f"  {', '.join(promo_optout)}\n")

    cross_only = [
        m["message_id"]
        for m in ds.messages
        if not _find_reported_history(m, ds) and _find_cross_user_reported_history(m, ds)
    ]
    print(f"Cross-user-only reported sources (not reported by this recipient, but by another): {len(cross_only)}")
    print(f"  {', '.join(cross_only)}\n")

    print(f"If LLM wrongly says NOTIFY, guardrails force MUTE on: {len(notify_would_mute)} messages")
    by_type = Counter(t for _, t, _ in notify_would_mute)
    print(f"  by type: {dict(by_type)}\n")

    print(f"If LLM wrongly says MUTE on verified business, restore NOTIFY on: {len(business_false_mute_fix)}")
    print(f"  {', '.join(business_false_mute_fix)}\n")

    print(f"If LLM says MUTE with wrong type (promotion placeholder), refine on: {len(mute_label_fixes)}")
    for line in mute_label_fixes[:15]:
        print(f"  {line}")
    if len(mute_label_fixes) > 15:
        print(f"  ... and {len(mute_label_fixes) - 15} more")
    print()

    if sample_conflicts:
        print(f"WARNING: {len(sample_conflicts)} sample label(s) expect notify but report/forward guardrail fires:")
        for line in sample_conflicts:
            print(f"  - {line}")
    else:
        print("Sample cross-check: no sample rows expect notify where report/forward guardrail would fire.")

    # Regression test: a cross-user-only reported source (weak, third-party signal)
    # must never override an LLM digest on benign-looking content — only notify.
    # (This is exactly the bug found with msg_090: same sender as a serial scammer,
    # but the message itself is an innocuous wrong-number inquiry.)
    print("\n=== Regression test: cross-user-only signal must not override digest ===")
    digest_regressions = []
    for msg in ds.messages:
        if _find_reported_history(msg, ds):
            continue  # same-user report is a strong signal, allowed to override digest
        if not _find_cross_user_reported_history(msg, ds):
            continue
        fake_digest = RouteResult(msg["message_id"], "digest", "personal", "audit", 0.8, "none")
        result = _apply_verified_business_override(
            _apply_safety_override(fake_digest, msg, ds), msg, ds
        )
        if result.action != "digest":
            digest_regressions.append(msg["message_id"])
    if digest_regressions:
        print(f"  FAIL: {len(digest_regressions)} message(s) incorrectly overridden: {digest_regressions}")
    else:
        print("  PASS: no cross-user-only signal overrides a digest decision.")

    # Key regression messages
    print("\n=== Key regression messages ===")
    key_ids = ["msg_023", "msg_091", "msg_040", "msg_048", "msg_090", "msg_095", "msg_108", "msg_109", "msg_110"]
    for mid in key_ids:
        msg = next(m for m in ds.messages if m["message_id"] == mid)
        rep = _find_reported_history(msg, ds)
        fwd = _find_forward_chain_history(msg, ds)
        vok, _ = _verified_business_restore(msg, ds)
        notify_result = RouteResult(mid, "notify", "unknown", "audit", 0.5, "none")
        after = _apply_verified_business_override(
            _apply_safety_override(notify_result, msg, ds), msg, ds
        )
        mute_promo = RouteResult(mid, "mute", "promotion", "audit", 0.5, "message_0136;message_0135" if mid == "msg_040" else "none")
        after_mute = _apply_verified_business_override(
            _apply_safety_override(mute_promo, msg, ds), msg, ds
        )
        print(
            f"{mid}: notify-> {after.action}/{after.message_type}"
            f" | mute/promotion-> {after_mute.action}/{after_mute.message_type}"
            f" | reported={rep['message_id'] if rep else '-'}"
            f" | forward={fwd['message_id'] if fwd else '-'}"
            f" | verified_restore={vok}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
