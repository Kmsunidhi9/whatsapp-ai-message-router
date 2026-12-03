from __future__ import annotations

import math
from dataclasses import dataclass

from config import EMBED_BATCH_SIZE, TOP_K_EVIDENCE
from context_builder import history_to_text
from data_loader import Dataset

def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def _relevance_boost(msg: dict[str, str], hist: dict[str, str]) -> float:
    boost = 0.0
    if msg.get("group_id") and msg["group_id"] == hist.get("group_id"):
        boost += 0.15
    if msg.get("business_id") and msg["business_id"] == hist.get("business_id"):
        boost += 0.15
    if msg.get("sender_user_id") and msg["sender_user_id"] == hist.get("sender_user_id"):
        boost += 0.12
    if msg.get("media_type") and msg["media_type"] == hist.get("media_type"):
        boost += 0.05
    try:
        fwd = int(msg.get("forwarded_count") or 0)
        hfwd = int(hist.get("forwarded_count") or 0)
        if fwd > 0 and hfwd > 0:
            boost += 0.08
    except ValueError:
        pass
    return boost


@dataclass
class Retriever:
    ds: Dataset
    _embed_cache: dict[str, list[float]] | None = None

    def _candidate_history(self, msg: dict[str, str]) -> list[dict[str, str]]:
        user_id = msg["user_id"]
        candidates = list(self.ds.message_history_by_user.get(user_id, []))
        # Also include same-group/business history from other users if sparse
        if len(candidates) < 20:
            gid = msg.get("group_id")
            bid = msg.get("business_id")
            seen = {c["message_id"] for c in candidates}
            for h in self.ds.message_history:
                if h["message_id"] in seen:
                    continue
                if gid and h.get("group_id") == gid:
                    candidates.append(h)
                    seen.add(h["message_id"])
                elif bid and h.get("business_id") == bid:
                    candidates.append(h)
                    seen.add(h["message_id"])
        return candidates

    def _ensure_embeddings(self, texts: list[str], keys: list[str]) -> dict[str, list[float]]:
        cache = self._embed_cache or {}
        missing_keys = [k for k in keys if k not in cache]
        if missing_keys:
            missing_texts = [texts[keys.index(k)] for k in missing_keys]
            for i in range(0, len(missing_texts), EMBED_BATCH_SIZE):
                batch_keys = missing_keys[i : i + EMBED_BATCH_SIZE]
                batch_texts = missing_texts[i : i + EMBED_BATCH_SIZE]
                vectors = ""
        return cache

    def retrieve(self, msg: dict[str, str], query_text: str) -> list[dict[str, str]]:
        candidates = self._candidate_history(msg)
        if not candidates:
            return []

        keys = [h["message_id"] for h in candidates]
        texts = [history_to_text(h) for h in candidates]
        cache = self._ensure_embeddings(texts, keys)

        query_vec = ""
        scored: list[tuple[float, dict[str, str]]] = []
        for h in candidates:
            vec = cache[h["message_id"]]
            score = _cosine(query_vec, vec) + _relevance_boost(msg, h)
            scored.append((score, h))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [h for _, h in scored[:TOP_K_EVIDENCE]]
