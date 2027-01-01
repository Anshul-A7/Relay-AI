"""Turn recognised signs into an English phrase suggestion. A phrase book plus simple rules, NOT a translator."""
from __future__ import annotations

import json
from pathlib import Path

QUESTION_WORDS = {"what", "where", "when", "who", "why", "how", "how are you", "which"}
STANDALONE = {"hello", "thank you", "good morning", "good afternoon", "good evening", "good night", "how are you"}


def load_phrases(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}
    data = json.loads(path.read_text("utf-8"))
    return {" ".join(k.lower().split()): str(v) for k, v in data.items()}


def compose(words: list[str], phrases: dict[str, str]) -> tuple[str, bool]:
    """Longest phrase-book matches first. Returns (sentence, everything_matched)."""
    out: list[str] = []
    i, complete = 0, True
    while i < len(words):
        for j in range(len(words), i, -1):
            found = phrases.get(" ".join(words[i:j]))
            if found:
                out.append(found)
                i = j
                break
        else:
            word = words[i]
            complete = False
            text = "I" if word == "i" else word[:1].upper() + word[1:]
            if word in STANDALONE:
                out.append(text + ("?" if word in QUESTION_WORDS else "."))
                i += 1
                continue
            run = [text]
            i += 1
            while i < len(words) and words[i] not in STANDALONE and not any(
                    " ".join(words[i:j]) in phrases for j in range(i + 1, len(words) + 1)):
                run.append("I" if words[i] == "i" else words[i])
                i += 1
            question = any(w.lower() in QUESTION_WORDS for w in run)
            out.append(" ".join(run) + ("?" if question else "."))
    return " ".join(out), complete


class SentenceBuilder:
    """Collects accepted sign events until the signer rests long enough or presses Done.

    Deduplicates duplicate TRANSPORT events strictly by segment_id (never by word equality),
    so legitimate repeated signs like ["good", "good"] are preserved.
    """

    def __init__(self, phrases: dict[str, str], idle_ms: float = 2500) -> None:
        self.phrases, self.idle_ms = phrases, idle_ms
        self.words: list[str] = []
        self.confidences: list[float] = []
        self.segment_ids: list[str] = []
        self._seen_segments: set[str] = set()
        self.number = 1

    def add(self, word: str, confidence: float, segment_id: str | int | None = None) -> bool:
        """Append sign event. Returns False only if the exact same segment_id was already added."""
        if segment_id is not None:
            key = str(segment_id)
            if key in self._seen_segments:
                return False
            self._seen_segments.add(key)
        self.words.append(word)
        self.confidences.append(confidence)
        if segment_id is not None:
            self.segment_ids.append(str(segment_id))
        return True

    def due(self, now_ms: float, last_sign_end_ms: float) -> bool:
        return bool(self.words) and now_ms - last_sign_end_ms >= self.idle_ms

    def close(self) -> tuple[int, str, list[str], float, bool]:
        sentence, complete = compose(self.words, self.phrases)
        result = (self.number, sentence, self.words, min(self.confidences, default=0.0), complete)
        self.number += 1
        self.words, self.confidences, self.segment_ids = [], [], []
        self._seen_segments.clear()
        return result
