"""Filter whisper hallucinated tails (YouTube boilerplate) before any text comparison."""
import re

PATS = [
    "اشترك", "اشتركوا", "القناه", "القناة", "شكرا", "شكرًا", "المشاهده", "المشاهدة",
    "ترجمه", "ترجمة", "نانسي", "قنقر", "قناه", "subscribe", "channel", "thanks",
    "watching", "amara", "org",
]


def _norm(s):
    s = re.sub("[\u064B-\u065F\u0670\u06D6-\u06ED\u0640\u0653-\u0655]", "", s)
    s = s.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا").replace("ى", "ي").replace("ة", "ه")
    return s.strip().lower()


def is_halluc(word):
    w = _norm(word)
    return any(p in w for p in PATS)


def strip_tail(words, total_dur, tail_s=5.0):
    """words: list of dicts with start/end/text (or str). Drop trailing hallucination words
    that sit inside the last tail_s seconds. Returns (kept_words, dropped)."""
    if not words:
        return words, []
    def st(w):
        return w["start"] if isinstance(w, dict) else 0.0
    def tx(w):
        return w["text"] if isinstance(w, dict) else w
    cut = total_dur - tail_s
    kept, dropped = list(words), []
    while kept and is_halluc(tx(kept[-1])) and st(kept[-1]) >= cut:
        dropped.append(kept.pop())
    return kept, dropped
