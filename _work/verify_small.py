"""Verify edges of specific files with the small model."""
import json, sys, re, difflib
from faster_whisper import WhisperModel

DIAC = re.compile("[\u064B-\u065F\u0670\u06D6-\u06ED\u08F0-\u08FF\u0640\u0653-\u0655\u06E1-\u06E9\u06DD-\u06DF\u0870-\u088F]")
NM = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه",
                    "ؤ": "و", "ئ": "ي", "ء": "", "ٓ": "", "ۥ": "و", "ۦ": "ي"})


def n(s):
    s = DIAC.sub("", s).translate(NM)
    return "".join(c for c in s if "\u0600" <= c <= "\u06FF").strip()


def sim(a, b):
    for p in ("وال", "بال", "فال", "كال", "ال", "و", "ف", "ب", "ل"):
        if a.startswith(p) and len(a) > len(p) + 1:
            a = a[len(p):]
        if b.startswith(p) and len(b) > len(p) + 1:
            b = b[len(p):]
    return 1.0 if a == b else difflib.SequenceMatcher(None, a, b).ratio()


def main():
    plan = json.load(open(sys.argv[1]))
    by = {u["key"]: u for u in plan["units"]}
    keys = sys.argv[2].split(",")
    outdir = sys.argv[3] if len(sys.argv) > 3 else "/tmp/bout"
    m = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=1, download_root="/tmp/models")
    for k in keys:
        u = by[k]
        segs, info = m.transcribe("%s/%s.mp3" % (outdir, k), language="ar", word_timestamps=True,
                                  beam_size=5, vad_filter=False, condition_on_previous_text=False)
        ws = [n(w.word) for s in segs for w in (s.words or []) if n(w.word)]
        exp = [n(x) for x in (u.get("expected") or "").split()]
        if not exp:
            print(k, "basmalah/na | heard:", " ".join(ws))
            continue
        print("%s dur=%.1f exp(%d) got(%d) | first %s~%s %.2f | last %s~%s %.2f" % (
            k, u["end"] - u["start"], len(exp), len(ws), exp[0], ws[0] if ws else "-",
            sim(exp[0], ws[0]) if ws else 0, exp[-1], ws[-1] if ws else "-",
            sim(exp[-1], ws[-1]) if ws else 0))
        if ws and (sim(exp[0], ws[0]) < 0.6 or sim(exp[-1], ws[-1]) < 0.6):
            print("     heard:", " ".join(ws[:6]), "...", " ".join(ws[-6:]))
            print("     exp  :", " ".join(exp[:6]), "...", " ".join(exp[-6:]))


if __name__ == "__main__":
    main()
