"""edgecheck.py <surah> <dumps...> -> per-unit: distance from the plan's edges to the matched
first/last ASR word. delta_start = start - first_word.start (negative = file starts after the word
onset). delta_end = end - last_word.end (positive = trailing silence kept)."""
import json, sys, difflib, re

DIAC = re.compile("[\u064B-\u065F\u0670\u06D6-\u06ED\u08F0-\u08FF\u0640\u0653-\u0655\u06E1-\u06E9\u06DD-\u06DF\u0870-\u088F]")
NM = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه", "ؤ": "و", "ئ": "ي", "ء": "", "ٓ": "", "ۥ": "و", "ۦ": "ي"})


def norm(s):
    s = DIAC.sub("", s).translate(NM)
    return "".join(c for c in s if "\u0600" <= c <= "\u06FF").strip()


def sim(a, b):
    a, b = norm(a), norm(b)
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    return difflib.SequenceMatcher(None, a, b).ratio()


surah = sys.argv[1]
plan = json.load(open("/tmp/bazzi_work/plan8.json"))
words = []
for f in sys.argv[2:]:
    words += json.load(open(f))["words"]
words.sort(key=lambda w: w["start"])
bad = 0
for u in plan["units"]:
    if not u["key"] or u["key"][:3] != surah or not u["expected"]:
        continue
    exp = u["expected"].split()
    def best(tok, centre):
        cand = [(sim(tok, w["text"]), w) for w in words if abs(w["start"] - centre) < 2.0]
        if not cand:
            return None, 0.0
        cand.sort(key=lambda c: -c[0])
        return cand[0][1], cand[0][0]
    wf, sf = best(exp[0], u["start"])
    wl, sl = best(exp[-1], u["end"])
    ds = u["start"] - wf["start"] if wf else 99
    de = u["end"] - wl["end"] if wl else 99
    flag = "  <== " if (abs(ds) > 0.55 or abs(de) > 0.75 or sf < 0.5 or sl < 0.5) else ""
    if flag:
        bad += 1
    print("%s ds=%+.2f de=%+.2f sf=%.2f sl=%.2f  %s|%s" % (u["key"], ds, de, sf, sl, exp[0], exp[-1]), flag)
print("flagged:", bad)
