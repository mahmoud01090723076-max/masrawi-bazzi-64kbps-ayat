"""check_small.py <surah> -> compare plan7 units against the small-ASR word stream (s77*.json)."""
import json, sys, difflib, re

DIAC = re.compile("[\u064B-\u065F\u0670\u06D6-\u06ED\u08F0-\u08FF\u0640\u0653-\u0655\u06E1-\u06E9\u06DD-\u06DF\u0870-\u088F]")
NM = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه", "ؤ": "و", "ئ": "ي", "ء": "", "ٓ": "", "ۥ": "و", "ۦ": "ي"})


def norm(s):
    s = DIAC.sub("", s).translate(NM)
    return "".join(c for c in s if "\u0600" <= c <= "\u06FF").strip()


def sim(a, b):
    a, b = norm(a), norm(b)
    if a == b:
        return 1.0
    return difflib.SequenceMatcher(None, a, b).ratio()


surah = sys.argv[1]
plan = json.load(open("/tmp/bazzi_work/plan8.json"))
words = []
for f in sys.argv[2:]:
    d = json.load(open(f))
    words += d["words"]
words.sort(key=lambda w: w["start"])
units = [u for u in plan["units"] if u["key"] and u["key"][:3] == surah]
for u in units:
    exp = (u["expected"] or "").split()
    if not exp:
        print("%s basmala %.2f-%.2f" % (u["key"], u["start"], u["end"]))
        continue
    inside = [w for w in words if u["start"] <= w["start"] < u["end"]]
    first = inside[0]["text"] if inside else "-"
    last = inside[-1]["text"] if inside else "-"
    s1 = sim(exp[0], first) if inside else 0.0
    s2 = sim(exp[-1], last) if inside else 0.0
    flag = ""
    if s1 < 0.5 or s2 < 0.5:
        flag = "  <== CHECK"
    print("%s %7.2f-%7.2f d=%5.2f w=%d/%d  %s|%s  vs  %s|%s%s" % (
        u["key"], u["start"], u["end"], u["end"] - u["start"], len(inside), len(exp),
        first, last, exp[0], exp[-1], flag))
