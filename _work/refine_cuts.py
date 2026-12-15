"""refine_cuts.py <surah> <dump...> -> place each ayah boundary at the END of the last silence run
before the next ayah's first small-ASR word. Writes plan8.json."""
import json, subprocess, sys, difflib, re
import numpy as np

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
plan = json.load(open("/tmp/bazzi_work/plan7.json"))
words = []
for f in sys.argv[2:]:
    words += json.load(open(f))["words"]
words.sort(key=lambda w: w["start"])

pages = [int(x) for x in plan["pages"]]
poff = {int(k): float(v) for k, v in plan["page_offsets"].items()}
pdur = {}
for p in pages:
    pdur[p] = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                    "-of", "csv=p=0", "/downloads/bp/Page_%03d.mp3" % p],
                                   capture_output=True, text=True).stdout.strip())
_cache = {}


def env(t):
    p = max([q for q in pages if poff[q] <= t])
    if p not in _cache:
        if len(_cache) > 2:
            _cache.pop(next(iter(_cache)))
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", "/downloads/bp/Page_%03d.mp3" % p,
                              "-ac", "1", "-ar", "8000", "-f", "s16le", "-"], capture_output=True).stdout
        x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        hop = 40
        n = len(x) // hop
        _cache[p] = (20 * np.log10(np.maximum(np.sqrt((x[:n * hop].reshape(n, hop) ** 2).mean(1)), 1e-9)), poff[p])
    return _cache[p]


def runs_of(a, b):
    e, x0 = env((a + b) / 2)
    i0 = max(0, int((a - x0) / 0.005))
    i1 = min(len(e), int((b - x0) / 0.005))
    seg = e[i0:i1]
    if len(seg) < 3:
        return [], seg, x0, i0, e
    thr = float(np.median(e)) - 9.0
    quiet = seg < thr
    runs, i = [], 0
    while i < len(quiet):
        if quiet[i]:
            j = i
            while j < len(quiet) and quiet[j]:
                j += 1
            if (j - i) * 0.005 >= 0.04:
                runs.append((i, j))
            i = j
        else:
            i += 1
    return runs, seg, x0, i0, e


units = [u for u in plan["units"] if u["key"] and u["key"][:3] == surah]
log = []
for u in units:
    if not u["expected"]:
        continue
    tgt = u["expected"].split()[0]
    lo, hi = u["start"] - 3.5, u["start"] + 3.5
    cand = [(sim(tgt, w["text"]), w) for w in words if lo <= w["start"] <= hi]
    if not cand:
        log.append((u["key"], "NO-CAND"))
        continue
    cand.sort(key=lambda c: (-c[0], abs(c[1]["start"] - u["start"])))
    s, w = cand[0]
    if s < 0.45:
        log.append((u["key"], "LOW-SIM %.2f %s" % (s, w["text"])))
        continue
    prev = [x for x in words if x["end"] <= w["start"] + 0.01]
    pend = prev[-1]["end"] if prev else w["start"] - 0.6
    a, b = pend - 0.5, w["start"] + 0.5
    runs, seg, x0, i0, e = runs_of(a, b)
    cands = [x0 + (i0 + r[1] - 1) * 0.005 for r in runs if x0 + (i0 + r[1] - 1) * 0.005 <= w["start"] + 0.25]
    if cands:
        c = round(max(cands), 3)
    else:
        k = int(np.argmin(seg)) if len(seg) else 0
        c = round(x0 + (i0 + k) * 0.005, 3)
    log.append((u["key"], round(u["start"], 2), "->", c, w["text"], round(s, 2)))
    u["start"] = c
for a, b in zip(units, units[1:]):
    a["end"] = b["start"]
for r in log:
    print(r)
json.dump(plan, open("/tmp/bazzi_work/plan8.json", "w"), ensure_ascii=False, indent=1)
print("wrote plan8.json")
