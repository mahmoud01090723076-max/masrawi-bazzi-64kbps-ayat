"""Apply the 6 basmala splits to the plan -> plan2.json."""
import json, wave
import numpy as np

SR = 8000
HOP = 80
plan = json.load(open("/tmp/bazzi_work/plan_bazzi.json"))
fix = json.load(open("/tmp/bazzi_work/basm_fix2.json"))


def env_of(path):
    with wave.open(path, "rb") as w:
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    n = len(x) // HOP
    return 20 * np.log10(np.maximum(np.sqrt((x[:n * HOP].reshape(n, HOP) ** 2).mean(1)), 1e-9))


def quiet_point(e, t0, a, b):
    """midpoint of the quiet run inside [a,b] (absolute), closest to the middle."""
    i0 = max(0, int((a - t0) * 100))
    i1 = min(len(e), int((b - t0) * 100))
    seg = e[i0:i1]
    med = float(np.median(e))
    runs, i = [], 0
    quiet = seg < med - 9.0
    while i < len(quiet):
        if quiet[i]:
            j = i
            while j < len(quiet) and quiet[j]:
                j += 1
            if (j - i) * HOP / SR >= 0.05:
                runs.append((i, j))
            i = j
        else:
            i += 1
    if not runs:
        return None
    mid = (a + b) / 2.0
    best = min(runs, key=lambda r: abs(t0 + (i0 + (r[0] + r[1]) / 2.0) * HOP / SR - mid))
    return t0 + (i0 + (best[0] + best[1]) / 2.0) * HOP / SR


units = plan["units"]
idx = {u["key"]: k for k, u in enumerate(units) if u["key"]}
report = {}
for n, f in [(int(k), v) for k, v in fix.items()]:
    if not f.get("ok"):
        print("%03d skipped" % n)
        continue
    t0 = f["basm_asr"][0] - 2.0
    e = env_of("/tmp/bazzi_work/w2_%03d.wav" % n)
    # wav starts at prev.start-1.0 (see fix_basm2.py)
    k1 = idx["%03d001" % n]
    u1 = units[k1]
    prev = units[k1 - 1]
    win_start = prev["start"] - 1.0
    b0, b1 = f["basm_asr"]
    c1 = quiet_point(e, win_start, b0 - 1.5, b0 - 0.02)
    c2 = quiet_point(e, win_start, b1 + 0.02, b1 + 1.5)
    if c1 is None:
        c1 = b0 - 0.15
    if c2 is None:
        c2 = b1 + 0.12
    report[n] = {"cut1": round(c1, 3), "cut2": round(c2, 3), "dur": round(c2 - c1, 2),
                 "prev_key": prev["key"], "prev_old_end": prev["end"]}
    print("%03d %s: prev %s end %.3f -> %.3f ; 000 %.3f..%.3f dur %.2f ; 001 starts %.3f (was %.3f)" % (
        n, "%03d000" % n, prev["key"], prev["end"], c1, c1, c2, c2 - c1, c2, u1["start"]))
    prev["end"] = round(c1, 3)
    newu = {"i": None, "kind": "basmalah", "key": "%03d000" % n, "start": round(c1, 3),
            "end": round(c2, 3), "ayah": None, "cov": None, "expected": None}
    units.insert(k1, newu)
    u1["start"] = round(c2, 3)
    idx = {u["key"]: k for k, u in enumerate(units) if u["key"]}
for k, u in enumerate(units):
    u["i"] = k
plan["units"] = units
plan["basmala_fix"] = report
json.dump(plan, open("/tmp/bazzi_work/plan2.json", "w"), ensure_ascii=False, indent=1)
import collections
keys = [u["key"] for u in units if u["key"]]
print("total units", len(keys), "000 count", sum(1 for k in keys if k.endswith("000")))
print("dupes", [k for k, c in collections.Counter(keys).items() if c > 1])
