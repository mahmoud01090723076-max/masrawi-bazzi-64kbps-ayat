"""Rebuild the short-ayah head boundaries of 073 and 074 from the small-ASR word stream."""
import json, wave
import numpy as np

SR = 8000
HOP = 80
plan = json.load(open("/tmp/bazzi_work/plan3.json"))
heads = json.load(open("/tmp/bazzi_work/heads_small.json"))


def env_of(path):
    with wave.open(path, "rb") as w:
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    n = len(x) // HOP
    return 20 * np.log10(np.maximum(np.sqrt((x[:n * HOP].reshape(n, HOP) ** 2).mean(1)), 1e-9))


def cut_before(env, x0, ns, words):
    """quiet-run midpoint just before next-ayah word start ns."""
    prev_end = max([w["end"] for w in words if w["end"] <= ns] or [ns - 1.2])
    a, b = prev_end + 0.02, ns - 0.02
    if b - a < 0.05:
        a, b = ns - 1.0, ns - 0.02
    i0 = max(0, int((a - x0) * 100))
    i1 = min(len(env), int((b - x0) * 100))
    seg = env[i0:i1]
    if len(seg) < 2:
        return ns - 0.1
    med = float(np.median(env))
    quiet = seg < med - 9.0
    runs, i = [], 0
    while i < len(quiet):
        if quiet[i]:
            j = i
            while j < len(quiet) and quiet[j]:
                j += 1
            if (j - i) * HOP / SR >= 0.03:
                runs.append((i, j))
            i = j
        else:
            i += 1
    if not runs:
        k = int(np.argmin(seg))
        return round(x0 + (i0 + k) * HOP / SR, 3)
    best = min(runs, key=lambda r: abs((i0 + (r[0] + r[1]) / 2.0) - (i0 + len(seg) / 2.0)))
    return round(x0 + (i0 + (best[0] + best[1]) / 2.0) * HOP / SR, 3)


CUTS = {
    "073": (806.0, ["073001", "073002", "073003", "073004", "073005", "073006"]),
    "074": (1102.0, ["074001", "074002", "074003", "074004", "074005", "074006",
                     "074007", "074008", "074009", "074010"]),
}
# next-ayah first-word start per key (from small ASR)
NS = {
    "073001": 812.60, "073002": 816.20, "073003": 821.50, "073004": 828.10,
    "073005": 834.70, "073006": 842.82,
    "074001": 1109.28, "074002": 1113.66, "074003": 1117.04, "074004": 1120.48,
    "074005": 1124.32, "074006": 1127.64, "074007": 1132.48, "074008": 1136.20,
    "074009": 1141.64, "074010": 1148.38,
}
by = {u["key"]: u for u in plan["units"] if u["key"]}
for tag, (x0, keys) in CUTS.items():
    env = env_of("/tmp/bazzi_work/head_%s.wav" % tag)
    words = heads[tag]
    for k in keys:
        c = cut_before(env, x0, NS[k], words)
        u = by[k]
        prev = plan["units"][u["i"] - 1]
        print("%s: cut %.3f  (%s end %.3f -> %.3f ; %s start %.3f -> %.3f)" % (
            k, c, prev["key"], prev["end"], c, k, u["start"], c))
        prev["end"] = c
        u["start"] = c
        by[prev["key"]] = prev
json.dump(plan, open("/tmp/bazzi_work/plan4.json", "w"), ensure_ascii=False, indent=1)
print("wrote plan4.json")
