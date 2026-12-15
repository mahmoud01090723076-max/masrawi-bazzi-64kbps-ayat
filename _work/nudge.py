"""nudge.py <plan_in> <plan_out> <keyA/keyB> ... -> move each boundary to the quietest point
within +/-0.45 s of its current position (page-aware)."""
import json, subprocess, sys
import numpy as np

src, dst = sys.argv[1], sys.argv[2]
plan = json.load(open(src))
pages = [int(x) for x in plan["pages"]]
poff = {int(k): float(v) for k, v in plan["page_offsets"].items()}
pdur = {}
for p in pages:
    pdur[p] = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                    "-of", "csv=p=0", "/downloads/bp/Page_%03d.mp3" % p],
                                   capture_output=True, text=True).stdout.strip())
by = {u["key"]: u for u in plan["units"] if u["key"]}
cache = {}


def env_at(t):
    p = max([q for q in pages if poff[q] <= t])
    if p not in cache:
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", "/downloads/bp/Page_%03d.mp3" % p,
                              "-ac", "1", "-ar", "8000", "-f", "s16le", "-"], capture_output=True).stdout
        x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        hop = 40
        n = len(x) // hop
        cache[p] = (20 * np.log10(np.maximum(np.sqrt((x[:n * hop].reshape(n, hop) ** 2).mean(1)), 1e-9)), poff[p])
    return cache[p]


for spec in sys.argv[3:]:
    a, b = spec.split("/")
    ua, ub = by[a], by[b]
    t = ua["end"]
    e, x0 = env_at(t)
    i0 = max(0, int((t - 0.45 - x0) / 0.005))
    i1 = min(len(e), int((t + 0.45 - x0) / 0.005))
    seg = e[i0:i1]
    k = int(np.argmin(seg))
    new = round(x0 + (i0 + k) * 0.005, 3)
    print("%s/%s %.3f -> %.3f (dB %.1f -> %.1f)" % (a, b, t, new, e[int((t - x0) / 0.005)], seg[k]))
    ua["end"] = new
    ub["start"] = new
json.dump(plan, open(dst, "w"), ensure_ascii=False, indent=1)
print("wrote", dst)
