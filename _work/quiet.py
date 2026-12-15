"""quiet.py t0 t1 -> 8 quietest 40ms points in the window (page-aware)."""
import json, subprocess, sys
import numpy as np

plan = json.load(open("/tmp/bazzi_work/plan6.json"))
pages = [int(x) for x in plan["pages"]]
poff = {int(k): float(v) for k, v in plan["page_offsets"].items()}
pdur = {}
for p in pages:
    pdur[p] = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                    "-of", "csv=p=0", "/downloads/bp/Page_%03d.mp3" % p],
                                   capture_output=True, text=True).stdout.strip())
t0, t1 = float(sys.argv[1]), float(sys.argv[2])
out = b""
for p in pages:
    ps, pe = poff[p], poff[p] + pdur[p]
    a, b = max(t0, ps), min(t1, pe)
    if b > a:
        out += subprocess.run(["ffmpeg", "-v", "error", "-ss", "%.3f" % (a - ps), "-t", "%.3f" % (b - a),
                               "-i", "/downloads/bp/Page_%03d.mp3" % p, "-ac", "1", "-ar", "8000",
                               "-f", "s16le", "-"], capture_output=True, check=True).stdout
x = np.frombuffer(out, dtype=np.int16).astype(np.float32) / 32768.0
hop = 40
n = len(x) // hop
e = 20 * np.log10(np.maximum(np.sqrt((x[:n * hop].reshape(n, hop) ** 2).mean(1)), 1e-9))
idx = np.argsort(e)[:10]
print("quietest:", sorted((round(t0 + float(i) * 0.005, 3), round(float(e[i]), 0)) for i in idx))
