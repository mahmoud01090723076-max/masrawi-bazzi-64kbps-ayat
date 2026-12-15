"""profile.py t0 t1 -> energy profile at 20 ms steps."""
import json, subprocess, sys
import numpy as np

p = json.load(open("/tmp/bazzi_work/plan24.json"))
poff = {int(k): float(v) for k, v in p["page_offsets"].items()}
pages = sorted(poff)
t0, t1 = float(sys.argv[1]), float(sys.argv[2])
out = b""
for pg in pages:
    d = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of",
                              "csv=p=0", "/downloads/bp/Page_%03d.mp3" % pg],
                             capture_output=True, text=True).stdout.strip())
    a, b = max(t0, poff[pg]), min(t1, poff[pg] + d)
    if b > a:
        out += subprocess.run(["ffmpeg", "-v", "error", "-ss", "%.3f" % (a - poff[pg]), "-t", "%.3f" % (b - a),
                               "-i", "/downloads/bp/Page_%03d.mp3" % pg, "-ac", "1", "-ar", "8000",
                               "-f", "s16le", "-"], capture_output=True).stdout
x = np.frombuffer(out, dtype=np.int16).astype(np.float32) / 32768.0
hop = 40
n = len(x) // hop
e = 20 * np.log10(np.maximum(np.sqrt((x[:n * hop].reshape(n, hop) ** 2).mean(1)), 1e-9))
print(" ".join("%.2f:%d" % (t0 + i * 0.005, round(float(e[i]))) for i in range(len(e))))
