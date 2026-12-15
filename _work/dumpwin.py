"""dumpwin.py t0 t1 [prompt] -> small ASR words with absolute times from the master."""
import json, subprocess, sys, wave
import numpy as np
from faster_whisper import WhisperModel

SR = 8000
plan = json.load(open("/tmp/bazzi_work/plan5.json"))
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
                               "-i", "/downloads/bp/Page_%03d.mp3" % p, "-ac", "1", "-ar", str(SR),
                               "-f", "s16le", "-"], capture_output=True, check=True).stdout
x = np.frombuffer(out, dtype=np.int16).astype(np.float32) / 32768.0
wav = "/tmp/bazzi_work/win_tmp.wav"
with wave.open(wav, "wb") as w:
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes((x * 32767).astype(np.int16).tobytes())
HOP = 80
n = len(x) // HOP
e = 20 * np.log10(np.maximum(np.sqrt((x[:n * HOP].reshape(n, HOP) ** 2).mean(1)), 1e-9))
np.save("/tmp/bazzi_work/win_env.npy", e)
m = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=1, download_root="/tmp/models")
prompt = sys.argv[3] if len(sys.argv) > 3 else None
segs, info = m.transcribe(wav, language="ar", word_timestamps=True, beam_size=5, vad_filter=False,
                          condition_on_previous_text=False, initial_prompt=prompt)
print("WORDS:", " ".join("%.2f:%s" % (w.start + t0, w.word.strip()) for s in segs for w in (s.words or [])))
print("ENV(0.05s):", " ".join("%.2f:%d" % (t0 + i * 0.05, round(float(e[int(i * 5)]))) for i in range(0, int(len(e) / 5), 1)))
