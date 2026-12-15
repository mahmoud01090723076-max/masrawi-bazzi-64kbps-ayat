"""Small-ASR word dump for the short-ayah heads of 073 and 074 (boundary rebuild input)."""
import json, subprocess, wave
import numpy as np
from faster_whisper import WhisperModel

SR = 8000
HOP = 80
plan = json.load(open("/tmp/bazzi_work/plan3.json"))
pages = [int(x) for x in plan["pages"]]
poff = {int(k): float(v) for k, v in plan["page_offsets"].items()}
pdur = {}
for p in pages:
    pdur[p] = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                    "-of", "csv=p=0", "/downloads/bp/Page_%03d.mp3" % p],
                                   capture_output=True, text=True).stdout.strip())


def extract(t0, t1):
    out = b""
    for p in pages:
        ps, pe = poff[p], poff[p] + pdur[p]
        a, b = max(t0, ps), min(t1, pe)
        if b > a:
            out += subprocess.run(["ffmpeg", "-v", "error", "-ss", "%.3f" % (a - ps), "-t", "%.3f" % (b - a),
                                   "-i", "/downloads/bp/Page_%03d.mp3" % p, "-ac", "1", "-ar", str(SR),
                                   "-f", "s16le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(out, dtype=np.int16).astype(np.float32) / 32768.0


m = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=1, download_root="/tmp/models")
out = {}
for tag, t0, t1 in (("073", 806.0, 852.0), ("074", 1102.0, 1150.0)):
    x = extract(t0, t1)
    wav = "/tmp/bazzi_work/head_%s.wav" % tag
    with wave.open(wav, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((x * 32767).astype(np.int16).tobytes())
    segs, info = m.transcribe(wav, language="ar", word_timestamps=True, beam_size=5, vad_filter=False,
                              condition_on_previous_text=False)
    ws = []
    for s in segs:
        for w in (s.words or []):
            ws.append({"start": round(w.start + t0, 2), "end": round(w.end + t0, 2), "text": w.word.strip()})
    out[tag] = ws
    print("=== %s" % tag)
    print(" ".join("%.2f:%s" % (w["start"], w["text"]) for w in ws))
json.dump(out, open("/tmp/bazzi_work/heads_small.json", "w"), ensure_ascii=False, indent=1)
