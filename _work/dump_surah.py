"""dump_surah.py t0 t1 out.json [prompt] -> small ASR words with absolute times (no env print)."""
import json, subprocess, sys, wave
import numpy as np
from faster_whisper import WhisperModel
sys.path.insert(0, "/tmp/bazzi_work")
from asrfilter import strip_tail

plan = json.load(open("/tmp/bazzi_work/plan7.json"))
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
wav = "/tmp/bazzi_work/ds.wav"
with wave.open(wav, "wb") as w:
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(8000)
    w.writeframes((x * 32767).astype(np.int16).tobytes())
m = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=1, download_root="/tmp/models")
prompt = sys.argv[4] if len(sys.argv) > 4 else None
segs, info = m.transcribe(wav, language="ar", word_timestamps=True, beam_size=5, vad_filter=False,
                          condition_on_previous_text=False, initial_prompt=prompt)
ws = [{"start": round(w.start + t0, 3), "end": round(w.end + t0, 3), "text": w.word.strip()}
      for s in segs for w in (s.words or []) if w.word.strip()]
ws, dropped = strip_tail(ws, t0 + float(info.duration))
json.dump({"t0": t0, "t1": t1, "words": ws, "dropped": [d["text"] for d in dropped]},
          open(sys.argv[3], "w"), ensure_ascii=False, indent=1)
print("words %d, dropped %d" % (len(ws), len(dropped)))
print(" ".join("%.2f:%s" % (w["start"], w["text"]) for w in ws))
