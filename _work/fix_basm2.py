"""Detect the 6 missed basmalas with small ASR (fuzzy 4-word match), split plan -> plan2.json."""
import json, subprocess, re, wave
import numpy as np
from faster_whisper import WhisperModel

SR = 8000
HOP = 80
PLAN = "/tmp/bazzi_work/plan_bazzi.json"
PAGES = "/downloads/bp"
DIAC = re.compile("[\u064B-\u065F\u0670\u06D6-\u06ED\u08F0-\u08FF\u0640\u0653-\u0655\u06E1-\u06E9\u06DD-\u06DF\u0870-\u088F]")
NM = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه", "ؤ": "و", "ئ": "ي", "ء": "", "ٓ": "", "ۥ": "و", "ۦ": "ي"})


def norm(s):
    s = DIAC.sub("", s).translate(NM)
    return "".join(c for c in s if "\u0600" <= c <= "\u06FF").strip()


def is_basm(ws, i):
    if i + 3 >= len(ws):
        return False
    a, b, c, d = [ws[i + k]["norm"] for k in range(4)]
    return a.startswith("بسم") and b.startswith("الله") and "رحمن" in c and "رحيم" in d


plan = json.load(open(PLAN))
pages = [int(x) for x in plan["pages"]]
poff = {int(k): float(v) for k, v in plan["page_offsets"].items()}
pdur = {}
for p in pages:
    pdur[p] = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                    "-of", "csv=p=0", "%s/Page_%03d.mp3" % (PAGES, p)],
                                   capture_output=True, text=True).stdout.strip())


def extract(t0, t1):
    out = b""
    for p in pages:
        ps, pe = poff[p], poff[p] + pdur[p]
        a, b = max(t0, ps), min(t1, pe)
        if b > a:
            out += subprocess.run(["ffmpeg", "-v", "error", "-ss", "%.3f" % (a - ps), "-t", "%.3f" % (b - a),
                                   "-i", "%s/Page_%03d.mp3" % (PAGES, p), "-ac", "1", "-ar", str(SR),
                                   "-f", "s16le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(out, dtype=np.int16).astype(np.float32) / 32768.0


def env_of(x):
    n = len(x) // HOP
    return 20 * np.log10(np.maximum(np.sqrt((x[:n * HOP].reshape(n, HOP) ** 2).mean(1)), 1e-9))


def gap_cut(e, med, t_a, t_b, x0, pre=0.20, post=0.50, min_run=0.06):
    lo, hi = max(t_a, x0) - pre, t_b + post
    i0 = max(0, int((lo - x0) * 100))
    i1 = min(len(e), int((hi - x0) * 100))
    seg = e[i0:i1]
    if len(seg) < 3:
        return None
    quiet = seg < med - 9.0
    runs, i = [], 0
    while i < len(quiet):
        if quiet[i]:
            j = i
            while j < len(quiet) and quiet[j]:
                j += 1
            runs.append((i, j)); i = j
        else:
            i += 1
    runs = [r for r in runs if (r[1] - r[0]) * HOP / SR >= min_run]
    if not runs:
        return None
    anchor = (t_a + t_b) / 2.0 - x0
    best = min(runs, key=lambda r: abs((i0 + (r[0] + r[1]) / 2.0) * HOP / SR - anchor))
    return x0 + (i0 + (best[0] + best[1]) / 2.0) * HOP / SR


TARGETS = [77, 81, 82, 85, 100, 110]
m = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=1, download_root="/tmp/models")
fix = {}
for n in TARGETS:
    u1 = [x for x in plan["units"] if x["key"] == "%03d001" % n][0]
    prev = plan["units"][u1["i"] - 1]
    t0 = prev["start"] - 1.0
    t1 = u1["end"] + 8.0
    x = extract(t0, t1)
    wav = "/tmp/bazzi_work/w2_%03d.wav" % n
    with wave.open(wav, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((x * 32767).astype(np.int16).tobytes())
    segs, info = m.transcribe(wav, language="ar", word_timestamps=True, beam_size=5, vad_filter=False,
                              condition_on_previous_text=False,
                              initial_prompt="بسم الله الرحمن الرحيم " + u1["expected"])
    ws = []
    for s in segs:
        for w in (s.words or []):
            t = norm(w.word.strip())
            if t:
                ws.append({"start": round(w.start + t0, 3), "end": round(w.end + t0, 3), "norm": t})
    idx = [i for i in range(len(ws)) if is_basm(ws, i)]
    e = env_of(x); med = float(np.median(e))
    # choose the basmala occurrence closest to u1.start
    if not idx:
        print("%03d NO BASMALA FOUND (window %.2f-%.2f)" % (n, t0, t1), flush=True)
        fix[n] = {"ok": False, "window": [t0, t1], "asr": ws[:8]}
        continue
    i = min(idx, key=lambda k: abs(ws[k]["start"] - u1["start"]))
    b0, b1 = ws[i]["start"], ws[i + 3]["end"]
    nxt = ws[i + 4]["start"] if i + 4 < len(ws) else b1 + 0.5
    c1 = gap_cut(e, med, prev["end"], b0, t0) if b0 - prev["end"] > 1.2 else prev["end"]
    c2 = gap_cut(e, med, b1, nxt, t0)
    if c2 is None:
        c2 = b1 + 0.10
    fix[n] = {"ok": True, "prev_end": prev["end"], "basm_asr": [b0, b1], "next_asr": nxt,
              "cut1": round(c1, 3), "cut2": round(c2, 3), "dur": round(c2 - c1, 2)}
    print("%03d basm %.2f-%.2f -> cut %.3f..%.3f dur=%.2f (u1 was %.2f-%.2f)" % (
        n, b0, b1, c1, c2, c2 - c1, u1["start"], u1["end"]), flush=True)
json.dump(fix, open("/tmp/bazzi_work/basm_fix2.json", "w"), ensure_ascii=False, indent=1)
