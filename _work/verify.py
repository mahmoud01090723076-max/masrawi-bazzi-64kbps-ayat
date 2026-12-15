"""Verify flagged units with small ASR on the produced mp3: first/last word vs expected."""
import json, sys
from faster_whisper import WhisperModel

plan = json.load(open("/tmp/bazzi_work/plan2.json"))
by = {u["key"]: u for u in plan["units"] if u["key"]}
m = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=1, download_root="/tmp/models")
for key in sys.argv[1:]:
    u = by[key]
    p = "/tmp/bazzi_out/%s.mp3" % key
    segs, info = m.transcribe(p, language="ar", word_timestamps=True, beam_size=5, vad_filter=False,
                              condition_on_previous_text=False, initial_prompt=u["expected"] or "بسم الله الرحمن الرحيم")
    ws = []
    for s in segs:
        for w in (s.words or []):
            t = w.word.strip()
            if t:
                ws.append(t)
    exp = (u["expected"] or "بِسۡمِ ٱللَّهِ ٱلرَّحۡمَٰنِ ٱلرَّحِيمِ").split()
    print("%s exp: %s ... %s" % (key, exp[0], exp[-1]))
    print("      got: %s ... %s   (dur %.2f, %d words)" % (ws[0] if ws else "-", ws[-1] if ws else "-",
                                                           float(info.duration), len(ws)), flush=True)
