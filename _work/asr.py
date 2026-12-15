"""ASR per page for the Bazzi master, cached.  asr.py <from> <to> [model]"""
import json, os, sys, time

OUT = "/tmp/bazzi_work"
os.makedirs(OUT, exist_ok=True)
SR = 22050


def norm_ar(s):
    import re
    DIAC = re.compile("[\u064B-\u065F\u0670\u06D6-\u06ED\u08F0-\u08FF\u0640\u0653-\u0655\u06E1-\u06E9\u06DD-\u06DF\u0870-\u088F]")
    NORM_MAP = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه",
                              "ؤ": "و", "ئ": "ي", "ء": "", "ٓ": "", "ۥ": "و", "ۦ": "ي"})
    s = DIAC.sub("", s).translate(NORM_MAP)
    return "".join(ch for ch in s if "\u0600" <= ch <= "\u06FF").strip()


def main():
    a, b = int(sys.argv[1]), int(sys.argv[2])
    model_name = sys.argv[3] if len(sys.argv) > 3 else "base"
    from faster_whisper import WhisperModel
    m = WhisperModel(model_name, device="cpu", compute_type="int8", cpu_threads=1,
                     download_root="/tmp/models")
    for p in range(a, b + 1):
        cp = os.path.join(OUT, ("asr_%03d.json" % p) if model_name == "base" else ("asr_%s_%03d.json" % (model_name, p)))
        if os.path.exists(cp):
            d = json.load(open(cp))
            print("page %d cached %d words" % (p, len(d["words"])), flush=True)
            continue
        src = "/downloads/bp/Page_%03d.mp3" % p
        t = time.time()
        segs, info = m.transcribe(src, language="ar", word_timestamps=True, beam_size=5,
                                  vad_filter=False, condition_on_previous_text=False)
        words = []
        for s in segs:
            for w in (s.words or []):
                txt = w.word.strip()
                n = norm_ar(txt)
                if not n:
                    continue
                words.append({"start": round(w.start, 3), "end": round(w.end, 3),
                              "text": txt, "norm": n})
        json.dump({"page": p, "duration": info.duration, "model": model_name, "words": words},
                  open(cp, "w"), ensure_ascii=False)
        print("page %d %.1fs -> %d words in %.1fs" % (p, info.duration, len(words), time.time() - t), flush=True)


if __name__ == "__main__":
    main()
