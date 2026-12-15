"""Plan for the Bazzi master: global ASR-to-text alignment, hafs ayah boundaries.

Produces plan_bazzi.json in the same shape enc.py expects:
  pages, page_offsets (sec), units[{key,kind,start,end,cov,expected}], continuous_cuts
"""
import json, os, sys, difflib
import numpy as np
import subprocess

SR = 22050
HOP = 220
WORK = "/tmp/bazzi_work"
PAGES_DIR = "/downloads/bp"


def norm_ar(s):
    import re
    DIAC = re.compile("[\u064B-\u065F\u0670\u06D6-\u06ED\u08F0-\u08FF\u0640\u0653-\u0655\u06E1-\u06E9\u06DD-\u06DF\u0870-\u088F]")
    NORM_MAP = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه",
                              "ؤ": "و", "ئ": "ي", "ء": "", "ٓ": "", "ۥ": "و", "ۦ": "ي"})
    s = DIAC.sub("", s).translate(NORM_MAP)
    return "".join(ch for ch in s if "\u0600" <= ch <= "\u06FF").strip()


def decode(path, sr=SR):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-ac", "2", "-ar", str(sr),
                          "-f", "s16le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.int16).reshape(-1, 2).copy()


def envelope(x, sr=SR):
    mono = x.mean(axis=1).astype(np.float64)
    n = len(mono) // HOP
    rms = np.sqrt((mono[:n * HOP].reshape(n, HOP) ** 2).mean(axis=1)) / 32768.0
    return 20 * np.log10(np.maximum(rms, 1e-9))


def gap_cut(env, hop, t_a, t_b, page_median, pre=0.15, post=0.45, min_run=0.08):
    if t_b - t_a > 0.10:
        anchor = (t_a + t_b) / 2.0
        lo, hi = t_a - pre, t_b + post
    else:
        anchor = t_b - 0.025
        lo, hi = anchor - pre, anchor + post
    thr = page_median - 9.0
    i0 = max(0, int(lo / hop))
    i1 = min(len(env), int(hi / hop))
    seg = env[i0:i1]
    if len(seg) < 2:
        return t_b - 0.025, True
    quiet = seg < thr
    runs, i = [], 0
    while i < len(quiet):
        if quiet[i]:
            j = i
            while j < len(quiet) and quiet[j]:
                j += 1
            runs.append((i, j))
            i = j
        else:
            i += 1
    runs = [r for r in runs if (r[1] - r[0]) * hop >= min_run]
    if not runs:
        return t_b - 0.025, True
    best = min(runs, key=lambda r: abs((i0 + (r[0] + r[1]) / 2.0) * hop - anchor))
    return (i0 + (best[0] + best[1]) / 2.0) * hop, False


BASM = ["بسم", "الله", "الرحمن", "الرحيم"]


def is_basm(norm_words, i):
    if i + 3 >= len(norm_words):
        return False
    a, b, c, d = norm_words[i:i + 4]
    return a.startswith("بسم") and b.startswith("الله") and "رحمن" in c and "رحيم" in d


def main():
    pages = [int(x) for x in sys.argv[1].split(",")] if len(sys.argv) > 1 else list(range(1, 50))
    d = json.load(open(os.path.join(WORK, "bazzi_hafsidx.json")))
    W, A, P, S, surahs = d["words"], d["ayah_starts"], d["page_starts"], d["surah_starts"], d["surahs"]
    nwords = len(W)
    # ayah end helper
    def ayah_end(i):
        return A[i + 1] if i + 1 < len(A) else nwords
    import bisect
    SA = [max(0, bisect.bisect_right(A, w) - 1) for w in S] + [len(A)]
    def surah_of_ayah(i):
        return max(1, bisect.bisect_right(SA, i))
    def ayah_key(i):
        s = surah_of_ayah(i)
        return "%03d%03d" % (s, i - SA[s - 1] + 1)

    # page offsets / envelopes (cached)
    nstart, envs, total = {}, {}, 0
    for p in pages:
        ep = os.path.join(WORK, "env_%03d.npy" % p)
        npth = os.path.join(WORK, "ns_%03d.npy" % p)
        if os.path.exists(ep) and os.path.exists(npth):
            e = np.load(ep); ns = int(np.load(npth)[0])
        else:
            x = decode(os.path.join(PAGES_DIR, "Page_%03d.mp3" % p))
            e = envelope(x); ns = len(x)
            np.save(ep, e); np.save(npth, np.array([ns]))
            del x
        envs[p] = e; nstart[p] = total; total += ns
        print("page %d %.2fs" % (p, ns / SR), flush=True)

    # global asr stream
    gw, basms = [], []
    for p in pages:
        a = json.load(open(os.path.join(WORK, "asr_%03d.json" % p)))
        off = nstart[p] / SR
        for w in a["words"]:
            gw.append({"start": w["start"] + off, "end": w["end"] + off,
                       "text": w["text"], "norm": w["norm"], "page": p})
    norms = [w["norm"] for w in gw]
    skip = set()
    i = 0
    while i < len(gw):
        n0 = norms[i]
        if n0.startswith("بس"):
            hit = None
            for j in range(i + 1, min(i + 6, len(norms))):
                if not norms[j].endswith("يم"):
                    continue
                mid = norms[i + 1:j + 1]
                if not any(("رح" in x or "روح" in x) for x in mid):
                    continue
                dur = gw[j]["end"] - gw[i]["start"]
                if not (1.5 <= dur <= 9.0):
                    continue
                gap = gw[j + 1]["start"] - gw[j]["end"] if j + 1 < len(gw) else 9.0
                if gap < 0.20:
                    continue
                hit = j
                break
            if hit is not None and i > 0:
                basms.append((gw[i]["start"], gw[hit]["end"], i))
                skip |= set(range(i, hit + 1))
                i = hit + 1
                continue
        i += 1
    keep = [k for k in range(len(gw)) if k not in skip]
    print("asr words %d, basmalah occurrences %d, kept %d" % (len(gw), len(basms), len(keep)), flush=True)

    # text words for the page span
    w0, w1 = P[pages[0] - 1], (P[pages[-1]] if pages[-1] < len(P) else nwords)
    tstart = w0
    tw = [norm_ar(x) for x in W[tstart:w1]]
    got = [gw[k]["norm"] for k in keep]
    sm = difflib.SequenceMatcher(None, tw, got, autojunk=False)
    pairs = {}
    pt = pg = 0
    if os.environ.get("NW") == "1":
        import functools
        def _strip(w):
            for pre in ("وال", "بال", "فال", "كال", "ال", "و", "ف", "ب", "ل"):
                if w.startswith(pre) and len(w) > len(pre) + 1:
                    return w[len(pre):]
            return w
        @functools.lru_cache(maxsize=None)
        def _sc(a, b):
            if a == b:
                return 2.0
            x, y = _strip(a), _strip(b)
            r = 1.0 if x == y else difflib.SequenceMatcher(None, x, y).ratio()
            return (1.0 + r) if r >= 0.6 else -0.6
        n_, m_ = len(tw), len(got)
        GAP = -0.45
        B = int(os.environ.get("NWBAND", "250"))
        NEG = -1e9
        rows = []
        prev = {}
        ptr = []
        for i in range(n_ + 1):
            c = int(i * m_ / max(1, n_))
            lo, hi = max(0, c - B), min(m_, c + B)
            cur = {}
            pt_ = {}
            for j in range(lo, hi + 1):
                if i == 0:
                    cur[j] = j * GAP; pt_[j] = 2 if j else 0
                    continue
                best, bp = NEG, 0
                if j > 0 and (j - 1) in prev:
                    v = prev[j - 1] + _sc(tw[i - 1], got[j - 1])
                    best, bp = v, 1
                if j in prev:
                    v = prev[j] + GAP
                    if v > best: best, bp = v, 3
                if (j - 1) in cur:
                    v = cur[j - 1] + GAP
                    if v > best: best, bp = v, 2
                cur[j] = best; pt_[j] = bp
            ptr.append(pt_); prev = cur
        i, j = n_, m_
        while i > 0 or j > 0:
            bp = ptr[i].get(j, 0)
            if bp == 1:
                if _sc(tw[i - 1], got[j - 1]) > 0:
                    pairs[i - 1 + tstart] = keep[j - 1]
                i -= 1; j -= 1
            elif bp == 3:
                i -= 1
            elif bp == 2:
                j -= 1
            else:
                break
    for blk in ([] if os.environ.get("NW") == "1" else sm.get_matching_blocks()):
        nt, ng = blk.a - pt, blk.b - pg
        if nt > 0 and ng > 0:
            k = min(nt, ng)
            if abs(nt - ng) <= max(4, 0.25 * max(nt, ng)):
                for j in range(k):
                    pairs[pt + j + tstart] = keep[pg + j]
        for j in range(blk.size):
            pairs[blk.a + j + tstart] = keep[blk.b + j]
        pt, pg = blk.a + blk.size, blk.b + blk.size
    print("matched %d / %d text words (%.1f%%)" % (len(pairs), len(tw), 100.0 * len(pairs) / len(tw)), flush=True)

    # ayah boundaries inside the span
    ai0 = max(0, bisect.bisect_right(A, tstart) - 1)
    ayahs = []
    i = ai0
    while i < len(A) and A[i] < w1:
        ayahs.append(i); i += 1
    anchors = sorted(pairs.items())

    def time_of_word(wi):
        if wi in pairs:
            return gw[pairs[wi]]["start"], gw[pairs[wi]]["end"]
        prev = None; nxt = None
        for k, g in anchors:
            if k < wi:
                prev = (k, g)
            elif k > wi:
                nxt = (k, g); break
        if prev is None and nxt is None:
            return 0.0, 0.0
        if prev is None:
            return gw[nxt[1]]["start"], gw[nxt[1]]["start"]
        if nxt is None:
            return gw[prev[1]]["end"], gw[prev[1]]["end"]
        t0 = gw[prev[1]]["end"]; t1 = gw[nxt[1]]["start"]
        frac = (wi - prev[0]) / max(1, (nxt[0] - prev[0]))
        t = t0 + frac * max(0.0, t1 - t0)
        return t, t

    # units: basmalah units + ayah units
    units = []
    for (b0, b1, idx) in basms:
        # surah that starts right after this basmalah
        nxt = [k for k in keep if k > idx]
        if nxt:
            tw_next = None
            for k, g in anchors:
                if g >= nxt[0]:
                    tw_next = k; break
            if tw_next is not None:
                s = surah_of_ayah(max(0, bisect.bisect_right(A, tw_next) - 1))
                units.append({"kind": "basmalah", "key": "%03d000" % s, "start": b0, "end": b1,
                              "ayah": None, "cov": None})
    have = {u["key"] for u in units}
    diag = []
    for s_i in range(1, len(S)):
        w_first = S[s_i]
        if not (tstart <= w_first < w1):
            continue
        key0 = "%03d000" % (s_i + 1)
        if key0 in have:
            continue
        t1 = time_of_word(w_first)[0]
        cand = [w for w in gw if w["end"] <= t1 + 0.3 and w["start"] >= t1 - 25.0]
        if not cand:
            diag.append((key0, "NO_ASR_WORDS", round(t1, 2)))
            continue
        idx = None
        for j in range(len(cand) - 1, -1, -1):
            if cand[j]["norm"].endswith("يم") and len(cand[j]["norm"]) > 3:
                idx = j
                break
        if idx is None:
            diag.append((key0, "NO_RHIM", round(t1, 2), " ".join(w["text"] for w in cand[-6:])))
            continue
        j0 = idx
        while j0 > 0 and idx - j0 < 5 and (cand[j0]["start"] - cand[j0 - 1]["end"]) < 0.60:
            j0 -= 1
        b0 = max(0.0, cand[j0]["start"] - 0.35)
        b1 = cand[idx]["end"]
        dur = b1 - b0
        txt = " ".join(w["text"] for w in cand[j0:idx + 1])
        if 1.5 <= dur <= 9.0:
            units.append({"kind": "basmalah", "key": key0, "start": b0, "end": b1,
                          "ayah": None, "cov": None})
            have.add(key0)
            diag.append((key0, "ok %.2fs" % dur, round(b0, 2), round(b1, 2), txt))
        else:
            diag.append((key0, "BAD %.2fs" % dur, round(b0, 2), round(b1, 2), txt))
    for d in diag:
        print("BASM", d, flush=True)
    for i in ayahs:
        a0, a1 = A[i], ayah_end(i)
        if a1 > w1:
            a1 = w1
        s0, e0 = time_of_word(a0)
        s1, e1 = time_of_word(a1 - 1)
        cov = sum(1 for k in range(a0, a1) if k in pairs)
        units.append({"kind": "ayah", "key": ayah_key(i), "start": s0, "end": e1,
                      "ayah": i, "cov": [cov, a1 - a0],
                      "expected": " ".join(W[a0:a1])})
    units.sort(key=lambda u: u["start"])
    repaired = []
    for k in range(1, len(units)):
        if units[k]["start"] < units[k - 1]["end"] - 1e-6:
            repaired.append((units[k - 1]["key"], units[k]["key"],
                             round(units[k]["start"], 2), round(units[k - 1]["end"], 2)))
            units[k]["start"] = units[k - 1]["end"]
    for r in repaired:
        print("MONO_FIX", r, flush=True)
    # muqattaat / single-token first ayah: end must reach the next unit's start
    MUQ = set()
    fixed = []
    for k in range(len(units) - 1):
        u = units[k]
        if u.get("kind") != "ayah" or not u.get("expected"):
            continue
        toks = u["expected"].split()
        if len(toks) > 2:
            continue
        s_i = surah_of_ayah(u["ayah"])
        if u["ayah"] != SA[s_i - 1]:
            continue
        p0 = pairs.get(u["ayah"])
        nxt_ayah = u["ayah"] + 1
        nxt_tok = norm_ar(W[A[nxt_ayah]].split()[0]) if nxt_ayah < len(A) else ""
        q = None
        if p0 is None:
            import bisect as _bs
            p0 = _bs.bisect_left([w["start"] for w in gw], u["start"]) - 1
            if p0 < 0:
                p0 = 0
        if nxt_tok:
            for cand in range(p0 + 1, min(p0 + 12, len(gw))):
                if difflib.SequenceMatcher(None, gw[cand]["norm"], nxt_tok).ratio() >= 0.55:
                    q = cand
                    break
        if q is not None and gw[q]["start"] > u["start"]:
            fixed.append((u["key"], round(u["end"], 2), round(gw[q]["start"], 2)))
            u["end"] = gw[q]["start"]
            if units[k + 1]["start"] < u["end"]:
                units[k + 1]["start"] = u["end"]
        elif units[k + 1]["start"] > u["end"]:
            fixed.append((u["key"], round(u["end"], 2), round(units[k + 1]["start"], 2)))
            u["end"] = units[k + 1]["start"]
    for f in fixed:
        print("MUQ_FIX", f, flush=True)
    # cut points between consecutive units
    env = np.full(total // HOP + 2, -100.0, dtype=np.float32)
    med = {}
    for p in pages:
        e = envs[p]
        env[(nstart[p] + np.arange(len(e)) * HOP) // HOP] = e
        med[p] = float(np.median(e))
    hop = HOP / SR
    def page_of(t):
        s = int(t * SR)
        for p in pages:
            if nstart[p] <= s < nstart[p] + int(np.load(os.path.join(WORK, "ns_%03d.npy" % p))[0]):
                return p
        return pages[-1]
    cuts, cont = [0.0], []
    for k in range(1, len(units)):
        ta = units[k - 1]["end"]; tb = units[k]["start"]
        c, is_c = gap_cut(env, hop, ta, tb, med[page_of(tb)])
        cuts.append(c)
        if is_c:
            cont.append({"after": units[k - 1]["key"], "before": units[k]["key"], "t": round(c, 3)})
    cuts.append(total / SR)
    for k in range(1, len(cuts)):
        if cuts[k] <= cuts[k - 1]:
            cuts[k] = cuts[k - 1] + 0.05
    out = {"pages": pages, "total_dur": round(total / SR, 3),
           "page_offsets": {str(p): round(nstart[p] / SR, 4) for p in pages},
           "continuous_cuts": cont, "units": []}
    for k, u in enumerate(units):
        out["units"].append({"i": k, "kind": u["kind"], "key": u["key"],
                             "start": round(cuts[k], 4), "end": round(cuts[k + 1], 4),
                             "ayah": u["ayah"], "cov": u["cov"], "expected": u.get("expected")})
    json.dump(out, open(os.path.join(WORK, "plan_bazzi.json"), "w"), ensure_ascii=False, indent=1)
    print("plan: %d units, %.2fs, %d continuous cuts" % (len(units), total / SR, len(cont)))
    bad = [(u["key"], u["cov"]) for u in out["units"] if u["cov"] and u["cov"][0] / max(1, u["cov"][1]) < 0.5]
    print("low coverage:", bad[:20], len(bad))


if __name__ == "__main__":
    main()
