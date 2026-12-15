"""Extra gates for a built surah set.

Policy (user rule, 15 Dec 2026): a repeated ayah INSIDE its own file is the
reciter's deliberate repetition - keep it. Only content from a NEIGHBOURING
ayah inside a file is a defect. So autocorrelation and long durations are
INFORMATIONAL; the decision rests on edge matching (first word = first word of
the ayah, last word = last word), confirmed with the small model.
"""
import argparse, json, os, subprocess, sys, bisect, difflib
import numpy as np

SR = 8000
HOP = 80  # 10 ms at 8 kHz


def norm_ar(s):
    import re
    DIAC = re.compile("[\u064B-\u065F\u0670\u06D6-\u06ED\u08F0-\u08FF\u0640\u0653-\u0655\u06E1-\u06E9\u06DD-\u06DF\u0870-\u088F]")
    M = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه",
                       "ؤ": "و", "ئ": "ي", "ء": "", "ٓ": "", "ۥ": "و", "ۦ": "ي"})
    s = DIAC.sub("", s).translate(M)
    return "".join(c for c in s if "\u0600" <= c <= "\u06FF").strip()


def strip_prefix(w):
    for pre in ("وال", "بال", "فال", "كال", "ال", "و", "ف", "ب", "ل"):
        if w.startswith(pre) and len(w) > len(pre) + 1:
            return w[len(pre):]
    return w


def sim(a, b):
    a, b = strip_prefix(a), strip_prefix(b)
    if a == b:
        return 1.0
    return difflib.SequenceMatcher(None, a, b).ratio()


def decode(path, sr=SR):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", str(sr),
                          "-f", "s16le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def env_of(path):
    x = decode(path)
    n = len(x) // HOP
    return np.sqrt((x[:n * HOP].reshape(n, HOP) ** 2).mean(axis=1) + 1e-12)


def autocorr_peak(env, min_lag_s=3.0, max_lag_s=30.0):
    e = env - env.mean()
    n = len(e)
    if n < 400:
        return 0.0, 0.0
    best, bl = 0.0, 0.0
    lo = int(min_lag_s * 100)
    hi = min(int(max_lag_s * 100), n // 2)
    base = np.sqrt((e ** 2).sum())
    for lag in range(lo, hi, 5):
        a = e[:n - lag]
        b = e[lag:]
        d = np.sqrt((a ** 2).sum() * (b ** 2).sum())
        if d <= 0:
            continue
        c = float((a * b).sum() / d)
        if c > best:
            best, bl = c, lag / 100.0
    return best, bl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--asr-dir", default="/tmp/bazzi_work")
    ap.add_argument("--surahs", required=True)
    ap.add_argument("--rate", type=float, default=0.0)
    ap.add_argument("--skip-ac", action="store_true")
    ap.add_argument("--plans", default="", help="comma list of plan files to use for rate check")
    args = ap.parse_args()
    surahs = [int(x) for x in args.surahs.split(",")]
    plan = json.load(open(args.plan))
    units = [u for u in plan["units"] if u.get("key") and int(u["key"][:3]) in surahs]
    gw = []
    for pgn in plan["pages"]:
        f = os.path.join(args.asr_dir, "asr_%03d.json" % pgn)
        a = json.load(open(f))
        off = float(plan["page_offsets"][str(pgn)])
        for w in a["words"]:
            gw.append((w["start"] + off, w["end"] + off, w["norm"]))
    gw.sort()
    starts = [w[0] for w in gw]
    ends = [w[1] for w in gw]

    # rate baseline
    rates = []
    for u in units:
        if not u.get("expected"):
            continue
        n = len(u["expected"].split())
        rates.append((u["end"] - u["start"]) / max(1, n))
    med = float(np.median(rates))
    print("rate baseline: median %.3f s/word (n=%d), p10 %.3f p90 %.3f" % (
        med, len(rates), np.percentile(rates, 10), np.percentile(rates, 90)))
    ref = args.rate or med

    edge_bad, rate_bad, ac_bad, g18_bad = [], [], [], []
    for u in units:
        key = u["key"]
        mp3 = os.path.join(args.dir, key + ".mp3")
        if not os.path.exists(mp3):
            continue
        if not u.get("expected"):
            continue
        ew = [norm_ar(x) for x in u["expected"].split()]
        i0 = bisect.bisect_left(starts, u["start"])
        first = gw[i0][2] if i0 < len(gw) and starts[i0] < u["end"] else ""
        i1 = bisect.bisect_right(ends, u["end"]) - 1
        last = gw[i1][2] if i1 >= 0 and ends[i1] > u["start"] else ""
        s1, s2 = sim(ew[0], first), sim(ew[-1], last)
        if s1 < 0.55 or s2 < 0.55:
            edge_bad.append((key, round(s1, 2), round(s2, 2), ew[0], first, ew[-1], last))
        r = (u["end"] - u["start"]) / max(1, len(ew))
        if len(ew) <= 3:
            # short units: compare against the surah median with a wider band, and never
            # reject a one-word madd letter (الم، حم، يس...) which naturally runs 3-8x
            madd = len(ew) == 1 and ew[0] in ("الم", "المص", "المص", "حم", "عسق", "كهيعص", "طه",
                                              "طس", "طسم", "يس", "ص", "ق", "ن", "الر", "المر", "حمعسق")
            if not madd and (r > ref * 1.6 or r < ref * 0.6):
                rate_bad.append((key, "SHORT", round(r, 2), len(ew), round(u["end"] - u["start"], 1)))
        elif r > ref * 2.2 or r < ref * 0.35:
            rate_bad.append((key, "LONG", round(r, 2), len(ew), round(u["end"] - u["start"], 1)))
        # autocorrelation
        if args.skip_ac:
            continue
        e = env_of(mp3)
        c, lag = autocorr_peak(e)
        if c > 0.85:
            ac_bad.append((key, round(c, 3), round(lag, 1)))
    # gap-18: boundary gaps > 2 s between consecutive asr words inside the surah
    for a, b in zip(units, units[1:]):
        ta = a["end"]
        i = bisect.bisect_left(starts, ta)
        if i > 0 and i < len(gw):
            gap = gw[i][0] - gw[i - 1][1]
            if gap > 2.0 and a.get("expected") and b.get("expected"):
                last_a = [norm_ar(x) for x in a["expected"].split()][-1]
                first_b = [norm_ar(x) for x in b["expected"].split()][0]
                s_last = sim(last_a, gw[i - 1][2])
                s_first = sim(first_b, gw[i][2])
                if s_last < 0.55 or s_first < 0.55:
                    g18_bad.append((a["key"], b["key"], round(gap, 1), last_a, gw[i - 1][2],
                                    first_b, gw[i][2], round(s_last, 2), round(s_first, 2)))
    print("edge mismatches: %d" % len(edge_bad))
    for x in edge_bad[:12]:
        print("   ", x)
    print("rate INFO (long = allowed if edges match): %d" % len(rate_bad))
    for x in rate_bad[:12]:
        print("   ", x)
    print("autocorrelation INFO (repeat inside file = allowed): %d" % len(ac_bad))
    for x in ac_bad[:12]:
        print("   ", x)
    print("gap18 suspects: %d" % len(g18_bad))
    for x in g18_bad[:12]:
        print("   ", x)


if __name__ == "__main__":
    main()
