"""coverage.py <plan> <manifest> <ref_rate> <surah...> -> coverage ratio per surah.
coverage = share of ayat whose mp3 duration is within 0.3x..3x of words*ref_rate."""
import json, sys, statistics

plan = json.load(open(sys.argv[1]))
man = {f["key"]: f for f in json.load(open(sys.argv[2]))["files"]}
ref = float(sys.argv[3])
tot_ok = tot = 0
for s in sys.argv[4:]:
    units = [u for u in plan["units"] if u["key"] and u["key"][:3] == s and u["expected"]]
    ok = 0
    bad = []
    for u in units:
        n = len(u["expected"].split())
        d = man[u["key"]]["mp3_dur"] if u["key"] in man else (u["end"] - u["start"])
        r = d / (n * ref)
        if 0.3 <= r <= 3.0:
            ok += 1
        else:
            bad.append((u["key"], n, round(d, 2), round(r, 2)))
    cov = ok / len(units) if units else 0
    tot_ok += ok
    tot += len(units)
    print("%s ayat=%2d coverage=%.1f%% %s" % (s, len(units), 100 * cov, bad[:4]))
print("TOTAL ayat=%d coverage=%.1f%%" % (tot, 100 * tot_ok / tot))
