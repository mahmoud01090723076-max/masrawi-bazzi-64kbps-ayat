"""ratecheck.py <plan> <manifest> <surah...> -> per-unit rate vs the surah median; flags suspects."""
import json, statistics, sys

plan = json.load(open(sys.argv[1]))
man = {f["key"]: f for f in json.load(open(sys.argv[2]))["files"]}
surahs = sys.argv[3:]
for s in surahs:
    units = [u for u in plan["units"] if u["key"] and u["key"][:3] == s and u["expected"]]
    rows = []
    for u in units:
        n = len(u["expected"].split())
        d = man[u["key"]]["mp3_dur"] if u["key"] in man else (u["end"] - u["start"])
        rows.append((u["key"], n, d, d / n))
    med = statistics.median([r[3] for r in rows])
    flags = []
    for k, n, d, r in rows:
        thr = 2.2 if n <= 3 else 1.7
        if r > med * thr:
            flags.append((k, n, round(d, 2), round(r, 2), round(r / med, 2)))
    print("%s n=%d median=%.2f  suspects=%d %s" % (s, len(rows), med, len(flags), flags))
