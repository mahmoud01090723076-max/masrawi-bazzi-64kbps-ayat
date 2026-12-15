import json,sys,difflib
sys.path.insert(0,'/tmp/bazzi_work')
from checks import norm_ar, sim
from faster_whisper import WhisperModel
plan=json.load(open('/tmp/bazzi_work/plan_bazzi.json'))
surahs=[int(x) for x in sys.argv[1].split(',')]
limit=int(sys.argv[2]) if len(sys.argv)>2 else 10**9
out=sys.argv[3] if len(sys.argv)>3 else '/tmp/perfile_out.json'
units=[u for u in plan['units'] if u.get('key') and int(u['key'][:3]) in surahs and u.get('expected')]
m=WhisperModel("small",device="cpu",compute_type="int8",cpu_threads=1,download_root="/tmp/models")
try: res=json.load(open(out))
except Exception: res={}
for u in units[:limit]:
    k=u['key']
    if k in res: continue
    segs,info=m.transcribe('/tmp/bout/%s.mp3'%k,language="ar",word_timestamps=True,beam_size=5,vad_filter=False,condition_on_previous_text=False)
    ws=[norm_ar(w.word) for s in segs for w in (s.words or []) if norm_ar(w.word)]
    ew=[norm_ar(x) for x in u['expected'].split()]
    s1=sim(ew[0],ws[0]) if ws else 0.0
    s2=sim(ew[-1],ws[-1]) if ws else 0.0
    res[k]={'s1':round(s1,2),'s2':round(s2,2),'n_exp':len(ew),'n_got':len(ws),
            'got_first':ws[0] if ws else '','got_last':ws[-1] if ws else ''}
    json.dump(res,open(out,'w'),ensure_ascii=False)
bad=[(k,v) for k,v in res.items() if v['s1']<0.6 or v['s2']<0.6]
print('checked',len(res),'bad',len(bad))
for k,v in sorted(bad): print(k,v)
