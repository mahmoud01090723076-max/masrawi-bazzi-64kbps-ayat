import json,sys,subprocess,os
sys.path.insert(0,'/tmp/bazzi_work')
from checks import norm_ar, sim
from faster_whisper import WhisperModel
plan=json.load(open('/tmp/bazzi_work/plan_bazzi.json'))
surahs=[int(x) for x in sys.argv[1].split(',')]
out=sys.argv[2]
units=[u for u in plan['units'] if u.get('key') and int(u['key'][:3]) in surahs and u.get('expected')]
m=WhisperModel("small",device="cpu",compute_type="int8",cpu_threads=1,download_root="/tmp/models")
try: res=json.load(open(out))
except Exception: res={}
os.makedirs('/tmp/clips',exist_ok=True)
def hear(path):
    segs,_=m.transcribe(path,language="ar",word_timestamps=False,beam_size=1,vad_filter=False,condition_on_previous_text=False)
    t=" ".join(s.text for s in segs)
    ws=[norm_ar(w) for w in t.split() if norm_ar(w)]
    return ws
for u in units:
    k=u['key']
    if k in res: continue
    src='/tmp/bout/%s.mp3'%k
    h1='/tmp/clips/%s_a.mp3'%k; h2='/tmp/clips/%s_b.mp3'%k
    subprocess.run(['ffmpeg','-v','error','-y','-i',src,'-t','2.2','-ac','1','-ar','16000',h1],check=True)
    subprocess.run(['ffmpeg','-v','error','-y','-sseof','-2.2','-i',src,'-ac','1','-ar','16000',h2],check=True)
    a=hear(h1); b=hear(h2)
    ew=[norm_ar(x) for x in u['expected'].split()]
    s1=sim(ew[0],a[0]) if a else 0.0
    s2=sim(ew[-1],b[-1]) if b else 0.0
    res[k]={'s1':round(s1,2),'s2':round(s2,2),'n_exp':len(ew),'gf':a[0] if a else '','gl':b[-1] if b else ''}
    json.dump(res,open(out,'w'),ensure_ascii=False)
    os.remove(h1); os.remove(h2)
print('done',len(res))
