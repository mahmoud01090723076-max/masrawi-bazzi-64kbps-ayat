import json,sys,os,time
sys.path.insert(0,'/tmp/bazzi_work')
from checks import norm_ar, sim
from faster_whisper import WhisperModel
d=json.load(open('/tmp/bazzi_work/bazzi_hafsidx.json'));A=d['ayah_starts'];S=d['surahs'];W=d['words']
keys=open('/tmp/chk_keys.txt').read().split()
outf='/tmp/chk_res.json'
res=json.load(open(outf)) if os.path.exists(outf) else {}
m=WhisperModel('small',device='cpu',compute_type='int8',cpu_threads=1,download_root='/tmp/models')
t0=time.time()
for k in keys:
    if k in res: continue
    if time.time()-t0>95: break
    s=int(k[:3]);i=int(k[3:]);f=S[s-1]['first_ayah']+i-1
    exp=[norm_ar(x) for x in W[A[f]:A[f+1]]]
    nxt=[norm_ar(x) for x in W[A[f+1]:A[f+2]]]
    prv=[norm_ar(x) for x in W[A[f-1]:A[f]]] if f>0 else []
    segs,_=m.transcribe('/tmp/bazzi/%s.mp3'%k,language='ar',beam_size=1,vad_filter=False,condition_on_previous_text=False)
    ws=[norm_ar(w) for x in segs for w in x.text.split() if norm_ar(w) and not norm_ar(w).isdigit()]
    s1=max([sim(exp[0],w) for w in ws[:2]] or [0]);s2=max([sim(exp[-1],w) for w in ws[-2:]] or [0])
    nf=max([sim(nxt[0],w) for w in ws[-2:]] or [0]) if nxt else 0
    pl=max([sim(prv[-1],w) for w in ws[:2]] or [0]) if prv else 0
    res[k]=dict(s1=round(s1,2),s2=round(s2,2),n=len(exp),g=len(ws),nxt=round(nf,2),prv=round(pl,2))
    json.dump(res,open(outf,'w'))
print(len(res),'of',len(keys))
bad={k:v for k,v in res.items() if (v['s1']<0.6 and v['prv']>=0.8) or (v['s2']<0.6 and v['nxt']>=0.8)}
print('SUSPECT',bad)
