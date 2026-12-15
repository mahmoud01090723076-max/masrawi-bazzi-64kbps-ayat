import json,sys,bisect
import numpy as np, subprocess
sys.path.insert(0,'/tmp/bazzi_work')
from checks import norm_ar, sim
SR=22050; HOP=220
plan=json.load(open('/tmp/bazzi_work/plan_bazzi.json'))
keys=sys.argv[1].split(',')
pages=[int(x) for x in plan['pages']]; poff={int(k):float(v) for k,v in plan['page_offsets'].items()}
gw=[]
for p in pages:
    a=json.load(open('/tmp/bazzi_work/asr_%03d.json'%p)); off=poff[p]
    for w in a['words']: gw.append((w['start']+off,w['end']+off,w['norm']))
gw.sort()
units=plan['units']; by={u['key']:u for u in units}
envs={}
def snap(t):
    p=max([q for q in pages if poff[q]<=t],default=pages[0])
    if p not in envs:
        raw=subprocess.run(["ffmpeg","-v","error","-i","/downloads/bp/Page_%03d.mp3"%p,"-ac","1","-ar",str(SR),"-f","s16le","-"],capture_output=True,check=True).stdout
        x=np.frombuffer(raw,dtype=np.int16).astype(np.float64)/32768.0; n=len(x)//HOP
        envs[p]=np.sqrt((x[:n*HOP].reshape(n,HOP)**2).mean(axis=1)+1e-12)
    e=envs[p]; hop=HOP/SR; i=int((t-poff[p])/hop); lo=max(0,i-14); hi=min(len(e),i+14)
    if hi<=lo: return t
    return poff[p]+(lo+int(np.argmin(e[lo:hi])))*hop
for k in keys:
    u=by.get(k); idx=[i for i,x in enumerate(units) if x['key']==k]
    if not u or not idx: print('missing',k); continue
    i=idx[0]; v=units[i+1] if i+1<len(units) else None
    lw=norm_ar(u['expected'].split()[-1])
    lo=bisect.bisect_left([w[0] for w in gw],u['end']-12.0)
    hi=bisect.bisect_right([w[0] for w in gw],u['end']+12.0)
    best=None
    for w in gw[lo:hi]:
        s=sim(w[2],lw)
        if best is None or s>best[0]: best=(s,w)
    if not best or best[0]<0.65:
        print('NO_MATCH',k,lw,best); continue
    s,w=best
    newt=snap(w[1]+0.03)
    print('FIX',k,'last=%s heard=%s s=%.2f old=%.2f new=%.2f'%(lw,w[2],s,u['end'],newt))
    u['end']=round(newt,4)
    if v: v['start']=round(newt,4)
json.dump(plan,open('/tmp/bazzi_work/plan_bazzi.json','w'),ensure_ascii=False,indent=1)
