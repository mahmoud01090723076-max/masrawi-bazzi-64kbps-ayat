import json,sys,bisect,difflib
sys.path.insert(0,'/tmp/bazzi_work')
from checks import norm_ar, sim
plan=json.load(open('/tmp/bazzi_work/plan_bazzi.json'))
surahs=[int(x) for x in sys.argv[1].split(',')]
units=[u for u in plan['units'] if u.get('key') and int(u['key'][:3]) in surahs and u.get('expected')]
gw=[]
for p in plan['pages']:
    a=json.load(open('/tmp/bazzi_work/asr_%03d.json'%p)); off=float(plan['page_offsets'][str(p)])
    for w in a['words']: gw.append((w['start']+off,w['end']+off,w['norm']))
gw.sort(); starts=[w[0] for w in gw]; ends=[w[1] for w in gw]
by={u['key']:u for u in units}
for u in units:
    ew=[norm_ar(x) for x in u['expected'].split()]
    i0=bisect.bisect_left(starts,u['start']); first=gw[i0][2] if i0<len(gw) and starts[i0]<u['end'] else ''
    i1=bisect.bisect_right(ends,u['end'])-1; last=gw[i1][2] if i1>=0 and ends[i1]>u['start'] else ''
    s1,s2=sim(ew[0],first),sim(ew[-1],last)
    if s1<0.55 or s2<0.55:
        k=int(u['key'][:3]); n=int(u['key'][3:])
        nk='%03d%03d'%(k,n+1)
        nx=by.get(nk)
        nfirst=norm_ar(nx['expected'].split()[0]) if nx and nx.get('expected') else ''
        flag=''
        if nfirst and sim(last,nfirst)>=0.6: flag='REAL_NEXT_IN_FILE'
        elif s1<0.55 and sim(first,ew[0])<0.55:
            prev='%03d%03d'%(k,n-1); pv=by.get(prev)
            plast=norm_ar(pv['expected'].split()[-1]) if pv and pv.get('expected') else ''
            if plast and sim(first,plast)>=0.6: flag='REAL_PREV_TAIL'
        print('%-8s s1=%.2f s2=%.2f exp[%s..%s] got[%s..%s] %s'%(u['key'],s1,s2,ew[0],ew[-1],first,last,flag))
