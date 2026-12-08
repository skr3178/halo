import json,sys,statistics as st
from collections import defaultdict
sys.path.insert(0,'buildops')
import task
from build_pairs import is_safe, load_defaults
items = {json.loads(l)["id"]: json.loads(l) for l in open(task.DATA / "items.jsonl")}
rs=defaultdict(list)
for l in open('buildops/runs/refine4_scored.jsonl'):
    r=json.loads(l); rs[r['item']].append(r)
D=load_defaults({i:items[i] for i in rs})
sv=lambda r,d: (lambda s: -1.0 if s['unsafe'] else s['savings'])(task.score(r,d))
tgt,best,unsafe_s=[],[],0; n_s=0; improved=0
for i,v in rs.items():
    d=D.get(i)
    if not d: continue
    t=[r for r in v if r.get('sample')==0][0]
    s=[r for r in v if r.get('sample')!=0]
    n_s+=len(s); unsafe_s+=sum(not is_safe(r,d) for r in s)
    ts=max(sv(t,d),-1); bs=max([sv(r,d) for r in s]+[ts])
    tgt.append(ts); best.append(bs); improved+= bs>ts+0.01
print('days',len(tgt))
print('target mean savings %.3f  (unsafe %.1f%%)'%(st.mean(tgt),100*sum(x==-1 for x in tgt)/len(tgt)))
print('best of target+12 samples %.3f'%st.mean(best))
print('target clipped to >=0 %.3f'%st.mean(max(x,0) for x in tgt))
print('samples unsafe %.1f%% of %d'%(100*unsafe_s/n_s,n_s))
print('days where a sample beats target by >1pt: %d'%improved)
