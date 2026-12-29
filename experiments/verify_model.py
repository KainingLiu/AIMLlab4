"""Cross-check every transition with the unmodified, pinned course Engine."""
import json, time, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
from kitchen import Board, layout, from_ob
from arena.engine import Engine
from arena.maps import generate,FAMILIES
from policy_lib import greedy

def verify(m, n=4):
    b=Board(m['grid'])
    engine=Engine(m)
    obs=engine.reset(dict(env_seeds=list(range(501,501+n)),random_spawn=m['source']=='generated',swap_starts=True))
    assert all(layout(o)==b.grid for o in obs)
    states=[from_ob(b,o) for o in obs]
    r1=np.random.default_rng(431)
    r2=np.random.default_rng(431)
    orders=0
    random=np.random.default_rng(1234)
    stats=[0,0,0,0]
    for t in range(400):
        actions=[[],[]]
        expected=[]
        for i,(s,o) in enumerate(zip(states,obs)):
            for k in (0,1):
                style=('balanced','patient','delivery')[(i+2*k)%3]
                a=greedy(o,k,r1,style=style)
                pred=b.greedy(s,k,r2,style)
                assert a==pred,(m['id'],t,i,s,k,a,pred,style)
                if i==n-1 or (i==n-2 and t%7==0): a=int(random.integers(6))
                actions[k].append(a)
            aa,cc=actions[0][-1],actions[1][-1]
            ns,r=b.step(s,aa,cc)
            expected.append(r)
            stats[0]+=int(aa==5 or cc==5)
            stats[1]+=int(aa==cc==5)
            stats[2]+=int(s[-1]!=ns[-1])
            stats[3]+=int(ns[0]!=b.moves[s[0]][aa] or ns[1]!=b.moves[s[1]][cc])
            states[i]=ns
        obs,rr,_=engine.step(*actions)
        np.testing.assert_equal(rr,expected)
        orders+=sum(expected)
        for i,o in enumerate(obs):
            assert states[i]==from_ob(b,o),(m['id'],t,i,states[i],from_ob(b,o))
    return dict(map=m['id'],steps=n*400,orders=orders,interact=stats[0],both_interact=stats[1],loose_change=stats[2],collisions=stats[3])

if __name__=='__main__':
    t=time.perf_counter()
    maps=json.loads(Path('public-maps.json').read_text())+[generate(f,1000+100*i) for i,f in enumerate(FAMILIES)]
    records=[]
    for m in maps:
        r=verify(m)
        print(r,flush=True)
        records.append(r)
    Path('results/model_check.json').write_text(json.dumps(dict(records=records,wall=time.perf_counter()-t),indent=2))
