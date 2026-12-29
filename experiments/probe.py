import sys,time,json
from pathlib import Path
from kitchen import Board
from partner import Forecast
from arena.maps import generate,FAMILIES
import numpy as np
from collections import Counter

def episode(f,m,k,seed,depth,width,style='balanced',dbg=False):
    b=f.b
    rng=np.random.default_rng(seed)
    s=b.initial(m['starts'],rng.integers(4,size=2).tolist())
    visits=Counter()
    trace=b''
    total=0
    calls=0
    elapsed=time.perf_counter()
    for t in range(400):
        visits[s]+=1
        if not trace:
            trace=f.search(s,k,min(depth,400-t),width,style,visits)[:10]
            calls+=1
        a,c=divmod(trace[0],6)
        pred,rp=b.step(s,a,c)
        g=b.greedy(s,1-k,rng,style)
        if k: a=g
        else: c=g
        ns,r=b.step(s,a,c)
        total+=r
        if dbg and (dbg=='full' or ns[2:4]!=s[2:4]):
            print('%3d %d%d (%d %d) (%d %d) %d%d %2d %2d'%(t,a,c,s[0]//4%b.w,s[0]//4//b.w,s[1]//4%b.w,s[1]//4//b.w,ns[2],ns[3],ns[4],ns[5]),ns[-1],total)
        trace=trace[1:] if pred==ns else b''
        s=ns
    return total,calls,time.perf_counter()-elapsed
if __name__=='__main__':
    maps=json.loads(Path('public-maps.json').read_text())+[generate(f,1000+100*i) for i,f in enumerate(FAMILIES)]
    d,w=map(int,sys.argv[1:3])
    if len(sys.argv)>3:
        m=maps[int(sys.argv[3])]
        print(episode(Forecast(Board(m['grid'])),m,int(sys.argv[4]),42,d,w,dbg=sys.argv[5] if len(sys.argv)>5 else True))
    else:
        for m in maps:
            f=Forecast(Board(m['grid']))
            print(m['id'],*[episode(f,m,k,42,d,w) for k in range(2)])
