"""Optimize offline on public layouts. The key is the observed grid, never a test id."""
import os,json,sys,subprocess,time,argparse,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from kitchen import Board
from partner import DEFAULT
MAPS=json.loads((ROOT/'public-maps.json').read_text())
OUT=ROOT/'results'/'search'
def solve(job):
    exe,m,index,width,weights,seed,mode,jitter,penalty,poses=job
    b=Board(m['grid'])
    start=time.perf_counter()
    p,q=poses or b.initial(m['starts'])[:2]
    args=[b.w,b.h,p,q,400,width,mode,seed,jitter,penalty]
    lines=[' '.join(map(str,args)),*(row.replace(' ','.') for row in m['grid']),' '.join(map(str,weights))]
    out=subprocess.run([exe],input='\n'.join(lines)+'\n',capture_output=True,text=True,check=True).stdout
    score,last,num,*tokens=map(int,out.split())
    state=(p,q,1,1,23,99 if len(b.pots)==1 else 23,())
    earned=0
    deliveries=[]
    moves=[]
    for t,z in enumerate(tokens):
        a,c=divmod(z,6)
        state,r=b.step(state,a,c)
        if r:
            earned+=r
            deliveries.extend([t+1]*r)
    assert score==earned and last==len(tokens) and last<=400,(score,earned,last)
    record=dict(map=m['id'],index=index,args=args,weights=weights,score=score,deliveries=deliveries,
                steps=num,actions=tokens,seconds=time.perf_counter()-start)
    path=OUT/f"{m['id']}_{index}.json"
    path.write_text(json.dumps(record,separators=(',',':')))
    print('%22s %4s %3d %3d %6.2f'%(m['id'],index,score,last,record['seconds']),flush=True)
    return record
def jobs(args):
    for rep in range(args.count):
        for idx in args.ids:
            m=MAPS[idx]
            b=Board(m['grid'])
            j=args.start+rep
            mode=[0,1,3,1,3,3][j%6]
            penalty=[.0007,.0007,.0003,.001,.001,.002][j%6]
            jitter=[.005,.011,.017,.022,.018,.026][j%6]
            seed=1977+idx*33+j*373
            rng=np.random.default_rng(seed)
            if j==0:
                w=list(DEFAULT)
            else:
                w=json.loads((ROOT/'results'/f'train/AB_{[11,22,33][(j-1)%3]}.json').read_text())['weights']
                if j>3:
                    w=(np.array(w)*np.exp(rng.normal(0,.18,16))).tolist()
                    w[:3]=(np.array(w[:3])*(.73/(3*w[0]+w[1]+w[2]))).tolist()
            poses=None
            if j>=3 and j%3:
                # Neutral starts next to stations reduce rendezvous time.
                legal=[p for g in b.food for p in b.approach[g]]
                orig=b.initial(m['starts'])
                a,c=orig[:2]
                p=int(rng.choice([i for i in legal if i//4 in b.paths[a//4]] or [a]))
                opts=[i for i in legal if i//4 in b.paths[c//4] and i//4!=p//4]
                if not opts: opts=[i*4 for i in b.paths[c//4] if i!=p//4]
                q=int(rng.choice(opts))
                poses=(p,q)
            yield args.exe,m,j,args.width,w,seed,mode,jitter,penalty,poses
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--exe',required=True)
    parser.add_argument('--workers',type=int,default=6)
    parser.add_argument('--width',type=int,default=1200)
    parser.add_argument('--start',type=int,default=0)
    parser.add_argument('--count',type=int,default=1)
    parser.add_argument('--ids',nargs='+',type=int,default=list(range(10)))
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        recs=list(pool.map(solve,jobs(args)))
