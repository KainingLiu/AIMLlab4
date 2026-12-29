"""Collect receding-horizon decisions from noisy, interactive training episodes."""
from build_plans import *
def init(m,b,rng,index):
    starts=m['starts']
    if m['source']=='generated' or index%12==11:
        start=[]
        for x,y in starts:
            avail=sorted(i for i in b.paths[y*b.w+x] if i not in start)
            start.append(int(rng.choice(avail)))
        starts=[(a%b.w,a//b.w) for a in start]
    if index%2: starts=starts[::-1]
    return b.initial(starts,rng.integers(4,size=2).tolist())

def improve(job):
    args,idx,k,style=job
    m=MAPS[idx]
    b=Board(m['grid'])
    seed=3431+idx*37+style*7+k
    rng=np.random.default_rng(seed)
    slots=[init(m,b,rng,i) for i in range(args.episodes)]
    w=json.loads((ROOT/f'results/train/AB_{args.policy}.json').read_text())['weights']
    settings=[b.w,b.h,k,style,args.width,args.depth,args.mode,seed,args.episodes]
    lines=[' '.join(map(str,settings)),*(r.replace(' ','.') for r in m['grid']),
           ' '.join(map(str,w))]+[f'{s[0]} {s[1]}' for s in slots]
    target=ROOT/'results'/args.out/f'{idx}-{k}-{style}'
    start=time.perf_counter()
    proc=subprocess.run([args.exe,str(target.with_suffix('.txt'))],input='\n'.join(lines)+'\n',
                         capture_output=True,text=True,check=True)
    stats=[]
    for i,line in enumerate(proc.stdout.splitlines()):
        parts=line.split()
        stats.append(list(map(int,parts[:4])))
        if i<4:
            ns=slots[i]
            nr=0
            for a,c in zip(parts[4][::2],parts[4][1::2]):
                aa,cc=(int(c),int(a)) if k else (int(a),int(c))
                ns,r=b.step(ns,aa,cc)
                nr+=r
            assert nr==stats[-1][0],(m['id'],i,nr,stats[-1][0])
    data=np.asarray(stats)
    mean=data[:,0].mean()
    record=dict(map=m['id'],role=k,style=style,settings=settings,weights=w,
                columns=['orders','cumulative_queries','cumulative_model_steps','cache_size'],
                data=stats,seconds=time.perf_counter()-start)
    target.with_suffix('.json').write_text(json.dumps(record,separators=(',',':')))
    print('%20s %d %d mean %6.2f start %6.2f last %6.2f calls %6d time %6.1f'%(m['id'],k,style,mean,
           np.mean(data[:20,0]),np.mean(data[-20:,0]),stats[-1][1],record['seconds']),flush=True)
    return mean
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--exe',required=True)
    p.add_argument('--workers',type=int,default=10)
    p.add_argument('--episodes',type=int,default=180)
    p.add_argument('--depth',type=int,default=56)
    p.add_argument('--width',type=int,default=100)
    p.add_argument('--policy',type=int,default=22)
    p.add_argument('--out',default='response')
    p.add_argument('--mode',type=int,default=1)
    p.add_argument('--ids',nargs='+',type=int,default=list(range(10)))
    p.add_argument('--styles',nargs='+',type=int,default=[0])
    args=p.parse_args()
    (ROOT/'results'/args.out).mkdir(parents=True,exist_ok=True)
    jobs=[(args,i,k,s) for s in args.styles for i in args.ids for k in (0,1)]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        vals=list(pool.map(improve,jobs))
    print('mean',np.mean(vals))
