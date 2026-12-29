"""Episodic policy search by the cross-entropy method. All decisions use the
current board and the history of the same episode. No OJ data is consumed.
Run at project root. See the replication instructions for the command line.
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import argparse, json, math, os, sys, time
import numpy as np
from kitchen import Board
from joint import Joint
from partner import Forecast, DEFAULT
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(1,str(ROOT/'src'))
from arena.maps import FAMILIES,generate

PUBLIC=json.loads((ROOT/'public-maps.json').read_text())
TRAIN=PUBLIC+[generate(f,1000+100*i) for i,f in enumerate(FAMILIES) if i>0]
DEV=[generate(f,1000+100*i+d) for i,f in enumerate(FAMILIES) for d in (20,40)]
assert not {tuple(m['grid']) for m in TRAIN}&{tuple(m['grid']) for m in DEV}
assert len({tuple(m['grid']) for m in TRAIN+DEV})==len(TRAIN+DEV)
OUT=ROOT/'results'/'train'
SEEDS=(11,22,33)
VARIANTS=('base','A','B','AB')
@lru_cache(maxsize=64)
def board(grid):
    return Board(grid)

def reset(m,seed):
    b=board(tuple(m['grid']))
    rng=np.random.default_rng(seed)
    starts=m['starts']
    if m['source']=='generated':
        start=[]
        for x,y in starts:
            avail=sorted(i for i in b.paths[y*b.w+x] if i not in start)
            start.append(int(rng.choice(avail)))
        starts=[(a%b.w,a//b.w) for a in start]
    if seed%2: starts=starts[::-1]
    s=b.initial(starts,rng.integers(4,size=2).tolist())
    return b,s

def play(m,k,seed,weights,variant,style='balanced',record=False):
    b,s=reset(m,seed)
    rng=np.random.default_rng(seed+30000)
    f=Forecast(b,weights)
    enhanced='B' in variant
    pred='A' in variant
    depth,width=(22,10) if enhanced else (9,4)
    plan=b''
    if k==-1:
        joint=Joint(b,f)
        path=joint.solve(s,400,14 if enhanced else 4)[2]
        plan=path+bytes([28])*(400-len(path))
    count=0
    learned=Counter()
    deliveries=[]
    trace=[]
    for t in range(400):
        if k==-1:
            a,c=divmod(plan[t],6)
        else:
            learned[s]+=1
            if not plan:
                plan=f.search(s,k,min(depth,400-t),width,'balanced',learned,0 if pred else 2)[:8]
            a,c=divmod(plan[0],6)
            expected,_=b.step(s,a,c)
            ally=b.greedy(s,1-k,rng,style)
            if k: a=ally
            else: c=ally
        ns,r=b.step(s,a,c)
        if k!=-1:
            # External changes trigger replanning, ignoring unmodelled changes
            # in the peer's pose in the static-peer ablation.
            ok=ns==expected if pred else ns[k]==expected[k] and ns[2:]==expected[2:]
            plan=plan[1:] if ok else b''
        if record: trace.append((s,a,c,r))
        s=ns
        count+=r
        if r: deliveries.extend([t+1]*r)
    return count,deliveries,trace

def cases(gen):
    # Matched across every candidate, variant and seed, changing initial states
    # and teammate random streams between iterations.
    return [(i,(gen+i)%2,27000+100*gen+5*i+gen%2) for i in range(len(TRAIN))]+[
        ((3*gen+2*j)%len(TRAIN),-1,28000+100*gen+2*j+gen%2) for j in range(4)]

def test_batch(param,variant,tasks):
    weights=tuple(map(float,param))
    return [play(TRAIN[i],k,seed,weights,variant)[0] for i,k,seed in tasks]

def optimize(job):
    variant,seed,gens,n=job
    rng=np.random.default_rng(seed)
    start=time.perf_counter()
    base=np.array(DEFAULT)
    # Broad prior including weak distance gradients. Cross-entropy updates
    # maximize team deliveries without adding intermediate reward.
    prior=np.array([.15,.04,.175,.08,.09,.05,.03,.011,.004,.004,.003,.003,.01,.045,.01,.06])
    mu=np.log(prior/base)+rng.normal(0,.16,len(base))
    sigma=np.full_like(base,.64)
    def policy(theta):
        w=base*np.exp(np.clip(theta,-2.3,1.2))
        w[:3]*=min(1.,.775/(3*w[0]+w[1]+w[2]))
        w[0]=max(.08,w[0])
        w[3]=min(.19,w[3])
        w[4]=min(.17,w[4])
        return w
    history=[]
    path=OUT/f'{variant}_{seed}.json'
    steps=0
    checkpoints=[]
    for gen in range(gens+1):
        tasks=cases(gen)
        current=policy(mu)
        episode_orders=test_batch(current,variant,tasks)
        steps+=400*len(tasks)
        check_tasks=cases(100) if gen%3==0 or gen==gens else []
        curves=test_batch(current,variant,check_tasks)
        if curves:
            checkpoints.append((sum(curves),gen,current.tolist()))
            steps+=400*len(curves)
        log=dict(iteration=gen,weights=current.tolist(),orders=episode_orders,cases=tasks,probe_orders=curves,
                 joint_steps=steps,elapsed=time.perf_counter()-start)
        if gen<gens:
            noise=rng.normal(size=(n//2,len(mu)))
            pop=mu+np.concatenate((noise,-noise))*sigma
            scores=[test_batch(policy(q),variant,tasks) for q in pop]
            steps+=n*400*len(tasks)
            # The highest-return quartile estimates the new search distribution.
            elite_idx=np.argsort(-np.sum(scores,axis=1),kind='stable')[:max(2,n//4)]
            elite=pop[elite_idx]
            mu=.22*mu+.78*elite.mean(axis=0)
            sigma=np.maximum(.12,.55*sigma+.45*elite.std(axis=0))
            log.update(candidates=[policy(q).tolist() for q in pop],candidate_orders=scores,
                       elite=elite_idx.tolist(),sigma=sigma.tolist())
        history.append(log)
        chosen=max(checkpoints,key=lambda z:(z[0],z[1]))
        result=dict(variant=variant,seed=seed,method='CEM',iterations=gens,population=n,
                    roles='-1: joint, 0/1: controlled role with balanced partner',probe_cases=cases(100),
                    train_maps=[m['id'] for m in TRAIN],joint_steps=steps,
                    elapsed=time.perf_counter()-start,history=history,selected_iteration=chosen[1],
                    weights=chosen[2],done=gen==gens)
        tmp=path.with_suffix('.tmp')
        tmp.write_text(json.dumps(result,separators=(',',':')))
        tmp.replace(path)
        print(variant,seed,gen,steps,round(np.mean(episode_orders),3),sum(curves),round(result['elapsed'],2),flush=True)
    return variant,seed,result['elapsed']

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=12)
    p.add_argument('--iterations',type=int,default=12)
    p.add_argument('--population',type=int,default=12)
    p.add_argument('--variants',nargs='+',default=VARIANTS)
    p.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
    args=p.parse_args()
    assert args.population%2==0
    OUT.mkdir(exist_ok=True,parents=True)
    jobs=[(v,s,args.iterations,args.population) for v in args.variants for s in args.seeds]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        print(list(pool.map(optimize,jobs)))
