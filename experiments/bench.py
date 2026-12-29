"""Evaluate the delivered archive in fresh workers. No inference imports from src."""
import argparse,collections,gc,hashlib,importlib.util,json,os,sys,tempfile,time,zipfile
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from kitchen import Board,from_ob
from arena.maps import generate,FAMILIES
from policy_lib import greedy

PUBLIC=json.loads((ROOT/'public-maps.json').read_text())
DEV=[generate(f,1000+100*j+c) for j,f in enumerate(FAMILIES) for c in (20,40)]

def load_zip(zpath,folder):
    now=time.perf_counter()
    with zipfile.ZipFile(zpath) as z:
        assert z.namelist()==['submission.py'] and z.testzip() is None
        target=Path(folder)/'submission.py'
        data=z.read('submission.py')
        target.write_bytes(data)
    obj=importlib.util.spec_from_file_location('cook_model',target)
    mod=importlib.util.module_from_spec(obj)
    obj.loader.exec_module(mod)
    return mod,time.perf_counter()-now,hashlib.sha256(data).hexdigest()

def start_states(m,b,seeds):
    ans=[]
    for i,n in enumerate(seeds):
        rng=np.random.default_rng(n)
        pos=[]
        for x,y in m['starts']:
            j=x+y*b.w
            if m['source']=='generated': j=int(rng.choice(sorted(k for k in b.paths[j] if k not in pos)))
            pos.append(j)
        if i%2:pos.reverse()
        ans.append(b.initial([(v%b.w,v//b.w) for v in pos],rng.integers(4,size=2).tolist()))
    return ans

def condition(mod,folder,m,b,engine,seeds,style,role,record=None):
    n=len(seeds)
    now=time.perf_counter()
    if engine is not None:
        obs=engine.reset(dict(env_seeds=seeds,random_spawn=m['source']=='generated',swap_starts=True))
        states=[from_ob(b,o) for o in obs]
    else:
        states=start_states(m,b,seeds)
        obs=[b.observation(s,0) for s in states]
    start=states.copy()
    roles=list((0,1) if style=='self' else () if style in ('rule','random') else (role,))
    agents={k:mod.Agent(str(folder)) for k in roles}
    for k,agent in agents.items():agent.reset([r*2+k for r in seeds],k)
    rands=[[np.random.default_rng(139001+2*r+k) for r in seeds] for k in range(2)]
    infer=[]
    scores=np.zeros(n)
    hist=[[] for _ in range(n)]
    for t in range(400):
        actions=[]
        for k in (0,1):
            if k in roles:
                t1=time.perf_counter()
                act=agents[k].act_batch(obs)
                infer.append(time.perf_counter()-t1)
                assert type(act) is list and len(act)==n and all(type(a) is int and 0<=a<6 for a in act)
            elif style=='random':
                act=[int(r.integers(6)) for r in rands[k]]
            elif style=='idle':
                act=[4]*n
            elif engine is not None:
                act=[greedy(o,k,r,'balanced' if style=='rule' else style) for o,r in zip(obs,rands[k])]
            else:
                act=[b.greedy(s,k,r,'balanced' if style=='rule' else style) for s,r in zip(states,rands[k])]
            actions.append(act)
        if engine is not None:
            obs,rewards,_=engine.step(*actions)
            if record:
                states=[from_ob(b,o) for o in obs]
        else:
            pairs=[b.step(s,a,c) for s,a,c in zip(states,*actions)]
            states=[s for s,r in pairs]
            rewards=[r for s,r in pairs]
            if t<399: obs=[b.observation(s,t+1) for s in states]
        scores+=rewards
        if record:
            for ix,s in enumerate(states):
                hist[ix].append([actions[0][ix],actions[1][ix],s,int(rewards[ix])])
    if record:
        worst=int(scores.argmin())
        target=record/f"{m['id']}_{style}_{role}.json"
        target.write_text(json.dumps(dict(spec=m,initial=start[worst],episode=worst,env_seed=seeds[worst],
                            steps=hist[worst],score=int(scores[worst])),separators=(',',':')))
    return dict(map=m['id'],family=m['family'],known=m in PUBLIC,role=role,partner=style,seeds=seeds,
                orders=scores.astype(int).tolist(),mean=float(scores.mean()),sd=float(scores.std(ddof=1)),
                zero=float((scores==0).mean()),wall=time.perf_counter()-now,infer=sum(infer),
                max_call=max(infer,default=0),p95_call=float(np.percentile(infer,95)) if infer else 0.)

def worker(task):
    args,idx,m=task
    if args.official:
        from arena.engine import Engine
        engine=Engine(m)
    else: engine=None
    b=Board(m['grid'])
    seeds=[args.seed+ix+idx*100 for ix in range(args.episodes)]
    out=ROOT/'results'/args.out
    with tempfile.TemporaryDirectory(prefix='kitchen_eval_') as folder:
        mod,sec,digest=load_zip(ROOT/'packages'/(args.tag+'.zip'),folder)
        cases=[]
        for style in args.styles:
            for k in ([-1] if style in ['self','rule','random'] else [0,1]):
                r=condition(mod,folder,m,b,engine,seeds,style,k,out/'traces' if args.trace else None)
                cases.append(r)
                print('%19s %8s %2d %6.2f max %5.3f infer %6.2f'%(m['id'],style,k,r['mean'],r['max_call'],r['infer']),flush=True)
        file=out/(m['id']+'.json')
        file.write_text(json.dumps(dict(source=digest,official=args.official,load_time=sec,conditions=cases),indent=1))
    if args.official:
        import jax
        del engine
        jax.clear_caches()
        gc.collect()
    return cases
def summary(results):
    groups=collections.defaultdict(list)
    for r in results:
        if r['partner'] in ('random','rule','idle'):continue
        groups[r['known'],r['partner']=='self',r['family'],r['map']].append(r['mean'])
    def agg(known,same):
        av=[]
        for f in FAMILIES:
            vals=[np.mean(v) for (a,b,fam,_),v in groups.items() if (a,b,fam)==(known,same,f)]
            if vals:av.append(np.mean(vals))
        return float(np.mean(av)) if av else None
    s,c,ns,nc=[agg(a,b) for a,b in [(True,True),(True,False),(False,True),(False,False)]]
    gen=(ns+nc)*.5 if None not in (ns,nc) else None
    value=(2*s+3*c+2*gen)/7 if None not in (s,c,gen) else None
    return dict(known_self=s,known_cross=c,new_self=ns,new_cross=nc,transfer=gen,local_weighted=value,
                max_call=max(r['max_call'] for r in results),max_infer=max(r['infer'] for r in results),
                conditions=len(results),episodes=sum(len(r['orders']) for r in results))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--tag',required=True)
    parser.add_argument('--out',required=True)
    parser.add_argument('--workers',type=int,default=6)
    parser.add_argument('--episodes',type=int,default=16)
    parser.add_argument('--seed',type=int,default=8881)
    parser.add_argument('--ids',nargs='+',type=int,default=None)
    parser.add_argument('--styles',nargs='+',default=['self','balanced','patient','delivery'])
    parser.add_argument('--official',action='store_true')
    parser.add_argument('--trace',action='store_true')
    parser.add_argument('--novel',type=int,default=0)
    args=parser.parse_args()
    maps=PUBLIC+DEV if args.novel==0 else [generate(f,30000+i*500+j) for i,f in enumerate(FAMILIES) for j in range(args.novel)]
    out=ROOT/'results'/args.out
    out.mkdir(parents=True,exist_ok=True)
    if args.trace: (out/'traces').mkdir(exist_ok=True)
    start=time.perf_counter()
    tasks=[(args,j,maps[j]) for j in (args.ids or list(range(len(maps))))]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results=[r for lst in pool.map(worker,tasks) for r in lst]
    s=summary(results)
    s['wall']=time.perf_counter()-start
    (out/'summary.json').write_text(json.dumps(s,indent=2))
    print(s)
