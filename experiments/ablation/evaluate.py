"""Matched control comparisons, keeping evaluation episodes separate from training."""
from train import *
import itertools
def outcome(job):
    variant,seed,i,role,mode=job
    policy=json.loads((OUT/f'{variant}_{seed}.json').read_text())
    assert policy['done']
    weights=policy['weights'] if mode=='trained' else policy['history'][0]['weights']
    m=(PUBLIC+DEV)[i]
    key=f'{variant}-{seed}-{i}-{role}-{mode}'
    # No random streams, partner policies or episodes flow between conditions.
    seeds=[700000+100*i+j for j in range(16)]
    data=[play(m,role,n,tuple(weights),variant,style='delivery')[0] for n in seeds]
    return dict(key=key,variant=variant,seed=seed,map=m['id'],family=m['family'],seen=i<10,
                mode=mode,role=role,partner='self' if role<0 else 'delivery',seeds=seeds,orders=data)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=10)
    parser.add_argument('--output',default='controls.jsonl')
    args=parser.parse_args()
    jobs=list(itertools.product(VARIANTS,SEEDS,range(20),(-1,0,1),['trained']))
    jobs+=list(itertools.product(['AB'],SEEDS,range(20),(-1,0,1),['initial']))
    np.random.default_rng(105).shuffle(jobs)
    start=time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool, (OUT.parent/args.output).open('w') as out:
        for i,r in enumerate(pool.map(outcome,jobs)):
            out.write(json.dumps(r,separators=(',',':'))+'\n')
            out.flush()
            if i%50==0:print(i,round(time.perf_counter()-start,1),flush=True)
    print('complete',len(jobs),time.perf_counter()-start)
