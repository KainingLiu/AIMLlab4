"""Contract, reset, dependency and batch independence checks for the exact ZIP.
Run with python -I -B. The actual submitted module imports only the standard library.
"""
import argparse,os,sys,tempfile,zipfile,importlib.util,hashlib,time,json,ast,copy
from pathlib import Path
import psutil
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from kitchen import Board
from arena.maps import generate,FAMILIES

def verify(archive):
    info={}
    proc=psutil.Process()
    try:
        if hasattr(proc,'cpu_affinity'): proc.cpu_affinity([proc.cpu_affinity()[0]])
    except Exception as e: info['affinity_note']=str(e)
    assert archive.stat().st_size<=512*1024**2
    info['zip_sha256']=hashlib.sha256(archive.read_bytes()).hexdigest()
    with zipfile.ZipFile(archive) as z:
        assert z.namelist()==['submission.py'] and z.testzip() is None
        assert sum(t.file_size for t in z.infolist())<=512*1024**2
        blob=z.read('submission.py')
    assert blob==(ROOT/'src'/'submission.py').read_bytes()
    info['py_sha256']=hashlib.sha256(blob).hexdigest()
    tree=ast.parse(blob)
    imports=sorted(set(n.module if isinstance(n,ast.ImportFrom) else n.names[0].name
                       for n in ast.walk(tree) if isinstance(n,(ast.Import,ast.ImportFrom))))
    assert all(name in sys.stdlib_module_names for name in imports)
    info['imports']=imports
    maps=json.loads((ROOT/'public-maps.json').read_text())+[generate(f,8701+j) for j,f in enumerate(FAMILIES)]
    with tempfile.TemporaryDirectory(prefix='independent_lab4_') as sandbox:
        dest=Path(sandbox)/'submission.py'
        dest.write_bytes(blob)
        start=time.perf_counter()
        spec=importlib.util.spec_from_file_location('entry',dest)
        module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        agent=module.Agent(sandbox)
        info['load_seconds']=time.perf_counter()-start
        assert info['load_seconds']<30
        seedlist=[113,117,119,107]
        boards=[Board(m['grid']) for m in maps]
        count=0
        longest=0
        for role in (0,1):
            for i,(m,b) in enumerate(zip(maps,boards)):
                start=b.initial(m['starts'])
                states=[start,(start[1],start[0],*start[2:]),
                        (start[0]^1,start[1]^2,*start[2:]),(start[1]^3,start[0]^2,*start[2:])]
                baseline=module.Agent(sandbox)
                baseline.reset([seedlist[2]],role)
                agent.reset(seedlist,role)
                shuffled=module.Agent(sandbox)
                shuffled.reset(seedlist[::-1],role)
                for t in range(40):
                    obs=[b.observation(s,t) for s in states]
                    before=copy.deepcopy(obs)
                    start_time=time.perf_counter()
                    result=agent.act_batch(obs)
                    longest=max(longest,time.perf_counter()-start_time)
                    assert obs==before
                    assert all(type(a) is int and 0<=a<6 for a in result)
                    assert result==shuffled.act_batch(obs[::-1])[::-1]
                    assert result[2:3]==baseline.act_batch(obs[2:3])
                    for j,a in enumerate(result):
                        c=(t+3*j)%6
                        states[j]=b.step(states[j],*[(a,c),(c,a)][role])[0]
                    count+=len(result)
        assert longest<5 and sorted(p.name for p in Path(sandbox).iterdir())==['submission.py']
        info.update(equal_actions=count,max_call_seconds=longest,rss_mib=proc.memory_info().rss/(1024**2))
        info['pass']=True
    return info
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag')
    args=p.parse_args()
    record=verify(ROOT/'packages'/(args.tag+'.zip'))
    (ROOT/'results'/f'check_{args.tag}.json').write_text(json.dumps(record,indent=2))
    print(record)
