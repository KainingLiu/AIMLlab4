"""Export learned parameters and inference only, as one auditable Python module."""
import argparse,hashlib,sys,json,zipfile
from pathlib import Path
from collections import defaultdict
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from decision import pack_state
from kitchen import Board
SRC=ROOT/'src'
DATA=ROOT/'results'
PUBLISH=ROOT/'packages'

def export(tag,folder,threshold,seed):
    weights=json.loads((DATA/'train'/f'AB_{seed}.json').read_text())['weights']
    plans=defaultdict(list)
    for path in sorted((DATA/'search').glob('*.json')):
        entry=json.loads(path.read_text())
        if entry['score']:
            plans[entry['map']].append(entry)
    header='"""AI3002 LAB4. A learned receding-horizon controller for cooperative cooking.\n'
    header+='All runtime parameters are in this file. No network, external weights or files.\n'
    header+='The geometry, opponent forecast and action model follow the public AI3002\n'
    header+='starter kit and the JaxMARL Overcooked task. See the replication notes.\n"""\n'
    chunks=[header]
    for name in ['kitchen','partner','joint','team','decision']:
        lines=(SRC/(name+'.py')).read_text(encoding='utf8').splitlines()
        chunks.append('\n'.join(line for line in lines if not line.startswith(('from kitchen ','from partner ','from joint ','from team '))))
    chunks.append('class PARAMS:\n    WEIGHTS = '+repr(tuple(weights))+'\n    TEAM = {}\n    REPLY = {}')
    inventory={}
    for i,m in enumerate(json.loads((ROOT/'public-maps.json').read_text())):
        grid=tuple(m['grid'])
        chosen=[]
        seen=set()
        for e in sorted(plans[m['id']],key=lambda e:(-e['score'],e['deliveries'][-1],sum(e['deliveries']))):
            p,q=e['args'][2:4]
            if (p,q) in seen or len(seen)>=4: continue
            if chosen and e['score']<chosen[0]['score']: continue
            seen.add((p,q))
            chosen.append(e)
        inventory[m['id']]={'search_indices':[e['index'] for e in chosen],'actions':[]}
        strings=['(%d,%d,bytes.fromhex(%r))'%(e['args'][2],e['args'][3],bytes(e['actions']).hex()) for e in chosen]
        chunks.append('PARAMS.TEAM[%r] = [%s]'%(grid,',\n'.join(strings)))
        for k in (0,1):
            model=[]
            source=folder
            if folder=='mixed':
                # Select the rollout budget on mean *training* return. Use the
                # smaller table if the gap is less than 0.05 orders.
                def mean_return(name):
                    rows=json.loads((DATA/name/f'{i}-{k}-0.json').read_text())['data']
                    return sum(r[0] for r in rows)/len(rows)
                source='wide' if mean_return('wide')>mean_return('strong')+.05 else 'strong'
                inventory[m['id']].setdefault('sources',[]).append(source)
            file=DATA/source/f'{i}-{k}-0.txt'
            for line in file.read_text().splitlines():
                p,q,x,y,u,v,a,count,*loose=map(int,line.split())
                if count<threshold: continue
                state=(p,q,x,y,u,v,tuple(sorted(loose)))
                key=pack_state(state)
                model.append((key<<3)+a)
            model.sort()
            assert len({e>>3 for e in model})==len(model)
            inventory[m['id']]['actions'].append(len(model))
            literal='\n'.join(' '.join(map(str,model[j:j+12])) for j in range(0,len(model),12))
            chunks.append('# Packed observed states, last three bits hold the action.\nPARAMS.REPLY[%r] = """\n%s\n"""'%((grid,k),literal))
    blob=('\n\n'.join(chunks)+'\n').encode('utf8')
    compile(blob,'submission.py','exec')
    (SRC/'submission.py').write_bytes(blob)
    PUBLISH.mkdir(exist_ok=True)
    target=PUBLISH/(tag+'.zip')
    info=zipfile.ZipInfo('submission.py',date_time=(2026,12,1,0,0,0))
    with zipfile.ZipFile(target,'w') as z:z.writestr(info,blob,compress_type=zipfile.ZIP_DEFLATED,compresslevel=7)
    with zipfile.ZipFile(target) as z:
        assert z.namelist()==['submission.py'] and z.read('submission.py')==blob and z.testzip() is None
    record=dict(training_seed=seed,weights=weights,source=folder,min_count=threshold,public=inventory,
                sha256=hashlib.sha256(blob).hexdigest(),bytes=len(blob),zip_bytes=target.stat().st_size,
                zip_sha256=hashlib.sha256(target.read_bytes()).hexdigest())
    (PUBLISH/(tag+'.json')).write_text(json.dumps(record,indent=2))
    print(target,record['zip_bytes'],record['bytes'],record['zip_sha256'])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--tag',default='team11')
    p.add_argument('--source',default='strong')
    p.add_argument('--min-count',type=int,default=1)
    p.add_argument('--seed',type=int,default=22)
    args=p.parse_args()
    export(args.tag,args.source,args.min_count,args.seed)
