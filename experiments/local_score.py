"""Offline LAB4 score on public teammates. Run only your own trusted Python ZIP.
No arguments rescales the saved #210 trials. --zip runs a new local evaluation.
"""
import argparse,hashlib,itertools,json,subprocess,sys,zipfile
from pathlib import Path
from datetime import datetime
from bench import ROOT, PUBLIC, DEV, summary

STYLES=('balanced','delivery','patient')

def analyze(directory):
    rows=[]
    sources=set()
    for m in PUBLIC+DEV:
        result=json.loads((directory/(m['id']+'.json')).read_text())
        sources.add(result['source'])
        if not result['official']:raise ValueError('Expected course Engine results')
        cases=[r for r in result['conditions'] if r['partner'] in ('self',*STYLES)]
        assert len(cases)==7 and len({(c['partner'],c['role']) for c in cases})==7
        assert all(c['map']==m['id'] and c['family']==m['family'] and len(c['orders'])==16 for c in cases)
        rows.extend(cases)
    assert len(sources)==1
    def score(subset):
        z=summary(subset)
        return {k:z[k] for k in ['known_self','known_cross','transfer','local_weighted','conditions','episodes']}
    views={}
    for pair in itertools.combinations(STYLES,2):
        sub=[x for x in rows if x['known'] or x['partner']=='self' or x['partner'] in pair]
        assert sum(x['known'] and x['partner']=='self' for x in sub)==10
        assert sum(x['known'] and x['partner']!='self' for x in sub)==60
        assert sum(not x['known'] for x in sub)==50
        views['+'.join(pair)]=score(sub)
    return {'submission_sha256':sources.pop(),'all_public':score(rows),'public_120':views}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--zip',type=Path,help='Trusted ZIP containing only submission.py')
    mode.add_argument('--saved',type=Path,help='Existing course-Engine run directory')
    p.add_argument('--seed',type=int,default=8881)
    p.add_argument('--workers',type=int,default=4)
    args=p.parse_args()
    where=ROOT/'results'/'mix_official'
    if args.saved:where=args.saved.resolve()
    if args.zip:
        archive=args.zip.resolve(strict=True)
        if archive.suffix.lower()!='.zip':p.error('Expected a ZIP file')
        with zipfile.ZipFile(archive) as z:
            if z.namelist()!=['submission.py']:p.error('Only a single submission.py at ZIP root is supported')
            expected=hashlib.sha256(z.read('submission.py')).hexdigest()
        tag='local_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        where=ROOT/'results'/tag
        subprocess.run([sys.executable,'-B',str(ROOT/'experiments'/'bench.py'),'--official','--workers',
                        str(args.workers),'--tag',str(archive.with_suffix('')),'--out',tag,
                        '--seed',str(args.seed)],cwd=ROOT,check=True)
    result=analyze(where)
    if args.zip:
        assert result['submission_sha256']==expected
        (where/'local_score.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print('Local public benchmark only. Hidden OJ partners, seeds and layouts are unavailable.')
    for label,item in [('all public styles',result['all_public']),*result['public_120'].items()]:
        print(f"{label:24s} {item['conditions']:3} conditions   self {item['known_self']:.3f}"
              f"   cross {item['known_cross']:.3f}   transfer {item['transfer']:.3f}   B {item['local_weighted']:.4f}")
    print(where)
if __name__=='__main__':main()
