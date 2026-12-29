"""Repeatable steps from frozen checkpoints to byte-identical code.
Run in the unpacked, separate copy of the replication package.
"""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT)
PY=[sys.executable,'-X','utf8','-B','-u']
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
def run(*args):
    print(' '.join(map(str,args)),flush=True)
    subprocess.run([*PY,*map(str,args)],check=True)
def checksum(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--full',action='store_true',help='relearn and regenerate all controllers from scratch')
    p.add_argument('--beam',type=Path)
    p.add_argument('--respond',type=Path)
    p.add_argument('--workers',type=int,default=8)
    p.add_argument('--official',action='store_true')
    args=p.parse_args()
    meta=json.loads(Path('packages/mix.json').read_text())
    start=time.perf_counter()
    if args.full:
        if not (args.beam and args.respond and args.beam.is_file() and args.respond.is_file()):
            p.error('Full retraining needs both compiled tools. See REPRODUCE.md.')
        run('experiments/ablation/train.py','--workers',args.workers,'--iterations',12,'--population',12)
        run('experiments/ablation/evaluate.py','--workers',args.workers)
        for width,first,count in ((1200,0,1),(4000,1,8),(14800,9,21)):
            run('experiments/search/build_plans.py','--exe',args.beam.resolve(),'--width',width,'--start',
                first,'--count',count,'--workers',args.workers,'--ids',*range(1 if first==9 else 0,10))
        for label,num,depth,width,seed in [('strong',900,80,280,22),('wide',1800,106,900,11)]:
            run('experiments/search/distill.py','--exe',args.respond.resolve(),'--workers',args.workers,
                '--episodes',num,'--depth',depth,'--width',width,'--mode',3,'--policy',seed,'--out',label)
    run('experiments/freeze.py','--tag','repeat','--source','mixed','--min-count',1,'--seed',22)
    run('experiments/check_zip.py','repeat')
    report={'code':checksum('src/submission.py'),'archive':checksum('packages/repeat.zip')}
    report['code_match']=report['code']==meta['sha256']
    report['archive_match']=report['archive']==meta['zip_sha256']
    report['wall']=time.perf_counter()-start
    Path('results/export_check.json').write_text(json.dumps(report,indent=2))
    print(report)
    if not report['code_match']:raise SystemExit('Code mismatch. Check compiler, package versions and original checkpoint selection.')
    if args.official:
        run('experiments/bench.py','--tag','repeat','--out','repeat_official','--official','--trace',
            '--workers',min(4,args.workers),'--styles','self','balanced','patient','delivery','rule','random')
        root=Path('results/repeat_official')
        for f in root.glob('*.json'):
            if f.stem=='summary':continue
            def orders(path):return [c['orders'] for c in json.loads(path.read_text())['conditions']]
            assert orders(f)==orders(Path('results/mix_official')/f.name),f.name
        print('All official per-episode orders agree.')
if __name__=='__main__':main()
