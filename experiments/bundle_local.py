"""Build a local, reproducible checkpoint archive. Never contacts a service."""
from pathlib import Path
import zipfile,hashlib,json
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'packages'/'LAB4-Team11-reproduce.zip'
INCLUDE=['REPRODUCE.md','README.txt','NOTICE.txt','THIRD_PARTY_LICENSE_JAXMARL.txt',
         'public-maps.json','environment.yml','requirements-simulator.txt','*.csv','src/**/*.py',
         'experiments/**/*.py','experiments/**/*.cpp','packages/mix.json','results/train/*.json',
         'results/controls.jsonl','results/experiment_summary.json','results/*.csv','results/search/*.json',
         'results/strong/*.*','results/wide/*.*','results/mix_official/**/*.json','results/mix_novel/*.json',
         'results/model_check.json','results/repeat_training.json','results/check_mix.json','results/pilot_failure.txt','results/export_check.json',
         'results/relay_novel/summary.json','results/pilot_novel/summary.json','results/oj210.json']
def build():
    files=sorted({p.relative_to(ROOT).as_posix() for pattern in INCLUDE for p in ROOT.glob(pattern) if p.is_file()})
    assert 'src/submission.py' in files and 'experiments/replicate.py' in files
    hashes={}
    with zipfile.ZipFile(OUT,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for f in files:
            assert not f.endswith(('.exe','.dll','.pyd','.tar','.pyc','.zip'))
            data=(ROOT/f).read_bytes()
            hashes[f]=hashlib.sha256(data).hexdigest()
            z.writestr(f,data)
        z.writestr('manifest.json',json.dumps(hashes,indent=1,ensure_ascii=False))
    with zipfile.ZipFile(OUT) as z:
        assert z.testzip() is None
        for file,h in hashes.items():
            assert hashlib.sha256(z.read(file)).hexdigest()==h
    print(len(files),OUT.stat().st_size,hashlib.sha256(OUT.read_bytes()).hexdigest())
if __name__=='__main__':build()
