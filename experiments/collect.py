"""Build matched, machine-readable tables directly from the frozen logs."""
import csv,hashlib,json,sys,statistics
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from arena.maps import FAMILIES,generate
D=ROOT/'results'
S=D/'train'
P=ROOT/'packages'
ORDER=['base','A','B','AB']
NAMES=['基准','仅 A','仅 B','A+B']
def read(p):return json.loads(p.read_text(encoding='utf8'))
def csvfile(path,headers,rows):
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f);w.writerow(headers.split());w.writerows(rows)
def main():
    controls=[json.loads(l) for l in (D/'controls.jsonl').read_text().splitlines()]
    assert len(controls)==len({x['key'] for x in controls})==900
    trials=[]
    curves=[]
    comparison=[]
    seeds=(11,22,33)
    for variant,name in zip(ORDER,NAMES):
        for seed in seeds:
            fn=S/f'{variant}_{seed}.json'
            info=read(fn)
            assert info['done']
            checks=[h for h in info['history'] if h['probe_orders']]
            for h in checks:
                curves.append([variant,seed,h['iteration'],h['joint_steps'],np.mean(h['probe_orders']),*h['probe_orders']])
            def match(method):
                return [x for x in controls if x['variant']==variant and x['seed']==seed and x['mode']==method]
            records=match('trained')
            def avg(rows):return float(np.mean([e['orders'] for e in rows]))
            assert len(records)==60
            comparison.append([variant,seed,avg(records),avg([r for r in records if r['role']==-1]),
                     avg([r for r in records if r['role']!=-1]),avg(match('initial')) if variant=='AB' else ''])
            digest=hashlib.sha256(json.dumps(info['weights'],separators=(',',':')).encode()).hexdigest()
            trials.append([name,seed,info['joint_steps'],round(info['elapsed'],3),info['selected_iteration'],
                           avg(records),str(fn.relative_to(ROOT).as_posix()),digest])
    csvfile(ROOT/'训练记录.csv','配置 训练种子 联合环境步数 单任务墙钟秒 选中轮次 固定开发集均值 原始日志 系数SHA256',trials)
    csvfile(D/'curves.csv','variant seed iteration steps mean '+' '.join('ep%02d'%i for i in range(18)),curves)
    csvfile(D/'comparison.csv','variant seed mean self cross initial',comparison)
    meta=read(P/'mix.json')
    assert hashlib.sha256((ROOT/'src'/'submission.py').read_bytes()).hexdigest()==meta['sha256']
    if (P/'LAB4-Team11-code.zip').is_file():
        assert hashlib.sha256((P/'LAB4-Team11-code.zip').read_bytes()).hexdigest()==meta['zip_sha256']
    results=[]
    metrics=[]
    for file in sorted((D/'mix_official').glob('*.json')):
        if file.stem=='summary':continue
        run=read(file)
        assert run['official'] and run['source']==meta['sha256']
        for r in run['conditions']:
            assert len(r['orders'])==16 and np.mean(r['orders'])==r['mean']
            results.append(r)
            label='组内策略' if r['partner']=='self' else '规则自协作' if r['partner']=='rule' else '随机自协作' if r['partner']=='random' else '交叉协作'
            metrics.append([label,r['map'],r['family'],'已知' if r['known'] else '留出',r['partner'],
                           r['role'] if r['role']!=-1 else '双角色',r['seeds'][0],16,r['mean'],round(r['sd'],5),
                           r['zero'],round(r['infer'],5),round(r['max_call'],5),file.relative_to(ROOT).as_posix(),
                           'results/mix_official/traces/'+r['map']+'_'+r['partner']+'_'+str(r['role'])+'.json'])
    assert len(metrics)==180
    csvfile(ROOT/'评估记录.csv','测试 地图ID 类别 划分 队友 本方角色 首个环境种子 回合数 平均订单 标准差 零单比例 模型调用合计秒 最慢单批秒 逐回合结果 最弱轨迹',metrics)
    public=read(ROOT/'public-maps.json')
    maps=[['公开训练',m['family'],'',m['id'],m['map_hash']] for m in public]
    for i,f in enumerate(FAMILIES):
        for off in (0,20,40):
            code=1000+i*100+off
            m=generate(f,code)
            if i==0 and not off:
                original=next(r for r in maps if r[-1]==m['map_hash'])
                original[2]=code
                continue
            maps.append(['补充训练' if off==0 else '仅开发验证',f,code,m['id'],m['map_hash']])
    assert len(maps)==len({r[4] for r in maps})==24
    csvfile(ROOT/'地图划分.csv','用途 地图类型 生成种子 地图ID map_hash',maps)
    summary=dict()
    for v in ORDER:
        x=np.asarray([r[2:5] for r in comparison if r[0]==v])
        summary[v]={'means':x.mean(0).tolist(),'stdev':x.std(0,ddof=1).tolist()}
    for partner in ('random','rule','self','balanced','delivery','patient'):
        x=np.array([r['orders'] for r in results if r['partner']==partner])
        summary[partner]=dict(n=x.size,mean=float(x.mean()),sd=float(x.std(ddof=1)),zero=float(np.mean(x==0)))
    summary['sum_steps']=sum(x[2] for x in trials)
    summary['mean_AB_init']=float(np.mean([r[-1] for r in comparison if r[0]=='AB']))
    summary['counterfactual']=summary['AB']['means'][0]-summary['mean_AB_init']
    summary['interaction']=summary['AB']['means'][0]-summary['A']['means'][0]-summary['B']['means'][0]+summary['base']['means'][0]
    (D/'experiment_summary.json').write_text(json.dumps(summary,indent=2))
    print(len(trials),len(curves),len(comparison),len(metrics),len(maps),summary['counterfactual'])
if __name__=='__main__':main()
