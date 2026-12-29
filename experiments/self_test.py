import time,json,sys
from pathlib import Path
from kitchen import Board
from joint import Joint
from arena.maps import generate,FAMILIES
def test(m,width):
    start=time.perf_counter()
    b=Board(m['grid'])
    plan=Joint(b)
    s=b.initial(m['starts'])
    score,t,path=plan.solve(s,400,width)
    total=0
    for token in path:
        s,r=b.step(s,*divmod(token,6))
        total+=r
    assert total==score,(total,score)
    print('%21s %2d %3d %6.3fs %6d %5d'%(m['id'],score,t,time.perf_counter()-start,len(plan.routes),len(plan.ties)))
    return score
if __name__=='__main__':
    maps=json.loads(Path('public-maps.json').read_text())+[generate(f,1000+100*i) for i,f in enumerate(FAMILIES)]
    for w in sys.argv[1:]:
        scores=[test(m,int(w)) for m in maps]
        print(sum(scores[:10])/10,sum(scores[10:])/5)
