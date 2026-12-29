"""Geometry-conditioned coordination. A public plan can be entered from
different spawn positions. For a new layout synthesize options from scratch."""
from collections import deque
from heapq import heappush,heappop
from joint import Joint

def exchange(path):
    return bytes((a%6)*6+a//6 for a in path)

def targets(b,root):
    a,c=(p//4 for p in root[:2])
    near=b.paths[a]
    fronts=[p for g in b.food for p in b.approach[g]]
    p=min((p for p in fronts if p//4 in near),default=4*a)
    right=[q for q in fronts if q//4!=p//4 and q//4 in b.paths[c]]
    if not right:
        right=[j*4 for j in b.paths[c] if j!=p//4]
        right.sort(key=lambda q:min(b.dist[q][g] for g in b.food+b.pots))
    return p,right[0]

def links(b):
    starts=[p for g in b.food for p in b.approach[g]]
    direct=min(b.dist[p][g] for p in starts for g in b.pots)
    options=[]
    for wall in b.counters:
        for take in b.approach.get(wall,()):
            for give in b.approach[wall]:
                if b.hops[give//4].get(take//4,0)<5: continue
                src=min(b.dist[give][g] for g in b.food)
                dest=min(b.dist[take][g] for g in b.pots)
                if src+dest<=direct+2:
                    cost=src+dest+.15*abs(src-dest-1)
                    options.append((cost,wall,give,take))
    return sorted(options)

def fresh(b,f):
    # Pure function of static walkability, station locations and frozen weights.
    # No episode state, ordering, random seed or reward is used to construct it.
    first=b.floor[0]
    other=next((j for j in b.floor if j not in b.paths[first]),b.floor[-1])
    if b.supply[other]: first,other=other,first
    p,q=targets(b,(first*4,other*4))
    s=(p,q,1,1,23,23 if len(b.pots)>1 else 99,())
    j=Joint(b,f)
    paths=[]
    for width in (12,52):
        _,_,path=j.solve(s,400,width)
        if path: paths.append((p,q,path))
    if not b.split:
        sites=links(b)
        if sites:
            _,wall,give,take=sites[0]
            a=b.dest[give][min(b.food,key=b.dist[give].__getitem__)]
            if a//4!=take//4:
                j.link=tuple(dict.fromkeys([wall]+[g for _,g,left,right in sites
                    if b.hops[give//4][left//4]<=2 and b.hops[take//4][right//4]<=2]))[:2]
                _,_,path=j.solve((a,take,*s[2:]),400,24)
                if path: paths.append((a,take,path))
    if not paths: return ()
    return prepare(b,paths)

def prepare(b,raw):
    variants=[]
    seen=set()
    for p,q,path in raw:
        for a,c,seq in ((p,q,path),(q,p,exchange(path))):
            if (a,c,seq) in seen: continue
            seen.add((a,c,seq))
            first0=next((v//6 for v in seq if v//6!=4),4)
            first1=next((v%6 for v in seq if v%6!=4),4)
            s=(a,c,1,1,23,23 if len(b.pots)>1 else 99,())
            deliveries=[]
            for t,v in enumerate(seq):
                s,r=b.step(s,*divmod(v,6))
                if r: deliveries.extend([t+1]*r)
            if deliveries:
                variants.append((a,c,first0==5,first1==5,tuple(deliveries),seq))
    variants.sort(key=lambda item:(-len(item[4]),item[4][-1],sum(item[4])))
    return tuple(variants)

def reach_pair(b,start,u,v,face0,face1):
    a=u//4
    c=v//4
    p,q=start[:2]
    i=p//4
    j=q//4
    d0=b.hops[a]
    d1=b.hops[c]
    if i not in d0 or j not in d1: return None
    # Search only positions, adding a final turn when an immediate interaction
    # requires it. A joint move cannot swap the positions or occupy one cell.
    Q=[(0,0,i,j,b'')]
    best={(i,j):0}
    while Q:
        _,neg,i,j,path=heappop(Q)
        t=-neg
        if t!=best[(i,j)]: continue
        if i==a and j==c:
            x,y=p,q
            for z in path:
                x,y=b.moves[x][z//6],b.moves[y][z%6]
            a0=u%4 if face0 and x!=u else 4
            a1=v%4 if face1 and y!=v else 4
            if a0!=4 or a1!=4:
                path+=bytes([a0*6+a1])
            return path
        for a0 in range(5):
            x=b.moves[4*i][a0]//4
            if x==i and a0!=4: continue
            for a1 in range(5):
                y=b.moves[4*j][a1]//4
                if y==j and a1!=4 or x==y or (x==j and y==i): continue
                if best.get((x,y),1000)<=t+1: continue
                best[x,y]=t+1
                heappush(Q,(max(d0[x],d1[y])+t+1,-t-1,x,y,path+bytes([6*a0+a1])))
    return None

def rendezvous(b,root,options):
    top=(-1,-1000)
    chosen=None
    for a,c,f0,f1,deliveries,seq in options:
        eta=max(b.hops[root[0]//4].get(a//4,999),b.hops[root[1]//4].get(c//4,999))
        if eta>=400: continue
        if (len(deliveries),-deliveries[-1]-eta)<=top: continue
        path=reach_pair(b,root,a,c,f0,f1)
        if path is None: continue
        n=len(path)
        ds=[v+n for v in deliveries if v+n<=400]
        if ds and (len(ds),-ds[-1])>top:
            top=len(ds),-ds[-1]
            chosen=path+seq
    return chosen
