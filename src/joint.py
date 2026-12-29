"""Joint receding-event search. Only the static layout and observed states enter.
The two robots choose a station each, then reconsider at the next interaction.
"""
from heapq import nlargest
from kitchen import Board, INF

class Joint:
    def __init__(self,board,scorer=None):
        self.b=b=board
        self.scorer=scorer
        self.depot={}
        self.routes={}
        self.shared={}
        self.d1={}
        for i in b.floor:
            near=b.near[i]
            self.depot[i] = tuple(tuple(w for w in gs if w in near) for gs in
                                  (b.food,b.dishes,b.pots,b.goals))
            for p in range(i*4,i*4+4):
                self.d1[p] = [min((b.dist[p][g] for g in gs),default=15) for gs in self.depot[i]]
        self.split=b.split
        if b.split:
            for g in next(v for v in b.shared.values() if v):
                poses=b.approach[g]
                src=next(p for p in poses if b.supply[p//4])
                dst=next(p for p in poses if not b.supply[p//4])
                self.shared[g]=(self.d1[src],self.d1[dst])
        self.ties={}
        self.link=()

    def relay_options(self,s,k):
        # In a narrow map the two agents can work from opposite sides
        # of a counter even if a long walking route also exists.
        b=self.b
        u,v,items=s[4:]
        h=s[k+2]
        if k==0:
            if h==1:
                count=len(items)+(s[3]==3)
                return b.food if count<=min(len(self.link),2) else (-1,)
            used={z>>4 for z in items}
            return tuple(g for g in self.link if g not in used) or (-1,)
        if h==1:
            choices=tuple(z>>4 for z in items if z&15==3 and max(u,v)>20)
            if min(u,v)<=20:
                choices+=b.dishes
            return choices or (-1,)
        if h==3:
            return tuple(g for g in b.pots if s[b.pot_idx[g]]>20) or b.pots
        if h==5:
            return tuple(g for g in b.pots if s[b.pot_idx[g]]<=20) or b.pots
        return b.goals

    def options(self,s,k):
        if self.link:
            return self.relay_options(s,k)
        p,h=s[k],s[2+k]
        u,v,items=s[4:]
        f,d,pots,goals=self.depot[p//4]
        dis=self.b.dist[p]
        if h==9: return goals
        if self.split:
            if not pots:
                if h==1:
                    no=sum(1 for z in items if z&15==3)
                    nd=len(items)-no+(s[3-k]==5)
                    result=()
                    if no<3: result+=f
                    if nd<1 and (u<23 or v<23 or no>=2): result+=d
                    return result or (-1,)
                used={z>>4 for z in items}
                lane=[g for g in self.shared if g not in used]
                lane.sort(key=lambda g:dis[g]+.7*self.shared[g][1][2]+.3*self.shared[g][0][int(h==3)])
                return tuple(lane[:2]) or (-1,)
            if h==1:
                choices=[z>>4 for z in items if (z&15)==3 and max(u,v)>20 or (z&15)==5 and min(u,v)<21]
                if choices:
                    return tuple(choices)
                return (-1,)
        if h==3:
            targets=tuple(g for g in pots if s[self.b.pot_idx[g]]>20)
            return targets or pots
        if h==5:
            return tuple(g for g in pots if s[self.b.pot_idx[g]]<=20) or pots
        # A plate in hand can start travelling before the last onion lands.
        openpots=(u>20)+(23>=v>20)
        ready=len(pots)-openpots
        other=s[3-k]
        plate=ready>(other==5) or (other==3 and min(u,v)==21)
        if not plate: return f
        if openpots==0 and min(u,v)>6 and other==5: return f
        return f+d

    def schedule(self,s,k,g):
        if g<0: return 100
        slot=self.b.pot_idx.get(g)
        if not slot: return 0
        t=s[slot]
        if s[k+2]==5: return t if t<=20 else 100
        return 0 if t>20 else 100

    def sidestep(self,p,q,g,h,a,c):
        key=(p,q,g,h,a,c)
        if key in self.ties: return self.ties[key]
        b=self.b
        bm=b.moves
        d=b.dist
        best=1e6
        result=(4,4)
        # Compare all one-step alternatives. Leaving a waiting station may
        # free a corridor. Reject swaps and prefer progress by the nearer chef.
        for aa in (a,4,0,1,2,3):
            if aa!=a and (a==5 or bm[p][aa]//4==p//4 and aa!=4): continue
            i=bm[p][aa]
            da=d[i][g]-d[p][g] if g!=-1 else 0
            for cc in (c,4,0,1,2,3):
                if cc!=c and (c==5 or bm[q][cc]//4==q//4 and cc!=4): continue
                j=bm[q][cc]
                if i//4==j//4 or (i//4==q//4 and j//4==p//4): continue
                dc=d[j][h]-d[q][h] if h!=-1 else 0
                value=da+dc+0.05*((aa!=a)+(cc!=c))
                if i//4==p//4 and j//4==q//4: value+=2.6
                elif g>=0 and h>=0:
                    ii=bm[i][b.act[i][g]]
                    jj=bm[j][b.act[j][h]]
                    if ii//4==jj//4 or (ii//4==j//4 and jj//4==i//4):
                        value+=1.4
                    if d[p][g]<d[q][h]: value+=.07*da
                    else: value+=.07*dc
                if value<best:
                    best=value
                    result=aa,cc
        self.ties[key]=result
        return result

    def route(self,p,q,g,h,delay0,delay1):
        key=(p,q,g,h,delay0,delay1)
        if key in self.routes: return self.routes[key]
        b=self.b
        bm=b.moves
        act=b.act
        path=bytearray()
        for t in range(30):
            a=act[p][g] if g>=0 else 4
            c=act[q][h] if h>=0 else 4
            if a==5 and t<delay0: a=4
            if c==5 and t<delay1: c=4
            if a==5 or c==5:
                path.append(a*6+c)
                res=(p,q,a,c,bytes(path))
                self.routes[key]=res
                return res
            i,j=bm[p][a],bm[q][c]
            if i//4==j//4 or (i//4==q//4 and j//4==p//4):
                a,c=self.sidestep(p,q,g,h,a,c)
                i,j=bm[p][a],bm[q][c]
            p,q=i,j
            path.append(a*6+c)
        self.routes[key]=None

    def neighbors(self,s):
        b=self.b
        p,q,x,y,u,v,data=s
        m0=self.options(s,0)
        m1=self.options(s,1)
        for g in m0:
            dw=self.schedule(s,0,g)
            for h in m1:
                dz=self.schedule(s,1,h)
                if g==h:
                    if g==-1: continue
                    if b.s[g]=='B' and (v==99 or max(u,v)>20): continue
                    if b.s[g]=='W': continue
                    if b.s[g]=='P' and x==y==5: continue
                if dw==dz==100: continue
                i,j=g,h
                if self.link and h==-1:
                    j=g if g in self.link else self.link[0]
                if self.split:
                    if g==-1 and h in self.shared and b.supply[q//4]: i=h
                    if h==-1 and g in self.shared and b.supply[p//4]: j=g
                route=self.route(p,q,i,j,dw,dz)
                if not route: continue
                pp,qq,a,c,path=route
                dt=len(path)-1
                state=pp,qq,x,y,max(0,u-dt) if u<21 else u,max(0,v-dt) if v<21 else v,data
                ns,r=b.step(state,a,c)
                if not r and (ns[2:4]==s[2:4]): continue
                yield ns,r,path

    def value(self,s):
        p,q,x,y,u,v,data=s
        # Fraction of an order in production, plus small approach potentials.
        value=0.
        for t in (u,v):
            if t<=20: value+=.746-.012*t
            elif t<=23: value+=(23-t)*.165
        if data: value+=sum(.050 if z&15==3 else .036 for z in data)
        for a,h in ((p,x),(q,y)):
            ds=self.d1[a]
            if h==9: value+=.988-.013*ds[3]
            elif h==5: value+=.141-.010*ds[2] if min(u,v)<21 else .005
            elif h==3: value+=.151-.011*ds[2]
            else: value+=.041-.009*min(ds[0],ds[1] if min(u,v)<=20 else 20)
        return value

    def solve(self,s,limit=400,width=6):
        best=(-1,0,b'')
        layers=[{} for _ in range(limit+1)]
        layers[0][s]=(0.,0,b'')
        for t in range(limit):
            layer=layers[t]
            if not layer: continue
            nodes=nlargest(width,layer.items(),key=lambda item:item[1][0])
            for state,(_,r,trace) in nodes:
                for ns,dr,path in self.neighbors(state):
                    nt=t+len(path)
                    if nt>limit: continue
                    nr=r+dr
                    nxt=layers[nt]
                    if ns in nxt and nxt[ns][1]>=nr: continue
                    full=trace+path
                    if nr>best[0] or (nr==best[0] and nt<best[1]):
                        best=nr,nt,full
                    v=self.value(ns)
                    if self.scorer is not None:
                        v=.25*v+.75*self.scorer.val(ns)
                    if self.link:
                        v+=.061*len(ns[6])+.015*(ns[2]==3)
                    nxt[ns]=(nr+v,nr,full)
            layer.clear()
        return best
