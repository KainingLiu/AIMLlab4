"""Short-horizon best response using predicted, observable teammate moves."""
from heapq import nlargest
from kitchen import Board

# Coefficients for potential differences, in units of a completed order.
DEFAULT=(.16,.065,.18,.11,.13,.074,.032,.014,.011,.011,.012,.010,.025,.04,.023,.08)

class Forecast:
    def __init__(self,b,weights=DEFAULT):
        self.b=b
        self.w=w=weights
        self.tval=[0.0]*100
        for t in range(24):
            self.tval[t]=(23-t)*w[0] if t>=21 else 3*w[0]+w[1]+w[2]*(1-t/20)
        self.pvalues={}
        self.poss={}
        self.deliver={}
        self.drop={}
        self.near={}
        self.wall={}
        self.staging={}
        self.gate={}
        for i in b.floor:
            near=b.near[i]
            no_pot=b.supply[i]
            relay=bool(b.shared[i])
            for p in range(i*4,i*4+4):
                dis=b.dist[p]
                def d(gs):
                    return min(22,min((dis[g] for g in gs),default=22))
                src=d(b.food)
                plat=d(b.dishes)
                goal=d(b.goals)
                pot0=dis[b.pots[0]]
                pot1=dis[b.pots[1]] if len(b.pots)>1 else 99
                spot=d(b.shared[i])
                self.gate[p]=spot
                self.staging[p]=(src,plat,pot0,pot1,goal)
                if no_pot: pot0=pot1=spot
                self.deliver[p]=.985-w[7]*goal
                self.near[p]=(pot0,pot1)
                # Include cardinal movement and productive turns, no need to
                # propose a turn to an inaccessible, empty outer wall.
                floor=tuple(a for a in range(4) if b.moves[p][a]//4!=i)
                self.wall[p]=tuple((a,b.fwd[i*4+a]) for a in range(4) if a not in floor)
                hands={}
                for h in (1,3,5,9):
                    allow={1:'OB',3:'P',5:'P',9:'X'}[h]
                    goals=[]
                    for a,g in self.wall[p]:
                        if b.s[g] in allow or (relay and g in b.shared[i] and h!=9):
                            goals.append(5 if a==p%4 else a)
                    hands[h]=tuple(goals)+floor+(4,)
                self.poss[p]=hands
                self.drop[p]=floor
                for flags in range(4):
                    needs = min(pot0 if flags&1 else 99,pot1 if flags&2 else 99)
                    done = min(pot0 if not flags&1 else 99,pot1 if not flags&2 else 99)
                    hold_o=w[3]-w[8]*min(needs,15) if needs<99 else w[3]*.58-w[8]*min(pot0,pot1)
                    hold_b=w[4]-w[9]*min(done,15) if done<99 else -w[13]
                    free_o=.035-w[10]*min(src,14)
                    free_b=.035-w[11]*min(plat,14)
                    if no_pot:
                        hold_o=w[5]*.7-w[8]*spot
                        hold_b=w[6]*.7-w[9]*spot
                    if relay and not no_pot:
                        free_o=free_b=.04-w[10]*spot
                    self.pvalues[p,flags]=(hold_o,hold_b,free_o,free_b)

    def val(self,s):
        p,q,x,y,u,v,data=s
        flags=(u>20)+2*(23>=v>20)
        vp=self.pvalues[p,flags]
        vq=self.pvalues[q,flags]
        w=self.w
        score=self.tval[u]+self.tval[v]
        plate=(u<=20)+(v<=20)-(x==5)-(y==5)
        if x==3: score+=vp[0]
        elif x==5: score+=vp[1]
        elif x==9: score+=self.deliver[p]
        else: score+=max(vp[2],vp[3]) if plate>0 else vp[2]
        if y==3: score+=vq[0]
        elif y==5: score+=vq[1]
        elif y==9: score+=self.deliver[q]
        else: score+=max(vq[2],vq[3]) if plate>0 else vq[2]
        if plate<0: score+=plate*w[13]
        if x==3 and y==3 and flags==0: score-=w[15]
        if data and self.b.split:
            owned0=self.b.supply[p//4]
            r=q if owned0 else p
            dist=self.b.dist[r]
            collect=20
            n=0
            for z in data:
                onion=(z&15)==3
                n+=onion
                if onion and n<=3: score+=w[5]
                if not onion and plate>0:
                    score+=w[6]
                    plate-=1
                if (onion and flags) or (not onion and min(u,v)<=20):
                    collect=min(collect,dist[z>>4])
            if (y if owned0 else x)==1 and collect<20: score+=.05-w[8]*collect
        return score

    def actions(self,s,k):
        p=s[k]
        h=s[k+2]
        b=self.b
        if h==5 and min(s[4],s[5])>20 and not b.supply[p//4]:
            return self.poss[p][h]+tuple(5 if a==p%4 else a for a,g in self.wall[p] if b.s[g]=='W')
        if s[6] and h==1 and not b.split:
            return self.poss[p][h]+tuple(5 if a==p%4 else a for a,g in self.wall[p]
                                          if any(t>>4==g for t in s[6]))
        return self.poss[p][h]

    def search(self,root,k,steps,width,style='balanced',visits=None,model=0):
        # Each layer keeps distinct joint states. The cumulative tie term
        # prefers earlier deliveries and makes a short approach preferable
        # to standing still when the final state is the same.
        b=self.b
        advance=b.step
        coef=self.w[12]
        beam=[(0.,0.,0,root,b'')]
        for depth in range(steps):
            nexts={}
            for _,carry,orders,s,trace in beam:
                c=b.greed(s,1-k,style)
                if c<0: c=4
                if model==1 and c<4 and s[1-k]//4!=b.moves[s[1-k]][c]//4: c=4
                if model==2: c=4
                for a in self.actions(s,k):
                    aa,cc=(c,a) if k else (a,c)
                    ns,r=advance(s,aa,cc)
                    if a==5 and ns[k+2]==s[k+2]: continue
                    nr=orders+r
                    if ns in nexts and (nr,carry)<=(nexts[ns][2],nexts[ns][1]): continue
                    avoid=0
                    if visits and depth<6:
                        avoid=min(4,visits.get(ns,0))*self.w[14]
                    v=nr+self.val(ns)-avoid
                    nexts[ns]=(v+carry,carry+coef*v,nr,ns,trace+bytes([aa*6+cc]))
            if not nexts: break
            beam=nlargest(width,nexts.values(),key=lambda entry:entry[0])
        return beam[0][-1]
