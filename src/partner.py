"""Short-horizon best response using predicted, observable teammate moves."""
from heapq import nlargest
from kitchen import Board

# Coefficients for potential differences, in units of a completed order.
DEFAULT=(.16,.065,.18,.11,.13,.074,.032,.014,.011,.011,.012,.010,.025,.04,.023,.08)

class Forecast:
    def __init__(self,b,weights=DEFAULT):
        self.b=b
        # In a single-file cul-de-sac let the teammate handle onion runs.
        # Entering together can prevent both robots from ever exiting.
        self.tunnel=set()
        ports=[p//4 for g in b.food for p in b.approach[g]]
        if len(ports)==1 and not b.split and len(b.paths[ports[0]])==len(b.floor):
            cell=ports[0]
            while cell not in self.tunnel:
                exits=[cell+d for d in b.offset if cell+d in b.paths and cell+d not in self.tunnel]
                if len(exits)!=1: break
                self.tunnel.add(cell)
                cell=exits[0]
            if len(self.tunnel)<2: self.tunnel.clear()
            self.exit=cell
        self.w=w=weights
        self.tval=[0.0]*100
        self.prep={}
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
                self.deliver[p]=.974-min(.19,w[7]*goal)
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
        if self.b.split:
            owned0=self.b.supply[p//4]
            r=q if owned0 else p
            dist=self.b.dist[r]
            collect=20
            n=0
            dishes=0
            for z in data:
                onion=(z&15)==3
                n+=onion
                if onion and n<=3: score+=w[5]
                if not onion and plate>0:
                    score+=w[6]
                    plate-=1
                if not onion: dishes+=1
                if (onion and flags) or (not onion and min(u,v)<=20):
                    collect=min(collect,dist[z>>4])
            if (y if owned0 else x)==1 and collect<20: score+=.05-w[8]*collect
            supply=(x if owned0 else y)
            if min(u,v)<=20 and (y if owned0 else x)!=5 and not dishes:
                if supply==5: score+=w[5]+w[6]
                elif supply==1: score-=w[10]*self.staging[p if owned0 else q][1]
            if supply==3 and n>=2: score-=w[3]
            if supply==5 and dishes: score-=w[4]
        return score

    def relay(self,s,k):
        """On opposite sides of a partition nobody can obstruct the route.
        Require progress to a productive interaction or a necessary wait."""
        b=self.b
        p=s[k]
        h=s[2+k]
        other=s[3-k]
        u,v,items=s[4:]
        shared=b.shared[p//4]
        if b.supply[p//4]:
            if h==1:
                n=sum((t&15)==3 for t in items)
                have=(len(items)>n or other==5)
                ready=(min(u,v)<=20 or n+(other==3)>=min(u,v)-20)
                if ready and not have: targets=b.dishes
                elif n<2: targets=b.food
                else: targets=()
            else:
                used={z>>4 for z in items}
                targets=[g for g in shared if g not in used]
                if targets:
                    q=s[1-k]
                    def cost(g):
                        dst=b.dest[q][g]
                        potcost=min((self.staging[b.dest[dst][pot]][4]*.45+b.dist[dst][pot]
                                     for pot in b.pots if (s[b.pot_idx[pot]]<=20)==(h==5)),default=8)
                        return b.dist[p][g]+.45*b.dist[q][g]+.85*potcost
                    targets=[min(targets,key=cost)]
        elif h==1:
            targets=[z>>4 for z in items if ((z&15)==5 and min(u,v)<=20) or
                     ((z&15)==3 and max(u,v)>20)]
            if not targets:
                # Approach the likely drop side without picking up a wrong item.
                q=s[1-k]
                used={z>>4 for z in items}
                likely=min((g for g in shared if g not in used),key=lambda g:b.dist[q][g],default=None)
                a=4 if likely is None else b.act[p][likely]
                return (4 if a==5 else a,)
        elif h==9: targets=b.goals
        elif h==3: targets=[g for g in b.pots if s[b.pot_idx[g]]>20]
        else:
            targets=[g for g in b.pots if s[b.pot_idx[g]]<=20]
            if len(targets)>1:
                targets=[min(targets,key=lambda g:max(b.dist[p][g],s[b.pot_idx[g]]+1)+
                         self.staging[b.dest[p][g]][4])]
        moves=[]
        for g in targets:
            a=b.act[p][g]
            if a==5 and g in b.pot_idx and h==5 and s[b.pot_idx[g]]>0: a=4
            if a not in moves: moves.append(a)
        return moves or (4,)

    def actions(self,s,k):
        p=s[k]
        h=s[k+2]
        b=self.b
        if b.split:
            return self.relay(s,k)
        if self.tunnel and p//4 in self.tunnel:
            return (b.first[p//4][self.exit],)
        if self.tunnel and h==1:
            moves=tuple(a for a in self.poss[p][h] if b.moves[p][a]//4 not in self.tunnel)
            if moves: return moves
        if h==9:
            g=min(b.goals,key=b.dist[p].__getitem__)
            a=b.act[p][g]
            if a==5: return (5,)
            if b.hops[p//4].get(s[1-k]//4,100)>2: return (a,)
        if h==5 and min(s[4],s[5])==0:
            g=min((z for z in b.pots if s[b.pot_idx[z]]==0),key=b.dist[p].__getitem__)
            a=b.act[p][g]
            if a==5: return (5,)
            if b.hops[p//4].get(s[1-k]//4,100)>2: return (a,)
        if h==5 and min(s[4],s[5])>20 and not b.supply[p//4] and not self.tunnel:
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
        if b.split:
            options=self.relay(root,k)
            if len(options)==1:
                a=options[0]
                c=b.greed(root,1-k,style)
                if c<0: c=4
                return bytes([c*6+a if k else a*6+c])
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
                    prev=nexts.get(ns)
                    if prev and (nr,carry)<=(prev[2],prev[5]): continue
                    avoid=0
                    if visits and depth<6:
                        avoid=min(4,visits.get(ns,0))*self.w[14]
                    v=nr+self.val(ns)-avoid
                    if prev and v+carry<=prev[0]: continue
                    nexts[ns]=(v+carry,carry+coef*v,nr,ns,trace+bytes([aa*6+cc]),carry)
            if not nexts: break
            beam=[entry[:5] for entry in nlargest(width,nexts.values(),key=lambda entry:entry[0])]
        # If role 0 has already taken the last soup this tick, the
        # simultaneous interaction has no effect. Replan on the next frame.
        return beam[0][-1] or bytes([28])
