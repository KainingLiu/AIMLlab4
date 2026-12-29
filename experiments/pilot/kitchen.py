"""Deterministic model of the observable kitchen. No simulator dependencies.

A pose is 4 * cell + facing. A state is (pose0, pose1, hand0, hand1,
pot0, pot1, objects). Loose objects are sorted cell*16+item integers.
An absent second pot has sentinel 99. Durations include the interaction.
"""
from collections import deque

EMPTY, WALL, ONION, PLATE, SOUP = 1, 2, 3, 5, 9
WAIT, USE = 4, 5
INF = 999
TILE = {1:' ',2:'W',3:'W',4:'O',5:'W',6:'B',7:'X',8:'P',9:'W'}

def layout(ob):
    return tuple(''.join(map(TILE.__getitem__, r)) for r in ob['objects'])

def from_ob(b, ob):
    a, c = ob['players']
    pots = ob['pot_timers']
    obj = ob['objects']
    loose = tuple((i<<4) + obj[y][x] for i,x,y in b.counter_xy if obj[y][x] in (3,5,9))
    timers = [pots[y][x] for x,y in b.pot_xy]
    return (b.pose(a), b.pose(c), a['inventory'], c['inventory'], timers[0],
            timers[1] if len(timers) > 1 else 99, loose)

class Board:
    def __init__(self, grid):
        self.grid = tuple(grid)
        self.h = len(grid)
        self.w = w = len(grid[0])
        self.s = s = ''.join(grid)
        self.n = n = len(s)
        self.offset = ofs = (-w,w,1,-1)
        self.floor, self.pots, self.food, self.dishes, self.goals, self.counters = [
            tuple(i for i,a in enumerate(s) if a == k) for k in ' POBXW']
        self.pot_xy = tuple((i%w,i//w) for i in self.pots)
        self.counter_xy = tuple((i,i%w,i//w) for i in self.counters)
        self.pot_idx = {i:4+k for k,i in enumerate(self.pots)}
        self.fwd = [i+d for i in range(n) for d in ofs]
        moves = self.moves = [None]*(4*n)
        for i in self.floor:
            m = tuple((i+d if s[i+d]==' ' else i)*4+a for a,d in enumerate(ofs))
            for a in range(4):
                p = i*4+a
                moves[p] = m+(p,p)
        self.hops = {}
        self.first = {}
        self.paths = {}
        self.near = {}
        for i in self.floor:
            routes = {i:()}
            q = deque([i])
            while q:
                j = q.popleft()
                for a,d in enumerate(ofs):
                    k = j+d
                    if k not in routes and s[k]==' ':
                        routes[k] = routes[j]+(a,)
                        q.append(k)
            self.paths[i] = routes
            self.hops[i] = {j:len(path) for j,path in routes.items()}
            self.first[i] = {j:(path[0] if path else WAIT) for j,path in routes.items()}
        self.stations = stations = tuple(i for i,c in enumerate(s) if c!=' ' and any(
            (i-d) in self.paths and (i-d)%w not in (0,w-1) for d in ofs))
        self.counter_xy = tuple((i,x,y) for i,x,y in self.counter_xy if i in stations)
        self.approach = {i:tuple((i-d)*4+a for a,d in enumerate(ofs) if i-d in self.paths) for i in stations}
        self.dist = {}
        self.act = {}
        self.dest = {}
        self.gcost = {}
        self.gmove = {}
        for i in self.floor:
            near = self.near[i] = frozenset(g for g in stations if any(
                p//4 in self.paths[i] for p in self.approach[g]))
            for a in range(4):
                p = i*4+a
                dist=[INF]*n
                act=[WAIT]*n
                dest=[-1]*n
                gcost=[100000]*n
                gmove=[WAIT]*n
                for g in near:
                    for end in self.approach[g]:
                        j=end//4
                        if j not in self.paths[i]: continue
                        d=self.hops[i][j]
                        action=self.first[i][j] if d else (USE if p==end else end%4)
                        prev=j-ofs[end%4]
                        straight=d>0 and self.hops[i].get(prev)==d-1
                        eta=d+1+(p!=end and not straight)
                        if eta<dist[g]:
                            dist[g]=eta
                            dest[g]=end
                            act[g]=(self.first[i][prev] if d>1 else end%4) if straight else action
                        v = d*10+(end%4!=a)
                        if v<gcost[g]:
                            gcost[g]=v
                            gmove[g]=action
                self.dist[p]=dist
                self.act[p]=act
                self.dest[p]=dest
                self.gcost[p]=gcost
                self.gmove[p]=gmove
        self.sources = self.food+self.dishes
        self.sites = tuple(sorted(self.sources+self.pots+self.goals))
        self.shared = {}
        self.supply = {}
        for i in self.floor:
            near = self.near[i]
            self.supply[i] = not any(g in near for g in self.pots)
            self.shared[i] = tuple(g for g in self.counters if g in near and any(
                e//4 not in self.paths[i] for e in self.approach[g]))
        self.split = any(self.supply.values())

    def pose(self, player):
        x,y=player['position']
        return (y*self.w+x)*4+player['direction']

    def initial(self, starts, dirs=(0,0)):
        a,c=((x+y*self.w)*4+d for (x,y),d in zip(starts,dirs))
        return a,c,1,1,23,(23 if len(self.pots)>1 else 99),()

    def step(self, state, a, c):
        p,q,x,y,u,v,loose = state
        pp=self.moves[p][a]
        qq=self.moves[q][c]
        if pp//4==qq//4 or (pp//4==q//4 and qq//4==p//4):
            pp=(p&~3)+(pp&3)
            qq=(q&~3)+(qq&3)
        r=0
        if a==USE or c==USE:
            for k,h,z,f in ((0,x,p,a),(1,y,q,c)):
                if f!=USE: continue
                g=self.fwd[z]
                obj=self.s[g]
                if obj=='P':
                    t=u if g==self.pots[0] else v
                    if h==3 and t>20:
                        t-=1
                        h=1
                    elif h==5 and t==0:
                        t=23
                        h=9
                    if g==self.pots[0]: u=t
                    else: v=t
                elif obj=='O' and h==1: h=3
                elif obj=='B' and h==1: h=5
                elif obj=='X' and h==9:
                    r+=1
                    h=1
                elif obj=='W':
                    token=next((t for t in loose if t>>4==g),0)
                    if token and h==1:
                        h=token&15
                        loose=tuple(t for t in loose if t!=token)
                    elif not token and h!=1:
                        loose=tuple(sorted(loose+((g<<4)+h,)))
                        h=1
                if k==0: x=h
                else: y=h
        if 0<u<=20: u-=1
        if 0<v<=20: v-=1
        return (pp,qq,x,y,u,v,loose),r

    def observation(self, state, step):
        p,q,x,y,u,v,loose=state
        w=self.w
        wall=[int(c!=' ') for c in self.s]
        obj=['  W O BXP'.index(c) if c!=' ' else 1 for c in self.s]
        times=[0]*self.n
        for i,t in zip(self.pots,(u,v)): times[i]=t
        for t in loose: obj[t>>4] = t&15
        def reshape(r): return [r[i:i+w] for i in range(0,self.n,w)]
        players=[dict(position=[z//4%w,z//4//w],direction=z%4,inventory=h) for z,h in ((p,x),(q,y))]
        return dict(width=w,height=self.h,step=step,remaining=400-step,walls=reshape(wall),
                    objects=reshape(obj),pot_timers=reshape(times),players=players)

    def greed(self,s,k,style='balanced'):
        """Most likely action for the public rule teammate, before random moves.
        Same option order as policy_lib.greedy. Costs in tenths of a step.
        """
        p=s[k]
        q=s[1-k]
        h=s[2+k]
        u,v,data=s[4:]
        gc=self.gcost[p]
        ga=self.gmove[p]
        supplier=self.supply[p//4]
        need=u>20 or 23>=v>20
        cook=u<=20 or v<=20
        best=10000
        action=-1
        if h==9:
            choices=[(g,0) for g in self.goals]
        elif h==3 or h==5:
            choices=[]
            for g,t in zip(self.pots,(u,v)):
                if h==3 and t>20: choices.append((g,0))
                if h==5 and t<=20: choices.append((g,t if style=='patient' else t*2))
            if supplier:
                used={t>>4 for t in data}
                choices.extend((g,30) for g in self.shared[p//4] if g not in used)
            elif (h==3 and not need) or (h==5 and not cook):
                used={t>>4 for t in data}
                choices.extend((g,120) for g in self.counters if g not in used)
        else:
            plate=cook and s[3-k]!=5
            delivery=style=='delivery'
            pcost=-80 if delivery else -40
            choices=[]
            if need and (not supplier or sum((t&15)==3 for t in data)<2):
                choices.extend((g,10) for g in self.food)
            if plate and (not supplier or not any((t&15)==5 for t in data)):
                choices.extend((g,pcost+10) for g in self.dishes)
            for token in data:
                g=token>>4
                item=token&15
                if item==9: choices.append((g,-200 if delivery else -120))
                elif not supplier and item==5 and plate: choices.append((g,pcost))
                elif not supplier and item==3 and need: choices.append((g,0))
        for g,extra in sorted(choices):
            cost=gc[g]+extra
            if cost<best:
                action=ga[g]
                best=cost
        if action<0: return -1
        if action<4 and self.moves[p][action]//4==q//4: return -2
        return action

    def greedy(self,state,k,rng,style='balanced'):
        noise={'balanced':.05,'patient':.025,'delivery':.035}[style]
        if rng.random()<noise: return int(rng.integers(0,5))
        a=self.greed(state,k,style)
        if a>=0: return a
        alt=.15 if a==-1 else (.1 if style=='patient' else .25)
        return int(rng.integers(0,5)) if rng.random()<alt else WAIT
