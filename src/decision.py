"""Inference for the AI3002 two-chef task. Only Python's standard library is used."""
from collections import Counter
from kitchen import Board, layout, from_ob
from team import fresh, prepare, rendezvous
from partner import Forecast
from joint import Joint

def pack_state(s):
    p,q,x,y,u,v,loose=s
    key=((((((p<<9)+q)<<4)+x)<<4)+y)
    key=(key<<12)+(u<<7)+v
    for item in loose:
        key=(key<<11)+item
    return (key<<4)+len(loose)

class Policy:
    def __init__(self,grid,params,role):
        self.b=b=Board(grid)
        self.role=role
        self.forecast=Forecast(b,params.WEIGHTS)
        self.options=prepare(b,params.TEAM[grid]) if grid in params.TEAM else fresh(b,self.forecast)
        self.reply={}
        for word in params.REPLY.get((grid,role),'').split():
            z=int(word)
            self.reply[z>>3]=z&7

class Episode:
    """A trajectory, a prediction and a short memory private to one batch item."""
    def __init__(self):
        self.expected=None
        self.joint=True
        self.route=b''
        self.seen=Counter()
        self.agreement=1.
        self.sample=0
        self.guess=None
        self.previous=None
        self.last_delivery=0

    def choose(self,policy,s,t):
        b=policy.b
        k=policy.role
        if self.expected is None:
            start=s
            prefix=b''
            if policy.forecast.tunnel:
                # Clear the single-file passage before assigning an onion run.
                fs=policy.forecast
                a,c=[b.first[z//4][fs.exit] if z//4 in fs.tunnel else 4 for z in s[:2]]
                prefix=bytes([6*a+c])
                start,_=b.step(s,a,c)
            self.route=rendezvous(b,start,policy.options) or b''
            if not self.route:
                self.route=Joint(b,policy.forecast).solve(start,400,10)[2]
            self.route=prefix+self.route
        elif self.joint and self.expected!=s:
            self.joint=False
            self.route=b''
        if self.joint and self.route:
            a,c=divmod(self.route[0],6)
            self.route=self.route[1:]
            self.expected,_=b.step(s,a,c)
            return c if k else a
        if self.joint: return 4
        if self.expected is not None and self.expected!=s: self.route=b''
        if self.previous is not None:
            if any(self.previous[2+i]==9 and s[2+i]==1 for i in range(2)):
                self.last_delivery=t
                self.seen.clear()
            self.agreement=.92*self.agreement+.08*float(s==self.guess)
            self.sample+=1
        self.previous=s
        self.seen[s]+=1
        unstable=self.sample>=12 and self.agreement<.64
        ally=b.greed(s,1-k)
        if ally<0: ally=4
        action=None
        if policy.reply and not unstable and self.seen[s]<4 and t-self.last_delivery<96:
            action=policy.reply.get(pack_state(s))
        if action is not None:
            self.route=b''
        else:
            if not self.route:
                depth,width=(20,9) if unstable else ((44,38) if policy.reply else (43,44))
                if self.seen[s]>=3:
                    depth,width=28,18
                self.route=policy.forecast.search(s,k,min(400-t,depth),width,'balanced',self.seen)[:16]
            a,c=divmod(self.route[0],6)
            self.route=self.route[1:]
            action=c if k else a
        self.expected,_=b.step(s,*((ally,action) if k else (action,ally)))
        self.guess=self.expected
        return int(action)

class Agent:
    def __init__(self,artifact_dir):
        self.artifact_dir=artifact_dir

    def reset(self,episode_seeds,role):
        self.role=int(role)
        self.slots=[Episode() for _ in episode_seeds]
        self.layouts={}

    def act_batch(self,observations):
        out=[]
        for j,ob in enumerate(observations):
            if ob['step']==0 or not hasattr(self.slots[j],'policy'):
                key=layout(ob)
                if key not in self.layouts:
                    self.layouts[key]=Policy(key,PARAMS,self.role)
                self.slots[j]=Episode()
                self.slots[j].policy=self.layouts[key]
            episode=self.slots[j]
            model=episode.policy
            out.append(episode.choose(model,from_ob(model.b,ob),int(ob['step'])))
        return out
