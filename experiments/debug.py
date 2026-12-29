from bench import *
def simulate(tag,m,k,seed,style='balanced',T=400,show=True):
    with tempfile.TemporaryDirectory() as tmp:
        mod,_,_=load_zip(ROOT/'packages'/(tag+'.zip'),tmp)
        b=Board(m['grid'])
        s=start_states(m,b,[seed])[0]
        p=mod.Policy(b.grid,mod.PARAMS,k)
        rng=np.random.default_rng(139001+seed*2+1-k)
        ep=mod.Episode()
        score=0
        for t in range(T):
            a=ep.choose(p,s,t)
            c=b.greedy(s,1-k,rng,style)
            if k: a,c=c,a
            ns,r=b.step(s,a,c)
            score+=r
            if show and (show=='all' or ns[2:4]!=s[2:4] or t%8==0):
                print('%3d %d%d (%d %d) (%d %d) %d%d %2d %2d'%(t,a,c,s[0]//4%b.w,s[0]//4//b.w,s[1]//4%b.w,s[1]//4//b.w,ns[2],ns[3],ns[4],ns[5]),ns[-1],score)
            s=ns
        return score
if __name__=='__main__':
    m=generate(sys.argv[2],int(sys.argv[3]))
    print(simulate(sys.argv[1],m,int(sys.argv[4]),13781,T=int(sys.argv[5])))
