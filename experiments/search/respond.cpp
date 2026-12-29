/* Improve learned short-horizon policies by rollouts with stochastic partners.
   The retained model is a sparse map from visible states to recommended actions. */
#define SHARED_SEARCH
#include "beam.cpp"
#include <unordered_map>
#include <fstream>
struct Choice {int score,action;};
Choice rule[M][N];
int route0[N][N],style,role,K,horizon;
void companions(){
    for(int i:floor1){
        int ds[N];fill(ds,ds+n,INF);
        queue<int> q;q.push(i);ds[i]=0;
        while(!q.empty()){
            int j=q.front();q.pop();
            for(int c=0;c<4;c++){
                int t=nav[4*j][c]/4;
                if(ds[t]>ds[j]+1){
                    ds[t]=ds[j]+1;
                    route0[i][t]=j==i?c:route0[i][j];
                    q.push(t);
                }
            }
        }
        for(int p=4*i;p<4*i+4;p++)for(int g=0;g<n;g++){
            auto &v=rule[p][g];
            v={10000,-1};
            for(int a=0;a<4;a++){
                int j=g-off4[a];
                if(j<0||j>=n||grid[j]!=' '||ds[j]>=INF)continue;
                int z=ds[j]*10+(p%4!=a);
                if(z<v.score)v={z,ds[j]>0?route0[i][j]:(p%4==a?5:a)};
            }
        }
    }
}
inline int greed(const State& s,int k){
    int p=s.p[k],h=s.h[k],q=s.p[1-k],u=s.t[0],v=s.t[1];
    bool cook=u<=20||v<=20,need=u>20||(np==2&&v>20);
    int best=8000,goal1=300,action=-1;
    auto add=[&](int g,int bonus){
        Choice c=rule[p][g];int d=c.score+bonus;
        if(d<best||(d==best&&g<goal1)){best=d;goal1=g;action=c.action;}
    };
    if(h==X){for(int g:goals)add(g,0);}
    else if(h!=E){
        for(int j=0;j<np;j++){
            int t=s.t[j];
            if(h==O&&t>20)add(pots[j],0);
            if(h==D&&t<=20)add(pots[j],t*(style==2?1:2));
        }
        if(supplier[p]){
            for(int g:gates)if(token(s,g)<0)add(g,30);
        }else if((h==O&&!need)||(h==D&&!cook)){
            for(int g=0;g<n;g++)if(grid[g]=='W'&&amt[g]&&token(s,g)<0)add(g,120);
        }
    }else{
        int want=cook&&s.h[1-k]!=D,pcost=style==1?-80:-40;
        int onions=0,ds=0;
        for(int i=0;i<8&&s.loose[i];i++){
            int id=s.loose[i],g=id&127;
            if(id&128){++ds;if(want&&!supplier[p])add(g,pcost);}
            else{++onions;if(need&&!supplier[p])add(g,0);}
        }
        if(want&&(!supplier[p]||!ds))for(int g:plates)add(g,pcost+10);
        if(need&&(!supplier[p]||onions<2))for(int g:food)add(g,10);
    }
    if(action>=0&&action<4&&nav[p][action]/4==q/4)return -2;
    return action;
}
inline int rollout_step(State& z,int a,int c){
    int aa=role?c:a,cc=role?a:c;
    int p=z.p[0],q=z.p[1],pp=nav[p][aa],qq=nav[q][cc];
    if(pp/4==qq/4||(pp/4==q/4&&qq/4==p/4)){
        pp=(p&~3)+(pp&3);qq=(q&~3)+(qq&3);
    }
    z.p[0]=pp;z.p[1]=qq;
    int score=0;
    if(aa==5)score+=max(0,interact(z,0));
    if(cc==5)score+=max(0,interact(z,1));
    if(z.t[0]&&z.t[0]<=20)--z.t[0];
    if(z.t[1]&&z.t[1]<=20)--z.t[1];
    return score;
}
inline int mate(const State& s,bool noisy){
    if(noisy&&uniform1()<(style==0?.05f:style==1?.035f:.025f))return random32()%5;
    int a=greed(s,1-role);
    if(a>=0)return a;
    if(noisy&&uniform1()<(a==-1?.15f:style==2?.10f:.25f))return random32()%5;
    return 4;
}
struct Stat {State s; int action,num=0;};
unordered_map<L,Stat> cache;
long long expanded=0;
int queries=0;
vector<int> plan(const State& root){
    vector<Node> batch={{root,0,0,0,-1,0}},next;
    int size=1;while(size<K*12)size*=2;
    vector<Entry> keys(size);
    vector<Back> chain;
    chain.reserve(K*horizon);
    float sum_best=-1e7f;
    int last=-1;
    for(int t=1;t<=horizon;t++){
        next.clear();
        for(auto& node:batch){
            auto &s=node.s;
            int c=mate(s,false);
            auto choices=options(s,role);
            for(int j=0;j<choices.cnt;j++){
                int a=choices.a[j];
                State z=s;
                int r=rollout_step(z,a,c);
                ++expanded;
                L hash=hash_state(z);
                int bucket=int(hash)&(size-1);
                while(keys[bucket].layer==t&&keys[bucket].hash!=hash)bucket=(bucket+1)&(size-1);
                Entry& e=keys[bucket];
                int total=node.reward+r;
                float credit=node.credit;
                int idx=e.index;
                if(e.layer==t){
                    if(total<next[idx].reward || (total==next[idx].reward&&credit<=next[idx].credit))continue;
                }else{
                    idx=int(next.size());e={hash,idx,t};
                    next.emplace_back();
                }
                next[idx]={z,total,0,credit,node.prev,a};
            }
        }
        if(next.empty())break;
        for(auto& a:next){
            float x=a.reward+phi(a.s);
            a.value=x+a.credit;
            a.credit+=theta[12]*.55f*x;
        }
        auto cmp=[](const Node& x,const Node& y){return x.value>y.value;};
        if(int(next.size())>K){
            nth_element(next.begin(),next.begin()+K,next.end(),cmp);
            next.resize(K);
        }
        for(auto& a:next){
            chain.push_back({a.prev,U(a.action)});
            a.prev=int(chain.size())-1;
            if(t==horizon && a.value>sum_best){
                sum_best=a.value;last=a.prev;
            }
        }
        batch.swap(next);
    }
    vector<int> path;
    for(int i=last;i>=0;i=chain[i].prev)path.push_back(chain[i].action);
    reverse(path.begin(),path.end());
    return path;
}
int action(const State& s,bool force){
    L key=hash_state(s);
    auto k=cache.find(key);
    if(force || k==cache.end()){
        ++queries;
        State z=s;
        vector<int> path=plan(s);
        for(int i=0;i<int(path.size())&&i<16;i++){
            L h=hash_state(z);
            auto it=cache.find(h);
            if(it==cache.end())cache.emplace(h,Stat{z,path[i],0});
            else if(i==0)it->second.action=path[i];
            else break;
            int c=mate(z,false);
            rollout_step(z,path[i],c);
        }
        k=cache.find(key);
        if(k==cache.end())return 4;
    }
    ++k->second.num;
    return k->second.action;
}
int main(int argc,char** argv){
    if(argc<2)return 2;
    ios::sync_with_stdio(false);
    int episodes;
    cin>>W>>H>>role>>style>>K>>horizon>>modes>>seed>>episodes;
    random1=seed+1;
    n=W*H;
    string row;
    for(int i=0;i<H;i++){cin>>row;replace(row.begin(),row.end(),'.',' ');grid+=row;}
    for(float &v:theta)cin>>v;
    if(grid.size()!=n || n>=N||!cin)return 2;
    setup();companions();
    int p,q;
    for(int i=0;i<episodes;i++){
        cin>>p>>q;
        if(!cin)return 3;
        State z={{S(p),S(q)},{E,E},{23,U(np==2?23:99)},{}};
        int num=0,stale=0;
        string replay;
        int check=i<4;
        for(int t=0;t<400;t++){
            int a=action(z,stale>=55&&stale%17==0);
            int c=mate(z,true);
            int r=rollout_step(z,a,c);
            if(check){replay+=char('0'+a);replay+=char('0'+c);}
            num+=r;stale=r?0:stale+1;
        }
        cout<<num<<" "<<queries<<" "<<expanded<<" "<<cache.size()<<" "<<replay<<"\n";
    }
    ofstream f(argv[1]);
    for(const auto& kv:cache){
        const auto& item=kv.second;
        if(!item.num)continue;
        const auto& z=item.s;
        f<<z.p[0]<<" "<<z.p[1]<<" "<<int(z.h[0])<<" "<<int(z.h[1])<<" "<<int(z.t[0])<<" "<<int(z.t[1])
         <<" "<<item.action<<" "<<item.num;
        for(int j=0;j<8 && z.loose[j];j++)f<<" "<<16*(z.loose[j]&127)+(z.loose[j]&128?5:3);
        f<<"\n";
    }
    return 0;
}
