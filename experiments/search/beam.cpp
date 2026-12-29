/* Offline improvement of joint plans on the published layouts.
   Input is geometry, start poses, learned coefficients and search budget.
   Only the exported data and Python policy go into the inference package. */
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <iostream>
#include <string>
#include <utility>
#include <vector>
#include <queue>
#include <chrono>
using namespace std;
using U=uint8_t;
using S=uint16_t;
using L=uint64_t;
const int N=128,M=4*N,INF=100;
const int E=1,O=3,D=5,X=9;
struct State {
    S p[2]; U h[2], t[2];
    U loose[8]; // low seven bits are the counter, high bit is the plate flag
};
struct Node {State s; int reward; float value,credit; int prev,action;};
struct Back {int prev; U action;};
struct Moves {int cnt=0; int a[6]; void add(int v){a[cnt++]=v;}};
int W,H,n,off4[4],modes,cap,seed;
int nav[M][6],forward1[M],dist1[M][N],hops[N][N],l0[M],l1[M],goal[M],gate[M];
int approach[N][4],amt[N],pt[N],pots[2],np=0;
bool shared[N],shortcut[N],supplier[M],relay;
string grid;
vector<int> floor1,food,plates,goals,gates;
float theta[16],fire[100],vpose[M][10][4];
int clampmin(int a,int b){return a<b?a:b;}
unsigned random1=7;
unsigned random32(){
    random1^=random1<<13;random1^=random1>>17;random1^=random1<<5;return random1;
}
float uniform1(){return (random32()&65535)/65536.f;}
void setup(){
    off4[0]=-W;off4[1]=W;off4[2]=1;off4[3]=-1;
    for(int i=0;i<n;i++){
        if(grid[i]==' ')floor1.push_back(i);
        if(grid[i]=='O')food.push_back(i);
        if(grid[i]=='B')plates.push_back(i);
        if(grid[i]=='X')goals.push_back(i);
        if(grid[i]=='P'){pt[i]=np;pots[np++]=i;}
    }
    for(int i:floor1)for(int a=0;a<4;a++){
        int p=4*i+a;
        forward1[p]=i+off4[a];
        if(grid[forward1[p]]!=' '){
            int g=forward1[p];
            approach[g][amt[g]++]=p;
        }
        nav[p][4]=nav[p][5]=p;
        for(int c=0;c<4;c++){
            int j=i+off4[c];
            nav[p][c]=4*(grid[j]==' '?j:i)+c;
        }
    }
    for(int i:floor1){
        auto d=hops[i];
        fill(d,d+n,INF);d[i]=0;
        queue<int> q;q.push(i);
        while(!q.empty()){
            int j=q.front();q.pop();
            for(int c=0;c<4;c++){
                int k=nav[4*j][c]/4;
                if(d[k]>d[j]+1){d[k]=d[j]+1;q.push(k);}
            }
        }
    }
    for(int g=0;g<n;g++)if(grid[g]=='W'){
        for(int a=0;a<amt[g];a++)for(int c=a+1;c<amt[g];c++){
            int d=hops[approach[g][a]/4][approach[g][c]/4];
            if(d==INF) shared[g]=true;
            if(d>=5) shortcut[g]=true;
        }
        if(shared[g])gates.push_back(g);
    }
    for(int i:floor1)for(int a=0;a<4;a++){
        int p=i*4+a;
        auto d=dist1[p];
        fill(d,d+n,INF);
        int dd[M];fill(dd,dd+4*n,INF);
        queue<int> q;q.push(p);dd[p]=0;
        while(!q.empty()){
            int z=q.front();q.pop();
            int g=forward1[z];
            d[g]=min(dd[z]+1,d[g]);
            for(int u=0;u<4;u++){
                int j=nav[z][u];
                if(dd[j]>dd[z]+1){dd[j]=dd[z]+1;q.push(j);}
            }
        }
        auto closest=[&](const vector<int>& targets){
            int t=INF;for(int g:targets)t=min(t,d[g]);return t;
        };
        l0[p]=closest(food);l1[p]=closest(plates);goal[p]=closest(goals);gate[p]=closest(gates);
        supplier[p]=d[pots[0]]==INF && (np==1 || d[pots[1]]==INF);
        relay=relay||supplier[p];
    }
    for(int t=0;t<=23;t++)fire[t]=(t>20?(23-t)*theta[0]:3*theta[0]+theta[1]+theta[2]*(20-t)/20.f);
    for(int i:floor1)for(int a=0;a<4;a++){
        int p=4*i+a;
        for(int f=0;f<4;f++){
            int placed=INF,ready=INF,any=INF;
            for(int j=0;j<np;j++){
                auto &t=(f&(1<<j))?placed:ready;
                t=min(t,dist1[p][pots[j]]);
                any=min(any,dist1[p][pots[j]]);
            }
            int src=min(l0[p],ready<INF?l1[p]:INF);
            float x=.035f-theta[10]*min(src,16);
            float o=theta[3]-theta[8]*min(14,placed);
            float d=theta[4]-theta[9]*min(14,ready);
            if(placed==INF)o=.54f*theta[3]-.006f*any;
            if(ready==INF)d=-.035f;
            if(supplier[p]){
                o=.70f*theta[5]-.007f*gate[p];
                d=.70f*theta[6]-.007f*gate[p];
            }else if(relay){
                x=.025f-.009f*gate[p];
            }
            vpose[p][E][f]=x;
            vpose[p][O][f]=o;
            vpose[p][D][f]=d;
            vpose[p][X][f]=.973f-min(.215f,theta[7]*goal[p]);
        }
    }
}
inline int token(const State& s,int g){
    for(int i=0;i<8 && s.loose[i];i++)if((s.loose[i]&127)==g)return i;
    return -1;
}
inline bool useful(const State& s,int role,int g){
    int h=s.h[role],p=s.p[role];
    switch(grid[g]){
        case ' ': return false;
        case 'P':return h==O||h==D;
        case 'O':return h==E;
        case 'B':return h==E&&(min(s.t[0],s.t[1])<=22||s.h[1-role]==O);
        case 'X':return h==X;
        case 'W':{
            if(h==X)return false;
            if(h==E)return !supplier[p]&&token(s,g)>=0;
            if(token(s,g)>=0||s.loose[7])return false;
            if(relay)return supplier[p]&&shared[g];
            return (modes&1 && shortcut[g]) || (modes&2 && h==O&&
                    s.t[0]<=20&&(np<2||s.t[1]<=20));
        }
    }
    return false;
}
inline Moves options(const State& s,int k){
    Moves v;
    int p=s.p[k],h=s.h[k];
    for(int a=0;a<4;a++){
        int j=nav[p][a];
        if(j/4!=p/4){v.add(a);continue;}
        int g=forward1[j];
        if(!useful(s,k,g))continue;
        if(j!=p){v.add(a);continue;}
        if(grid[g]=='P' && !((h==O&&s.t[pt[g]]>20)||(h==D&&s.t[pt[g]]==0))) continue;
        v.add(5);
        if(h==X || (h==D&&grid[g]=='P')){v.cnt=1;v.a[0]=5;return v;}
    }
    v.add(4);
    return v;
}
inline int interact(State& s,int role){
    int g=forward1[s.p[role]];
    auto& h=s.h[role];
    switch(grid[g]){
        case 'O': if(h!=E)return -1; h=O;break;
        case 'B': if(h!=E)return -1; h=D;break;
        case 'X': if(h!=X)return -1; h=E;return 1;
        case 'P':{
            auto& t=s.t[pt[g]];
            if(h==O && t>20){--t;h=E;}
            else if(h==D && t==0){t=23;h=X;}
            else return -1;
            break;
        }
        case 'W':{
            int idx=token(s,g);
            if(idx>=0 && h==E){
                h=s.loose[idx]&128?D:O;
                for(int j=idx;j<7;j++)s.loose[j]=s.loose[j+1];
                s.loose[7]=0;
            }else if(idx<0 && (h==O||h==D) && !s.loose[7]){
                int item=g+(h==D?128:0);
                int j=0;
                while(s.loose[j] && s.loose[j]<item)j++;
                for(int v=7;v>j;v--)s.loose[v]=s.loose[v-1];
                s.loose[j]=item;
                h=E;
            }else return -1;
            break;
        }
        default:return -1;
    }
    return 0;
}
inline int step(State& z,int a,int b){
    int p=z.p[0],q=z.p[1],pp=nav[p][a],qq=nav[q][b];
    if(pp/4==qq/4 || (pp/4==q/4&&qq/4==p/4))return -1;
    z.p[0]=pp;z.p[1]=qq;
    int hits=0;
    if(a==5){int r=interact(z,0);if(r<0)return -1;hits+=r;}
    if(b==5){int r=interact(z,1);if(r<0)return -1;hits+=r;}
    if(z.t[0]&&z.t[0]<=20)--z.t[0];
    if(z.t[1]&&z.t[1]<=20)--z.t[1];
    return hits;
}
inline float phi(const State& z){
    int u=z.t[0],v=z.t[1];
    int flags=(u>20)+2*(v>20&&np>1);
    float result=fire[u]+fire[v];
    for(int k=0;k<2;k++)result+=vpose[z.p[k]][z.h[k]][flags];
    if(z.h[0]==D && z.h[1]==D && max(u,v)>20)result-=.125f;
    if(z.h[0]==O && z.h[1]==O && !flags)result-=.075f;
    if(z.loose[0]){
        int onions=0,plates1=0;
        for(int i=0;i<8 && z.loose[i];i++){
            int q=z.loose[i],g=q&127;
            bool plate=q&128;
            int count=plate?++plates1:++onions;
            bool hand=shared[g]||shortcut[g];
            if(count<=(plate?1:hand?3:1)){
                float val=plate?theta[6]:theta[5];
                if(!hand)val*=.41f;
                result+=val;
            }else result-=.028f;
        }
    }
    return result;
}
inline L hash_state(const State& s){
    L u,v;memcpy(&u,&s,8);memcpy(&v,s.loose,8);
    u^=v*0x9E3779B185EBCA87ull;
    u=(u^(u>>29))*0xBF58476D1CE4E5B9ull;
    u=(u^(u>>32))*0x94D049BB133111EBull;
    return u^(u>>29);
}
struct Entry {L hash; int index,layer;};
#ifndef SHARED_SEARCH
int main(){
    ios::sync_with_stdio(false);
    int p,q,T,width;float jitter,penalty;
    cin>>W>>H>>p>>q>>T>>width>>modes>>seed>>jitter>>penalty;
    random1=seed+1;
    n=W*H;
    string row;
    for(int i=0;i<H;i++){cin>>row;replace(row.begin(),row.end(),'.',' ');grid+=row;}
    for(auto &u:theta)cin>>u;
    if(grid.size()!=n || n>=N||!cin)return 2;
    setup();
    State init={{S(p),S(q)},{E,E},{23,U(np==2?23:99)},{}};
    vector<Node> batch={{init,0,0,0,-1,0}},next;
    int size=1;while(size<width*64)size*=2;
    vector<Entry> index1(size);
    vector<Back> chain;chain.reserve(T*width);
    vector<float> family(24*24*4*4,0.f);
    int score=0,last=-1,tick=0;
    long long visits=0;
    for(int t=1;t<=T;t++){
        next.clear();
        for(const Node& parent:batch){
            const State& s=parent.s;
            auto va=options(s,0),vb=options(s,1);
            for(int i=0;i<va.cnt;i++)for(int j=0;j<vb.cnt;j++){
                int a=va.a[i],b=vb.a[j];
                State z=s;
                int r=step(z,a,b);
                if(r<0)continue;
                ++visits;
                L hash=hash_state(z);
                int bucket=int(hash)&(size-1);
                while(index1[bucket].layer==t&&index1[bucket].hash!=hash)bucket=(bucket+1)&(size-1);
                Entry& e=index1[bucket];
                int total=parent.reward+r;
                float credit=parent.credit;
                int idx=e.index;
                if(e.layer==t){
                    if(total<next[idx].reward || (total==next[idx].reward&&credit<=next[idx].credit))continue;
                }else{
                    idx=int(next.size());e={hash,idx,t};
                    next.emplace_back();
                }
                next[idx]={z,total,0,credit,parent.prev,a*6+b};
            }
        }
        if(next.empty())break;
        fill(family.begin(),family.end(),0.f);
        for(auto& a:next){
            auto& z=a.s;
            int key=(((z.t[0]*24+z.t[1]%24)*4+(z.h[0]>>1)%4)*4+((z.h[1]>>1)%4));
            float x=a.reward+phi(z);
            a.value=x+a.credit+jitter*uniform1()-family[key];
            family[key]=min(.30f,family[key]+penalty);
            a.credit=.95f*a.credit+.003f*x;
        }
        auto cmp=[](const Node& x,const Node& y){return x.value>y.value;};
        if(int(next.size())>width){
            nth_element(next.begin(),next.begin()+width,next.end(),cmp);
            next.resize(width);
        }
        sort(next.begin(),next.end(),cmp);
        for(auto& a:next){
            chain.push_back({a.prev,U(a.action)});
            a.prev=int(chain.size())-1;
            if(a.reward>score){
                score=a.reward;
                last=a.prev;tick=t;
            }
        }
        batch.swap(next);
    }
    vector<int> path;
    for(int j=last;j>=0;j=chain[j].prev)path.push_back(chain[j].action);
    reverse(path.begin(),path.end());
    cout<<score<<" "<<tick<<" "<<visits<<"\n";
    for(int a:path)cout<<a<<" ";
    cout<<"\n";
}
#endif
