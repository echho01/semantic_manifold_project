// Exact F2 persistence of Cone(C_*(VR(A)) -> C_*(VR(min(A,B)))).
// Positive-dimensional ordinary VR persistence uses the same reducer (ordinary=1).
#include <vector>
#include <array>
#include <algorithm>
#include <iterator>
#include <cstdint>
using namespace std;
using Col=vector<int>;
struct S {
    int edge; double time;
    int count;
    array<int,6> boundary;
};
static int choose[40][7];
struct Build {
    int n;
    const double* weights;
    int v[6];
    vector<S>* cells;
    bool suspended;
    int base_size;
    int dim;
    void add(int depth,int start,int e) {
        if(depth==dim+1){
            S s{}; s.edge=e; s.time=weights[e];
            if(suspended) s.boundary[s.count++]=int(cells->size())-base_size;
            if(dim>0){
                for(int omit=0;omit<=dim;++omit){
                    int id=0,j=1;
                    for(int a=0;a<=dim;++a) if(a!=omit)id+=choose[v[a]][j++];
                    s.boundary[s.count++]=id+(suspended?base_size:0);
                }
            }
            cells->push_back(s);
            return;
        }
        for(int u=start;u<=n-1-(dim-depth);++u){
            v[depth]=u;
            int best=e;
            for(int j=0;j<depth;++j){
                int k=v[j]*n+u+(suspended?n*n:0);
                if(weights[k]>weights[best]) best=k;
            }
            add(depth+1,u+1,best);
        }
    }
};
// Convert colex simplex index to enumeration order in each dimension.
static void indices(vector<int>& ids,int *v,int n,int k,int depth,int start,int rank,int& idx){
    if(depth==k){ids[rank]=idx++;return;}
    for(int j=start;j<=n-(k-depth);++j)
        indices(ids,v,n,k,depth+1,j+1,rank+choose[j][depth+1],idx);
}
extern "C" int pairs(int n,int md,int ordinary,const double* weights,int* out,int cap) {
    if(n<3 || n>36 || md>3 || md<1) return -1;
    for(int i=0;i<=n;i++){
        choose[i][0]=1;
        for(int j=1;j<=6;++j)choose[i][j]=i?choose[i-1][j-1]+choose[i-1][j]:0;
    }
    vector<S> cells[5];
    vector<int> order[5],lex[6],rank[5];
    int nc=0;
    for(int d=0;d<=md+1;++d){
        int idx=0;
        lex[d+1].resize(choose[n][d+1]);
        indices(lex[d+1],nullptr,n,d+1,0,0,0,idx);
        auto& b=cells[d];
        b.reserve(choose[n][d+1]+choose[n][d]);
        Build gen{n,weights,{},&b,false,0,d};
        gen.add(0,0,0);
        if(d>=1 && !ordinary){
            gen.suspended=true; gen.dim=d-1;
            gen.base_size=choose[n][d+1];
            gen.add(0,0,n*n);
        }
        auto& o=order[d];o.resize(b.size());
        for(int i=0;i<(int)o.size();++i)o[i]=i;
        stable_sort(o.begin(),o.end(),[&](int i,int j){return b[i].time<b[j].time;});
        rank[d].resize(o.size());
        for(int i=0;i<(int)o.size();++i)rank[d][o[i]]=i;
    }
    for(int d=2;d<=md+1;++d){
        auto& rows=cells[d-1]; auto& r=rank[d-1];
        vector<Col> piv(rows.size());
        Col col,other;
        for(int j:order[d]){
            const auto& c=cells[d][j];
            col.clear();
            bool suspend=j>=choose[n][d+1];
            for(int l=0;l<c.count;++l){
                int id=c.boundary[l];
                if(!suspend)id=lex[d][id];
                else if(l>0)id=choose[n][d]+lex[d-1][id-choose[n][d+1]];
                col.push_back(r[id]);
            }
            sort(col.begin(),col.end());
            while(!col.empty()){
                int i=col.back();
                if(piv[i].empty()){
                    const auto& birth=rows[order[d-1][i]];
                    if(c.time>birth.time){
                        if(nc>=cap)return -2;
                        out[3*nc]=d-1; out[3*nc+1]=birth.edge; out[3*nc+2]=c.edge;
                        ++nc;
                    }
                    piv[i]=col;break;
                }
                other.clear();
                set_symmetric_difference(col.begin(),col.end(),piv[i].begin(),piv[i].end(),back_inserter(other));
                col.swap(other);
            }
        }
    }
    return nc;
}
