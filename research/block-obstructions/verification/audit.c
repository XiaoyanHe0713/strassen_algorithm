#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

typedef struct { unsigned char a,b,m,edge; } path;
EXPORT int feasible(const path *paths,const signed char *a,const signed char *b,const signed char *m,int den,int num) {
    int w[49],v[7]={0};
    for(int e=0;e<49;e++) w[e]=-1000;
    int highest=-1000;
    for(int i=0;i<96;i++) {
        const path p=paths[i]; int e=p.edge;
        int c=den*(a[p.a]+b[p.b]-m[p.m])-num;
        if(c>w[e]) {
            w[e]=c;
            if(c>highest) highest=c;
            if(c+w[7*(e%7)+e/7]>0) return 0;
        }
    }
    if(highest<=0) return 1;
    for(int pass=0;pass<7;pass++){
        int changed=0;
        for(int u=0;u<7;u++) for(int j=0;j<7;j++) {
            int s=v[u]+w[u*7+j]; if(s>v[j]){v[j]=s; changed=1;}
        }
        if(!changed) return 1;
    }
    return 0;
}

EXPORT int classify(const path *paths,const int *order,int nroute,
                                   const signed char *a,const signed char *bs,int nB,int *out) {
    int misses=0;
    for(int bidx=0;bidx<nB;bidx++){
        const signed char *b=bs+16*bidx; signed char m[16];
        for(int i=0;i<4;i++) for(int j=0;j<4;j++){
            int mx=-1;for(int k=0;k<4;k++){int t=a[4*i+k]+b[4*k+j]; if(t>mx)mx=t;}m[4*i+j]=mx;
        }
        int r=0;
        for(;r<nroute;r++) if(feasible(paths+order[r]*96,a,b,m,1,0)) break;
        out[bidx]=r;
        misses+=(r==nroute);
    }
    return misses;
}
