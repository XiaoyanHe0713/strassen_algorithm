#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Standard seven products as bit sets of source blocks A, B and retained output blocks C.
// Block bit 1<<(2*row+column). Signs irrelevant for the routed-magnitude observable.
static const int L[7]={9,12,1,8,3,5,10};
static const int R[7]={9,1,10,5,8,3,12};
static const int D[7]={9,12,10,5,3,8,1};
static const int beta6[6][6]={{1,0,1,2,0,0},{2,2,0,1,0,0},{1,2,2,0,0,0},
                             {1,0,2,1,1,1},{2,2,0,0,2,2},{0,2,1,1,2,2}};
static const int alpha4[4][4]={{0,0,4,4},{1,0,0,0},{0,3,0,4},{0,3,3,0}};
static const int beta4[4][4]={{4,0,0,0},{0,4,0,1},{0,0,4,1},{0,1,0,3}};
static int A[6][6],B[6][6],M[6][6], n,V,N;
typedef struct { int i,j,p,k,l,q,tail,head; } Arc;
static Arc arc[400]; static int narcs;
static int parts[120][6],nparts,perm[6],dist[8000];

static void makeparts(int h, int mask){
    if(h==N) {memcpy(parts[nparts++],perm,N*sizeof(int)); return;}
    for(int a=0;a<N;a++) if(!(mask & (1<<a)) && !(h>0 && h<n && a<=perm[h-1])){
        perm[h]=a; makeparts(h+1,mask|(1<<a));
    }
}
static void makearcs(void){
    int seen[4][4][4]={0};
    for(int s=0;s<7;s++) for(int a=0;a<4;a++) for(int b=0;b<4;b++) for(int c=0;c<4;c++){
        if(!(L[s]&(1<<a))||!(R[s]&(1<<b))||!(D[s]&(1<<c))) continue;
        if(seen[a][b][c]++) continue;
        int p=a/2,k=a%2,l=b/2,q=b%2,i=c/2,j=c%2;
        if(p==i && k==l && q==j) continue;
        for(int x=0;x<n;x++) for(int y=0;y<n;y++) for(int z=0;z<n;z++){
            const int co[]={p-i,j-q,l-k}, vert[]={1+x,1+n+y,1+2*n+z};
            int t=0,h=0;
            for(int v=0;v<3;v++){ if(co[v]>0){if(h)abort();h=vert[v];}
                                   if(co[v]<0){if(t)abort();t=vert[v];}}
            arc[narcs++]=(Arc){i*n+x,j*n+y,p*n+x,k*n+z,l*n+z,q*n+y,t,h};
        }
    }
}
static int score(int *rows,int *inner,int *cols){
    int W[10][10],F[11][10]={0};
    for(int j=0;j<V;j++)for(int i=0;i<V;i++)W[j][i]=-100;
    for(int z=0;z<narcs;z++){
        const Arc *a=&arc[z];
        int w=A[rows[a->p]][inner[a->k]]+B[inner[a->l]][cols[a->q]]-M[rows[a->i]][cols[a->j]];
        if(w>W[a->head][a->tail]) W[a->head][a->tail]=w;
    }
    for(int t=1;t<=V;t++)for(int j=0;j<V;j++){
        int best=-1000;
        for(int i=0;i<V;i++) {int v=F[t-1][i]+W[j][i]; if(v>best)best=v;}
        F[t][j]=best;
    }
    // Least common multiple of 1,...,10 is 2520. Every ratio is represented exactly.
    int max=0;
    for(int j=0;j<V;j++){
        int min=1000000;
        for(int t=0;t<V;t++){int v=(F[V][j]-F[t][j])*(2520/(V-t)); if(v<min)min=v;}
        if(min>max)max=min;
    }
    return max;
}
static void check(int size){
    N=size; n=N/2; V=1+3*n; narcs=0; nparts=0;
    memset(dist,0,sizeof(dist));
    for(int i=0;i<N;i++) for(int j=0;j<N;j++) {
        A[i][j]=(N==4?alpha4[i][j]:2*(i==j)); B[i][j]=(N==4?beta4[i][j]:beta6[i][j]);
    }
    for(int i=0;i<N;i++) for(int j=0;j<N;j++) {
        M[i][j]=-100;
        for(int k=0;k<N;k++){int q=A[i][k]+B[k][j]; if(q>M[i][j])M[i][j]=q;}
    }
    makeparts(0,0); makearcs();
    int count=0;
    for(int i=0;i<nparts;i++)if(parts[i][0]==0)
      for(int k=0;k<nparts;k++)for(int j=0;j<nparts;j++){
        int val=score(parts[i],parts[k],parts[j]); if(val<0||val>=8000)abort();
        dist[val]++; count++;
      }
    printf("N=%d choices=%d directed monomials=%d total=%d\n",N,nparts,narcs,count);
    for(int a=0;a<8000;a++)if(dist[a])printf("%d/2520: %d\n",a,dist[a]);
    fflush(stdout);
}
int main(void){ check(4); check(6); }
