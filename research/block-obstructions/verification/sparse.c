#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

typedef unsigned short u16;
typedef unsigned char u8;
typedef struct { u8 r[4],k[4],c[4]; } Route;

// Return the bit mask of all parenthesizations that computed zero.
// Bit zero is (((a+b)+c)+d).
static u16 zeros4(double a,double b,double c,double d) {
    double x[]={a,b,c,d};
    int bit=0; u16 mask=0;
    for(int i=0;i<3;i++) for(int j=i+1;j<4;j++){
        int rest[2],count=0;
        for(int k=0;k<4;k++) if(k!=i && k!=j) rest[count++]=k;
        double s=x[i]+x[j], y=x[rest[0]], z=x[rest[1]];
        if((s+y)+z==0) mask|=1u<<bit;
        if((s+z)+y==0) mask|=1u<<(bit+1);
        bit+=2;
    }
    if((a+b)+(c+d)==0) mask|=1<<12;
    if((a+c)+(b+d)==0) mask|=1<<13;
    if((a+d)+(b+c)==0) mask|=1<<14;
    return mask;
}

EXPORT void witnesses(const Route *routes,int nr,const double *A,const double *B,int draws,int *counts) {
    counts[0]=counts[1]=counts[2]=0;
    for(int r=0;r<nr;r++){
        Route rt=routes[r];
        u16 safe[4][4]; unsigned zm[4]={0};
        for(int i=0;i<2;i++) for(int j=0;j<2;j++) for(int I=0;I<2;I++) for(int J=0;J<2;J++){
            int has=0;
            for(int h=0;h<4;h++) if(A[rt.r[2*I+i]*4+h]!=0 && B[4*h+rt.c[2*J+j]]!=0) has=1;
            if(!has) zm[2*i+j]|=1u<<(2*I+J);
            safe[2*I+J][2*i+j]=I==J ? 32767:1;
        }
        int F=1,bl=1,en=1;
        for(int d=0;d<draws && en;d++){
            const double *aa=A+d*16,*bb=B+d*16;
            for(int i=0;i<2;i++) for(int j=0;j<2;j++) {
                int e=2*i+j, z=zm[e]; if(!z) continue;
                double p[7];
                for(int h=0;h<2;h++){
                    double a=aa[4*rt.r[i]+rt.k[h]], b=aa[4*rt.r[i]+rt.k[2+h]], c=aa[4*rt.r[2+i]+rt.k[h]], fA=aa[4*rt.r[2+i]+rt.k[2+h]];
                    double ee=bb[4*rt.k[h]+rt.c[j]], f=bb[4*rt.k[h]+rt.c[2+j]], g=bb[4*rt.k[2+h]+rt.c[j]], hh=bb[4*rt.k[2+h]+rt.c[2+j]];
                    double temp[7]={(a+fA)*(ee+hh),(c+fA)*ee,a*(f-hh),fA*(g-ee),(a+b)*hh,(c-a)*(ee+f),(b-fA)*(g+hh)};
                    for(int n=0;n<7;n++) p[n]=h ? p[n]+temp[n]:temp[n];
                }
                if(z&1 && safe[0][e]) safe[0][e]&=zeros4(p[0],p[3],-p[4],p[6]);
                if(z&2 && p[2]+p[4]!=0) safe[1][e]=0;
                if(z&4 && p[1]+p[3]!=0) safe[2][e]=0;
                if(z&8 && safe[3][e]) safe[3][e]&=zeros4(p[0],-p[1],p[2],p[5]);
            }
            for(int b=0;b<4;b++){
                u16 common=safe[b][0]&safe[b][1]&safe[b][2]&safe[b][3];
                if(!(common&1)) F=0;
                if(!common) bl=0;
                for(int e=0;e<4;e++) if(!safe[b][e]) en=0;
            }
        }
        counts[0]+=!F; counts[1]+=!bl; counts[2]+=!en;
    }
}
