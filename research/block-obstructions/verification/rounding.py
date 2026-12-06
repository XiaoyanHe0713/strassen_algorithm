from pathlib import Path
import numpy as np
from fractions import Fraction as F
from itertools import product
from math import ldexp
import json
def output(a,b,c,d,e,f,g,h):
    p1=(a+d)*(e+h)
    p2=(c+d)*e
    p3=a*(f-h)
    p4=d*(g-e)
    p5=(a+b)*h
    p6=(c-a)*(e+f)
    p7=(b-d)*(g+h)
    return ((p1+p4)-p5)+p7,p3+p5,p2+p4,((p1-p2)+p3)+p6
A=[0.,0.,.1,.1]; B=[0.,.1,.3,.9]
print('raw',output(*A,*B))
for d in product(range(-2,3),repeat=3):
    # R=(0,d[0]), T=(0,d[1]), S=(0,d[2])
    r,t,s = [0,d[0]],[0,d[1]],[0,d[2]]
    a=[ldexp(A[2*i+k],r[i]+t[k]) for i,k in product(range(2),repeat=2)]
    b=[ldexp(B[2*k+j],s[j]-t[k]) for k,j in product(range(2),repeat=2)]
    C=output(*a,*b)
    if C[0]==0 and C[1]==0:
        print('fixed schedule powers',d,'structural output row',C[:2]); break

p=Path(__file__).resolve().parent.parent/'code'
def exact_eta(A,B,C):
    af=[[F(x) for x in row] for row in A]; bf=[[F(x) for x in row] for row in B]
    G=[[sum(abs(af[i][k]*bf[k][j]) for k in range(6)) for j in range(6)] for i in range(6)]
    prod=[[sum(af[i][k]*bf[k][j] for k in range(6)) for j in range(6)] for i in range(6)]
    return float(max(abs(F(C[i,j])-prod[i][j])/G[i][j] for i,j in product(range(6),repeat=2))),float((abs(C-np.array(prod,float))/np.array(G,float)).max())
cases=[('a',20),('a',40),('a',60),('b',100),('b',200)]
for name,L in cases:
    cfg=json.loads((p/('cand6_'+name+'.json')).read_text()); la,lb=np.array(cfg['la']),np.array(cfg['lb'])
    g=np.random.default_rng(17)
    for draw in range(2):
        A=g.choice([-1.,1.],(6,6))*np.ldexp(g.uniform(1,2,(6,6)),np.round(L*(la-la.max())).astype(int))
        B=g.choice([-1.,1.],(6,6))*np.ldexp(g.uniform(1,2,(6,6)),np.round(L*(lb-lb.max())).astype(int))
        C=np.zeros((6,6))
        for k in range(6):
            C=C + A[:,k,None]*B[None,k,:]
        print(name,L,draw,'classical exact vs nearest-product eta',exact_eta(A,B,C))
