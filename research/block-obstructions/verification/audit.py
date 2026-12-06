import ctypes as ct
import sys
import itertools as it
import json
import time
from collections import Counter
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "code"
perms = tuple(it.permutations(range(4)))
p4 = np.array(perms)
N = np.arange(16).reshape(4,4)
orbits = (1 << N[p4[:,None,:,None],p4[None,:,None,:]]).reshape(-1,16)
bits = (np.arange(65536)[:,None] >> np.arange(16)) & 1
seen = np.zeros(65536,bool)
As = []
for i in range(65536):
    if not seen[i]:
        As.append(i)
        seen[(orbits * bits[i]).sum(axis=1)] = True
Bs = np.array([[(k >> n)&1 for n in range(4) for k in cols]
               for cols in it.combinations_with_replacement(range(16),4)],dtype=np.int8)

# Seven products written with block letters a,b,c,d and e,f,g,h.
# Signs are immaterial for the envelope. Remove genuine terms and duplicates.
L = ['ad','cd','a','d','ab','ac','bd']
R = ['eh','e','fh','eg','h','ef','gh']
O = [(0,3,4,6),(2,4),(1,3),(0,1,2,5)]
shape=set()
for o,terms in enumerate(O):
    I,J=divmod(o,2)
    for t in terms:
        for ll,rr in it.product(L[t],R[t]):
            P,K=divmod(ord(ll)-ord('a'),2); H,Q=divmod(ord(rr)-ord('e'),2)
            if (P,Q,K)!=(I,J,H): shape.add((I,J,P,K,H,Q))
assert len(shape)==12
pairings=[x for x in perms if x[0]<x[1]]
routes=list(it.product(pairings,repeat=3))
sh=[]
for I,J,P,K,H,Q in sorted(shape):
    for i,j,h in it.product(range(2),repeat=3):
        nd=[(P-I,1+i),(J-Q,3+j),(H-K,5+h)]
        pos=[v for coef,v in nd if coef>0]; neg=[v for coef,v in nd if coef<0]
        assert len(pos)<=1 and len(neg)<=1
        e=7*(neg or [0])[0]+(pos or [0])[0]
        sh.append((P*2+i,K*2+h,H*2+h,Q*2+j,I*2+i,J*2+j,e))
sh=np.array(sh)
rt=np.array(routes)
fields=[4*rt[:,0,sh[:,0]]+rt[:,1,sh[:,1]],4*rt[:,1,sh[:,2]]+rt[:,2,sh[:,3]],
        4*rt[:,0,sh[:,4]]+rt[:,2,sh[:,5]],np.broadcast_to(sh[:,6],(len(rt),len(sh)))]
paths=np.array(np.stack(fields,-1),dtype=np.uint8,order='C')
suffix = {'win32': '.dll', 'darwin': '.dylib'}.get(sys.platform, '.so')
lib = ct.CDLL(str(HERE / ('audit' + suffix)))
addr=lambda a:a.ctypes.data_as(ct.c_void_p)
lib.feasible.argtypes=[ct.c_void_p]*4+[ct.c_int]*2
lib.classify.argtypes=[ct.c_void_p]*2+[ct.c_int]+[ct.c_void_p]*2+[ct.c_int,ct.c_void_p]
nr=len(paths); order=np.random.default_rng(123).permutation(nr).astype(np.int32)
out=np.empty(len(Bs),np.int32)
print('A orbits',len(As),'B columns',len(Bs),'fully oriented routes',nr,flush=True)
fail=[]; start=time.monotonic()
for c in As:
    a=np.array(bits[c],np.int8)
    count=lib.classify(addr(paths),addr(order),nr,addr(a),addr(Bs),len(Bs),addr(out))
    if count:
        fail += [(c,int(j)) for j in np.flatnonzero(out==nr)]
print('Exact complete independent search elapsed %.2fs'%(time.monotonic()-start),'failures',fail,flush=True)
d=json.loads((DATA/'twolevel.json').read_text())
assert len(As)*len(Bs)==d['total'] and set(fail)==set(map(tuple,d['failures']))
for code,b in fail:
    a=np.array(bits[code],np.int8); z=Bs[b]
    m=(a.reshape(4,4)[:,:,None]+z.reshape(4,4)[None,:,:]).max(axis=1).copy()
    check=lambda den,num:sum(lib.feasible(addr(r),addr(a),addr(z),addr(m),den,num) for r in paths)
    below=check(7,3); at=check(2,1)
    assert below==0 and at
    print(code,b,'routes <=3/7, <=1/2:',below,at,flush=True)

def pair_profile(a,b):
    a=np.array(a); b=np.array(b)
    ra=a @ (1<<np.arange(4)); cb=(1<<np.arange(4)) @ b
    def multiplicity(c):
        import math
        return math.prod(math.factorial(x) for x in Counter(c).values())
    joint=0; keys=[]
    for p in p4:
        ra1=tuple(sorted(a[:,p] @ (1<<np.arange(4))))
        cb1=tuple(sorted((1<<np.arange(4)) @ b[p,:]))
        if ra1==tuple(sorted(ra)) and cb1==tuple(sorted(cb)): joint+=1
        keys.append((ra1,cb1))
    return 24**3//(joint*multiplicity(ra)*multiplicity(cb)),min(keys)
keys={}
for c,j in fail:
    s,k=pair_profile(bits[c].reshape(4,4),Bs[j].reshape(4,4)); keys[k]=s
print('failure orbit sizes:',list(keys.values()),'total labelled:',sum(keys.values()),flush=True)
rows=json.loads((DATA/'fill_classes.json').read_text())
fg=json.loads((DATA/'fill.json').read_text())
print('sparse saved statistics',fg['stats'],'unresolved F reps',len(fg['obstructed']),flush=True)
keys={}
for r in rows:
    s,k=pair_profile(r['za'],r['zb'])
    assert s==r['size'] and k not in keys
    keys[k]=s
stat=Counter()
for r in rows:
    for typ in ('F','B','E'):
        sym=typ=='F' or r['sym_'+typ]
        assert sym==(r['num_'+typ]==nr)
        if sym: stat[typ]+=1
print('sparse from archive, independent stabilizers: classes, label count, FBE',len(keys),sum(keys.values()),stat,flush=True)
print('most routes from one saved witness range',min(r['most'] for r in rows),max(r['most'] for r in rows),'all-route single sets',sum(r['most']==nr for r in rows),flush=True)
