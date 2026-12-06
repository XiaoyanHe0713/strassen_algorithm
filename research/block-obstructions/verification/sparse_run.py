import ctypes as ct
import sys
import itertools as it
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
data=here.parent/'code'
rows=json.loads((data/'fill_classes.json').read_text())
f=json.loads((data/'fill.json').read_text())['obstructed']
ps=[p for p in it.permutations(range(4)) if p[0]<p[1]]
routes=np.array(list(it.product(ps,repeat=3)),np.uint8)
suffix = {'win32': '.dll', 'darwin': '.dylib'}.get(sys.platform, '.so')
lib = ct.CDLL(str(here / ('sparse' + suffix)))
lib.witnesses.argtypes=[ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_void_p]
addr=lambda a:a.ctypes.data_as(ct.c_void_p)
bs={v:i for i,v in enumerate(it.combinations_with_replacement(range(16),4))}
ids={}; mul=1<<np.arange(16)
for r in rows:
    code=int(np.array(r['za']).ravel()@mul); col=tuple((1<<np.arange(4)) @ np.array(r['zb']))
    ids[(code,bs[col])]=r
ordered=[ids[(a,b)] for a,b,_,_ in f if (a,b) in ids]
assert len(ordered)==len(rows)
def check(z):
    i,r=z; g=np.random.default_rng(2026+i)
    a=np.array(r['za']);b=np.array(r['zb'])
    A=np.empty((30,4,4));B=A.copy()
    for draw in range(30):
        A[draw]=a*g.uniform(1,2,(4,4))*g.choice([-1.,1.],(4,4))
        B[draw]=b*g.uniform(1,2,(4,4))*g.choice([-1.,1.],(4,4))
    n=np.zeros(3,np.int32)
    lib.witnesses(addr(routes),len(routes),addr(A),addr(B),30,addr(n))
    target=tuple(r['num_'+s] for s in ['F','B','E'])
    if tuple(n)!=target: raise ValueError((i,n,target))
    one_a=np.array(r['wA']);one_b=np.array(r['wB'])
    single=np.zeros(3,np.int32);lib.witnesses(addr(routes),len(routes),addr(one_a),addr(one_b),1,addr(single))
    if single[0]!=r['most']: raise ValueError((i,single,r['most']))
    return n==len(routes)
start=time.monotonic()
with ThreadPoolExecutor(max_workers=7) as pool:
    counts=np.zeros(3,int)
    for i,obs in enumerate(pool.map(check,enumerate(ordered)),1):
        counts+=obs
        if i in [1,100,1000,2000,3000,4000,4584]:
            print(i,counts.tolist(),round(time.monotonic()-start,1),flush=True)
