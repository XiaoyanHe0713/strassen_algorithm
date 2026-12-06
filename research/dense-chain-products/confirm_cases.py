"""New seeds and three additional numerical families, held apart from screening."""
import random
import torch
from chain_cases import _basis, make_chain

FAMILIES=("independent","clustered","alternating","shuffled","perturbed","graded",
          "shifted","unbalanced_subspace","shears")
SEEDS=(90713,128293,166339)


def make_confirm(n, family, seed, device="cuda"):
    spec={"id": f"{family}-{seed}", "family":family, "seed":seed}
    if family in FAMILIES[:6]:
        return make_chain(n,spec,device)
    rand=random.Random(seed)
    gen=torch.Generator(device=device).manual_seed(seed+n)
    signs=[1]*4+[-1]*4
    right_count=n//2
    if family=="shifted":
        offset=rand.choice([1,2,3])
        signs=signs[offset:]+signs[:offset]
    elif family=="unbalanced_subspace":
        right_count=rand.choice([n//8,3*n//4])
    scale=rand.uniform(3.3,4.65)
    spectrum=torch.full((n,),1./scale,device=device,dtype=torch.float64)
    spectrum[:right_count]=scale
    left=_basis(n,device,gen)
    result=[]
    if family=="shears":
        # Four alternating upper/lower shears, then their inverses in reverse order.
        # All shears have spectral norm <=1+|t|<4.4, including the inverses.
        shear=[(j%2,(torch.rand(n//2,device=device,dtype=torch.float64,generator=gen)+.6)
                 *rand.uniform(1.3,2.1)) for j in range(4)]
        shear += [(side,-v) for side,v in reversed(shear)]
    for j,sign in enumerate(signs):
        right=_basis(n,device,gen)
        if family=="shears":
            side,v=shear[j]
            a,b=left.chunk(2,dim=1)
            transformed=torch.cat((a, b+a*v),dim=1) if side==0 else torch.cat((a+b*v,b),dim=1)
        else:
            transformed=left * spectrum**sign
        result.append((transformed @ right.T).float())
        left=right
    return torch.stack(result)
