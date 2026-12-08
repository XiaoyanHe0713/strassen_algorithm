"""Materialize small Walsh lifts and check the induction, including conversions."""
from fractions import Fraction

from obstruction import power_two, rounded


def matmul(a,b):
    return [[sum(x*y for x,y in zip(row,col) if x and y) for col in zip(*b)] for row in a]


def cast(a,bits):
    return [[rounded(x,bits) for x in row] for row in a]


def tensor(a,h):
    return [[x*y for x in row for y in subrow] for row in a for subrow in h]


def evaluate(tree, inputs, k, precision):
    if isinstance(tree,int):
        scalar = inputs[tree]
        return scalar,k,tensor(scalar,k)
    left,right=tree
    a,lift_a,whole_a=evaluate(left,inputs,k,precision)
    b,lift_b,whole_b=evaluate(right,inputs,k,precision)
    bits=53 if tree in precision else 24
    scalar=cast(matmul(cast(a,bits),cast(b,bits)),bits)
    lift=matmul(lift_a,lift_b)
    whole=cast(matmul(cast(whole_a,bits),cast(whole_b,bits)),bits)
    assert whole==tensor(scalar,lift)
    assert cast(whole,24)==tensor(cast(scalar,24),lift)
    return scalar,lift,whole


if __name__=="__main__":
    r,e=power_two(-6),power_two(-26)
    a=[[(1+r)/2,(1-r)/2],[(1-r)/2,(1+r)/2]]
    b=[[Fraction(1),e],[e,Fraction(-1)]]
    inputs=[a,a,a,b,a,a,a,a]
    u=((0,1),2)
    bu=(3,((4,5),6))
    ubu=(u,bu)
    witness=(ubu,7)
    for m in (2,4,8):
        d=m.bit_length()-1
        scale=power_two(-((d+1)//2))
        k=[[(-1)**((i&j).bit_count())*scale for j in range(m)] for i in range(m)]
        low,_,_=evaluate(witness,inputs,k,set())
        wide,_,_=evaluate(witness,inputs,k,{bu,ubu})
        exact=inputs[0]
        for x in inputs[1:]:
            exact=matmul(exact,x)
        assert wide==cast(exact,24) and low!=wide
        for tree in (((0,1),((2,3),((4,5),(6,7)))),
                     (((((((0,1),2),3),4),5),6),7)):
            evaluate(tree,inputs,k,{tree})
        print(f"Order {2*m}: lifted nodes, casts and exact witness verified.")
