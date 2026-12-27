"""Post-solve short proof: pack disjoint record pairs with mutually exclusive edge disjunctions."""
from verify import *
def options(p):
    groups=defaultdict(list)
    for r,i,v,B,z in rows(p['scope']+'-cuts'):
        targets={p['edges'][e][1] for e in B}
        if len(targets)==1:groups[targets.pop()].append((i,tuple(B)))
    return sorted({(v,i,A,j,B) for v,g in groups.items() for i,A in g for j,B in g if i<j and set(A).isdisjoint(B)})
def pack(p):
    from scipy.optimize import milp,Bounds,LinearConstraint
    from scipy.sparse import csc_matrix
    import numpy as np
    pairs=options(p)
    matrix=csc_matrix(([1.]*(2*len(pairs)),([x for _,i,_,j,_ in pairs for x in (i,j)],np.repeat(np.arange(len(pairs)),2))))
    z=milp(-np.ones(len(pairs)),integrality=1,bounds=Bounds(0,1),constraints=LinearConstraint(matrix,0,1))
    return [a for a,x in zip(pairs,z.x) if x>.5]
def check(p,proof):
    # Do not rely on solver status, tolerance or reported objective.
    available=set(options(p));seen=set()
    for v,i,A,j,B in proof:
        assert (v,i,tuple(A),j,tuple(B)) in available
        assert i not in seen and j not in seen
        seen.update([i,j])
    assert len(proof)<=p['exact_loss']
    print(p['scope'],'valid disjoint pairs',len(proof),'by child',dict(Counter(r[0] for r in proof)))
if __name__=='__main__':
    for tag in ['cell25','common','old601']:
        p=read(tag)
        name=tag+'-pairs'
        if '--make' in sys.argv:
            proof=pack(p)
            (O/(name+'.json')).write_bytes((json.dumps(proof,separators=(',',':'))+'\n').encode())
        check(p,read(name))
