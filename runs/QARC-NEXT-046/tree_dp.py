"""Rooted out-forest dynamic program, independent of the antichain code."""
from graphlib import TopologicalSorter
from bisect import bisect_right


def optimum(score,edges,q,tau,scale,budget,withdraw=(),retain=()):
    n = len(score)
    q,withdraw,retain = set(q),set(withdraw),set(retain)
    if not (withdraw | retain)<=q or withdraw & retain or budget<0 or tau<0:
        raise ValueError("bad conditioning or budget")
    parent = {i:[] for i in range(n)}
    kids = {i:[] for i in range(n)}
    for i,j,t in edges:
        if t<0 or parent[j]:
            raise ValueError("requires a rooted out-forest with nonnegative tolerances")
        parent[j].append(i);kids[i].append((j,t))
    b = min(budget,len(q))
    infeasible = len(q)+1
    def product(x,y):
        z=[infeasible]*(b+1)
        for i,a in enumerate(x):
            for j in range(b-i+1):
                z[i+j]=min(z[i+j],a+y[j])
        return z
    grids = {}
    costs = {}
    for u in reversed(list(TopologicalSorter(parent).static_order())):
        grid = {0,score[u],max(0,score[u]-tau)}
        for v,w in kids[u]:
            grid.update(x-w for x in grids[v] if x>=w)
        grids[u] = sorted(grid)
        costs[u] = []
        for x in grids[u]:
            values = [infeasible]*(b+1)
            if u in q:
                if u not in retain and abs(x-score[u])<=tau:values[0]=1
                if u not in withdraw:
                    if x==score[u]:values[0]=0
                    elif b:values[1]=0
            elif abs(x-score[u])<=tau:values[0]=0
            for v,w in kids[u]:
                values=product(values,costs[v][bisect_right(grids[v],x+w)-1])
            if costs[u]:
                values=list(map(min,values,costs[u][-1]))
            costs[u].append(values)
    root=[0]+[infeasible]*b
    for i in parent:
        if not parent[i]:root=product(root,costs[i][-1])
    return None if min(root)==infeasible else min(root)
