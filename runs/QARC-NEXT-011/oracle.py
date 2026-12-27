"""Independent exact integer feasibility, exhaustive release, and L1 certificate arithmetic."""
from collections import defaultdict,deque
from itertools import combinations

import numpy as np

from io11 import SCALE,EPS,DELTA


class Dag:
    def __init__(self,axis,edges):
        self.axis=tuple(axis)
        self.n=len(axis)
        lookup={name:i for i,name in enumerate(axis)}
        if len(lookup)!=self.n:
            raise ValueError('duplicate graph ID')
        self.edges=sorted((lookup[a],lookup[b]) for a,b in edges)
        if len(set(self.edges))!=len(self.edges):
            raise ValueError('duplicate direct edge')
        parent,child=np.array(self.edges,dtype=int).T
        self.parent,self.child=parent,child
        after=[[] for _ in axis]
        incoming=np.bincount(child,minlength=self.n).tolist()
        for a,b in self.edges:
            after[a].append(b)
        ready=deque(i for i,x in enumerate(incoming) if not x)
        order=[]
        depth=[0]*self.n
        while ready:
            a=ready.popleft()
            order.append(a)
            for b in after[a]:
                depth[b]=max(depth[b],depth[a]+1)
                incoming[b]-=1
                if not incoming[b]:
                    ready.append(b)
        if len(order)!=self.n:
            raise ValueError('graph is cyclic')
        grouped=defaultdict(list)
        for a,b in self.edges:
            grouped[depth[a]].append((a,b))
        self.levels=[np.array(grouped[d],dtype=int).T for d in sorted(grouped)]
        self.distance={}
        self.paths={}
        for anchor in range(self.n):
            queue=deque([anchor])
            route={anchor:(anchor,)}
            while queue:
                a=queue.popleft()
                for b in after[a]:
                    if b not in route:
                        route[b]=(*route[a],b)
                        queue.append(b)
            for b,p in route.items():
                if b!=anchor:
                    self.distance[anchor,b]=(len(p)-1)*EPS
                    self.paths[anchor,b]=p
        self.path_left,self.path_right,self.path_gap=np.array(
            [(a,b,d) for (a,b),d in sorted(self.distance.items())],dtype=np.int64).T

    def boxes(self,s,q,tau):
        low=np.maximum(s-tau,0)
        hi=np.minimum(s+tau,SCALE)
        q=list(q)
        low[q],hi[q]=0,SCALE
        return low,hi

    def upper(self,hi):
        u=np.array(hi,copy=True)
        for a,b in self.levels:
            if u.ndim==1:
                np.minimum.at(u,b,u[a]+EPS)
            else:
                np.minimum.at(u,(slice(None),b),u[:,a]+EPS)
        return u

    def lower(self,low):
        l=np.array(low,copy=True)
        for a,b in reversed(self.levels):
            np.maximum.at(l,a,l[b]-EPS)
        return l

    def direct_resid(self,values):
        return max(0,int(np.max(values[self.child]-values[self.parent]-EPS,initial=0)))

    def enum(self,s,query,tau):
        q=tuple(sorted(query))
        lo0,hi0=self.boxes(s,q,tau)
        if np.any(lo0>self.upper(hi0)):
            return None,[]
        for k in range(len(q)+1):
            freed=list(combinations(q,k))
            low=np.broadcast_to(lo0,(len(freed),self.n)).copy()
            high=np.broadcast_to(hi0,(len(freed),self.n)).copy()
            for i,released in enumerate(freed):
                fixed=sorted(set(q)-set(released))
                low[i,fixed]=high[i,fixed]=s[fixed]
            ok=np.all(low<=self.upper(high),axis=1)
            if ok.any():
                return k,[d for d,flag in zip(freed,ok,strict=True) if flag]
        raise ArithmeticError('all released should have been feasible')

    def cost1(self,s,node,tau):
        lo,hi=self.boxes(s,[node],tau)
        upper=self.upper(hi)
        if np.any(lo>upper):
            return None
        lower=self.lower(lo)
        return int(max(0,lower[node]-s[node],s[node]-upper[node]))

    def check_display(self,s,q,tau,sol):
        removed=set(sol.get('removed',[]))
        if not removed<=set(q):
            raise ValueError('removed anchor outside query')
        retained=sorted(set(q)-removed)
        values=np.asarray(sol['displayed'],dtype=np.int64)
        if len(values)!=len(retained) or (values<0).any() or (values>SCALE).any():
            raise ValueError('displayed scores are invalid')
        lo,hi=self.boxes(s,retained,tau)
        lo[retained]=hi[retained]=values
        u=self.upper(hi)
        if np.any(lo>u) or self.direct_resid(u):
            raise ValueError('saved primal witness is not feasible on original edges')
        changed=[v for v,value in zip(retained,values,strict=True) if s[v]!=value]
        disp=sum(abs(int(s[v])-int(value)) for v,value in zip(retained,values,strict=True))
        if sorted(sol['edits'])!=changed or int(sol['disp'])!=disp:
            raise ValueError('witness edit/displacement mismatch')
        return disp,self.direct_resid(u)

    def certificate(self,s,query,tau,sol):
        q=sorted(query)
        lo,hi=self.boxes(s,q,tau)
        upper=self.upper(hi)
        if sol['status']=='infeasible':
            if not (lo>upper).any() or sol['decision']!=['infeasible']*2:
                raise ValueError('invalid infeasibility claim')
            return None
        if (lo>upper).any():
            raise ValueError('feasibility contradiction')
        if 'lower' not in sol:
            if sol['decision']!=['uncertain']*2:
                raise ValueError('threshold claim lacks certificate')
            return None
        disp,primal_residual=self.check_display(s,q,tau,sol)
        lower=self.lower(lo)
        sz={v:0 for v in q}
        sf={v:1 for v in q}
        base=0
        signatures=set()
        for op,*nodes,lam in sol['dual']:
            signature=(op,*nodes)
            if type(lam) is not int or lam<0 or signature in signatures or not set(nodes)<=set(q):
                raise ValueError('invalid dual sign, index or duplicate')
            signatures.add(signature)
            if op=='path':
                a,b=nodes
                base-=lam*self.distance[a,b]
                sz[a]-=lam
                sz[b]+=lam
            else:
                v,=nodes
                sign={'plus':1,'signed_minus':-1}[op]
                base-=sign*lam*int(s[v])
                sz[v]+=sign*lam
                sf[v]-=lam
        correction=sum(min(sz[v]*int(lower[v]),sz[v]*int(upper[v]))+min(0,sf[v])*SCALE for v in q)
        valid_bound=max(0,base+correction)
        guess=['within' if disp<=d else 'over' if valid_bound>d else 'uncertain' for d in DELTA]
        if (valid_bound!=sol['lower'] or disp!=sol['upper'] or disp<valid_bound
            or guess!=sol['decision'] or (sol['status']=='optimal')!=(disp==valid_bound)):
            raise ValueError('certificate bounds or threshold decisions differ')
        return dict(lower=valid_bound,upper=disp,primal_residual=primal_residual,
                    raw_stationarity=max([abs(v) for v in (*sz.values(),*sf.values())],default=0),
                    bare_bound=base,nontrivial_endpoint_correction=correction!=0)

    def background_gaps(self,grid):
        matrix=grid[:,self.path_right]-grid[:,self.path_left]-self.path_gap
        return np.maximum(0,matrix.max(axis=1)),matrix

    def lp(self,s,q,tau):
        from scipy.optimize import linprog
        from scipy.sparse import coo_matrix

        n,k=self.n,len(q)
        a,b,data,rhs=[],[],[],[]
        inequalities=[((p,-1),(c,1),EPS/SCALE) for p,c in self.edges]
        for j,v in enumerate(q):
            inequalities.extend([((v,1),(n+j,-1),s[v]/SCALE),((v,-1),(n+j,-1),-s[v]/SCALE)])
        for i,(left,right,value) in enumerate(inequalities):
            a.extend([i,i])
            b.extend([left[0],right[0]])
            data.extend([left[1],right[1]])
            rhs.append(value)
        matrix=coo_matrix((data,(a,b)),shape=(len(rhs),n+k)).tocsc()
        lo,hi=self.boxes(s,q,tau)
        lower=np.r_[lo/SCALE,np.zeros(k)]
        upper=np.r_[hi/SCALE,np.ones(k)]
        answer=linprog(np.r_[np.zeros(n),np.ones(k)],A_ub=matrix,b_ub=rhs,bounds=list(zip(lower,upper,strict=True)),
                       method='highs-ds',options={'time_limit':5})
        if answer.status==2:
            return None,None
        if not answer.success:
            raise ValueError(f'Full graph LP unresolved: {answer.message}')
        residual=max(0,float(np.max(matrix@answer.x-rhs)),float(np.max(lower-answer.x)),float(np.max(answer.x-upper)))
        return float(answer.fun),residual
