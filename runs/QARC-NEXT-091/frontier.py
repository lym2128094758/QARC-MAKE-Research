"""Cost of the first bit, including hidden mixing with no query."""
from decision import *
def frontier(A,n,k,eta,base):
 L=loss(A,n)/k;T,m=L.shape;rows=[];rhs=[]
 # maximize v subject to L' q >= base, a_i0+a_i1 >= v, a_ib <= q' L_b
 for col in L.T:rows.append(np.r_[-col,np.zeros(2*n+1)]);rhs.append(-base)
 for i in range(n):
  for b in (0,1):
   w=np.where((np.arange(T)>>i&1)==b,1-eta,eta)
   for col in L.T:rows.append(np.r_[-col*w,np.eye(2*n)[2*i+b],0]);rhs.append(0)
  v=np.zeros(2*n+1);v[2*i:2*i+2]=-1;v[-1]=1
  rows.append(np.r_[np.zeros(T),v]);rhs.append(0)
 z=linprog([0]*(T+2*n)+[-1],np.array(rows),rhs,[np.r_[np.ones(T),np.zeros(2*n+1)]],[1])
 assert z.success
 return max(0.,base+z.fun)
def main():
 study=R/'QARC-NEXT-092';data=list(csv.DictReader((study/'conditions.csv').open()));out=[]
 for (cid,k),x in sorted({(a['structure'],int(a['k'])):a for a in data if int(a['m'])>1}.items()):
  A=list(map(int,cid.split('.')));n=max(A).bit_length();base=float(x['base'])
  for e in [0,.1,.2,.25,.3,.4,.49,.5]:
   cost=frontier(A,n,k,e,base);forced=float(x['hidden'+str(e)])
   assert cost+1e-7>=forced and cost<=base+1e-7
   above=solve(A,n,k,e,cost+1e-5,depth=1)['value']
   assert abs(above-base)<1e-7
   below=solve(A,n,k,e,max(0.,cost-1e-5),depth=1)['value']
   if cost>1e-6:assert below<base-1e-8
   out.append(dict(structure=cid,k=k,e=e,forced=forced,allow_no_query=cost,below=below,above=above))
 with (D/'cost.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,out[0].keys(),lineterminator='\n');w.writeheader();w.writerows(out)
 print('cases',len(out),'strict',sum(x['allow_no_query']-x['forced']>1e-7 for x in out),max(out,key=lambda x:x['allow_no_query']-x['forced']))
if __name__=='__main__':main()
