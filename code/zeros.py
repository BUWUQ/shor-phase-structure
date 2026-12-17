import numpy as np, collections, math
from fractions import Fraction as F
def zeros(rt,tau,tol=1e-9):
    j=np.arange(rt); Ms=np.arange(1,2**(tau-1)); y=j[:,None]/rt-Ms[None,:]/2**tau
    N=np.sin(np.pi*((pow(2,tau,rt)*j)%rt)/rt)**2; W=N[:,None]/np.sin(2*np.pi*y)**2
    Z=W*np.exp(2j*np.pi*y); S=Z.sum(0); sc=np.abs(Z).sum(0)
    return [F(int(M),2**tau) for M in Ms[np.abs(S)/sc<tol]]
if __name__=="__main__":
    for rt in [3,5,7,9,11,13,15,17,21,31]:
        o=next(k for k in range(1,400) if pow(2,k,rt)==1)
        print(f"\nr~={rt}, ord_r~(2)={o}")
        for tau in range(2,15):
            z=zeros(rt,tau)
            if z: print(f"  tau={tau:2d} 2^tau mod r~={pow(2,tau,rt):3d}: mu = {[str(x) for x in z][:12]}{' ...' if len(z)>12 else ''} (n={len(z)})")
