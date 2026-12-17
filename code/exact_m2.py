import numpy as np, math, time, sys
from lam import fwht, order, lam_exact, m2
def state(N,a,s=1):
    n=N.bit_length(); r=order(a,N); k=(r&-r).bit_length()-1; ro=r>>k; b=pow(a,1<<k,N)
    psi=np.zeros(1<<n,complex)
    for j in range(ro): psi[pow(b,j,N)]+=np.exp(-2j*np.pi*s*j/ro)/math.sqrt(ro)
    return psi,n,ro
def m2_exact(psi,n):
    sup=np.nonzero(psi)[0]; xs=np.unique((sup[:,None]^sup[None,:]).ravel()); tot=0.0; idx=np.arange(1<<n)
    for x in xs:
        f=np.conj(psi[idx^x])*psi; F=fwht(f); tot+=float(np.sum(np.abs(F)**4))
    return -math.log2(tot/(1<<n))
for N,a in [(18923,2),(18923,5),(18923,3)]:
    psi,n,D=state(N,a); t0=time.time(); me=m2_exact(psi,n)
    S=set(np.nonzero(psi)[0].tolist()); le=lam_exact(S,n)
    print(f"N={N} a={a} n={n} D={D}: exact M2={me:.4f} | model w/ exact Λ={m2(D,le):.4f} | model w/ random Λ (D^4/2^n)={m2(D,D*(D-1)*(D-2)*(D-3)/2**n):.4f}  ({time.time()-t0:.0f}s)",flush=True)
