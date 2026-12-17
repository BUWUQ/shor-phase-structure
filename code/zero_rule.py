import numpy as np
def v2(x):
    x=int(x); return (x & -x).bit_length()-1 if x else 99
mismatch=0; checked=0; zeros_total=0
for rt in range(3,302,2):
    j=np.arange(rt)
    for tau in range(2,17):
        g=pow(2,tau,rt); a=max(v2(g),v2(rt-g))             # largest a with 2^a | g or 2^a | (rt-g)
        Ms=np.arange(1,2**(tau-1)); y=j[:,None]/rt-Ms[None,:]/2**tau
        N=np.sin(np.pi*((g*j)%rt)/rt)**2; W=N[:,None]/np.sin(2*np.pi*y)**2
        Z=W*np.exp(2j*np.pi*y); S=Z.sum(0); sc=np.abs(Z).sum(0)
        obs=np.abs(S)/sc<1e-9
        pred=np.array([(a>=2) and (M % (2**max(tau-a,0))==0) for M in Ms])   # mu = M/2^tau in 2^-a Z
        mismatch+=int(np.sum(obs!=pred)); checked+=len(Ms); zeros_total+=int(obs.sum())
print(f"checked {checked} records; observed S=0: {zeros_total}; mismatches with rule: {mismatch}")
