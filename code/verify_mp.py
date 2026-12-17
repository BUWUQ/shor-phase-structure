import numpy as np, mpmath as mp
mp.mp.dps=80
def S_mp(rt,tau,M):
    s=mp.mpc(0); sc=mp.mpf(0)
    for j in range(rt):
        y=mp.mpf(j)/rt-mp.mpf(M)/2**tau; N=mp.sin(mp.pi*((pow(2,tau,rt)*j)%rt)/rt)**2
        w=N/mp.sin(2*mp.pi*y)**2; z=w*mp.expjpi(2*y); s+=z; sc+=abs(z)
    return s,sc
# regenerate candidate list
cands=[]
for rt in range(3,302,2):
    j=np.arange(rt)
    for tau in range(2,17):
        Ms=np.arange(1,2**(tau-1)); y=j[:,None]/rt-Ms[None,:]/2**tau
        N=np.sin(np.pi*((pow(2,tau,rt)*j)%rt)/rt)**2; W=N[:,None]/np.sin(2*np.pi*y)**2
        Z=W*np.exp(2j*np.pi*y); S=Z.sum(0); sc=np.abs(Z).sum(0)
        for i in np.nonzero((np.abs(S.imag)/sc<1e-9)&(np.abs(S)/sc>=1e-9))[0]: cands.append((rt,tau,int(Ms[i])))
print("candidates",len(cands))
true_zero=[]; minim=mp.mpf(1)
for (rt,tau,M) in cands:
    s,sc=S_mp(rt,tau,M); r=abs(mp.im(s))/sc; minim=min(minim,r)
    if r<mp.mpf(10)**-60: true_zero.append((rt,tau,M))
print("exact (|Im S|/scale < 1e-60) among candidates:",len(true_zero),true_zero[:5]," smallest |Im|/scale:",mp.nstr(minim,5))
# also check S=0 cases are exact: sample
zs=[(5,2,1),(5,4,4),(7,5,8)]
for c in zs:
    s,sc=S_mp(*c); print("S=0 case",c,"|S|/scale =",mp.nstr(abs(s)/sc,5))
