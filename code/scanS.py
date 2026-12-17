import numpy as np
bad=[]; zeroS=[]; tested=0
for rt in range(3,302,2):
    j=np.arange(rt)
    for tau in range(2,17):
        Ms=np.arange(1,2**(tau-1)); y=j[:,None]/rt-Ms[None,:]/2**tau
        N=np.sin(np.pi*((pow(2,tau,rt)*j)%rt)/rt)**2
        W=N[:,None]/np.sin(2*np.pi*y)**2                       # mu != 0 so no 0/0 (M>=1, M<2^(tau-1))
        Z=W*np.exp(2j*np.pi*y); S=Z.sum(0); scale=np.abs(Z).sum(0); tested+=len(Ms)
        rel_abs=np.abs(S)/scale; rel_im=np.abs(S.imag)/scale
        for i in np.nonzero(rel_im<1e-9)[0]:
            (zeroS if rel_abs[i]<1e-9 else bad).append((rt,tau,int(Ms[i]),float(rel_abs[i])))
print("tested",tested)
print("Im S = 0 but S != 0 (true counterexamples):",len(bad),bad[:8])
print("S = 0 exactly (phase undefined):",len(zeroS),zeroS[:8])
