"""Claim: in the intermediate regime, with record m_1..m_{tau-1}, M = sum m_l 2^{l-1}, mu = M/2^tau,
S ∝ sum_{j in Z_rt} [sin^2(pi 2^tau j/rt) / sin^2(2 pi (j/rt - mu))] * exp(2 pi i (j/rt - mu)),
and Im S ∝ G(mu) = sum_{j=1}^{rt-1} N_j / sin(2 pi (j/rt - mu)),  N_j = sin^2(pi 2^tau j/rt)."""
import numpy as np
def S_direct(rt,E,ms):
    tau=len(ms)+1; c=np.zeros(rt,complex); c[0]=1
    for l,m in enumerate(ms,1):
        p=pow(2,E-l,rt); phi=-2*np.pi*sum(mm*2.0**(-(l-ll+1)) for ll,mm in enumerate(ms[:l-1],1))
        c=c+(-1)**m*np.exp(1j*phi)*np.roll(c,p)
    p=pow(2,E-tau,rt); phi=-2*np.pi*sum(mm*2.0**(-(tau-ll+1)) for ll,mm in enumerate(ms,1))
    S=np.vdot(c,np.exp(1j*phi)*np.roll(c,p)); return S/abs(S)
def S_closed(rt,tau,M):
    mu=M/2**tau; j=np.arange(rt); y=j/rt-mu; N=np.sin(np.pi*2**tau*j/rt)**2
    with np.errstate(divide='ignore',invalid='ignore'):
        W=np.where(np.abs(np.sin(2*np.pi*y))<1e-15, 4.0**(tau-1), N/np.sin(2*np.pi*y)**2)
    S=np.sum(W*np.exp(2j*np.pi*y)); return S/abs(S)
rng=np.random.default_rng(0); worst=0
for _ in range(300):
    rt=int(rng.choice([3,5,7,9,15,21,45])); E=12; tau=int(rng.integers(2,E+1)); ms=list(rng.integers(0,2,tau-1))
    M=sum(m*2**(l-1) for l,m in enumerate(ms,1))
    worst=max(worst,abs(S_direct(rt,E,ms)-S_closed(rt,tau,M)))
print("max |S_direct - S_closed| (normalized phases):",worst)
