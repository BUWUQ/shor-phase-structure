import numpy as np, math
from lam import order
def run(N,a,t=None,seed=0,y0=1):
    rng=np.random.default_rng(seed); n=N.bit_length(); t=t or 2*n+1
    psi=np.zeros(N,complex); psi[y0]=1.0          # register restricted to Z_N (permutation space)
    perm=[None]*(t+1); ms=[]; rows=[]
    for tau in range(1,t+1):
        p=pow(a,2**(t-tau),N); idx=np.array([(p*y)%N for y in range(N)])
        psi1=np.zeros(N,complex); psi1[idx]=psi      # U^p |y> = |p y>
        phi=-2*np.pi*sum(m*2.0**(-(tau-l+1)) for l,m in enumerate(ms,1))
        psi1=psi1*np.exp(1j*phi)
        ov=np.vdot(psi,psi1)                          # <psi0|psi1>, both normalized
        # measure in X basis: outcome 0 <-> (psi+psi1)/2
        b0=(psi+psi1)/2; b1=(psi-psi1)/2; p0=np.vdot(b0,b0).real
        m=0 if rng.random()<p0 else 1; v=b0 if m==0 else b1; psi=v/np.linalg.norm(v)
        D=int(np.sum(np.abs(psi)>1e-9))
        rows.append((tau,abs(ov),np.angle(ov)/np.pi if abs(ov)>1e-9 else float('nan'),p0,m,D)); ms.append(m)
    return rows,ms
if __name__=="__main__":
    for N,a in [(21,2),(85,3),(18923,2),(18923,3)]:
        r=order(a,N); k=(r&-r).bit_length()-1; n=N.bit_length(); t=2*n+1
        print(f"\nN={N} a={a} r={r}=2^{k}*{r>>k}, t={t}, late regime tau>{t-k}")
        rows,ms=run(N,a,seed=1)
        for (tau,ab,ph,p0,m,D) in rows:
            if tau<=3 or tau>=t-k-2: print(f"  tau={tau:2d} |<psi0|psi1>|={ab:.4f} phase/pi={ph:+.4f} P(0)={p0:.4f} m={m} D={D}")
