"""Exact test: in the intermediate regime (register on the r~-cycle, V = shift), is S=<psi0|psi1> ever exactly real?
Elements of Q(zeta), zeta = exp(i*pi/H), zeta^H = -1, stored as integer vectors (negacyclic)."""
import numpy as np, itertools, sys
def mul(a,b,H):
    c=np.convolve(a,b); out=c[:H].copy(); out[:len(c)-H]-=c[H:]; return out
def conj(a,H):
    out=np.zeros(H,dtype=object); out[0]=a[0]
    for k in range(1,H): out[H-k]-=a[k]          # zeta^-k = -zeta^(H-k)
    return out
def mono(e,H):
    e%=2*H; v=np.zeros(H,dtype=object)
    if e<H: v[e]=1
    else: v[e-H]=-1
    return v
def scan(rt,E,mode="all",seeds=0):
    H=2**E; zero=np.zeros(H,dtype=object); found=[]; total=0
    def step(c,tau,ms):
        nonlocal total
        e=E-tau; p=pow(2,e,rt)
        a=-sum(m*2*H//(2**(tau-l+1)) for l,m in enumerate(ms,1))   # exponent of zeta for e^{i phi_tau}
        w=mono(a,H)
        Vc=[c[(j-p)%rt] for j in range(rt)]                          # (V^p c)_j = c_{j-p}
        S=zero.copy()
        for j in range(rt): S=S+mul(conj(c[j],H),mul(w,Vc[j],H),H)
        total+=1
        nz=any(x!=0 for x in S); real=all(x==0 for x in (S-conj(S,H)))
        if nz and real: found.append((tau,tuple(ms)))
        if tau==E: return
        for m in (0,1):
            sgn=1 if m==0 else -1
            new=[c[j]+sgn*mul(w,Vc[j],H) for j in range(rt)]
            if all(all(x==0 for x in v) for v in new): continue      # impossible outcome
            step(new,tau+1,ms+[m])
    c=[np.zeros(H,dtype=object) for _ in range(rt)]; c[0][0]=1
    step(c,1,[])
    return total,found
for rt,E in [(3,9),(5,9),(7,8),(9,8),(15,7)]:
    total,found=scan(rt,E)
    print(f"r~={rt} steps={E}: states checked={total}, exactly-real nonzero S at tau>=2: {[f for f in found if f[0]>=2][:6]} (count {len([f for f in found if f[0]>=2])})",flush=True)
