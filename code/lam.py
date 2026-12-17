import numpy as np, math, sys
def fwht(a):
    a=a.copy(); h=1; n=len(a)
    while h<n:
        a=a.reshape(-1,2*h); x=a[:,:h].copy(); y=a[:,h:].copy(); a[:,:h]=x+y; a[:,h:]=x-y; a=a.reshape(-1); h*=2
    return a
def order(a,N):
    r=1; x=a%N
    while x!=1: x=x*a%N; r+=1
    return r
def lam_exact(S,L):
    f=np.zeros(1<<L); f[list(S)]=1; F=fwht(f); C=np.rint(fwht(F*F)/(1<<L))  # C(x)=#ordered pairs (m,n) m^n=x
    D=len(S); A=C.copy(); A[0]-=D; A=A/2     # unordered pairs, m!=n
    return 4*float(np.sum(A*(A-1)))
def m2(D,Lam): return 4*math.log2(D)-math.log2(4*Lam+6*D*D-5*D)
def analyze(N,a,label=""):
    L=N.bit_length(); r=order(a,N); k=(r&-r).bit_length()-1; ro=r>>k
    # intermediate-regime support: orbit of y=1 under a^(2^k)  (size r_odd)
    b=pow(a,1<<k,N); S={pow(b,j,N) for j in range(ro)}; D=len(S)
    if D<8: return None
    le=lam_exact(S,L); lr=D*(D-1)*(D-2)*(D-3)/2**(L-1)
    return dict(N=N,a=a,L=L,r=r,D=D,lam_exact=le,lam_rand=lr,M2_exact=m2(D,le),M2_rand=m2(D,lr),label=label)
if __name__=="__main__":
    out=[]
    for N,a,lab in [(18923,2,"paper N"),(18923,3,"paper N"),(18923,5,"paper N"),(18923,7,"paper N"),
                    (32767,3,"2^15-1"),(32767,5,"2^15-1"),(2**15+1,3,"2^15+1"),(21845,2,"(2^16-1)/3"),
                    (2**16-1,2,"2^16-1 a=2"),(2**17-1-0,3,"2^17-1 prime")]:
        if math.gcd(a,N)!=1: continue
        r=analyze(N,a,lab)
        if r: out.append(r); print(f"{lab:12s} N={N} a={a} r={r['r']} D={r['D']:6d} Λ exact={r['lam_exact']:.3e} rand={r['lam_rand']:.3e} ratio={r['lam_exact']/max(r['lam_rand'],1e-9):7.2f}  M2 exact={r['M2_exact']:.3f} rand={r['M2_rand']:.3f}",flush=True)
