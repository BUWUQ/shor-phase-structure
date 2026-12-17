import sympy as sp
w,zeta,Z,H=sp.symbols('w zeta Z H')
n,h=sp.symbols('n h',integer=True,positive=True)
def P(base_sign,expo):   # (s*zeta)^expo with s=±1, n odd, h odd ; express via Z=zeta^n, H=zeta^h
    # expo is linear in n,h plus constant
    e=sp.expand(expo); cn=e.coeff(n); ch=e.coeff(h); c0=e.subs({n:0,h:0})
    val=Z**cn*H**ch*zeta**c0
    if base_sign==-1:
        parity=(cn+ch+c0)   # n,h odd -> (-1)^(cn*1+ch*1+c0) parity uses n,h odd
        val=val*(-1)**sp.Integer(int(cn+ch+c0)%2)
    return val
def at(expr_terms,s):
    pass
# Build A(w) = -zeta*Q(w)*E(w)/(w+s*zeta)^2 with Q = 2w^3 - w^(h+3) - w^(n-h+3), E = n w^(n-1)/(w^n-1); Res at w=s*zeta = A'(s*zeta)
def res(s):
    # write A = -zeta * n * Num(w) / (D(w)), use quotient rule manually with monomials
    # Num = (2w^3 - w^(h+3) - w^(n-h+3)) * w^(n-1);  Den = (w^n - 1)(w + s*zeta)^2   [pole partner is (w - s*zeta)^2 removed]
    mon=[(2,3+n-1),(-1,h+3+n-1),(-1,n-h+3+n-1)]
    def ev(coefexp_list,ws):   # evaluate sum c*w^e at w = s*zeta
        return sum(c*P(s,e) for c,e in coefexp_list)
    Num=ev(mon,s); dNum=ev([(c*e,e-1) for c,e in mon],s)
    wn=P(s,n); Den=(wn-1)*(s*zeta+s*zeta)**2
    dDen=n*P(s,n-1)*(s*zeta+s*zeta)**2 + (wn-1)*2*(s*zeta+s*zeta)
    return -zeta*n*(dNum*Den-Num*dDen)/Den**2
S = -(res(1)+res(-1)) + n*(h+1)/2*H
S=sp.simplify(sp.together(S))
print("S =",S)
import cmath, math
def S_direct(rt,g,mu):
    return sum(math.sin(math.pi*g*j/rt)**2*cmath.exp(2j*math.pi*(j/rt-mu))/math.sin(2*math.pi*(j/rt-mu))**2 for j in range(rt))
for rt,g,mu in [(5,3,1/8),(9,5,3/16),(13,5,5/32),(21,5,3/64),(31,23,7/32)]:
    zv=cmath.exp(2j*math.pi*mu)
    val=complex(S.subs({n:rt,h:g,zeta:zv,Z:zv**rt,H:zv**g}).evalf())
    print(rt,g,mu,"closed",val," direct",S_direct(rt,g,mu))
