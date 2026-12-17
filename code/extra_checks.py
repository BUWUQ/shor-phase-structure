"""Supplementary checks that were run during the analysis (each corresponds to a claim in README).
Run: python3 extra_checks.py   (~1-2 min)"""
import numpy as np, math, random
from fractions import Fraction as F
from lam import order, lam_exact
from semiclassical import run

print("=== A. Halving recursion, exact rational arithmetic (all branches q, random records) ===")
def dist_half(x):
    y = x % F(1, 2); return min(y, F(1, 2) - y)
random.seed(0); bad = 0; checks = 0
for rt in [3, 5, 9, 15, 45, 161]:
    for q in range(rt):
        T = 20; ms = [random.randint(0, 1) for _ in range(T)]
        def x(tau):
            mu = sum(F(m, 2 ** (tau - l + 1)) for l, m in enumerate(ms[:tau - 1], 1))
            return (F(2 ** (T - tau) * q, rt) - mu) % 1
        for tau in range(2, T + 1):
            d = (x(tau - 1) - F(ms[tau - 2], 2)) % 1
            if d > F(1, 2): d -= 1
            checks += 1
            if dist_half(x(tau)) != abs(d) / 2: bad += 1
            if q != 0 and dist_half(x(tau)) == 0: bad += 1
print(f"  checks={checks}, violations={bad}  (theory: 0)")

print("\n=== B. Deviation * 2^(tau-1) bounded; constant depends only on r~ ===")
cases = [(21, 2), (33, 5), (55, 2), (57, 5), (77, 2), (143, 2), (187, 2), (391, 3), (899, 2), (1147, 3), (2021, 2)]
for N, a in cases:
    r = order(a, N); k = (r & -r).bit_length() - 1; ro = r >> k; t = 2 * N.bit_length() + 1
    ts = math.ceil(math.log2(ro)) if ro > 1 else 0; W = 0
    for seed in range(20):
        rows, _ = run(N, a, seed=seed)
        for (tau, ab, ph, p0, m, D) in rows:
            if ts < tau <= t - k and ab > 1e-9:
                W = max(W, min(abs(ph), abs(abs(ph) - 1)) * 2 ** (tau - 1))
    print(f"  N={N:5d} a={a} r~={ro:4d}: max dev*2^(tau-1) = {W:.3f}")

print("\n=== C. All-zero record: probability exactly 1/r~, weight on q=0 mode -> 1 ===")
for rt, E in [(3, 12), (5, 12), (9, 12), (45, 14)]:
    c = np.zeros(rt, complex); c[0] = 1; P = 1.0
    for tau in range(1, E + 1):
        p = pow(2, E - tau, rt); new = (c + np.roll(c, p)) / 2
        P *= np.vdot(new, new).real / np.vdot(c, c).real; c = new
    q = np.abs(np.fft.fft(c / np.linalg.norm(c))) ** 2 / rt
    print(f"  r~={rt}: P={P:.4f} (1/r~={1/rt:.4f}); q=0 weight={q[0]:.6f}")

print("\n=== D. mu=1/4: T(g)=sum_j cos(2pi g j/r~)/cos(2pi j/r~) = +-r~  (Chebyshev) ===")
for rt in [5, 7, 9, 11, 13, 15, 21, 31, 45]:
    th = 2 * np.pi * np.arange(rt) / rt
    vals = sorted({int(round(np.sum(np.cos(g * th) / np.cos(th)))) for g in range(rt)})
    print(f"  r~={rt}: T(g) takes values {vals}")

print("\n=== E. Lambda deviation: range effect vs arithmetic structure (N=18923, n=15) ===")
rng = np.random.default_rng(0); N = 18923; n = 15
for a in [2, 5, 3]:
    r = order(a, N); k = (r & -r).bit_length() - 1; ro = r >> k; b = pow(a, 1 << k, N)
    S = {pow(b, j, N) for j in range(ro)}; D = len(S); le = lam_exact(S, n)
    rnd = [lam_exact(set(rng.choice(N, D, replace=False).tolist()), n) for _ in range(5)]
    print(f"  a={a} D={D}: Lambda orbit={le:.3e} | random subsets of [0,N)={np.mean(rnd):.3e} | uniform D^4/2^n={D**4/2**n:.3e}  ratio orbit/range={le/np.mean(rnd):.2f}")

print("\n=== F. Probabilities of records with S=0 (control qubit maximally entangled) ===")
def prob(rt, tau, M):
    j = np.arange(rt); y = j / rt - M / 2 ** tau; Nj = np.sin(np.pi * ((pow(2, tau, rt) * j) % rt) / rt) ** 2
    return float((Nj / np.sin(2 * np.pi * y) ** 2).sum() / (rt * 4.0 ** (tau - 1)))
for c in [(5, 4, 4), (9, 6, 8), (15, 7, 16), (11, 8, 32), (13, 9, 64)]:
    print(f"  (r~,tau,M)={c}: P(record) = {prob(*c):.5f}")
print("\nDone.")
