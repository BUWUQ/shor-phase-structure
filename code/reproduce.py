"""Reproduce the main claims of the note. Run: python3 reproduce.py
Each block prints a short PASS/number so results can be checked at a glance."""
import numpy as np, math, cmath
from lam import order
from semiclassical import run

print("=== 1. Exact halving of the phase deviation (intermediate regime) ===")
for N, a in [(1147, 3), (2021, 2), (18923, 2)]:
    r = order(a, N); k = (r & -r).bit_length() - 1; t = 2 * N.bit_length() + 1
    rows, _ = run(N, a, seed=3)
    devs = [(min(abs(ph), abs(abs(ph) - 1))) for (tau, ab, ph, p0, m, D) in rows if tau <= t - k and ab > 1e-9]
    rat = [devs[i + 1] / devs[i] for i in range(len(devs) - 1) if devs[i] > 1e-12 and devs[i + 1] > 1e-13]
    print(f"  N={N}: last deviation ratios ~ {np.round(rat[-5:], 4).tolist()}  (theory: 1/2)")

print("\n=== 2. Late-regime exact decoupling (overlap = 0) ===")
for N, a in [(18923, 2), (18923, 3)]:
    r = order(a, N); k = (r & -r).bit_length() - 1; t = 2 * N.bit_length() + 1
    rows, _ = run(N, a, seed=1)
    ov = [ab for (tau, ab, ph, p0, m, D) in rows if tau > t - k]
    print(f"  N={N} a={a}: late-regime |overlap| = {[round(x, 8) for x in ov]}")

print("\n=== 3. Closed form for the overlap S (explicit trig formula) ===")
def S_direct(n, g, mu):
    return sum(math.sin(math.pi * g * j / n) ** 2 * cmath.exp(2j * math.pi * (j / n - mu)) / math.sin(2 * math.pi * (j / n - mu)) ** 2 for j in range(n))
def S_formula(n, g, mu):
    h = g if g % 2 else n - g
    A = 2 * math.pi * h * mu; B = 2 * math.pi * n * mu
    Re = (4 * n - 2 * h) * math.cos(A) + 2 * h * math.cos(A - 2 * B) - 4 * n * math.cos(B)
    Im = 4 * math.sin(B) * (1 - math.cos(A - B))
    return -n * (Re + 1j * Im) / (8 * math.sin(B) ** 2)
rng = np.random.default_rng(1); worst = 0
for _ in range(2000):
    n = int(rng.choice(range(3, 200, 2))); g = int(rng.integers(1, n)); tau = int(rng.integers(2, 14)); M = int(rng.integers(1, 2 ** (tau - 1)))
    worst = max(worst, abs(S_direct(n, g, M / 2 ** tau) - S_formula(n, g, M / 2 ** tau)) / max(1, abs(S_direct(n, g, M / 2 ** tau))))
print(f"  max relative error over 2000 random records: {worst:.2e}  (PASS if < 1e-6)")

print("\n=== 4. Realness theorem + zero rule ===")
def v2(x): x = int(x); return (x & -x).bit_length() - 1 if x else 99
mism = 0; checked = 0; zeros = 0; real_nonzero = 0
for n in range(3, 160, 2):
    j = np.arange(n)
    for tau in range(2, 15):
        g = pow(2, tau, n); a = max(v2(g), v2(n - g))
        Ms = np.arange(1, 2 ** (tau - 1)); y = j[:, None] / n - Ms[None, :] / 2 ** tau
        Nj = np.sin(np.pi * ((g * j) % n) / n) ** 2; W = Nj[:, None] / np.sin(2 * np.pi * y) ** 2
        Z = W * np.exp(2j * np.pi * y); S = Z.sum(0); sc = np.abs(Z).sum(0)
        obs_zero = np.abs(S) / sc < 1e-9
        obs_realnz = (np.abs(S.imag) / sc < 1e-9) & ~obs_zero
        pred_zero = np.array([(a >= 2) and (M % (2 ** max(tau - a, 0)) == 0) for M in Ms])
        mism += int(np.sum(obs_zero != pred_zero)); checked += len(Ms); zeros += int(obs_zero.sum()); real_nonzero += int(obs_realnz.sum())
print(f"  records checked: {checked};  S=0 observed: {zeros};  zero-rule mismatches: {mism}")
print(f"  real-and-nonzero S (mu!=0): {real_nonzero}   (theory: 0 -> 'S real => S=0')")
print("\nAll checks done.")
