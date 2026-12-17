# Exact phase and entanglement structure of the control qubit in the semiclassical Shor / iterative phase-estimation circuit

**Author:** Batuhan Akbal (Istanbul) · **Date:** 14 December 2026 · **License:** MIT

This note proves and corrects an empirical observation of Paviglianiti, Seclì, Tirrito & Savona
(*The true cost of factoring: linking magic and number-theoretic complexity in Shor's algorithm*,
[arXiv:2605.05347](https://arxiv.org/abs/2605.05347), 2026). They observed numerically that, in the
intermediate regime of the semiclassical (single recycled control qubit) order-finding circuit, the
control-qubit relative phase φ "is not random, but becomes either 0 or π," adding: "we have no
analytic proof of this result."

This is a purely mathematical characterization of the circuit's behaviour. It describes what the
state *is*; it does not change what the algorithm computes, its success probability, or its cost.

## Setup

Order-finding for `a mod N`, period `r = 2^k · r̃` with `r̃` odd. One recycled control qubit; each
step applies a Hadamard, a controlled power of `U_a` (`U_a|y⟩ = |a·y mod N⟩`), a feedback phase set
by earlier outcomes, a second Hadamard, and a measurement. Just before the second Hadamard the state
is `(|0⟩ψ0 + |1⟩ψ1)/√2`; we study `S = ⟨ψ0|ψ1⟩` and `φ = arg S`. The record of outcomes is summarised
by `μ = M/2^τ` with `M = Σ_l m_l 2^{l−1}`.

## Results

In the intermediate regime the register lives on the `r̃`-cycle (the coset of `⟨a^{2^k}⟩`), with
eigenphases `2πq/r̃`. Writing `g = 2^τ mod r̃` and `h` for the odd representative of `{g, r̃−g}`:

**1. Closed form for the overlap** (proved via residues; poles only at `w = ±e^{2πiμ}` and ∞):

```
S = −n / (8 sin²β) · [ (4n−2h)cos α + 2h cos(α−2β) − 4n cos β + 4i sin β (1 − cos(α−β)) ]
```

with `n = r̃`, `α = 2πhμ`, `β = 2πnμ`. In particular `Im S = −n sin²(π(n−h)μ) / sin(2πnμ)`.

**2. Realness theorem.** For `μ ≠ 0`: `S ∈ ℝ ⟺ S = 0`. (When `Im S = 0` the real part vanishes too.)

**3. Exact statement of the phase claim.** The control-qubit phase φ is *exactly* 0 or π only for the
all-zero record (`μ = 0`), which carries no period information. For every other record, either
`S = 0` (phase undefined; the control qubit is **maximally entangled** with the register) or φ ∉ πℤ
and the deviation from πℤ halves at every step, converging exponentially but never reaching 0 or π.

**4. Zero rule (number-theoretic).** With `a* = max(v₂(g), v₂(r̃−g))` (`v₂` = 2-adic valuation):
`S = 0 ⟺ a* ≥ 2 and μ ∈ 2^{−a*}ℤ`. So the records where the control qubit stays maximally entangled
in the *intermediate* regime are fixed entirely by the 2-adic structure of `2^τ mod r̃`.

**5. Late-regime decoupling.** For `τ > t−k` the overlap is *exactly* 0 and the control qubit is
maximally entangled (equal norms + orthogonal branches, both proved), with the support size doubling
each step.

A corollary for the magic analysis of arXiv:2605.05347: the geometric term Λ (count of bitstring
quadruples with vanishing XOR) is computed exactly here by an XOR–Fast-Walsh-Hadamard transform. The
random-bitstring approximation used there overestimates `M₂` by ~0.4–0.8 bit at `N = 18923`; with the
exact Λ their formula is accurate to ~0.003 bit. For `a = 3, 5` the deviation is almost entirely a
*range effect* (the orbit lies in `[0, N)`, not in all of `[0, 2ⁿ)`; random subsets of `[0, N)`
reproduce Λ within 4%). For `a = 2` there is genuine arithmetic structure: multiplication by 2 is a
bit shift, so orbit elements are XOR-correlated and Λ is 1.87× the range-matched random value,
lowering the magic.

**Further quantitative facts** (all checked in `code/extra_checks.py`):
* The halving recursion holds exactly for every branch and every record (exact rational arithmetic,
  4522 cases, 0 violations), and `dev · 2^{τ−1}` stays bounded by a constant depending only on `r̃`
  (11 `(N, a)` pairs, 20 runs each).
* The all-zero record has probability exactly `1/r̃` and projects onto the `q = 0` eigenmode.
* At `μ = ¼`, `Σ_j cos(2πgj/r̃)/cos(2πj/r̃) = ±r̃` (Chebyshev identity); hence `S(¼)` is either 0 or
  purely imaginary, i.e. φ is undefined or exactly ±π/2 — the point farthest from {0, π}.
* Records with `S = 0` are rare: e.g. probability 1/32 for `(r̃, τ) = (5, 4)`, down to 6·10⁻⁵ for `(13, 9)`.

### What is new and what is not

* The Fejér-kernel weighting of eigencomponents in adaptive/iterative phase estimation, and the
  recursive accumulation of the phase error, are **standard** (e.g. arXiv:2308.02307, arXiv:2609.40128;
  Kitaev; Griffiths–Niu). We use them.
* **New here** (not found in a targeted literature search — not exhaustive): the residue closed form
  for `S`, the realness theorem, the number-theoretic zero rule, the exact (corrected) statement of
  the φ ∈ {0, π} claim, the exact-Λ correction, and the identification of the maximally-entangled
  records.

### Status (honest classification)

Results 1, 2, 4 (`μ=¼` case), 5 are **proved**; result 4 in full and result 3 are **proved** via the
closed form, with the general picture also verified exhaustively (9.8M records, `r̃ ≤ 301`, `τ ≤ 16`;
210 float-borderline candidates re-checked at 80 digits), and independently by exact (non-floating-point)
arithmetic in the cyclotomic field ℚ(ζ_{2^s}) over every measurement record for small `r̃`. This has not been peer-reviewed. Before any
submission, a broader literature check and contact with the arXiv:2605.05347 authors is advisable.

## Reproduce

```bash
pip install numpy sympy mpmath
python code/reproduce.py        # ~4 s: all main claims
python code/residue2.py         # symbolic residue derivation of the closed form
python code/verify_mp.py        # 80-digit recheck of borderline cases
python code/zero_rule.py        # zero rule over ~10^7 records
python code/exact_phase.py      # EXACT arithmetic in Q(zeta_{2^s}), all measurement records:
                                #   S real & nonzero only for the all-zero record
python code/extra_checks.py     # supplementary checks (halving, bounds, 1/r~, Chebyshev, Lambda structure)
python code/exact_m2.py         # exact M2 of Shor states vs the analytic model (N=18923)
```

## Acknowledgments

Analysis, code and text were developed with the assistance of Claude (Anthropic), an AI model. All
results were checked by exact numerical simulation and, where stated, by high-precision arithmetic.
The author takes full responsibility for the content.

---

**Türkçe özet.** Tek yardımcı kübit kullanan yarı-klasik Shor (periyot bulma) devresinde, EPFL ekibi
(arXiv:2605.05347) kontrol kübitinin fazının hep 0 ya da π olduğunu gözlemlemiş ama "ispatımız yok"
demişti. Bu not o iddiayı ispatlıyor ve düzeltiyor: faz tam 0/π sadece tüm ölçümlerin sıfır olduğu
(ve periyot bilgisi taşımayan) durumda oluşur; diğer kayıtlarda ya kübit tamamen dolanık kalır (örtüşme
tam sıfır) ya da faz 0/π'ye üstel hızla yaklaşır ama ulaşmaz. Örtüşme için kapalı bir formül, dolanık
kalmayı belirleyen sayı-teorik bir kural (2-adik değerleme) ve "gerçelse sıfırdır" teoremi veriyoruz.
Bu, algoritmanın hesabını ya da maliyetini değiştirmeyen, salt matematiksel bir karakterizasyondur.
