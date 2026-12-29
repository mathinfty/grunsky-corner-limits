# Finite parts of the Grunsky determinant and the Loewner and Fekete–Pommerenke energies at corners

[Paper](corners.pdf) · [TeX](corners.tex) · [Numerical checks](CHECKS.md) · [Earlier work](LITERATURE.md)

This preprint gives proofs of both assertions in [Johansson and Viklund, Conjecture 1.8](https://arxiv.org/pdf/2309.00308v2#page=7). Its starting point is their asymptotic formula for the Grunsky coefficients at corners. Pages 1–10 contain the two limits, power error estimates and the change of cutoff. The geometric identification of the constants and a converse occupy the remaining sections.

## What converges

Let $D$ be a bounded Jordan domain with analytic sides and interior angles $\pi\alpha_p$ at its corners, $0<\alpha_p<2$. Put $\gamma_p=2-\alpha_p$ and

$$
a=\frac16\sum_p(\alpha_p+\alpha_p^{-1}-2),\qquad
b=\sum_p(\gamma_p+\gamma_p^{-1}-2).
$$

Write $B$ for the exterior Grunsky matrix, $P_n$ for projection to indices $1,\ldots,n$ and $\eta_r$ for the image of the circle by $g(rz)/r$, with $g$ the exterior map. For some $\delta>0$, Theorem 1.1 gives

$$
\begin{aligned}
-\log\det(I-P_nBB^\ast P_n)&=a\log n+C_D+O(n^{-\delta}),\\
I^L(\eta_r)/12&=a\log(1/(r-1))+C_D^{\rm ext}+O((r-1)^\delta),\\
I^F(\eta_r)/2&=b\log(1/(r-1))+F_D+O((r-1)^\delta).
\end{aligned}
$$

The **first and third** formulas answer the stated conjecture. The first determinant uses the full inner index in $BB^\ast$ and equals the normalized area partition function. Truncating that index at $n$ can change the constant.

## How the constants fit together

- **The cutoff matters.** The difference $C_D-C_D^{\rm ext}$ is a sum of single-angle terms. In the presence of a corner it exceeds $(\gamma_{\rm E}+\log 4)a$. Section 5 gives an absolutely convergent series. Section 11 reduces the entire sum at a given angle to one-dimensional integrals. It uses a domain bounded by two circular arcs and a strong Szegő limit for the symmetric Meixner–Pollaczek weight.
- **Geometric formulas.** Theorem 1.2 expresses $C_D$ through a relative zeta determinant for the two planar complementary domains, local corner scale factors and angle functions. Sections 6–9 compare three operations on a corner, namely smoothing by exterior equipotentials, deleting a physical disk and taking the zeta determinant. Theorem 7.1 computes $F_D$ by an ordinary Dirichlet minimization with explicit point interactions.
- **A converse.** In Theorem 10.1 only the marked corners need analytic sides nearby. The rest of the Jordan boundary can be arbitrary. All three remainders have finite limits exactly when $g''/g'$ belongs to exterior $L^2$ after subtracting the indicated corner terms. Otherwise all three tend to positive infinity. This statement includes Jordan boundaries of positive area. No rate is asserted in this generality.

## Status

AI-assisted research manuscript, December 2026. The arguments are written mathematical proofs. The six scripts supply numerical diagnostics for selected formulas. There is no Lean formalization or external peer review. The [literature note](LITERATURE.md) describes the scope and limits of the priority search.
