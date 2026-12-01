# Static susceptibility

`qed.susceptibility(H, O, T)` evaluates the static (isothermal) susceptibility of Hermitian
operators,

\[
\chi_O(T) = -\frac{\partial^2 F}{\partial h^2}\Big|_{h=0}\ \text{for}\ H - hO
= \int_0^\beta \langle O(\tau) O\rangle\,d\tau - \beta\langle O\rangle^2
= \frac{1}{Z}\sum_{m,n} e^{-\beta E_m}\,|\langle n|O|m\rangle|^2\,K(E_n - E_m) - \beta\langle O\rangle^2,
\]

with the Kubo kernel $K(\omega) = (1 - e^{-\beta\omega})/\omega$, $K(0) = \beta$. It uses the
pole pass of [`qed.qfi`](qfi.md): symmetry-resolved finite-temperature Lanczos over every source
sector, the unbroadened poles $E_n - E_m$ of each pair of Ritz states, and both Krylov bases
fully reorthogonalised, here with the kernel $K$. There is no frequency grid and no broadening,
so the small temperature dependence of $\chi$ is not hidden under an $O(\eta)$ bias.

```python
import qed

n = 12
b = qed.input.HamiltonianBuilder(n)
b.xxz([(i, (i + 1) % n) for i in range(n)], 1.0, 1.5)
H = b.to_operator()
X = qed.Operator(n)
for i in range(n):
    X = X + qed.Operator.product(n, "x", [i])
r = qed.susceptibility(H, X, [0.1, 0.5, 1.0], samples=40, krylov=160, seed=7)
r.chi / n          # per site
```

The result holds `chi` and its parts: `kubo` (the integral over the ensemble's states),
`outside` (below), `mean` ($\langle O\rangle$) and `weight` ($\langle O^2\rangle$), with `E`, `C`
and `lnZ` from the same source runs. Operators or operator families may be passed together; the
last array axis is temperature. No division by the site count is implicit.

## Numerics

Each pole enters as $e^{-\beta(\min(E_m, E_n) - E_\mathrm{ref})}\,\beta\,g(\beta|E_n - E_m|)$,
$g(y) = (1 - e^{-y})/y$, $g(0) = 1$, which equals $e^{-\beta(E_m - E_\mathrm{ref})}K(E_n - E_m)$:
the $e^{\beta|\omega|}$ of a downward pole is folded into the Boltzmann factor of its lower level.
Each sample's reference lies at or below every Ritz value of its source and of its targets, so no
exponent is positive and nothing overflows at any temperature. A degenerate pair (an operator that
commutes with H) weighs $\beta$: such an operator gives the Curie form
$\beta(\langle O^2\rangle - \langle O\rangle^2)$.

Source sectors with at most `dense_max_dim` states (default 512; 0 always samples), whose target
sectors are no larger, are summed exactly over the dense eigenpairs of both; `exact_blocks` counts
them. With every block below the crossover the result is the exact Lehmann sum. Larger sectors are
sampled with `samples` random vectors of `krylov` Lanczos steps each: converge both, and use
independent nonzero seeds for the uncertainty (combine runs as described in [qfi](qfi.md)).

## Restricted ensembles

`sym=qed.Symmetry(sz=n_up)` (or a parity, or a momentum selection) restricts the source states to
that sector: Z is taken over them, and a `("restricted_ensemble", ...)` diagnostic says so. The
operator still reaches every sector it leads to. In the canonical sum every pair of levels
$(m, n)$ appears twice, once from each level, and the two terms are equal,
$e^{-\beta E_m}K(E_n - E_m) = e^{-\beta E_n}K(E_m - E_n)$. When $n$ lies outside the ensemble only
the first is sampled. `outside` adds the second, so a pair with one level outside counts twice
and a pair with both outside not at all. `chi` then equals the canonical value up to the Boltzmann
weight outside the ensemble: an operator that changes Sz by one, with the ensemble the lowest Sz
sector, gives the canonical $\chi$ up to corrections of order $e^{-\Delta/T}$, $\Delta$ the gap to the
reached sectors. `kubo` alone, the literal sum over the ensemble's own states, is about half of it.

## Cost

Memory per sample: the source Krylov basis and one target basis at a time,
$16\,\mathrm{B}\times$`krylov`$\times(D_\mathrm{source} + D_\mathrm{target})$, on top of the
Hamiltonian's sector operators (see [architecture](architecture.md), memory budgets). Time per
sample: `krylov` H applies on the source and on each target sector, plus the full
reorthogonalisation, $O(\mathrm{krylov}^2 D)$ per Lanczos run. Measure one sample with a small
`krylov` before production runs. Total spin, `k0` and irrep selections are refused; dynamics walks
momentum sectors only.

Method reference: Jaklič and Prelovšek, [Phys. Rev. B 49, 5065 (1994)](https://doi.org/10.1103/PhysRevB.49.5065).
