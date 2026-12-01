"""Static susceptibility from FTLM poles against an independent dense Lehmann sum."""

import numpy as np
import pytest

qed = pytest.importorskip("qed")
from support.oracle import dense, terms_of

N = 10


def ring(jz, dimer=1.0, n=N):
    """XXZ ring, Jxy = 1 and Jz = jz on even bonds, both times `dimer` on odd ones."""
    b = qed.input.HamiltonianBuilder(n)
    for i in range(n):
        s = 1.0 if i % 2 == 0 else dimer
        b.xxz([(i, (i + 1) % n)], s, s * jz)
    return b.to_operator()


def total(op, signs=None, n=N):
    signs = np.ones(n) if signs is None else signs
    return sum((qed.Operator.product(n, op, [i], float(signs[i])) for i in range(n)), qed.Operator(n))


def eigen(h, n=N):
    """Every eigenpair of the dense H, solved per up-spin count: energies, vectors, up spins."""
    hm = dense(terms_of(h), n)
    pop = np.array([bin(s).count("1") for s in range(1 << n)])
    e = np.zeros(1 << n)
    up = np.zeros(1 << n, int)
    v = np.zeros((1 << n, 1 << n), complex)
    col = 0
    for k in range(n + 1):
        idx = np.nonzero(pop == k)[0]
        w, u = np.linalg.eigh(hm[np.ix_(idx, idx)])
        cols = np.arange(col, col + len(idx))
        e[cols], up[cols] = w, k
        v[np.ix_(idx, cols)] = u
        col += len(idx)
    return e, v, up


def lehmann(spec, o, ts, n_up=None, n=N):
    """(chi, kubo, outside, mean) by the defining sums: p_m K(E_n - E_m), K(w) = (1 - e^{-w/T}) / w,
    K(0) = 1/T, over the canonical ensemble, or over the levels with n_up up spins (a pair with one
    level outside counts twice, a pair with both outside not at all)."""
    e, v, up = spec
    om = v.conj().T @ dense(terms_of(o), n) @ v
    a2 = np.abs(om) ** 2  # a2[n, m] = |<n|O|m>|^2
    inside = np.ones(len(e), bool) if n_up is None else up == n_up
    ref = e.min()
    out = []
    for t in ts:
        b = 1.0 / t
        p = np.exp(-b * (e - ref))  # p[m]
        dw = e[:, None] - e[None, :]  # dw[n, m] = E_n - E_m
        deg = np.abs(dw) < 1e-13
        safe = np.where(deg, 1.0, dw)
        k = np.where(deg, b, -np.expm1(-b * dw) / safe) * p[None, :]  # p_m K(E_n - E_m)
        z = p[inside].sum()
        own = (a2 * k)[:, inside]
        kubo = own.sum() / z
        outside = own[~inside].sum() / z
        mean = (p * np.real(np.diag(om)))[inside].sum() / z
        out.append((kubo + outside - b * mean**2, kubo, outside, mean))
    return np.array(out).T


def thermo(spec, ts):
    e = spec[0]
    out = []
    for t in ts:
        p = np.exp(-(e - e.min()) / t)
        p /= p.sum()
        en = p @ e
        out.append((en, (p @ e**2 - en**2) / t**2))
    return np.array(out).T


TS = [0.05, 0.2, 1.0, 5.0]


def test_exact_below_the_crossover_equals_lehmann():
    h = ring(1.5, 0.6)
    spec = eigen(h)
    stag = total("x", (-1.0) ** np.arange(N))
    r = qed.susceptibility(h, [total("x"), stag], TS)
    assert r.chi.shape == (2, len(TS)) and r.exact_blocks > 0 and r.placement["host_krylov"] == 0
    for i, o in enumerate((total("x"), stag)):
        chi, kubo, outside, mean = lehmann(spec, o, TS)
        np.testing.assert_allclose(r.chi[i], chi, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(r.kubo[i], kubo, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(r.outside[i], 0, atol=1e-12)
        np.testing.assert_allclose(r.mean[i], mean, atol=1e-10)
    en, cv = thermo(spec, TS)
    np.testing.assert_allclose(r.E, en, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(r.C, cv, rtol=1e-9, atol=1e-10)


def test_sampled_converges_to_lehmann():
    h = ring(1.5, 0.6)
    o = total("x")
    ts = [0.2, 1.0, 5.0]
    chi = lehmann(eigen(h), o, ts)[0]

    def err(samples, seed):
        r = qed.susceptibility(h, o, ts, krylov=64, samples=samples, seed=seed, dense_max_dim=0)
        assert r.exact_blocks == 0
        return np.sqrt(np.mean((r.chi / chi - 1) ** 2))

    few = np.mean([err(8, s) for s in (11, 12, 13, 14)])
    many = err(512, 21)
    assert many < 0.1, many
    assert many < few, (few, many)


def test_conserved_operator_is_curie():
    h = ring(1.5, 0.6)
    sz = total("z")
    spec = eigen(h)
    chi = lehmann(spec, sz, TS)[0]
    e, _, up = spec
    m = up - N / 2  # each level's Sz
    for t, c in zip(TS, chi):
        p = np.exp(-(e - e.min()) / t)
        p /= p.sum()
        np.testing.assert_allclose(c, (p @ m**2 - (p @ m) ** 2) / t, rtol=1e-12)
    r = qed.susceptibility(h, sz, TS)
    np.testing.assert_allclose(r.chi, chi, rtol=1e-10, atol=1e-10)
    # every pole is degenerate: the Kubo integral is <O^2> / T, sample by sample
    s = qed.susceptibility(h, sz, TS, krylov=64, samples=6, seed=5, dense_max_dim=0)
    np.testing.assert_allclose(s.kubo, s.weight / np.asarray(TS), rtol=1e-8, atol=1e-12)


def test_restricted_ensemble_counts_outside_pairs_twice():
    # strong dimers: the Sz = 0 levels lie a gap of about one below every Sz = +-1 level; the probe
    # is staggered within each dimer, so it moves the dimer singlet to a triplet
    h = ring(1.5, 0.2)
    spec = eigen(h)
    o = total("x", (-1.0) ** np.arange(N))
    ts = [0.05, 0.1, 0.5]
    r = qed.susceptibility(h, o, ts, sym=qed.Symmetry(sz=N // 2))
    assert any(d[0] == "restricted_ensemble" for d in r.diagnostics)
    chi, kubo, outside, _ = lehmann(spec, o, ts, n_up=N // 2)
    np.testing.assert_allclose(r.chi, chi, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(r.kubo, kubo, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(r.outside, outside, rtol=1e-10, atol=1e-10)
    # O changes Sz: every pair has one level outside, so the mirror terms equal the ensemble's own
    np.testing.assert_allclose(r.outside, r.kubo, rtol=1e-10)
    # and at low T the restricted value is the canonical one, up to the weight outside (the literal
    # sum over the ensemble's own levels, kubo, is half of it)
    full = qed.susceptibility(h, o, ts)
    np.testing.assert_allclose(full.chi, lehmann(spec, o, ts)[0], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(r.chi[:2], full.chi[:2], rtol=1e-2)
    np.testing.assert_allclose(2 * r.kubo[:2], full.chi[:2], rtol=1e-2)


def test_normalisation_shift_and_shape():
    h = ring(1.5, 0.6)
    o = total("x")
    a = qed.susceptibility(h, o, [0.3, 1.0])
    b = qed.susceptibility(h, [2 * o], [0.3, 1.0])
    assert a.chi.shape == (2,) and b.chi.shape == (1, 2)
    np.testing.assert_allclose(b.chi[0], 4 * a.chi, rtol=1e-10)
    shifted = qed.susceptibility(h + qed.Operator.product(N, "", [], 2.75), o, [0.3, 1.0])
    np.testing.assert_allclose(shifted.chi, a.chi, rtol=1e-9)
    np.testing.assert_allclose(shifted.E, a.E + 2.75, atol=1e-9)


@pytest.mark.parametrize("temps", [None, [], [0], [-1], [np.nan]])
def test_invalid_temperatures(temps):
    with pytest.raises(qed.errors.InvalidRequest):
        qed.susceptibility(ring(1.5), total("x"), temps)


def test_invalid_operators_and_ensembles():
    h = ring(1.5)
    with pytest.raises(qed.errors.InvalidRequest, match="Hermitian"):
        qed.susceptibility(h, qed.Operator.product(N, "+", [0]), [1])
    with pytest.raises(qed.errors.InvalidRequest, match="Sz and momentum only"):
        qed.susceptibility(ring(1.0), total("x"), [1], sym=qed.Symmetry(total_spin=0))
    with pytest.raises(qed.errors.InvalidRequest, match="dense_max_dim"):
        qed.susceptibility(h, total("x"), [1], dense_max_dim=-1)


@pytest.mark.gpu
def test_susceptibility_cpu_gpu():
    if not qed._core.cuda_device_count():
        pytest.skip("requires a GPU")
    h = ring(1.5, 0.6)
    args = dict(T=[0.2, 0.8, 2.0], krylov=64, samples=12, seed=917, dense_max_dim=0)
    cpu = qed.susceptibility(h, [total("x"), total("z")], device="cpu", **args)
    gpu = qed.susceptibility(h, [total("x"), total("z")], device="gpu", **args)
    np.testing.assert_allclose(gpu.chi, cpu.chi, rtol=1e-8, atol=1e-9)
    np.testing.assert_allclose(gpu.E, cpu.E, atol=1e-9)
