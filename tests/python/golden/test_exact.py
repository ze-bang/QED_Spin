"""The records of several operators in one call (cases.family_cases, cases.observable_cases) against exact sums.

golden.py stores what the library returned: a value that was wrong on that day would stay. These records, in every
stored file that holds them, are compared with sums over the eigenstates of the model's term list (support.oracle,
never through the library).
"""

from __future__ import annotations

import functools
import math
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("qed")
pytest.importorskip("scipy")
import golden
import cases
from grid.models import Oracle
from support import oracle

N = 12  # the sites of every model here
UP = np.array([bin(s).count("1") for s in range(1 << N)])
MODELS = {m.name: m for m in [*cases.models(), cases.gm.MODELS["xyz12"]]}
CASES = [
    c
    for c in cases.build_cases()
    if c.name.endswith(("/cosSz", "/cosSx", "/pairs", "/measure/T=1/auto", "/observables"))
]
REFS = Path(__file__).parent / "refs"
STORED = {p.relative_to(REFS).as_posix(): golden._load(p)["records"] for p in sorted(REFS.glob("*/*.json.gz"))}
SOME = slice(None, None, 10)  # the frequencies compared: every pole has a tail at each of them


@functools.lru_cache(maxsize=None)
def matrix(model, name):
    """H, S^2 or one of cases.operator_terms."""
    m = MODELS[model]
    if name == "S^2":
        return oracle.sparse([t for i in range(N) for j in range(N) for t in oracle.dot(i, j)], N)
    return oracle.sparse(m.terms if name == "H" else cases.operator_terms(m)[name], N)


def block(model, name, rows, columns):
    return matrix(model, name)[rows][:, columns]


@functools.lru_cache(maxsize=None)
def levels(model, states):
    """{label: (basis states, E, W)}, the eigenstates of H that a case averages over: a block is one number of up spins
    (its parity where H changes it), W holds the states as columns on the block's basis states."""
    m = MODELS[model]
    label = UP if m.u1 else UP % 2
    if states == "momentum":
        translations, orders, _ = cases.torus(m)
        elements = Oracle.abelian_elements(translations, orders, cases.momenta(m)[1])
        B = oracle.joint_eigenspace(N, *zip(*elements))
    out = {}
    for q in [N // 2] if "sz=" in states else np.unique(label):
        at = np.flatnonzero(label == q)
        part = np.eye(len(at))
        if states == "momentum":
            part = B[at][:, np.any(B[at], axis=0)]
        elif states == "total_spin=1":
            s2, U = np.linalg.eigh(block(model, "S^2", at, at).toarray().real)
            part = U[:, np.abs(s2 - 2) < 1e-6]
        H = part.conj().T @ block(model, "H", at, at) @ part
        E, X = np.linalg.eigh(H if np.any(H.imag) else H.real)
        if len(E):
            out[q] = at, E, part @ X
    return out


def weights(model, states, T):
    """{label: p_m}: Boltzmann weights, the ground states alone and alike at T = 0 (T None)."""
    E = {q: x[1] for q, x in levels(model, states).items()}
    low = min(e.min() for e in E.values())
    p = {q: (e - low < 1e-8).astype(float) if T is None else np.exp(-(e - low) / T) for q, e in E.items()}
    Z = sum(x.sum() for x in p.values())
    return {q: x / Z for q, x in p.items()}


def pair_sums(model, states, operators, T, kernels):
    """sum_mn p_m K(E_n - E_m) conj(<n|A|m>) <n|B|m>: an array [K, A, B]; m runs over `states`, n over every level."""
    p, out = weights(model, states, T), np.zeros((len(kernels), len(operators), len(operators)), complex)
    for q, (source, Em, W) in levels(model, states).items():
        live = p[q] > 0
        for target, En, V in levels(model, "auto").values():
            parts = [block(model, name, target, source) for name in operators]
            if live.any() and any(x.nnz for x in parts):
                X = np.stack([V.conj().T @ (x @ W[:, live]) for x in parts])
                gap = En[:, None] - Em[live]
                for k, K in enumerate(kernels):
                    out[k] += np.tensordot(X.conj() * (K(gap) * p[q][live]), X, axes=([1, 2], [1, 2]))
    return out


@functools.lru_cache(maxsize=None)
def diagonal(model, states, name):
    """{label: <m|O|m>}"""
    kept = levels(model, states).items()
    return {q: np.sum(W.conj() * (block(model, name, at, at) @ W), axis=0) for q, (at, _, W) in kept}


def averages(model, states, names, T):
    """<O>(T): a row per operator."""
    p = [weights(model, states, t) for t in T]
    return np.array([[sum(x[q] @ d for q, d in diagonal(model, states, name).items()) for x in p] for name in names])


def thermodynamics(model, states, T):
    E = np.concatenate([x[1] for x in levels(model, states).values()])
    r = Oracle.thermo(E, T)
    return {**r, "entropy": r["S"], "lnZ": -r["F"] / np.asarray(T), "e0": [E.min()]}


def spectra(model, states, operators, T):
    """S[A, B, omega], a Lorentzian at each transferred energy."""
    kernels = [lambda gap, w=w: cases.ETA / math.pi / ((w - gap) ** 2 + cases.ETA**2) for w in cases.OMEGA[SOME]]
    return cases.parts(np.moveaxis(pair_sums(model, states, operators, T, kernels), 0, -1))


def qfi(model, states):
    """F = 2 sum_mn (p_m - p_n)^2 / (p_m + p_n) |<n|O|m>|^2 : the library's three estimators agree in the exact sum."""
    F, weight = [], []
    for T in cases.STATIC["T"]:
        ratio = lambda gap, T=T: np.exp(-gap / T)  # p_n / p_m
        kernels = [lambda gap: 2 * (1 - ratio(gap)) ** 2 / (1 + ratio(gap)), np.ones_like]
        f, w = pair_sums(model, states, ["cos Sz"], T, kernels)[:, 0, 0].real
        F.append(f)
        weight.append(w)
    return {"F": F, "F_positive": F, "F_squared": F, "weight": weight}


def susceptibility(model, states):
    """chi = kubo + outside - mean^2 / T, kubo the sum of p_m (1 - exp(-gap / T)) / gap |<n|O|m>|^2; outside: its part
    with n outside the ensemble (S^x leaves one S^z sector always, all of them never)."""
    kubo, weight = [], []
    for T in cases.STATIC["T"]:
        kernel = lambda gap, T=T: np.where(np.abs(gap) < 1e-11, 1 / T, -np.expm1(-gap / T) / np.where(gap, gap, 1.0))
        k, w = pair_sums(model, states, ["cos Sx"], T, [kernel, np.ones_like])[:, 0, 0].real
        kubo.append(k)
        weight.append(w)
    kubo = np.array(kubo)
    outside = kubo if "sz=" in states else 0 * kubo
    return {"chi": kubo + outside, "kubo": kubo, "outside": outside, "mean": 0 * kubo, "weight": weight}


def measured(model):
    a, b, T = ["Sz_a", "SaSb"], ["Sz_b", "SbSc"], [1.0]
    C = pair_sums(model, "auto", a + b, T[0], [np.ones_like])[0][:2, 2:]
    r = thermodynamics(model, "auto", T)
    return {
        "S": spectra(model, "auto", ["cos Sz", "SaSb"], T[0]),
        "expect": cases.parts(averages(model, "auto", ["SxSx", "loop"], T)),
        "C": cases.parts(C),
        "mean_a": cases.parts(averages(model, "auto", a, T)),
        "mean_b": cases.parts(averages(model, "auto", b, T)),
        **{f"thermal/{k}": r[k] for k in ("E", "C", "entropy", "F", "lnZ", "e0")},
    }


def thermal(model, symmetry):
    T = np.linspace(0.25, 3.0, 8)
    r = thermodynamics(model, "auto", T)
    out = {"T": T, **{k: r[k] for k in ("E", "C", "S", "F", "lnZ")}}
    if MODELS[model].u1 and symmetry == "auto":  # one S^z sector a block: M and chi exist
        sz2 = [sum(x.sum() * (q - N / 2) ** 2 for q, x in weights(model, "auto", t).items()) for t in T]
        out |= {"M": 0 * T, "chi": np.array(sz2) / T / N}
    return {**out, "O": cases.parts(averages(model, "auto", ["SxSx", "loop"], T))}


def expected(name):
    """The record of a case, its spectra at the frequencies SOME."""
    model, _, verb, *rest = name.split("/")
    states = "/".join(rest[1:-1])
    if verb == "thermal":
        return thermal(model, states)
    if verb == "measure":
        return measured(model)
    if verb == "dynamics":
        probes, cold = ["Sz_q", "S+_q", "bond"], rest[0] == "T=0"
        e0 = {"e0": thermodynamics(model, states, [1.0])["e0"]} if cold else {}
        return {"S": spectra(model, states, probes, None if cold else 1.0), **e0}
    static = qfi(model, "auto") if verb == "qfi" else susceptibility(model, states)
    r = thermodynamics(model, "auto" if verb == "qfi" else states, cases.STATIC["T"])
    return static | {k: r[k] for k in ("E", "C", "lnZ", "e0")}


def tolerance(case, key):
    """The largest deviation, in units of the largest value of a list."""
    if case.tier == "exact":  # a spectrum of 12 Lanczos steps: the limit of the grid's spectra at T = 0
        return 0.02 if key == "S" and "/total_spin=1/" in case.name else 1e-10
    # Four to eight random vectors. Many of them converge to the exact sums.
    return 0.05 if key.split("/")[-1] in ("T", "E", "lnZ", "e0") else 0.3


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.name)
def test_the_stored_record_is_the_exact_sum(case):
    want = expected(case.name)
    found = {file: records[case.name]["values"] for file, records in STORED.items() if case.name in records}
    assert any(file.endswith("/cpu.json.gz") for file in found), "no stored record"
    for file, got in found.items():
        assert got.keys() == want.keys()
        for key, exact in want.items():
            stored, exact = np.asarray(got[key]), np.ravel(exact)
            if key == "S" and "/thermal/" not in case.name:
                stored = stored.reshape(-1, len(cases.OMEGA))[:, SOME].ravel()
            limit = max(1e-10, tolerance(case, key) * np.max(np.abs(exact)))
            np.testing.assert_allclose(stored, exact, rtol=0, atol=limit, err_msg=f"{file}: {key}")
