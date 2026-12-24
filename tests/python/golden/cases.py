"""Golden cases: every verb x symmetry option on a zoo of small models.

Records hold values only, keyed by physical content: sorted energy multisets, per-level
(energy, multiplicity) lists, thermodynamic and spectral curves. Engine-internal block
indices never appear, so a renumbering of the blocks is not a change.

Tiers (golden.py): exact -- deterministic; stochastic -- fixed-seed sampling. Every full
spectrum of a model up to DENSE_MAX_N sites must also equal its dense spectrum (support.oracle),
checked at record and compare time (golden.py dense_inconsistencies).
"""

from __future__ import annotations

import cmath
import contextlib
import io
import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Callable

import numpy as np

import qed  # the package selected by PYTHONPATH / QED_CORE_DIR
from qed import Symmetry
from qed.input import HamiltonianBuilder, Op

from support import models as gm
from support import oracle

DEVICE = "cpu"
DENSE_MAX_N = 10
OMEGA, ETA = np.linspace(-1.0, 4.0, 41), 0.15  # of every spectrum: transferred energies, Lorentzian half width


@dataclass
class GCase:
    name: str
    tier: str
    run: Callable[[], dict]


def probe_operator(N, terms):
    """A one-body observable sum_i c_i Op_i from (ops, sites, coeff) terms."""
    b = HamiltonianBuilder(N)
    for ops, sites, c in terms:
        b.add_one_body({"+": Op.Sp, "-": Op.Sm, "z": Op.Sz}[ops[0]], sites[0], complex(c))
    return b.to_operator()


def quiet(fn):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn()


def fl(x):
    return [float(v) for v in np.asarray(x, dtype=float).ravel()]


def levels(r):
    return {"energy": fl([L.energy for L in r.levels]), "multiplicity": [int(L.multiplicity) for L in r.levels]}


# -----------------------------------------------------------------------------
# case families
# -----------------------------------------------------------------------------
def symmetry_options(m):
    """(label, Symmetry) pairs the model physically carries."""
    half = m.N // 2
    out = [
        ("none", Symmetry.none()),
        ("auto", Symmetry.auto()),
        ("auto/point_group=off", Symmetry(point_group=False)),
        ("spatial=none", Symmetry(spatial=None)),
    ]
    if m.u1:
        out.append((f"sz={half}", Symmetry(spatial=None, sz=half)))
        out.append((f"auto/sz={half}", Symmetry(sz=half)))
    elif m.parity:
        out.append(("sz=even", Symmetry(spatial=None, sz="even")))
    if m.flip:
        out.append(("auto/spin_flip=require", Symmetry(spin_flip="require")))
    if m.real:
        out.append(("auto/time_reversal=require", Symmetry(time_reversal="require")))
    if getattr(m, "su2", False):
        out.append(("total_spin=min", Symmetry(spatial=None, total_spin=0.0 if m.N % 2 == 0 else 0.5)))
    return out


def spectrum_cases(m):
    H = m.operator()
    cs = []
    for label, sym in symmetry_options(m):
        # a full spectrum without spatial symmetry is 2^N levels: only for small N
        if not label.startswith("total_spin") and (m.N <= 12 or label.startswith("auto")):
            cs.append(
                GCase(
                    f"{m.name}/api/spectrum/{label}",
                    "exact",
                    lambda sym=sym: {
                        "eigenvalues": fl(np.sort(quiet(lambda: qed.spectrum(H, sym=sym, device=DEVICE)).energies))
                    },
                )
            )
        cs.append(
            GCase(
                f"{m.name}/api/eigs/{label}/k=4",
                "exact",
                lambda sym=sym: {"energies": fl(quiet(lambda: qed.eigs(H, 4, sym=sym, device=DEVICE)).energies)},
            )
        )
    return cs


def eigs_detail_cases(m):
    """Per-level records (energy, multiplicity) and vectors' Rayleigh energies."""
    H = m.operator()
    Hd = oracle.dense(m.terms, m.N) if m.N <= DENSE_MAX_N else None

    def lv():
        return levels(quiet(lambda: qed.eigs(H, 6, sym=Symmetry.auto(), device=DEVICE)))

    def vec():
        r = quiet(lambda: qed.eigs(H, 3, sym=Symmetry.auto(), vectors=True, device=DEVICE))
        vs = r.vectors()
        if Hd is None:
            return {"count": len(vs)}
        ray = [float(np.vdot(v, Hd @ v).real / np.vdot(v, v).real) for v in vs]
        res = max(float(np.linalg.norm(Hd @ v - e * v) / np.linalg.norm(v)) for v, e in zip(vs, ray))
        if res > 1e-6:
            raise AssertionError(f"vector residual {res:.1e}")
        return {"rayleigh": fl(np.sort(ray)), "count": len(vs)}

    return [
        GCase(f"{m.name}/api/eigs/auto/levels/k=6", "exact", lv),
        GCase(f"{m.name}/api/eigs/auto/vectors/k=3", "exact", vec),
    ]


def thermal_cases(m):
    H = m.operator()
    T = np.linspace(0.25, 3.0, 8)
    cs = []
    for label, sym in (("auto", Symmetry.auto()), ("none", Symmetry.none())):
        cs.append(
            GCase(
                f"{m.name}/api/thermal/exact/{label}",
                "exact",
                lambda sym=sym: _thermo(quiet(lambda: qed.thermal(H, T, method="exact", sym=sym, device=DEVICE))),
            )
        )
        for method, kw in (
            ("ftlm", dict(samples=8, krylov=40)),
            ("mtpq", dict(samples=4)),
            ("ftlm", dict(samples=8, krylov=40, exact_states=8)),
        ):
            tag = "oftlm" if "exact_states" in kw else method
            cs.append(
                GCase(
                    f"{m.name}/api/thermal/{tag}/{label}",
                    "stochastic",
                    lambda sym=sym, method=method, kw=kw: _thermo(
                        quiet(lambda: qed.thermal(H, T, method=method, sym=sym, seed=11, device=DEVICE, **kw))
                    ),
                )
            )
    return cs


def _thermo(r):
    out = {"T": fl(r.T), "E": fl(r.E), "C": fl(r.C), "S": fl(r.entropy)}
    if getattr(r, "M", None) is not None and len(r.M):
        out["M"], out["chi"] = fl(r.M), fl(r.chi)
    return out


def dynamics_cases(m):
    H = m.operator()
    N = m.N
    O = probe_operator(N, [(("z",), (i,), cmath.exp(1j * math.pi * i) / math.sqrt(N)) for i in range(N)])
    cs = []
    for label, sym in (("auto", Symmetry.auto()), ("none", Symmetry.none())):
        cs.append(
            GCase(
                f"{m.name}/api/dynamics/T=0/{label}/SzQ",
                "exact",
                lambda sym=sym: {
                    "S": fl(quiet(lambda: qed.dynamics(H, O, OMEGA, eta=ETA, sym=sym, krylov=80, device=DEVICE)).S[0])
                },
            )
        )
        cs.append(
            GCase(
                f"{m.name}/api/dynamics/T=1/{label}/SzQ",
                "stochastic",
                lambda sym=sym: {
                    "S": fl(
                        quiet(
                            lambda: qed.dynamics(
                                H, O, OMEGA, eta=ETA, T=[1.0], sym=sym, krylov=40, samples=6, seed=11, device=DEVICE
                            )
                        ).S[0]
                    )
                },
            )
        )
    return cs


def expect_cases(m):
    H = m.operator()
    bond = gm.Model("S0.S1", m.N, gm.heisenberg_terms([(0, 1)])).operator()

    def run():
        r = quiet(lambda: qed.expect(H, [bond], 4, sym=Symmetry.auto(), device=DEVICE))
        return {
            "energy": fl(r.energies),
            "multiplicity": [int(x) for x in r.multiplicities],
            "bond": fl(np.real(r.values[:, 0])),
        }

    return [GCase(f"{m.name}/api/expect/auto/S0.S1/k=4", "exact", run)]


# -----------------------------------------------------------------------------
# several operators in one call: test_exact.py compares these records with sums over the dense spectrum
# -----------------------------------------------------------------------------
STATIC = dict(T=[0.5, 1.0], samples=4, krylov=30, seed=11)
DYNAMIC = dict(eta=ETA, samples=6, seed=11)
THERMAL = dict(samples=8, seed=11, dense_max_dim=0)  # 0: every block is sampled, also below 512 states
# Lanczos steps, chosen so that rounding (H times 1 + 1e-14) moves no record by more than 2e-12. At T = 0 that takes
# FULL, as many steps as the largest sector has states: after 20 steps up to 4e-4 moves. With a total spin, and for
# S_a.S_b, nothing beyond about 15 steps is reproducible. The averages are SHALLOW too: after so few steps the samples
# differ in their lowest level, so that a sample with a wrong weight shows.
FULL, DEEP, SHALLOW = 80, 40, 12


def torus(m):
    """(the unit translations, their orders, the coordinates of each site): a model without a lattice is a ring."""
    Lx, Ly = m.lattice or (m.N, 1)
    xy = [(j % Lx, j // Lx) for j in range(m.N)]
    return [[(x + dx) % Lx + Lx * ((y + dy) % Ly) for x, y in xy] for dx, dy in ((1, 0), (0, 1))], (Lx, Ly), xy


def momenta(m):
    """(q of the probes, k of the source states that select(momentum=) keeps), in units of 2 pi / the orders."""
    return ((1, 1), (2, 0)) if m.lattice else ((5, 0), (6, 0))


def operator_terms(m):
    """The operators of these cases as term lists (support.oracle). Sites a, b, c: a triangle, or three in a row."""
    _, shape, xy = torus(m)
    q, (a, b, c) = momenta(m)[0], (0, 1, m.lattice[0] if m.lattice else 2)
    cos = [math.cos(2 * math.pi * sum(n * r / L for n, r, L in zip(q, site, shape))) for site in xy]
    return {
        "Sz_q": oracle.fourier(m.N, xy, shape, q, "z"),
        "S+_q": oracle.fourier(m.N, xy, shape, q, "+"),
        # one part has a cross spectrum with S^z_q, the other one with S^+_q
        "bond": [(1.0, (("+", a), ("-", b))), (1.0, (("z", a), ("+", b)))],
        "cos Sz": [(w, (("z", j),)) for j, w in enumerate(cos)],
        "cos Sx": [t for j, w in enumerate(cos) for t in oracle._expand(w, (("x", j),))],
        "Sz_a": [(1.0, (("z", a),))],
        "Sz_b": [(1.0, (("z", b),))],
        "SaSb": oracle.dot(a, b),
        "SbSc": oracle.dot(b, c),
        "SxSx": oracle._expand(1.0, (("x", a), ("x", b))),  # changes S^z by 0 and +-2
        # (S_a.S_b)(S_b.S_c) = S_a.S_c / 4 - i S_a.(S_b x S_c) / 2: a complex average where H has a handedness
        "loop": [(x * y, u + v) for x, u in oracle.dot(a, b) for y, v in oracle.dot(b, c)],
    }


def operators(m, *names):
    terms = operator_terms(m)
    return [gm.Model(name, m.N, terms[name]).operator() for name in names]


def fields(r, *names):
    return {name: fl(getattr(r, name)) for name in names}


def parts(x):
    """A complex array: its real parts, then its imaginary parts."""
    return fl([np.real(x), np.imag(x)])


def family_cases(m):
    H, half = m.operator(), m.N // 2
    cos_z, cos_x, SaSb, SbSc, Sz_a, Sz_b, SxSx, loop = operators(
        m, "cos Sz", "cos Sx", "SaSb", "SbSc", "Sz_a", "Sz_b", "SxSx", "loop"
    )
    probes = operators(m, "Sz_q", "S+_q", "bond")

    def qfi():
        r = quiet(lambda: qed.qfi(H, cos_z, device=DEVICE, **STATIC))
        return fields(r, "F", "F_positive", "F_squared", "weight", "E", "C", "lnZ", "e0")

    def susceptibility(sym, **kw):
        r = quiet(lambda: qed.susceptibility(H, cos_x, sym=sym, device=DEVICE, **STATIC, **kw))
        return fields(r, "chi", "kubo", "outside", "mean", "weight", "E", "C", "lnZ", "e0")

    def dynamics(sym, T, krylov):
        kw = dict(T=T, sym=sym, krylov=krylov, device=DEVICE, **DYNAMIC)
        r = quiet(lambda: qed.dynamics(H, probes, OMEGA, B="all", **kw))
        return {"S": parts(r.S), "e0": fl(r.e0)} if T is None else {"S": parts(r.S)}  # e0 is not computed at T > 0

    def measure():
        asked = [
            qed.Dynamics([cos_z, SaSb], OMEGA, B="all", krylov=SHALLOW, **DYNAMIC),
            qed.Expect([SxSx, loop]),
            qed.Correlations([Sz_a, SaSb], [Sz_b, SbSc]),
        ]
        r = quiet(lambda: qed.measure(H, asked, T=[1.0], device=DEVICE))
        spectra, one, two = r
        return {
            "S": parts(spectra.S),
            "expect": parts(one.values),
            "C": parts(two.C),
            "mean_a": parts(two.mean_a),
            "mean_b": parts(two.mean_b),
            **{f"thermal/{k}": v for k, v in fields(r.thermal, "E", "C", "entropy", "F", "lnZ", "e0").items()},
        }

    cs = [GCase(f"{m.name}/api/qfi/auto/cosSz", "stochastic", qfi)]
    for label, sym in (("auto", Symmetry.auto()), (f"auto/sz={half}", Symmetry(sz=half))):
        name = f"{m.name}/api/susceptibility"
        cs.append(GCase(f"{name}/exact/{label}/cosSx", "exact", lambda sym=sym: susceptibility(sym)))
        cs.append(
            GCase(f"{name}/ftlm/{label}/cosSx", "stochastic", lambda sym=sym: susceptibility(sym, dense_max_dim=0))
        )
    translations, orders, _ = torus(m)
    one_momentum = {tuple(t): Fraction(k, L) for t, k, L in zip(translations, momenta(m)[1], orders)}
    choices = [
        ("auto", Symmetry.auto(), FULL, DEEP),
        ("momentum", Symmetry(spatial=translations).select(momentum=one_momentum), FULL, DEEP),
    ]
    if not m.lattice:
        choices.append(("total_spin=1", Symmetry(total_spin=1), SHALLOW, SHALLOW))
    for label, sym, cold, warm in choices:
        name = lambda T: f"{m.name}/api/dynamics/T={T}/{label}/pairs"
        cs.append(GCase(name(0), "exact", lambda sym=sym, k=cold: dynamics(sym, None, k)))
        cs.append(GCase(name(1), "stochastic", lambda sym=sym, k=warm: dynamics(sym, [1.0], k)))
    return cs + [GCase(f"{m.name}/api/measure/T=1/auto", "stochastic", measure)]


def observable_cases(m):
    H, T, obs = m.operator(), np.linspace(0.25, 3.0, 8), operators(m, "SxSx", "loop")

    def run(sym, method, **kw):
        r = quiet(lambda: qed.thermal(H, T, method=method, observables=obs, sym=sym, device=DEVICE, **kw))
        return {**_thermo(r), **fields(r, "F", "lnZ"), "O": parts(r.O)}

    def sampled(sym, **kw):
        return run(sym, "ftlm", krylov=SHALLOW, **THERMAL, **kw)

    cs = []
    for label, sym in (("auto", Symmetry.auto()), ("none", Symmetry.none())):
        name = lambda method: f"{m.name}/api/thermal/{method}/{label}/observables"
        cs.append(GCase(name("exact"), "exact", lambda sym=sym: run(sym, "exact")))
        cs.append(GCase(name("ftlm"), "stochastic", lambda sym=sym: sampled(sym)))
        cs.append(GCase(name("oftlm"), "stochastic", lambda sym=sym: sampled(sym, exact_states=8)))
    return cs


# -----------------------------------------------------------------------------
# the matrix
# -----------------------------------------------------------------------------
def models():
    """The golden zoo (support.models)."""
    zoo = list(quiet(gm.make_audit_models)) + gm.nlce_clusters() + [gm.tri_chiral_3x3()]
    m12, _ = gm.tri_j1j2((2, 2), (-2, 4), 0.125, "tri12_j1j2")
    return zoo + [m12, gm.square_j1j2(4, 1.0, "square4x4_j2=1")]


_DENSE = {}


def dense_spectra():
    """{model name: its full spectrum, ascending} for every model up to DENSE_MAX_N sites, from
    the dense matrix of its term list (support.oracle); computed once."""
    if not _DENSE:
        for m in models():
            if m.N <= DENSE_MAX_N and m.name not in _DENSE:
                _DENSE[m.name] = np.linalg.eigvalsh(oracle.dense(m.terms, m.N))
    return _DENSE


def build_cases(device="cpu"):
    global DEVICE
    DEVICE = device
    zoo = models()
    cases, seen = [], set()
    for m in zoo:
        if m.name in seen:
            continue
        seen.add(m.name)
        cases += spectrum_cases(m)
        cases += eigs_detail_cases(m)
    by = {m.name: m for m in zoo}
    for nm in ("j1j2_chain12", "square4x3", "tri_chiral4x3", "tfim10"):
        cases += thermal_cases(by[nm])
    for nm in ("j1j2_chain12", "square4x3"):
        cases += dynamics_cases(by[nm])
    for nm in ("j1j2_chain12", "kagome2x2", "tri12_j1j2", "square4x4_j2=1"):
        cases += expect_cases(by[nm])
    for nm in ("j1j2_chain12", "tri_chiral4x3"):
        cases += family_cases(by[nm])
    # xyz12: the grid's ring with S^z parity but no S^z
    for m in (by["j1j2_chain12"], by["tri_chiral4x3"], gm.MODELS["xyz12"]):
        cases += observable_cases(m)
    return cases
