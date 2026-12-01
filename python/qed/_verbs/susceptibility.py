"""Static (isothermal, Kubo) susceptibility from energy-resolved Lanczos poles."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

from .. import _core, _log
from ..errors import InvalidRequest
from .dynamics import _operators, _spec
from .symmetry import Symmetry


@dataclass
class SusceptibilityResult:
    """Static susceptibility of each Hermitian operator, with temperature on the last axis.

    ``chi`` is -d^2F/dh^2 of H - h O: ``kubo + outside - mean**2 / T``. ``kubo`` is
    int_0^beta <O(tau) O> dtau over the ensemble's own states, ``outside`` the mirror terms of the
    pairs whose second level lies outside a restricted ensemble (0 for the canonical one),
    ``mean`` is <O> and ``weight`` the zeroth moment <O^2> (both from the same source runs).
    ``E``, ``C`` and ``lnZ`` describe the ensemble. No division by site count is implicit.
    ``exact_blocks`` counts the source sectors summed exactly (``dense_max_dim``); the rest
    are sampled.
    """

    T: np.ndarray
    chi: np.ndarray
    kubo: np.ndarray
    outside: np.ndarray
    mean: np.ndarray
    weight: np.ndarray
    E: np.ndarray
    C: np.ndarray
    lnZ: np.ndarray
    e0: float
    samples: int
    krylov: int
    seed: int
    exact_blocks: int
    device_blocks: int
    symmetry: Symmetry = field(repr=False)
    diagnostics: list = field(default_factory=list)
    placement: dict = field(default_factory=dict)


@_log.replays
def susceptibility(
    H,
    O,
    T: Sequence[float],
    *,
    sym: Optional[Symmetry] = None,
    krylov: int = 160,
    samples: int = 40,
    seed: int = 0,
    device: str = "cpu",
    dense_max_dim: Optional[int] = None,
) -> SusceptibilityResult:
    """Static (isothermal) susceptibility of Hermitian operators, from FTLM poles.

    chi(T) = -d^2F/dh^2 at h = 0 for H - h O, i.e.
    (1/Z) sum_{m,n} e^{-E_m/T} |<n|O|m>|^2 K(E_n - E_m) - <O>^2 / T with the Kubo kernel
    K(w) = (1 - e^{-w/T}) / w, K(0) = 1/T. The pole pass is the one :func:`qfi` uses (every
    source sector, unbroadened Lanczos poles, both Krylov bases fully reorthogonalised), with
    this kernel; ``E``, ``C`` and ``lnZ`` come from the same source runs. Source sectors with
    at most ``dense_max_dim`` states (``None``: 512; 0: always sample), whose targets are no
    larger, are summed exactly over their dense eigenpairs instead of sampled.

    ``O`` accepts the same operator/family containers as ``dynamics``; every operator must be
    Hermitian. ``sym`` may restrict the ensemble by Sz (``sz=``, an up-spin count, or a parity)
    and momentum: the source states are then that sector's, Z is taken over them (a
    ``("restricted_ensemble", ...)`` diagnostic says so), and O still reaches every sector it
    leads to. A pair of levels with one outside the ensemble counts twice (``outside`` holds its
    mirror term, which the outside level would contribute as a source), a pair with both outside
    not at all: ``chi`` then equals the canonical value up to the Boltzmann weight outside the
    ensemble. Total-spin, ``k0`` and irrep selections are refused. Sampled methods need
    ``samples`` and ``krylov`` converged; use independent nonzero seeds to estimate uncertainty.
    """
    ops, axes = _operators(O, "O")
    if any(not op.is_hermitian() for op in ops):
        raise InvalidRequest("susceptibility requires Hermitian operators; split complex modes into Hermitian parts")
    sym = Symmetry.auto() if sym is None else sym
    if sym.total_spin is not None or len(sym.only_k0) or len(sym.only_irrep) or len(sym.only_irrep_character):
        raise InvalidRequest(
            "susceptibility restricts the ensemble by Sz and momentum only; total_spin, k0 and irrep "
            "selections are not supported"
        )
    if T is None:
        raise InvalidRequest("susceptibility requires positive temperatures; T=None is not a thermal state")
    if dense_max_dim is None:
        exact = 512
    elif isinstance(dense_max_dim, bool) or int(dense_max_dim) < 0:
        raise InvalidRequest(f"dense_max_dim must be >= 0 or None, got {dense_max_dim}")
    else:
        exact = int(dense_max_dim)
    d, temps, rows = _spec([0.0, 1.0, 2.0], 1.0, T, krylov, samples, seed, 1e-8, device, None, True)
    d.static_moments = True
    d.exact_max_dim = exact
    d.thermodynamics = True
    d.observables = ops
    diagnostics: list = []
    r = _core.sectors.dynamics(H, sym.resolve(H, diagnostics), [(o, None) for o in ops], d)
    shape = tuple(axes) + (len(temps),)
    raw = np.asarray(r.S, complex)[:, rows, :].reshape(shape + (3,))
    kubo, outside, weight = (raw[..., i].real for i in range(3))
    mean = np.asarray(r.O, complex)[: len(ops)][:, rows].real.reshape(shape)
    return SusceptibilityResult(
        T=temps,
        chi=kubo + outside - mean**2 / temps,
        kubo=kubo,
        outside=outside,
        mean=mean,
        weight=weight,
        E=np.asarray(r.E, float)[rows],
        C=np.asarray(r.V, float)[rows] / temps**2,
        lnZ=np.asarray(r.lnZ, float)[rows],
        e0=float(r.e0),
        samples=int(samples),
        krylov=int(krylov),
        seed=int(seed),
        exact_blocks=int(r.exact_sources),
        device_blocks=int(r.device_blocks),
        symmetry=sym,
        diagnostics=diagnostics + [tuple(x) for x in r.diagnostics],
        placement=dict(r.placement),
    )
