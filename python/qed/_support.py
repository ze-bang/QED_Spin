"""``qed.support``: can QED_Spin run a ``spin_model/1`` model, and with how much memory.

:func:`support` answers the question a planner asks every code before it runs anything, in the
shared ``support/1`` shape (docs/model_file.md, "Can QED_Spin run it?"): for each of six tasks,
whether QED_Spin can do it on this model, with which engine, the memory a job needs, or the reasons
it cannot.

The answer takes the same path as a real call. The model is read by :func:`qed.from_spin_model`,
so a model it refuses (a spin other than 1/2, 64 sites or more, an infinite cluster) is refused
here with the same sentence. The memory estimate counts the symmetry blocks the engine would build
for ``SpinModel.symmetry`` the way the engine counts them (Burnside's count over the translation
group, Sz, the spin flip), without building any, and adds each task's working set from the
engine's own estimate (``qed._core.footprint``, include/ed/core/footprint.h).
"""

from __future__ import annotations

import argparse
import functools
import itertools
import json
import math
import subprocess
import sys
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Optional

from . import _core
from ._commit import COMMIT as _ARCHIVE_COMMIT
from ._groups import abelian_generators
from ._perm import compose, order
from .errors import InvalidRequest, Unsupported
from .model_file import SpinModel, _load, from_spin_model

SCHEMA = "support/1"
CODE = "QED_Spin"
TASKS = ("ground_state", "spectrum", "thermodynamics", "dynamics", "quench", "classical_order")
NEVER = {
    "quench": (
        "QED_Spin has no real-time evolution: it gives eigenstates, thermodynamics and frequency-resolved "
        "dynamics, not a state evolved after a change of the Hamiltonian"
    ),
    "classical_order": (
        "QED_Spin diagonalises the quantum Hamiltonian; classical ground states, ordering temperatures and "
        "energy barriers need a classical method"
    ),
}
DENSE_MAX_DIM = 8192  # the largest block for which spectrum and thermodynamics pick the dense engines
SPECTRUM_LEVELS = 4  # the levels per block of the spectrum task's Krylov engine (eigs per_block)
GIB = float(1 << 30)  # memory_gb counts 2^30 bytes, as Slurm's --mem does

# The memory model (docs/model_file.md, "How the memory is estimated"): the memory a job needs, from
# the process (_BASE), the orbit tables, and the costliest block under the engine's own budget rules
# (docs/architecture.md, "Memory budgets"). Bytes per state or per entry.
_BASE = 0.2 * GIB  # the interpreter with numpy, qed and spin_model loaded, and H built (0.18 GiB measured)
_STATE = 24.0  # a block's representatives (8), norms (8) and lookup (about 8)
_ORBIT = 10.0  # an orbit-table entry: the representative and its stabiliser id
_CSR_ROW = 8.0  # the reduced CSR (docs/architecture.md): a row pointer ...
_CSR_ENTRY = 6.0  # ... and a 4-byte column with a 1-2 byte dictionary id per entry (5-5.5 measured)
_CSR_CHARGE = 7.0  # the CSR budget charges 7 bytes an entry ...
_CSR_SHARE = 0.55  # ... within 0.55 x the free RAM, less the solver's reserve (ED_SYM_SECTOR_CSR_BUDGET_GIB)
_EIGS_VECTORS = 6  # the reserve of an eigs block for one level: 16 bytes x dim x 6 (x (3k + 30) for k levels)
_GUARD = 0.9  # the RAM guard refuses a working set above 90% of the free RAM
_CACHES = 0.75  # the caches (eigs's pruning stars, the orbit-table registry) take up to a quarter of the free RAM
_RANK_TABLE_MAX = 0.5 * GIB  # ED_SYM_REP_RANKTABLE_BUDGET_GIB: the shared rank table, C(N, n_up) int32
_TABLES_KEPT = 8  # the orbit-table registry
_DENSE_QUEUE = 16 * GIB  # the host dense queue (or a quarter of the free RAM)
_EIGS_DENSE_MAX = 1600  # eigs's dense crossover for k <= 10
_THERMAL_DENSE_MAX = 512  # thermal's sampled methods solve blocks up to this densely
_POOL_MAX_DIM = 1 << 16  # sampled thermal blocks below this run together, one thread each (kHostPoolMaxDim)
_POOL_THREADS = 64  # the threads assumed for that pool
_GS_STEPS = 150  # Lanczos steps of the ground-state vector, all kept while the block allows it
_GS_KEPT_MAX_DIM = 1 << 22  # above this, the ground-state vector replays its recurrence instead


@dataclass(frozen=True)
class Block:
    """One symmetry block the engine would build. ``n_up``: its up spins (-1 for a parity half or
    the full space); ``dim``: its states; ``real``: a real matrix (real H, real characters), which
    eigs may solve on a real lane; ``solved``: False for the mirror (Sz -> -Sz) or time-reversal
    partner of a block that is solved in its place."""

    n_up: int
    dim: int
    real: bool
    solved: bool


def _cycles(perm) -> list:
    seen = [False] * len(perm)
    out = []
    for s in range(len(perm)):
        length, t = 0, s
        while not seen[t]:
            seen[t] = True
            t = perm[t]
            length += 1
        if length:
            out.append(length)
    return out


def _fixed_by_up_spins(cycles: list, n: int) -> list:
    """The coefficients of prod_cycles (1 + x^len): entry k counts the states with k up spins that
    the permutation leaves unchanged (each cycle all up or all down)."""
    poly = [1] + [0] * n
    for length in cycles:
        for d in range(n, length - 1, -1):
            poly[d] += poly[d - length]
    return poly


def _characters(A: list) -> list:
    """Every character of the abelian permutation group ``A``, each as a list over ``A`` of
    theta(g) in [0, 1) (exact fractions) with chi(g) = exp(2 pi i theta(g))."""
    ident = tuple(range(len(A[0])))
    if len(A) == 1:
        return [[Fraction(0)]]
    gens = [tuple(g) for g in abelian_generators(A)]
    orders = [order(g) for g in gens]
    out = []
    for steps in itertools.product(*(range(o) for o in orders)):
        theta = {ident: Fraction(0)}
        frontier, ok = [ident], True
        while frontier and ok:  # walk the Cayley graph; every edge must agree
            nxt = []
            for g in frontier:
                for h, s, o in zip(gens, steps, orders):
                    c, t = compose(g, h), (theta[g] + Fraction(s, o)) % 1
                    if c not in theta:
                        theta[c] = t
                        nxt.append(c)
                    elif theta[c] != t:
                        ok = False
            frontier = nxt
        if ok and len(theta) == len(A):
            out.append([theta[tuple(g)] for g in A])
    if len(out) != len(A):
        raise RuntimeError(f"support: found {len(out)} characters of an abelian group of {len(A)} elements")
    return out


def _cyclic_classes(A: list) -> list:
    """The elements of ``A`` grouped by the cyclic subgroup they generate. The fixed-state counts
    depend only on the cycle type, which all generators of one cyclic subgroup share, and the sum
    of a character over them is an integer: so the Burnside sums below are exact."""
    index = {tuple(g): i for i, g in enumerate(A)}
    ident = tuple(range(len(A[0])))
    classes: dict = {}
    for i, g in enumerate(A):
        g, p, powers = tuple(g), ident, []
        while True:
            p = compose(p, g)
            powers.append(index[p])
            if p == ident:
                break
        classes.setdefault(frozenset(powers), []).append(i)
    return list(classes.values())


def _exact(total: int, size: int) -> int:
    """A Burnside count: ``total`` / ``size``, which must divide."""
    if total % size:
        raise RuntimeError(f"support: a Burnside sum {total} is not a multiple of the group order {size}")
    return total // size


def _theta_invariant(H) -> bool:
    """H commutes with time reversal Theta = prod_i (i sigma^y_i) K, which maps S^z -> -S^z, S^+ -> -S^-,
    S^- -> -S^+ and conjugates the coefficients: the spin-flip image of each term, conjugated, with a
    sign per raising or lowering factor."""
    n = int(H.num_sites)
    out = None
    for c, ops, sites in H.image(list(range(n)), flip=True).terms():
        sign = -1.0 if sum(o in "+-" for o in ops) % 2 else 1.0
        t = _core.Operator.product(n, ops or "I", tuple(sites) or (0,), sign * complex(c).conjugate())
        out = t if out is None else out + t
    return out is not None and out.equals(H)


def _row_entries(terms) -> float:
    """Mean nonzeros per row of H in the S^z basis: the diagonal, and per flip mask (the sites a term
    raises or lowers) the share of states some term of the mask acts on, one required configuration
    of those sites per term."""
    diagonal, masks = False, {}
    for c, ops, sites in terms:
        if c == 0:
            continue
        mask = need = 0
        for o, s in zip(ops, sites):
            if o in "+-":
                mask |= 1 << s
                need |= (1 << s) if o == "-" else 0  # S^- acts on an up spin, S^+ on a down spin
        if mask == 0:
            diagonal = True
        else:
            masks.setdefault(mask, set()).add(need)
    return float(diagonal) + sum(len(v) / 2.0 ** bin(m).count("1") for m, v in masks.items())


class Sectors:
    """The symmetry blocks of ``m.H`` under ``m.symmetry``, counted as the engine counts them
    (docs/architecture.md, "Symmetry sectors"), without building any.

    ``blocks`` (:class:`Block`), ``orbits`` (``{subspace: orbits of the translation group}``),
    ``momentum_max`` (the largest momentum sector without the spin flip: the target sectors of
    dynamics), ``sz`` (``"U1"``, ``"parity"`` or ``"none"``), ``translations`` (the group's size),
    ``spin_flip``, ``time_reversal`` (``"K"``, ``"theta"`` or None), ``real``, ``row_entries``.
    """

    def __init__(self, m: SpinModel):
        H, n = m.H, m.n_sites
        self.n_sites = n
        A, _ = m.symmetry.groups(H)  # the translation hint: an abelian group, no point group
        self.translations = len(A)
        terms = H.terms()
        scale = max((abs(complex(c)) for c, _, _ in terms), default=0.0)
        self.real = all(abs(complex(c).imag) <= 1e-12 * scale for c, _, _ in terms)
        content = _core.sectors.sz_content(H)
        self.sz = {"U1": "U1", "Parity": "parity"}.get(content.name, "none")
        self.spin_flip = bool(H.image(list(range(n)), flip=True).equals(H))
        theta = (not self.real) and _theta_invariant(H)
        self.time_reversal = "K" if self.real else ("theta" if theta else None)
        self.row_entries = _row_entries(terms)

        chars = _characters(A)
        classes = _cyclic_classes(A)
        g = len(A)
        conj = {tuple(c): i for i, c in enumerate(chars)}
        partner = [conj[tuple((-t) % 1 for t in c)] for c in chars]
        real_char = [all(2 * t % 1 == 0 for t in c) for c in chars]
        # Per class: the fixed-state polynomial, the number of cycles, and whether every cycle is even.
        shape = []
        for members in classes:
            cyc = _cycles(A[members[0]])
            shape.append((_fixed_by_up_spins(cyc, n), len(cyc), all(c % 2 == 0 for c in cyc)))
        # The character sums over each class (integers): R[chi][class].
        R = [[round(sum(math.cos(2 * math.pi * float(c[i])) for i in members)) for members in classes] for c in chars]

        if self.sz == "U1":
            subspaces = [(k, k, 2 * k == n) for k in range(n + 1)]  # (key, n_up, closed under the flip)
        elif self.sz == "parity":
            subspaces = [(("parity", p), -1, n % 2 == 0) for p in (0, 1)]
        else:
            subspaces = [("full", -1, True)]
        mirror = self.spin_flip or theta  # n_up and N - n_up (or the parity halves, N odd) are solved once

        def fixed(poly, key):
            if self.sz == "U1":
                return poly[key]
            if self.sz == "parity":
                return sum(poly[k] for k in range(key[1], n + 1, 2))
            return sum(poly)

        def flip_fixed(cycles, all_even, key):
            if not all_even:
                return 0
            if self.sz == "parity" and (n // 2) % 2 != key[1]:
                return 0
            return 1 << cycles

        self.blocks, self.orbits, self.momentum_max = [], {}, 0
        for key, n_up, flip_closed in subspaces:
            f = [fixed(p, key) for p, _, _ in shape]
            h = [flip_fixed(cy, ev, key) for _, cy, ev in shape]
            solved_subspace = not (
                mirror and ((self.sz == "U1" and 2 * n_up < n) or (self.sz == "parity" and n % 2 and key[1] == 1))
            )
            if solved_subspace:
                self.orbits[key] = _exact(sum(R[0][j] * f[j] for j in range(len(classes))), g)
            extend = self.spin_flip and flip_closed
            folds = self.real or (theta and flip_closed and not extend)
            for ci in range(len(chars)):
                sf = sum(R[ci][j] * f[j] for j in range(len(classes)))
                self.momentum_max = max(self.momentum_max, _exact(sf, g))
                solved = solved_subspace and (not folds or ci <= partner[ci])
                real = self.real and real_char[ci]
                if extend:
                    sh = sum(R[ci][j] * h[j] for j in range(len(classes)))
                    dims = [_exact(sf + sh, 2 * g), _exact(sf - sh, 2 * g)]
                else:
                    dims = [_exact(sf, g)]
                self.blocks += [Block(n_up, d, real, solved) for d in dims if d > 0]

    @property
    def solved(self) -> list:
        return [b for b in self.blocks if b.solved]

    @property
    def largest(self) -> int:
        return max(b.dim for b in self.blocks)

    def summary(self) -> dict:
        return {
            "n_sites": self.n_sites,
            "hilbert_dim": 1 << self.n_sites,
            "sz": self.sz,
            "translations": self.translations,
            "spin_flip": self.spin_flip,
            "time_reversal": self.time_reversal,
            "blocks": len(self.solved),
            "largest_block": self.largest,
            "row_entries": round(self.row_entries, 3),
        }


# ---- memory -------------------------------------------------------------------------------------------------
def _fp(path: str, dim: int, **shape) -> float:
    """Host bytes of one solver path's working set (the engine's footprint)."""
    return float(_core.footprint(path, int(dim), **shape)[0])


class _Memory:
    """The memory a job needs for each task, in bytes: (default, least). Default: the job memory under
    which the engine's own budget rules admit its fastest lanes (the stored reduced CSR, the kept
    Lanczos basis, a full dense queue); least: the memory it still runs in, on the row walk with
    the recurrence replayed and one dense block at a time, which the engine falls back to on its
    own in a smaller job (slower). Both leave the quarter of the free memory the engine's caches may
    take (eigs's pruning stars, the orbit-table registry), and the RAM guard's tenth."""

    def __init__(self, s: Sectors):
        self.s = s
        n = s.n_sites
        tables = []
        for key, orbits in s.orbits.items():
            rank = 4.0 * math.comb(n, key) if isinstance(key, int) else 0.0
            tables.append(_ORBIT * orbits + (rank if rank <= _RANK_TABLE_MAX else 0.0))
        tables.sort(reverse=True)
        self.tables = (sum(tables[:_TABLES_KEPT]), tables[0])

    def _job(self, default: float, least: float) -> tuple:
        """(default, least) job memories from the bytes the costliest block needs on each."""
        d = _BASE + self.tables[0] + default / _CACHES
        return d, min(d, _BASE + self.tables[1] + least / _CACHES)  # a real lane can undercut the least complex one

    def _operator(self, dim: int) -> tuple:
        """(with the reduced CSR, without): the block's basis data and its stored H."""
        data = _STATE * dim
        return data + dim * (_CSR_ROW + _CSR_ENTRY * self.s.row_entries), data

    def _admit(self, dim: int, reserve: float) -> float:
        """The free memory under which a block's reduced CSR is built: its basis data, then the CSR
        budget's charge (7 bytes an entry) and the solver's reserve within 0.55 of the rest."""
        return _STATE * dim + (_CSR_CHARGE * self.s.row_entries * dim + reserve) / _CSR_SHARE

    def _worst(self, cost) -> tuple:
        """The task's (default, least) job memory: the costliest solved block under
        ``cost(block) -> (default, least)``."""
        costs = [cost(b) for b in self.s.solved]
        return self._job(max(c[0] for c in costs), max(c[1] for c in costs))

    def ground_state(self) -> tuple:
        """``qed.eigs(H, 1, vectors=True)``: per block a dense solve with vectors, or the certified
        ground-state vector keeping its Lanczos basis while that fits in half the free memory
        (replaying it above 2^22 states)."""

        def cost(b):
            op, bare = self._operator(b.dim)
            if b.dim <= _EIGS_DENSE_MAX:
                w = _fp("dense_vectors", b.dim)
                return (op + w) / _GUARD, (bare + w) / _GUARD
            lane = 0.5 if b.real else 1.0  # a real block runs on 8-byte vectors
            kept = min(_GS_STEPS, b.dim) if b.dim <= _GS_KEPT_MAX_DIM else 0
            ws = lane * _fp("gs_kept", b.dim, krylov=kept)
            default = max((op + ws) / _GUARD, self._admit(b.dim, 16.0 * _EIGS_VECTORS * b.dim))
            if kept:
                default = max(default, op + 2.0 * ws)
            return default, (bare + _fp("gs_two_pass", b.dim)) / _GUARD

        return self._worst(cost)

    def dense(self) -> tuple:
        """Every eigenvalue of every block (``qed.spectrum``, ``qed.thermal(method="exact")``): the
        dense queue holds as many block matrices as fit in 16 GiB or a quarter of the free memory
        (default: the full queue; least: one block at a time)."""
        blocks = self.s.solved
        mats = [_fp("dense_values", b.dim) for b in blocks]
        top = max(mats)
        op = max(self._operator(b.dim) for b in blocks)
        queue = min(sum(mats), _DENSE_QUEUE)
        default = _BASE + self.tables[0] + op[0] + max(top / _GUARD, queue)
        least = _BASE + self.tables[1] + (op[1] + top / _GUARD) / _CACHES
        return default, min(default, least)

    def lowest_per_block(self, levels: int = SPECTRUM_LEVELS) -> tuple:
        """``qed.eigs(H, per_block=levels)``: thick-restart Krylov-Schur on every block."""
        keep = levels + max(levels // 2, 8)

        def cost(b):
            op, bare = self._operator(b.dim)
            if b.dim <= _EIGS_DENSE_MAX:
                w = _fp("dense_values", b.dim)
                return (op + w) / _GUARD, (bare + w) / _GUARD
            lane = 0.5 if b.real else 1.0
            ws = lane * _fp("krylov_schur", b.dim, krylov=2 * keep + 20, k=levels)
            reserve = 16.0 * b.dim * (3 * levels + 30)
            return (
                max((op + ws) / _GUARD, self._admit(b.dim, reserve)),
                (bare + _fp("krylov_schur", b.dim, krylov=keep + 2, k=levels)) / _GUARD,
            )

        return self._worst(cost)

    def sampled(self, path: str) -> tuple:
        """``qed.thermal(method="ftlm" / "mtpq")``: a block of 2^16 states or more alone with every
        thread, one sample's vectors at a time, while the smaller blocks wait with their bases; then
        those run together, one thread each, with their stored H."""

        def ws(dim):
            return _fp("dense_values", dim) if dim <= _THERMAL_DENSE_MAX else _fp(path, dim)

        pool = [b.dim for b in self.s.solved if b.dim < _POOL_MAX_DIM]
        held = _STATE * sum(pool)
        working = sum(sorted((ws(d) for d in pool), reverse=True)[:_POOL_THREADS])
        default = (sum(self._operator(d)[0] for d in pool) + working) / _GUARD
        least = (held + working) / _GUARD
        for d in {b.dim for b in self.s.solved if b.dim >= _POOL_MAX_DIM}:
            op, bare = self._operator(d)
            w = _fp(path, d)
            default = max(default, held + max((op + w) / _GUARD, self._admit(d, w)))
            least = max(least, held + (bare + w) / _GUARD)
        return self._job(default, least)

    def dynamics(self) -> tuple:
        """``qed.dynamics(H, O, omega)`` at T = 0: the ground-state solve, then per target momentum
        sector a continued fraction (the probe's image of the ground state and three Lanczos vectors)."""
        gs = self.ground_state()
        t = self.s.momentum_max
        op, bare = self._operator(t)
        cf = _fp("gs_two_pass", t) + 16.0 * self.s.largest
        d, m = self._job(max((op + cf) / _GUARD, self._admit(t, cf)), (bare + cf) / _GUARD)
        return max(gs[0], d), max(gs[1], m)


# ---- the answer ---------------------------------------------------------------------------------------------
@functools.lru_cache(maxsize=1)
def commit() -> str:
    """This QED_Spin's commit: written by ``git archive`` (frozen builds, release archives), else from
    git when the package is in a QED_Spin checkout (suffix ``-dirty`` with uncommitted changes to
    tracked files), else ``"unknown"``."""
    if not _ARCHIVE_COMMIT.startswith("$"):
        return _ARCHIVE_COMMIT[:8]
    here = Path(__file__).resolve()

    def git(*args):
        r = subprocess.run(["git", "-C", str(here.parent), *args], capture_output=True, text=True, timeout=10)
        return r.stdout.strip() if r.returncode == 0 else ""

    try:
        top = git("rev-parse", "--show-toplevel")
        if not top or (Path(top) / "python" / "qed" / here.name).resolve() != here:
            return "unknown"
        sha = git("rev-parse", "--short=8", "HEAD")
        dirty = git("status", "--porcelain", "--untracked-files=no")
        return (sha + ("-dirty" if dirty else "")) if sha else "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _gb(x: float) -> float:
    return max(round(x / GIB, 3), 0.001)


def _cannot(reason: str) -> dict:
    return {"can": False, "engine": None, "cost": None, "reasons": [reason]}


def _verdict(task: str, engine: str, estimate: tuple, limit: Optional[float], largest: int) -> tuple:
    """(answer, reason or None) for one engine: refused when even its least memory exceeds ``limit``."""
    default, least = estimate
    if limit is not None and least > limit:
        reason = (
            f"{task} by the {engine} engine needs at least {least / GIB:.3g} GB here (the largest symmetry "
            f"block has {largest:,} states), more than max_memory_gb = {limit / GIB:g}"
        )
        return None, reason
    job = default if limit is None else min(default, limit)
    cost = {"core_hours": None, "memory_gb": _gb(job), "memory_gb_min": _gb(least)}
    return {"can": True, "engine": engine, "cost": cost, "reasons": []}, None


def _choose(task: str, options: list, limit: Optional[float], largest: int) -> dict:
    """The first engine of ``options`` ([(engine, estimate)], preferred first) that fits; refused with
    the reason of the leanest one when none does. ``engines`` gives every option's verdict."""
    answer, verdicts, leanest = None, {}, None
    for engine, estimate in options:
        a, reason = _verdict(task, engine, estimate, limit, largest)
        verdicts[engine] = {"can": a is not None, "reason": reason or ""}
        if a is not None and answer is None:
            answer = a
        if leanest is None or estimate[1] < leanest[0]:
            leanest = (estimate[1], reason)
    if answer is None:
        answer = _cannot(leanest[1])
    if len(options) > 1:
        answer["engines"] = verdicts
    return answer


def _limit(max_memory_gb) -> Optional[float]:
    if max_memory_gb is None:
        return None
    if isinstance(max_memory_gb, bool) or not isinstance(max_memory_gb, (int, float)):
        raise InvalidRequest(f"support: max_memory_gb must be a number of GB or None, got {max_memory_gb!r}")
    if not (math.isfinite(max_memory_gb) and max_memory_gb > 0):
        raise InvalidRequest(f"support: max_memory_gb must be finite and > 0, got {max_memory_gb!r}")
    return float(max_memory_gb) * GIB


def support(model, max_memory_gb: Optional[float] = None, *, cluster: Optional[dict] = None) -> dict:
    """QED_Spin's ``support/1`` answer for a ``spin_model/1`` model (docs/model_file.md).

    ``model``: anything :func:`qed.from_spin_model` takes (a path, a JSON string, a dict or a
    ``spin_model.Model``), with ``cluster`` as there. ``max_memory_gb``: the memory the run may use
    (GB of 2^30 bytes); a task whose least memory exceeds it is refused with the numbers. Without
    it, only the model decides.

    Returns a dict: ``schema`` ("support/1"), ``code``, ``version``, ``commit``, ``model_hash``,
    ``spin_model_version``, and ``tasks``, which gives each of ``ground_state``, ``spectrum``,
    ``thermodynamics``, ``dynamics``, ``quench`` and ``classical_order`` as ``{"can", "engine",
    "cost", "reasons"}``. A "can" names its engine (``eigs``; ``spectrum`` or ``eigs``; ``exact``,
    ``ftlm`` or ``mtpq``; ``dynamics``) and its ``cost``: ``memory_gb`` (the memory to give the job
    for the engine's default, fastest lanes, at most ``max_memory_gb``), ``memory_gb_min`` (the least
    it runs in, on slower lanes) and ``core_hours`` (None: no estimate). A task with several engines
    also lists each one's verdict in ``engines``. A "cannot" gives one sentence per obstacle in
    ``reasons``. ``sectors`` summarises the symmetry blocks the estimate counted (spin-1/2 models only).

    A model :func:`qed.from_spin_model` refuses is refused for every task with its reason. A file
    the reader refuses raises :class:`qed.errors.InvalidRequest`, as there.
    """
    limit = _limit(max_memory_gb)
    sm, source, _ = _load(model, cluster)
    out = {
        "schema": SCHEMA,
        "code": CODE,
        "version": str(_core.__version__),
        "commit": commit(),
        "model_hash": str(source.hash),
        "spin_model_version": str(sm.__version__),
    }
    try:
        m = from_spin_model(source)
    except Unsupported as e:
        tasks = {t: _cannot(str(e)) for t in TASKS if t not in NEVER}
    else:
        s = Sectors(m)
        mem = _Memory(s)
        # The dense engines first while every block is small enough; else the Krylov and sampled ones.
        spectrum = [("spectrum", mem.dense()), ("eigs", mem.lowest_per_block())]
        thermal = [("exact", mem.dense()), ("ftlm", mem.sampled("ftlm")), ("mtpq", mem.sampled("mtpq"))]
        if s.largest > DENSE_MAX_DIM:
            spectrum, thermal = spectrum[::-1], thermal[1:] + thermal[:1]
        big = s.largest
        tasks = {
            "ground_state": _choose("ground_state", [("eigs", mem.ground_state())], limit, big),
            "spectrum": _choose("spectrum", spectrum, limit, big),
            "thermodynamics": _choose("thermodynamics", thermal, limit, big),
            "dynamics": _choose("dynamics", [("dynamics", mem.dynamics())], limit, big),
        }
        out["sectors"] = s.summary()
    tasks.update({t: _cannot(r) for t, r in NEVER.items()})
    out["tasks"] = {t: tasks[t] for t in TASKS}
    return out


def main(argv: Optional[list] = None) -> int:
    """``python -m qed.support MODEL.json [--max-memory-gb X] [--cluster JSON]``: print the answer."""
    p = argparse.ArgumentParser(
        prog="python -m qed.support",
        description="Print QED_Spin's support/1 answer (can it run each task, with which engine and memory) "
        "for a spin_model/1 model file.",
    )
    p.add_argument("model", help="the model file, or '-' to read the document from standard input")
    p.add_argument("--max-memory-gb", type=float, default=None, help="refuse tasks that need more (GB of 2^30 bytes)")
    p.add_argument("--cluster", default=None, help="a JSON object replacing a lattice-form file's cluster")
    a = p.parse_args(argv)
    try:
        source = sys.stdin.read() if a.model == "-" else a.model
        cluster = None if a.cluster is None else json.loads(a.cluster)
        answer = support(source, a.max_memory_gb, cluster=cluster)
    except (ValueError, ImportError, OSError) as e:  # InvalidRequest is a ValueError
        print(f"python -m qed.support: {e}", file=sys.stderr)
        return 2
    json.dump(answer, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0
