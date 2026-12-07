"""EigResult.block_operator: one symmetry block of an operator as a matrix-vector product in the sector
basis of a level's stored vector (EigResult.block_vector). On the 12-site triangular torus with J1-J2
XXZ couplings, every block, two levels each: H applied to a stored vector gives E v; <v_j|O v_i>
equals matrix_element for invariant operators, Hermitian or not; each block assembled column by
column is Hermitian, holds the block's levels, and all blocks together, each counted by its
multiplicity, give the dense spectrum of H. Operators that do not map a block to itself are refused;
a loaded result gives the same blocks; scipy's LinearOperator and cg take the matvec."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pytest

qed = pytest.importorskip("qed")

from support import oracle  # noqa: E402
from support.triangular import NN_OFFSETS, NNN_OFFSETS, TriangularTorus  # noqa: E402

J2, DELTA = 0.1, 0.5


def _xxz(N, terms):
    """sum over (bonds, Jxy, Jz) of Jxy (Sx Sx + Sy Sy) + Jz Sz Sz on every bond."""
    b = qed.input.HamiltonianBuilder(N)
    for bonds, jxy, jz in terms:
        b.xxz(bonds, jxy, jz)
    return b.to_operator()


@pytest.fixture(scope="module")
def tri12():
    tt = TriangularTorus("12")
    N = tt.N
    nn = [(i, j) for i, j, _ in tt.bonds(NN_OFFSETS)]
    nnn = [(i, j) for i, j, _ in tt.bonds(NNN_OFFSETS)]
    ops = {
        "H": _xxz(N, [(nn, 1.0, DELTA), (nnn, J2, J2 * DELTA)]),
        "Q": _xxz(N, [(nn, 1.0, -2.0), (nnn, J2, -2.0 * J2)]),  # the rank-2 quadrupole
        "X": _xxz(N, [(nnn, 1.0, DELTA)]),  # the NNN bonds alone
    }
    perms = [list(t) for t in tt.translation_group()] + [list(p) for _, p in tt.point_group()]
    sym = qed.Symmetry(spatial=perms)
    r = qed.eigs(ops["H"], sym=sym, vectors=True, per_block=2)
    blocks = defaultdict(list)  # the levels of each block, by its quantum numbers
    for i, L in enumerate(r.levels):
        blocks[(L.n_up, L.sz_parity, L.k0, L.k_raw, L.flip_parity, L.irrep)].append(i)
    return dict(N=N, ops=ops, sym=sym, r=r, blocks=list(blocks.values()))


def _assemble(A):
    """The block's matrix, column by column."""
    M = np.empty((A.dim, A.dim), dtype=complex)
    for c in range(A.dim):
        e = np.zeros(A.dim, dtype=complex)
        e[c] = 1.0
        M[:, c] = A.matvec(e)
    return M


def test_stored_vectors_are_eigenvectors(tri12):
    r, H = tri12["r"], tri12["ops"]["H"]
    assert len(tri12["blocks"]) > 20
    for levels in tri12["blocks"]:
        A = r.block_operator(H, levels[0])
        assert A.lane in ("csr", "walk") and A.dtype == np.complex128 and A.shape == (A.dim, A.dim)
        assert (A.nnz > 0) == (A.lane == "csr")
        for i in levels:
            v, E = r.block_vector(i), r.levels[i].energy
            assert v.shape == (A.dim,) and v.dtype == np.complex128
            assert abs(np.linalg.norm(v) - 1.0) < 1e-12
            assert np.linalg.norm(A.matvec(v) - E * v) <= 1e-10 * max(1.0, abs(E))
        assert A.applies == len(levels)


@pytest.mark.parametrize("name", ["Q", "X", "H+iQ"])
def test_block_matrix_elements_match_matrix_element(tri12, name):
    r, ops = tri12["r"], tri12["ops"]
    O = ops["H"] + 1j * ops["Q"] if name == "H+iQ" else ops[name]
    pairs = 0
    for levels in tri12["blocks"]:
        A = r.block_operator(O, levels[0])
        for i in levels:
            Av = A.matvec(r.block_vector(i))
            for j in levels:
                ref = r.matrix_element(O, j, i)
                assert abs(np.vdot(r.block_vector(j), Av) - ref) <= 1e-12 * max(1.0, abs(ref))
                pairs += i != j
    assert pairs > 0


def test_block_matrices_give_the_dense_spectrum(tri12):
    r, H, N = tri12["r"], tri12["ops"]["H"], tri12["N"]
    union = []
    for levels in tri12["blocks"]:
        M = _assemble(r.block_operator(H, levels[0]))
        assert np.linalg.norm(M - M.conj().T) <= 1e-12 * max(1.0, np.linalg.norm(M))
        w = np.linalg.eigvalsh(M)
        np.testing.assert_allclose(w[: len(levels)], [r.levels[i].energy for i in levels], rtol=0, atol=1e-10)
        union.append(np.repeat(w, r.levels[levels[0]].multiplicity))
    union = np.sort(np.concatenate(union))
    assert union.size == 2**N
    exact = np.linalg.eigvalsh(oracle.dense(oracle.terms_of(H), N))
    np.testing.assert_allclose(union, exact, rtol=0, atol=1e-9)


def test_total_sz_acts_as_its_value_where_the_flip_is_not_used(tri12):
    r, N = tri12["r"], tri12["N"]
    Sz = qed.Operator(N)
    for i in range(N):
        Sz.add_one_body(qed.OP_SZ, i, 1.0)
    seen = 0
    for levels in tri12["blocks"]:
        L = r.levels[levels[0]]
        if L.flip_parity >= 0:
            with pytest.raises(qed.errors.InvalidRequest, match="flip"):
                r.block_operator(Sz, levels[0])
            continue
        v = r.block_vector(levels[0])
        np.testing.assert_allclose(r.block_operator(Sz, levels[0]).matvec(v), (L.n_up - N / 2) * v, atol=1e-12)
        seen += 1
    assert seen > 0


def test_refusals(tri12):
    r, N, H = tri12["r"], tri12["N"], tri12["ops"]["H"]
    bond = qed.Operator(N)
    bond.add_two_body(qed.OP_SZ, 0, qed.OP_SZ, 1, 1.0)  # one bond: not translation invariant
    with pytest.raises(qed.errors.InvalidRequest, match="commute"):
        r.block_operator(bond, 0)
    raise_all = qed.Operator(N)
    for i in range(N):
        raise_all.add_one_body(qed.OP_SPLUS, i, 1.0)  # invariant under the space group, changes S^z
    fixed_sz = next(i for i, L in enumerate(r.levels) if L.n_up >= 0)
    with pytest.raises(qed.errors.InvalidRequest, match="S\\^z"):
        r.block_operator(raise_all, fixed_sz)
    with pytest.raises(qed.errors.InvalidRequest, match="sites"):
        r.block_operator(qed.Operator(N - 2), 0)
    with pytest.raises(qed.errors.InvalidRequest):
        r.block_operator("H", 0)
    with pytest.raises(IndexError):
        r.block_operator(H, len(r.levels))
    with pytest.raises(qed.errors.Unsupported):
        r.block_operator(H, 0, device="gpu")
    A = r.block_operator(H, 0)
    with pytest.raises(qed.errors.InvalidRequest):
        A.matvec(np.zeros(A.dim + 1))
    no_vectors = qed.eigs(H, sym=tri12["sym"], per_block=1)
    with pytest.raises(qed.errors.InvalidRequest, match="vector"):
        no_vectors.block_operator(H, 0)
    with pytest.raises(qed.errors.InvalidRequest, match="vector"):
        no_vectors.block_vector(0)


def test_a_loaded_result_gives_the_same_blocks(tri12, tmp_path):
    r, H = tri12["r"], tri12["ops"]["H"]
    r.save(tmp_path / "tri12.npz")
    s = qed.load_eigs(tmp_path / "tri12.npz")
    for levels in tri12["blocks"]:
        A, B = r.block_operator(H, levels[0]), s.block_operator(H, levels[0])
        assert B.dim == A.dim
        for i in levels:
            v = s.block_vector(i)
            np.testing.assert_array_equal(v, r.block_vector(i))
            np.testing.assert_allclose(B.matvec(v), A.matvec(v), rtol=0, atol=1e-13)
            assert np.linalg.norm(B.matvec(v) - s.levels[i].energy * v) <= 1e-10 * max(1.0, abs(s.levels[i].energy))


def test_scipy_linear_operator_and_cg(tri12):
    sla = pytest.importorskip("scipy.sparse.linalg")
    r, H, Q = tri12["r"], tri12["ops"]["H"], tri12["ops"]["Q"]
    i0 = 0  # the lowest level; its block holds a second, higher level
    A = r.block_operator(H, i0)
    v0, E0 = r.block_vector(i0), r.levels[i0].energy
    op = sla.LinearOperator((A.dim, A.dim), matvec=A.matvec, dtype=A.dtype)
    np.testing.assert_allclose(op @ v0, E0 * v0, atol=1e-10)
    assert (op @ v0.reshape(-1, 1)).shape == (A.dim, 1)
    np.testing.assert_allclose(A.as_linear_operator().matvec(v0), E0 * v0, atol=1e-10)
    # (H - E0) phi = (1 - |v0><v0|) Q v0 on the complement of v0, by conjugate gradients on the
    # positive definite H - E0 + |v0><v0|.
    b = r.block_operator(Q, i0).matvec(v0)
    b -= v0 * np.vdot(v0, b)
    shifted = sla.LinearOperator(
        (A.dim, A.dim), matvec=lambda x: A.matvec(x) - E0 * x.ravel() + v0 * np.vdot(v0, x), dtype=A.dtype
    )
    phi, info = sla.cg(shifted, b)
    assert info == 0
    assert abs(np.vdot(v0, phi)) <= 1e-4 * np.linalg.norm(b)
    assert np.linalg.norm(A.matvec(phi) - E0 * phi - b) <= 1e-4 * np.linalg.norm(b)
