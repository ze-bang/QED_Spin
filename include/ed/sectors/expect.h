#pragma once
// =============================================================================
// include/ed/sectors/expect.h
//
// Expectation values and matrix elements over the eigenpairs eigs() returns.
//
// expect(): <O> of each level, averaged over the level's symmetry multiplet -- the value
// that does not depend on which partner the solver happened to return. The average is
// <psi| Obar |psi>, where Obar is O averaged over the symmetry group (the site
// permutations, and the Sz flip where it folds the level); complex conjugation, which
// pairs a level with its time-reversed partner, is averaged in the result. Obar commutes
// with every symmetry, so it acts inside the level's own block basis with the same kernels
// as H -- nothing is expanded to the Sz sector or the full space. Terms of O that change
// Sz (or its parity, in a parity sector) have no diagonal element and are dropped. Under a
// total-spin restriction with an SU(2)-symmetric H a level is a whole spin multiplet, and an O
// that is not SU(2) invariant enters through its SU(2)-scalar part (ed::ops::su2_scalar_part),
// whose expectation is the multiplet average; such an O with a term on more than 5 sites raises
// ed::Unsupported. In a uniform field every member is a level of its own and O enters as it is.
//
// matrix_element(): <v_i| O |v_j> between two returned vectors -- the partners the solver
// chose. O is arbitrary: it may change Sz and break every symmetry.
//
// transition_amplitudes(): <m'|O|n'> between every member of two sets of levels' multiplets, for
// many operators at once -- the raw material of line strengths and transition pair matrices.
//
// evaluate(): <X> for operators and <A_a^dag B_b> for every pair of operator lists, averaged as
// expect() averages them, from one sweep. The products are formed exactly in the spin-1/2
// algebra, and the averaged operators are deduplicated before the sweep: pairs related by a
// symmetry average to the same operator (up to a factor), so a family of n operators costs about
// n^2 / |G| operators, not n^2. expect() itself goes through the same evaluator.
//
// BlockOperator: one symmetry block of an operator O as a matrix-vector product, in the sector basis
// of a returned vector -- built once, applied to any vector of that basis (linear solves, Krylov
// methods on stored eigenvectors). O must map the block to itself.
// =============================================================================

#include <ed/sectors/sectors.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ed::sectors {

/// values[level][op] for every level of `r`; each level must carry a vector (eigs with
/// vectors = true). `s` is the Spec `r` was computed with.
[[nodiscard]] std::vector<std::vector<Complex>> expect(const EigsResult& r, const Spec& s,
                                                       const std::vector<const ::Operator*>& ops);

/// <v_i| O |v_j> for levels i and j of `r`; O may hold terms on any number of sites. A level
/// index out of range throws std::out_of_range; O on another number of sites or with a
/// non-finite coefficient, or a level without a vector, throws ed::InvalidRequest.
[[nodiscard]] Complex matrix_element(const EigsResult& r, const ::Operator& O, std::size_t i, std::size_t j);

/// O on the sector basis of the vector the solver returned for levels[level] of `r` (the basis
/// matrix_element() reads and EigsResult files store): out = O in for any vector of that basis, in
/// the same coordinates and normalisation as the level's amplitudes (the basis is orthonormal).
/// Built once -- the reduced CSR the eigensolve applies H with, when it fits the CSR budget
/// (csr_policy.h, ED_SYM_SECTOR_CSR_BUDGET_GIB), else the CSR-free walk -- then applied as often as
/// needed; its memory goes with the last copy. It shares the basis with `r` (a basis without a fast
/// representative lookup, as a loaded result holds it, is copied with one) and does not use `r`
/// afterwards.
///
/// O must map the block to itself: commute with every element of the basis's group (its site
/// permutations and, in a sector of the spin flip, the global flip), conserve S^z in a sector of
/// fixed n_up and the parity of S^z in a parity half; else ed::InvalidRequest. O need not be
/// Hermitian. Under a total-spin restriction the block is the S^z sector the tower was solved in
/// (no projection onto the tower). A level index out of range throws std::out_of_range; O on
/// another number of sites or with a non-finite coefficient, or a level without a vector, throws
/// ed::InvalidRequest. Host only.
class BlockOperator {
public:
    BlockOperator(const EigsResult& r, const ::Operator& O, std::size_t level);

    /// The number of basis states: the length of the level's vector.
    [[nodiscard]] std::size_t dim() const;
    /// out = O in, each of dim() entries; in and out must not overlap.
    void apply(const Complex* in, Complex* out) const;
    /// How apply() runs: "csr" (the reduced CSR), "walk" (the CSR-free gather: the CSR did not fit
    /// its budget) or "gpu-gather" (a device kernel on host vectors, when no CSR fits).
    [[nodiscard]] std::string lane() const;
    /// The reduced CSR's entries and bytes (0 without one), and the seconds its build took.
    [[nodiscard]] std::uint64_t nnz() const;
    [[nodiscard]] std::uint64_t csr_bytes() const;
    [[nodiscard]] double build_seconds() const;
    /// apply() calls so far, and their total seconds.
    [[nodiscard]] std::uint64_t applies() const;
    [[nodiscard]] double apply_seconds() const;

private:
    struct Impl;
    std::shared_ptr<const Impl> impl_;
};

/// Many quantities from one sweep: out[level] lists <X> for every X in `singles`, then, for each
/// pair request in order, <A_a^dag B_b> (B_b acts first) at a * B.size() + b -- each multiplet-
/// averaged as expect() averages it. Each level must carry a vector.
[[nodiscard]] std::vector<std::vector<Complex>> evaluate(const EigsResult& r, const Spec& s,
                                                         const std::vector<const ::Operator*>& singles,
                                                         const std::vector<PairRequest>& pair_requests);

/// <m'|O|n'> for every operator O, every member n' of the multiplets of the `initial` levels of `ri`
/// and every member m' of the `final` levels of `rf`. amplitudes[(o * n_final + m) * n_initial + n];
/// level l's members are offsets[l] .. offsets[l + 1] - 1. The members of a multiplet (the
/// solver's vector first, then its images, orthonormalised) are a gauge choice; sums over them, such
/// as line strengths, are not.
struct TransitionAmplitudes {
    std::size_t n_ops = 0, n_initial = 0, n_final = 0;
    std::vector<std::size_t> initial_offsets, final_offsets;
    std::vector<Complex> amplitudes;
};

/// The amplitudes between two sets of levels, each from an eigs result with vectors; both results
/// must use one abelian group (their momentum sectors are where the multiplets are expanded) and
/// may come from different, targeted calls. Each multiplet goes into momentum sectors, and one
/// program per (source, target) sector pair carries every operator: what cannot connect the two
/// momenta (O_q maps k to k - q) or the two S^z sectors is an exact zero, not computed. Levels of a
/// total-spin restriction raise ed::Unsupported (their S^z members are not in the result).
[[nodiscard]] TransitionAmplitudes transition_amplitudes(const EigsResult& ri, const Spec& si,
                                                         const std::vector<std::size_t>& initial, const EigsResult& rf,
                                                         const Spec& sf, const std::vector<std::size_t>& final,
                                                         const std::vector<const ::Operator*>& ops);

/// The evaluator behind expect() and evaluate(): out[level][x] = the multiplet average of the
/// canonical operator xs[x] in each level.
[[nodiscard]] std::vector<std::vector<Complex>> averaged_values(const EigsResult& r, const Spec& s,
                                                                const std::vector<ed::ops::MaskedOperator>& xs);

}  // namespace ed::sectors
