# Model files: `qed.from_spin_model`

A `spin_model/1` model file describes a spin model once, for every code that reads the format:
the sites with their spin S, and the Hamiltonian H as a sum of coefficients times products of
single-site spin operators. The file gives them explicitly (site indices) or on a lattice (a unit
cell, bonds, plaquettes and a cluster). Its reference reader is the Python package `spin_model`.
The reader expands a lattice file into the explicit form, writes the canonical form whose SHA-256
is the *model hash*, checks the file (site indices, S, Hermiticity) and finds the conserved
quantities. `qed.from_spin_model` reads a file through it and returns everything QED_Spin needs:

```python
import qed

m = qed.from_spin_model("square_j1j2.json")              # a path, a JSON string, a dict or a spin_model.Model
m = qed.from_spin_model(doc, cluster={"L": [4, 4], "bc": "periodic"})   # another cluster for a lattice file
r = m.run(qed.eigs, 4)               # qed.eigs(m.H, 4, sym=m.symmetry), with the model recorded
r.energies                           # energies of the file's H, in the file's energy unit
r.model["model_hash"]                # the model hash, stored with the result
```

`from_spin_model` needs `spin_model` to be importable (installed, or on `PYTHONPATH`); without it
the call raises `ImportError` and says so. Nothing else in `qed` uses it.

## What `from_spin_model` returns

A `qed.SpinModel`:

| attribute | meaning |
|---|---|
| `H` | the Hamiltonian, a `qed.Operator`; the file's constant energy shift is included, so every energy a verb returns is an energy of the file's H |
| `builder()` | a new `qed.input.HamiltonianBuilder` holding the same terms, to which more terms (a probe field, say) may be added |
| `symmetry` | a `qed.Symmetry` built from the reader's hints (below) |
| `translations` | `{name: permutation}`: the file's translations (`"T1"`, `"T2"`, ... along the periodic lattice directions) that leave H invariant, in QED_Spin's permutation convention |
| `hints` | the reader's conserved quantities: `"U1:Sz"` (total Sᶻ), `"SU2"` (full spin rotation), `"real"` (a real matrix in the Sᶻ basis), `"translations"` (`{name: invariant}`) |
| `hash` | the model hash |
| `provenance` | `{"format", "model_hash", "name", "energy_unit", "n_sites", "spin_model_version", "spin_model_commit", "qed_version"}` |
| `record(result)` | sets `result.model` to a copy of `provenance` and returns the result |
| `run(verb, *args, **kwargs)` | `verb(H, *args, **kwargs)` with `sym=symmetry` unless `sym` is given, then `record` |
| `constant`, `name`, `energy_unit`, `n_sites`, `num_terms` | from the file; `num_terms` counts the canonical terms |
| `frames` | None, or each site's local frame (rows: the local x, y, z axes in global coordinates) |
| `source`, `report` | the reader's expanded model and its checks |

Store `provenance` (or `result.model`) with every result you keep: the model hash names the
Hamiltonian exactly, however the file was written.

## How the file becomes H

- **Terms.** The reader's canonical form writes every term with Sᶻ, S⁺ and S⁻ only (Sˣ and Sʸ
  expanded), the factors ordered by site, equal terms merged, zeros dropped. Each canonical term
  becomes one `HamiltonianBuilder.add_product` (that is, one `qed.Operator.product`): a product on
  any number of sites, with factors on one site multiplied by the spin-1/2 algebra. No term is
  dropped. The constant is added as the identity.
- **Basis.** The file's basis on a site is |S, m⟩ with digit 0 for m = +S. QED_Spin's basis
  state has bit i set when site i is up. So the file's state with digits k_i is QED_Spin's state
  with bit i equal to 1 − k_i: the same matrix in the complementary order.
- **Local frames.** When sites carry local frames, the file's operators act in them: the Sᶻ basis
  of a site is its local z axis. An observable built with `qed.Operator` acts in the same frames;
  rotate a global-frame observable with `frames` first.
- **Checks.** The reader refuses a non-Hermitian H, an unknown key, a bad index or S; QED_Spin
  then checks H's Hermiticity again in its own algebra. Both raise `qed.errors.InvalidRequest`
  with the reason.

## The symmetry hint

`m.symmetry` is `qed.Symmetry(spatial=<the invariant translations, or None>)`, with `sz`,
`spin_flip` and `time_reversal` left at `"auto"`: the engine finds Sᶻ (or its parity), the spin
flip and time reversal itself, and checks every permutation it uses against H. The reader stores
the translation along a periodic direction as σ, the site each site moves to; QED_Spin's
permutation p says which site's spin each site receives, so p = σ⁻¹. On a periodic chain, `T1` is
`qed.symmetry.translation(N, 1)`. Momentum labels then follow the convention of
[symmetry](symmetry.md) (T ψ = e^{−2πiθ} ψ), for example
`r.momentum(0, list(m.translations.values()))`.

The hint is a choice, not a requirement: pass any other `sym=` to the verbs, for example
`sym=qed.Symmetry()` to let the engine look for the point group as well.

## What QED_Spin refuses

QED_Spin stores one bit per site. `from_spin_model` raises `qed.errors.Unsupported`, with the
reason, for:

- a spin other than 1/2 on any site (spin 1, spin 3/2, mixed spins);
- 64 sites or more;
- an infinite cluster (`bc` infinite, for infinite DMRG). Give the lattice file a finite
  `cluster`, or tile the model with `spin_model.tile`.

Every term kind of the format (products of any length, exchange matrices, fields, single-ion
terms, scalar chirality, Hermitian-conjugate shortcuts, local frames) is read for spin 1/2.

## Can QED_Spin run it? `qed.support`

`qed.support` answers the question a planner asks every code before it runs anything: can QED_Spin
do this task on this model, with which engine, and with how much memory. The answer is one
`support/1` document, the shape shared by the codes that read `spin_model/1` files:

```python
a = qed.support("model.json")                     # anything from_spin_model takes; cluster= as there
a = qed.support("model.json", max_memory_gb=64)   # refuse a task that cannot fit in 64 GB
a["tasks"]["ground_state"]
# {"can": True, "engine": "eigs",
#  "cost": {"core_hours": None, "memory_gb": 3.1}, "reasons": []}
```

From a shell, `python -m qed.support model.json [--max-memory-gb 64] [--cluster '{"L": [6, 6], "bc": "periodic"}']`
prints the same document as JSON (`-` reads the file from standard input). A file the reader
refuses exits with status 2 and its reason on standard error.

The answer takes the same path as a real call: the model is read by `from_spin_model`, so a model
it refuses is refused for every task with the same sentence, and a file the reader refuses raises
`qed.errors.InvalidRequest` as there. Nothing is diagonalised and no symmetry block is built.

### The answer

| field | meaning |
|---|---|
| `schema` | `"support/1"` |
| `code`, `version`, `commit` | `"QED_Spin"`, `qed.__version__`, and the commit of this copy of QED_Spin: written into `qed/_commit.py` by `git archive`, else read from git in a checkout (suffix `-dirty` with uncommitted changes to tracked files), else `"unknown"` |
| `model_hash`, `spin_model_version` | the model hash and the reader's version |
| `tasks` | one entry per task below: `can` (true or false), `engine` (the engine a "can" uses, else null), `cost` (below, null for a "cannot"), `reasons` (one sentence per obstacle; empty for a "can") |
| `tasks[...]["engines"]` | for a task with several engines, each engine's own verdict: `{"can", "reason"}` (`reason` empty for a "can") |
| `sectors` | QED_Spin's own addition, for spin-1/2 models: the symmetry blocks the estimate counted: `n_sites`, `hilbert_dim` (2^N), `sz` (`"U1"`, `"parity"` or `"none"`: what H conserves along z), `translations` (the size of the translation group of `SpinModel.symmetry`), `spin_flip`, `time_reversal` (`"K"`, `"theta"` or null), `blocks` (the blocks solved), `largest_block` (its states), `row_entries` (mean nonzeros per row of H) |

`cost` holds `memory_gb`, the memory to give the job for the engine's default (fastest) lanes,
and `core_hours`, null (no time estimate yet). `memory_gb` is a job size: the run's peak memory
stays below it. In a smaller job the engine drops to slower lanes by itself (no stored operator
matrices, no kept Krylov vectors), but how much less memory it then needs is not estimated, so a
smaller job is not promised to run. GB here means 2^30 bytes, as a Slurm `--mem` request counts it.

### Tasks and engines

| task | engine | the call it stands for |
|---|---|---|
| `ground_state` | `eigs` | `qed.eigs(m.H, 1, vectors=True, sym=m.symmetry)`: the lowest level and its vector, for correlations |
| `spectrum` | `spectrum` while every block has at most 8192 states, else `eigs` | `qed.spectrum(m.H)` (every level of every block), or `qed.eigs(m.H, per_block=4)` (the four lowest levels of every block) |
| `thermodynamics` | `exact` while every block has at most 8192 states, else `ftlm`; `mtpq` also listed | `qed.thermal(m.H, T, method=...)` |
| `dynamics` | `dynamics` | `qed.dynamics(m.H, O, omega)` at T = 0 (S(q, ω) and other spectra) |
| `quench` | never | QED_Spin has no real-time evolution |
| `classical_order` | never | QED_Spin is a quantum method |

The first four are "can" for every model `from_spin_model` reads (spin 1/2, fewer than 64 sites,
a finite cluster). With `max_memory_gb` an engine is refused when its `memory_gb` exceeds the
limit, with the numbers in the reason; the task then takes its next engine that fits, or is
refused with the reason of its cheapest engine. Without a limit only the model decides, so check
`memory_gb` before submitting a large cluster.

### How the memory is estimated

The estimate counts the symmetry blocks the engine builds for `SpinModel.symmetry`, without
building any: per subspace (every Sz sector, an Sz-parity half, or the full space) and per
momentum of the translation group, Burnside's count of the states, split by the spin flip where
H has it and the subspace is its own image; of each Sz and -Sz pair, and of each pair of opposite
momenta that time reversal relates, one block is solved. A test checks these blocks against the
blocks the engine solves.

The engine adapts to the memory a job has: it stores a block's H only when its budget admits it,
keeps Lanczos vectors only while they fit, and fills spare memory with caches. The estimate
follows the engine's own rules (`docs/architecture.md`, "Memory budgets") for the costliest
block. A job needs:

- the process: the interpreter with numpy, `qed` and `spin_model` loaded (about 0.2 GB);
- the orbit tables of the largest subspaces (10 bytes an orbit; the eight newest are kept) and
  their rank tables (4 bytes a state of the Sz sector, when that is at most 0.5 GB);
- for the costliest block, its basis (about 24 bytes a state), its stored H (8 bytes a row and
  6 bytes a nonzero; the nonzeros per row come from H's terms) and the task's working set from
  the engine's own estimate (`include/ed/core/footprint.h`):
  - `ground_state`: up to 150 kept Lanczos vectors (8 bytes an entry on a real block) up to
    2^22 states, the replayed recurrence above; a block of at most 1600 states, dense with vectors;
  - `spectrum` and `exact`: 24 bytes a matrix entry, with as many blocks queued at once as fit in
    16 GB; `eigs` with `per_block=4`: a thick-restart Krylov-Schur cycle;
  - `ftlm` and `mtpq`: one sample's five vectors; blocks below 2^16 states wait with their bases
    and then run together, one thread each (64 threads assumed);
  - `dynamics`: the ground state, then per target momentum sector its basis, stored H, five
    vectors and the ground state;
- room for the engine's rules: a stored H is built only when its charge (7 bytes a nonzero) and
  the solver's reserve fit in 0.55 of the free memory; the ground-state vector keeps its Lanczos
  vectors while they fit in half of it; a working set may use 90% of it; and a quarter of it is
  left to the caches (the blocks `eigs` estimates before solving, the orbit-table registry).

In a job of `memory_gb` the measured peak was 0.3 to 0.7 of it (chains, square and kagome
clusters of 24 to 30 sites; the dense engines lowest, as they count the full queue), so the
estimate errs high, by up to a factor of three (nearly four for the dense engines). In a job
larger than `memory_gb` the caches grow with the free memory (up to a quarter of it), so the
measured peak grows too: `eigs` keeps the blocks it has estimated, and the dense engines queue up
to 16 GB of matrices. The estimate assumes
the CPU lanes and the engine's default memory settings (`ED_SYM_SECTOR_CSR_BUDGET_GIB` and the
other variables of `qed.debug_env()` unset); it does not count `device="gpu"`, thermal observables
(FTLM then keeps every Krylov vector), the probe's own stored matrix in `dynamics`, or a point
group passed as `sym=`. A frustrated model can need more Lanczos steps than 150; the engine then
keeps what fits and replays the rest.
