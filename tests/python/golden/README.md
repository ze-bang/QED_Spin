# Golden-master harness

Records the VALUES every public verb returns on small systems at a reference commit,
and compares later commits against them. It complements the coverage grid
(`tests/python/grid`, which checks against a dense reference): the golden suite also
pins behaviour that has no closed-form reference -- fixed-seed thermal curves, which
calls raise, how many eigenvalues come back.

## Layout

| file | role |
|---|---|
| `../support/models.py` | the shared model zoo: the audit models, open NLCE-shaped clusters, a tilted triangular torus, a time-reversal-breaking 3x3 torus, square 4x4 J1-J2 at J2 = 1 (and the grid's models) |
| `../support/oracle.py` | the one dense oracle: the matrix of a model's term list, never through the library |
| `cases.py`  | the case matrix (verb x lane x option); each case returns a JSON-able record |
| `golden.py` | `record` / `compare` / `list` |
| `test_*.py` | tests of `golden.py` and of the stored references |
| `refs/<tag>/{cpu,gpu}.json.gz` | references, one directory per reference commit |

A record holds numbers only (energies, multiplicities, curves) or the error that a call raises.
The momentum and symmetry labels of levels are tested by the grid's `labels` cells.

## Tiers

| tier | meaning | tolerance |
|---|---|---|
| `exact` | deterministic | 1e-10 |
| `stochastic` | fixed-seed sampling | 1e-10 |

The sampled thermal records (FTLM, mTPQ, OFTLM) diagonalise the blocks of dimension <= 512
exactly (the default `dense_max_dim` of `qed.thermal`) and sample the larger ones. Those with
operators (`.../observables`) and the sampled susceptibilities have `dense_max_dim=0`, like the
grid: random vectors in every block. The C++ unit tests gate the sampling kernels too.

`record` runs every case twice; a case whose two passes disagree is stored under
`quarantine`, reported by `compare`, and never gates.

The head of a reference (`meta`) names the commit, the device, the date and the `ED_*`, `QED_*`
and `OMP_NUM*` variables of the run that recorded it. The files are public, so a value that
holds a path is stored as `<path>`.

## Running (compute nodes only)

    scripts/gate/submit.sh <account> --build-only        # builds the extension (submits a job)
    sbatch --export=ALL,DEVICE=cpu,MODE=record,REF=tests/python/golden/refs/<tag>/cpu.json.gz  scripts/golden/run.sbatch
    sbatch --export=ALL,DEVICE=cpu,MODE=compare,REF=tests/python/golden/refs/<tag>/cpu.json.gz scripts/golden/run.sbatch
    sbatch --gpus-per-node=h100:1 --mem=48G --export=ALL,DEVICE=gpu,MODE=compare,REF=tests/python/golden/refs/<tag>/gpu.json.gz scripts/golden/run.sbatch


Bitwise evidence for a refactor that claims to change nothing: record the base build once
(`MODE=record ONCE=1 REF=<scratch>/base_cpu.json.gz`), then on the new build
`MODE=compare TOL=0 REF=<scratch>/base_cpu.json.gz`. `TOL` replaces every tier's tolerance,
and at 0 the job lists every value path that differs at all, with its absolute and relative
difference. `GOT=<file>` compares two recorded files without running anything (run it twice
on one build to measure run-to-run determinism first). The gate never passes `TOL`.

A change lands only when both compare jobs exit 0 (the gate runs them). Re-blessing a reference is its
own commit and carries the `compare` output that justified it.

Removing a feature on purpose: delete its cases from `cases.py`, then
`MODE=retire ONLY="<exact names>" REASON="..."`. `retire` refuses while `cases.py` still
produces a named case, and keeps the names of the dropped records in `meta.retired` with the
commit and reason; their values are in the history of the file. New cases enter with
`MODE=bless_new REASON="..."`.

Every record that holds the complete spectrum of a model of at most `cases.DENSE_MAX_N` sites
must equal the dense spectrum of the model's term list (`support.oracle`), checked by `record`
(which refuses to write a reference that disagrees) and by `compare`: a reference only records
what the code returned, so a lane that was wrong when it was taken would otherwise stay green.
`test_exact.py` compares the records of several operators in one call (quantum Fisher information,
susceptibilities, cross spectra, `qed.measure`, thermal averages) with sums over such dense
eigenstates: deterministic ones to 1e-10 (one of 12 Lanczos steps to 2 %), those of 4 to 8 random
vectors to 5 % (energies) or 30 %.
