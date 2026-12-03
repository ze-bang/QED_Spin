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
