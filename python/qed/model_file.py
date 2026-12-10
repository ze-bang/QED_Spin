"""``qed.from_spin_model``: a spin model from a ``spin_model/1`` model file (docs/model_file.md).

The file describes any spin model once, for every code that reads the format: sites with their
spin S, and H as a sum of coefficients times products of single-site spin operators, given
explicitly or on a lattice. Its reference reader, the ``spin_model`` package, expands the file,
checks it (indices, S, Hermiticity) and finds its conserved quantities. This module turns the
reader's canonical terms into a :class:`qed.input.HamiltonianBuilder` and the reader's hints into
a :class:`qed.Symmetry`:

.. code-block:: python

    import qed

    m = qed.from_spin_model("model.json")  # a path, a JSON string, a dict or a spin_model.Model
    r = m.run(qed.eigs, 4)                  # qed.eigs(m.H, 4, sym=m.symmetry), recorded
    r.energies                              # energies of the file's H, its constant included
    r.model["model_hash"]                   # the file's model hash

QED_Spin stores one bit per site, so it takes spin-1/2 models only, on fewer than 64 sites and
on a finite cluster; anything else is refused with the reason (:class:`qed.errors.Unsupported`).
"""

from __future__ import annotations

import inspect
from typing import Any, Optional

from . import _core
from ._builder import HamiltonianBuilder
from ._verbs.symmetry import Symmetry
from .errors import InvalidRequest, Unsupported

_LETTER = {"Sz": "z", "Sp": "+", "Sm": "-"}  # the reader's canonical factors -> Operator.product letters


def _reader():
    """The ``spin_model`` package (the format's reference reader), or ImportError saying so."""
    try:
        import spin_model
    except ImportError as e:
        raise ImportError(
            "qed.from_spin_model reads spin_model/1 files through their reference reader, the "
            "spin_model package, which is not importable here; install it or put it on PYTHONPATH"
        ) from e
    return spin_model


def _spin_text(two_s: int) -> str:
    return str(two_s // 2) if two_s % 2 == 0 else f"{two_s}/2"


def _refuse_unsupported(model) -> None:
    """Unsupported, with the reason, for a model QED_Spin cannot diagonalise."""
    if model.infinite:
        raise Unsupported(
            "from_spin_model: the model is infinite (bc 'infinite'); exact diagonalization needs a "
            "finite cluster: give the lattice form a finite 'cluster', or tile the model (spin_model.tile)"
        )
    other = [s for s, t in enumerate(model.twoS) if t != 1]
    if other:
        spins = ", ".join(_spin_text(t) for t in sorted({model.twoS[s] for s in other}))
        raise Unsupported(
            f"from_spin_model: QED_Spin stores one bit per site, so it diagonalises spin-1/2 models only; "
            f"this model has S = {spins} on {len(other)} of its {model.N} sites (the first is site {other[0]})"
        )
    if model.N >= 64:
        raise Unsupported(f"from_spin_model: the model has {model.N} sites; QED_Spin takes fewer than 64")


def _inverse(perm) -> list:
    out = [0] * len(perm)
    for s, t in enumerate(perm):
        out[int(t)] = s
    return out


class SpinModel:
    """A ``spin_model/1`` model read for QED_Spin, made by :func:`from_spin_model`.

    * ``H``: the Hamiltonian as a :class:`qed.Operator`, the file's constant included, so every
      energy a verb returns is an energy of the file's H. :meth:`builder` gives the same terms as a
      fresh :class:`qed.input.HamiltonianBuilder`, to which more terms may be added.
    * ``symmetry``: a :class:`qed.Symmetry` built from the reader's hints: the lattice translations
      that leave H invariant (``spatial``, or None when there are none), and ``"auto"`` for Sz,
      spin flip and time reversal (the engine finds and checks those itself). ``translations``
      maps each translation's name in the file (``"T1"``, ...) to its permutation in QED_Spin's
      convention (site i of the image carries what site p[i] carried).
    * ``hints``: the reader's conserved quantities: ``"U1:Sz"``, ``"SU2"``, ``"real"`` and
      ``"translations"`` (``{name: invariant}``).
    * ``hash``: the model hash (SHA-256 of the canonical explicit form); ``provenance``: a dict to
      store with every result (:meth:`record` attaches it; :meth:`run` runs a verb and attaches it).
    * ``frames``: None, or each site's local frame (rows: local x, y, z in global coordinates).
      The file's operators act in these frames, so S^z of an operator built with
      :class:`qed.Operator` is the local S^z of its site.
    * ``source``: the reader's ``spin_model.Model``; ``report``: its checks.
    """

    def __init__(self, model, report: dict, reader_version: str, reader_commit: str):
        self.source = model
        self.report = report
        self.n_sites = int(model.N)
        self.name = str(model.name)
        self.energy_unit = str(model.energy_unit)
        self.hash = str(model.hash)
        self.frames = None if model.frames is None else [list(map(list, f)) for f in model.frames]
        terms, constant = model.canonical()
        self._terms = [
            ("".join(_LETTER[o] for o, _ in ops), tuple(int(s) for _, s in ops), complex(c)) for c, ops in terms
        ]
        self.constant = float(complex(constant).real)
        self.hints = dict(report["hints"])
        stored = dict(model.geometry.get("translations") or {})
        self.translations = {}
        for name, invariant in sorted(self.hints.get("translations", {}).items()):
            p = _inverse(stored[name])
            if invariant and p != list(range(self.n_sites)) and p not in self.translations.values():
                self.translations[name] = p
        self.symmetry = Symmetry(spatial=list(self.translations.values()) or None)
        self.provenance = {
            "format": "spin_model/1",
            "model_hash": self.hash,
            "name": self.name,
            "energy_unit": self.energy_unit,
            "n_sites": self.n_sites,
            "spin_model_version": reader_version,
            "spin_model_commit": reader_commit,
            "qed_version": _core.__version__,
        }
        self.H = self.builder().to_operator()
        if not self.H.is_hermitian():
            raise InvalidRequest(
                "from_spin_model: H is not Hermitian in QED_Spin's own check, though the reader passed it; "
                "a coefficient differs from the conjugate of its adjoint's by more than rounding"
            )

    def builder(self) -> HamiltonianBuilder:
        """A new :class:`qed.input.HamiltonianBuilder` holding the file's H: one product per canonical
        term of the reader (``add_product``), and the constant as the identity on site 0."""
        b = HamiltonianBuilder(self.n_sites)
        for ops, sites, c in self._terms:
            b.add_product(ops, sites, c)
        if self.constant != 0.0:
            b.add_product("I", (0,), self.constant)
        return b

    @property
    def num_terms(self) -> int:
        """The number of canonical terms (the constant not counted)."""
        return len(self._terms)

    def record(self, result: Any) -> Any:
        """Attach ``provenance`` to ``result`` as ``result.model`` (a copy) and return ``result``."""
        try:
            result.model = dict(self.provenance)
        except AttributeError:
            raise InvalidRequest(f"SpinModel.record: cannot attach the model to a {type(result).__name__}") from None
        return result

    def run(self, verb, *args, **kwargs) -> Any:
        """``verb(self.H, *args, **kwargs)`` for any verb of qed (``qed.eigs``, ``qed.thermal``, ...),
        with ``sym=self.symmetry`` unless ``sym`` is given; the result goes through :meth:`record`."""
        if "sym" not in kwargs and "sym" in inspect.signature(verb).parameters:
            kwargs["sym"] = self.symmetry
        return self.record(verb(self.H, *args, **kwargs))

    def __repr__(self) -> str:
        return (
            f"SpinModel(name={self.name!r}, n_sites={self.n_sites}, terms={self.num_terms}, "
            f"hash={self.hash[:12]}..., translations={sorted(self.translations)}, "
            f"U1:Sz={self.hints.get('U1:Sz')}, SU2={self.hints.get('SU2')})"
        )


def from_spin_model(source, cluster: Optional[dict] = None) -> SpinModel:
    """Read a ``spin_model/1`` model file into a :class:`SpinModel` (docs/model_file.md).

    ``source``: a path, a JSON string, a dict, or an expanded ``spin_model.Model``. ``cluster``
    replaces the cluster of a lattice-form file (for example ``{"L": [4, 4], "bc": "periodic"}``).
    The reference reader (the ``spin_model`` package) expands and checks the file; a document it
    refuses (an unknown key, a bad index or S, a non-Hermitian H) raises
    :class:`qed.errors.InvalidRequest` with its reason. A model QED_Spin cannot diagonalise (a
    spin other than 1/2 on any site, 64 sites or more, an infinite cluster) raises
    :class:`qed.errors.Unsupported` with the reason. No term is dropped: every canonical term of
    the reader goes into H.
    """
    sm, model, report = _load(source, cluster)
    _refuse_unsupported(model)
    return SpinModel(model, report, str(sm.__version__), str(sm.commit()))


def _load(source, cluster: Optional[dict]) -> tuple:
    """``(spin_model, model, report)``: the reader, the expanded and checked ``spin_model.Model`` and
    its checks, or InvalidRequest with the reader's reason (shared by :func:`qed.support`)."""
    sm = _reader()
    try:
        if isinstance(source, sm.Model):
            if cluster is not None:
                raise InvalidRequest(
                    "from_spin_model: 'cluster' applies to a lattice-form document, not to an expanded spin_model.Model"
                )
            model = source
        else:
            model = sm.load(source, cluster)
        report = sm.check(model)
    except sm.ModelError as e:
        raise InvalidRequest(f"from_spin_model: the model file is refused by its reader: {e}") from e
    return sm, model, report
