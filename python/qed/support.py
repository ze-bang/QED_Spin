"""``python -m qed.support MODEL.json``: print QED_Spin's ``support/1`` answer for a model file.

``qed.support`` is the function :func:`qed._support.support` (docs/model_file.md); this module is
its command line: ``python -m qed.support MODEL.json [--max-memory-gb X] [--cluster JSON]``. Its
output is the answer, so it is the one module of the package that writes to the console
(exempt from scripts/check_no_print.sh).
"""

import argparse
import json
import sys
import types
from typing import Optional

from ._support import support

__all__ = ["main", "support"]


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


class _CallableModule(types.ModuleType):
    """``import qed.support`` binds this module to the name ``qed.support``, which is also the
    function: calling the module calls the function, so both spellings keep working."""

    def __call__(self, *args, **kwargs):
        return support(*args, **kwargs)


sys.modules[__name__].__class__ = _CallableModule

if __name__ == "__main__":
    sys.exit(main())
