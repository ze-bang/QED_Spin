"""``python -m qed.support MODEL.json``: print QED_Spin's ``support/1`` answer for a model file.

``qed.support`` is the function :func:`qed._support.support` (docs/model_file.md); this module is
its command line: ``python -m qed.support MODEL.json [--max-memory-gb X] [--cluster JSON]``.
"""

import sys
import types

from ._support import main, support

__all__ = ["main", "support"]


class _CallableModule(types.ModuleType):
    """``import qed.support`` binds this module to the name ``qed.support``, which is also the
    function: calling the module calls the function, so both spellings keep working."""

    def __call__(self, *args, **kwargs):
        return support(*args, **kwargs)


sys.modules[__name__].__class__ = _CallableModule

if __name__ == "__main__":
    sys.exit(main())
