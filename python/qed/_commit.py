"""The commit of a ``git archive`` of QED_Spin (frozen builds, release archives).

``git archive`` writes the commit into ``COMMIT`` (``.gitattributes``: ``export-subst``). In a git
checkout it stays unexpanded, and :func:`qed._support.commit` asks git instead.
"""

COMMIT = "$Format:%H$"
