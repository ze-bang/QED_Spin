#!/bin/bash
# The shared code rules, checked by the separate tool code-checks: one owner per function, calls go
# down only, no leftovers of replaced names, the interface list, wrong input refused, no dead text,
# big files only shrink, no outputs or pasted copies (rules 1, 2, 4, 5, 7, 9, 10, 11). Today's counts
# are in checks/recorded.json and the interface in checks/interface.txt: a new violation, or a public
# name that is not in the list, fails. Clones of the other codes beside this checkout let rule 1 look
# across codes. Extra arguments go to the tool (e.g. --codes DIR, --all).
# The tool's path is QED_CODE_CHECKS, set in the personal site file like QED_VENV (scripts/env.sh).
# After an approved change of the interface or a clean-up: code-checks . --record --interface.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
site="${QED_SITE_ENV:-${HOME}/.config/qed/site.env}"
if [ -z "${QED_CODE_CHECKS:-}" ] && [ -f "${site}" ]; then
    set +u
    # shellcheck disable=SC1090  # the personal site file, outside the repository
    source "${site}"
    set -u
fi
if [ -z "${QED_CODE_CHECKS:-}" ]; then
    echo "code_checks: QED_CODE_CHECKS is not set. Set it to the code-checks command in your site file" \
         "(QED_SITE_ENV, default ~/.config/qed/site.env)." >&2
    exit 2
fi
exec "${QED_CODE_CHECKS}" . "$@"
