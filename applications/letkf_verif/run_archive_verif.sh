#!/bin/bash
# Cron entry point; arguments are forwarded to archive_and_verify.py.
#
# After the experiment archives are retrieved and verified, the operational
# RTOFS nowcast files are pulled from HPSS by get_hpss_rtofs.py. That runs
# even if the first step failed, and the script exits non-zero if either did.
# RTOFS_OPTS adds options for get_hpss_rtofs.py (e.g. RTOFS_OPTS="--max-days 30").
set -euo pipefail
set +u
source /etc/profile.d/modules.sh
set -u
module purge
module use "$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../.." && pwd)/modulefiles"
module load EVA/ursa
APP=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)

rc=0
for arg in "$@"; do
    case "$arg" in
        -h|--help) exec python "$APP/archive_and_verify.py" "$@" ;;
    esac
done
python "$APP/archive_and_verify.py" "$@" || rc=$?

rtofs_rc=0
# shellcheck disable=SC2086  # RTOFS_OPTS is a word list on purpose
python "$APP/../display_diags/get_hpss_rtofs.py" ${RTOFS_OPTS:-} || rtofs_rc=$?

if [ "$rc" -ne 0 ]; then
    exit "$rc"
fi
exit "$rtofs_rc"
