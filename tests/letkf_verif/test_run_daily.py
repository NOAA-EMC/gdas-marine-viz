"""run_daily.sh's success check: the job must exit 0 and leave a fresh
page/letkf_verification.complete, which build_report.py writes only once every
page (and the tarball, unless --tar none) is written.

Runs the real script with stand-ins for sbatch, the venv and newest_cycle.py.
Needs bash, flock and GNU stat, as on HPC and in CI; skipped elsewhere.
"""

import os
import shutil
import subprocess

import pytest

APP = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), 'applications', 'letkf_verif')


def _gnu_stat():
    try:
        return subprocess.run(['stat', '-c', '%Y', '/'], capture_output=True).returncode == 0
    except OSError:
        return False


pytestmark = pytest.mark.skipif(
    not (shutil.which('bash') and shutil.which('flock') and _gnu_stat()),
    reason='needs bash, flock and GNU stat')

# The job: write the report page, the tarball unless WRITE_TAR=0 and the
# completion marker unless WRITE_DONE=0 into the --chdir directory, then
# exit JOB_RC.
FAKE_SBATCH = """#!/bin/bash
for a in "$@"; do case $a in --chdir=*) out=${a#--chdir=} ;; esac; done
mkdir -p "$out/page"
echo page > "$out/page/letkf_verification.html"
[ "${WRITE_TAR:-1}" = 1 ] && echo tar > "$out/page/letkf_verification.tar"
[ "${WRITE_DONE:-1}" = 1 ] && echo done > "$out/page/letkf_verification.complete"
echo 4242
exit "${JOB_RC:-0}"
"""


def run_daily(tmp_path, write_tar=True, write_done=True, job_rc=0):
    app = tmp_path / 'app'
    if not app.exists():
        app.mkdir()
        shutil.copy(os.path.join(APP, 'run_daily.sh'), app)
        (app / 'newest_cycle.py').write_text('print("2026010100")\n')
        (tmp_path / 'venv' / 'bin').mkdir(parents=True)
        (tmp_path / 'venv' / 'bin' / 'activate').write_text('')
        sbatch = tmp_path / 'sbatch'
        sbatch.write_text(FAKE_SBATCH)
        sbatch.chmod(0o755)
        (tmp_path / 'cfg').mkdir()
        (tmp_path / 'cfg' / 'experiments.yaml').write_text('cycles:\n  stop: 2026010100\n')
    env = dict(os.environ, VENV=str(tmp_path / 'venv'), SBATCH_CMD=str(tmp_path / 'sbatch'),
               RSYNC_HOOK='touch %s' % (tmp_path / 'hooked'),
               WRITE_TAR='1' if write_tar else '0', WRITE_DONE='1' if write_done else '0',
               JOB_RC=str(job_rc))
    cfg = tmp_path / 'cfg'
    result = subprocess.run(['bash', str(app / 'run_daily.sh'), str(cfg / 'experiments.yaml')],
                            env=env, capture_output=True, text=True)
    daily = cfg / 'daily'
    return (result.returncode, (daily / 'LAST_SUCCESS').exists(),
            (daily / 'LAST_FAILURE').read_text() if (daily / 'LAST_FAILURE').exists() else '',
            result.stdout)


def test_complete_report_with_tarball_is_success(tmp_path):
    rc, success, _, out = run_daily(tmp_path)
    assert (rc, success) == (0, True), out
    assert 'page and tarball refreshed' in out
    assert (tmp_path / 'hooked').exists()


def test_complete_report_without_tarball_is_success(tmp_path):
    """--tar none: no tarball, but the marker says every page was written."""
    rc, success, _, out = run_daily(tmp_path, write_tar=False)
    assert (rc, success) == (0, True), out
    assert 'page refreshed (no tarball written)' in out
    assert (tmp_path / 'hooked').exists()


@pytest.mark.parametrize('write_tar', [True, False])
def test_incomplete_report_is_not_published(tmp_path, write_tar):
    """A fresh main page (or tarball) is not enough: a later page may have
    failed, and run_verif.sh still exits 0 after a failed report."""
    rc, success, failure, _ = run_daily(tmp_path, write_tar=write_tar, write_done=False)
    assert (rc, success) == (1, False)
    assert 'exit=0 report_complete=0' in failure
    assert not (tmp_path / 'hooked').exists()


def test_failed_job_is_a_failure(tmp_path):
    rc, success, failure, _ = run_daily(tmp_path, job_rc=1)
    assert (rc, success) == (1, False)
    assert 'exit=1 report_complete=1' in failure
