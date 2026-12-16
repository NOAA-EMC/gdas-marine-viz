"""run_daily.sh's success check: the job must refresh the tarball or, when
BUILD_OPTS holds --tar none, the report page (it writes no tarball then).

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

# The job: write the report page, and the tarball unless WRITE_TAR=0, into
# the --chdir directory, then exit JOB_RC.
FAKE_SBATCH = """#!/bin/bash
for a in "$@"; do case $a in --chdir=*) out=${a#--chdir=} ;; esac; done
mkdir -p "$out/page"
echo page > "$out/page/letkf_verification.html"
[ "${WRITE_TAR:-1}" = 1 ] && echo tar > "$out/page/letkf_verification.tar"
echo 4242
exit "${JOB_RC:-0}"
"""


def run_daily(tmp_path, build_opts='', write_tar=True, job_rc=0):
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
               BUILD_OPTS=build_opts, RSYNC_HOOK='touch %s' % (tmp_path / 'hooked'),
               WRITE_TAR='1' if write_tar else '0', JOB_RC=str(job_rc))
    cfg = tmp_path / 'cfg'
    for stamp in ('LAST_SUCCESS', 'LAST_FAILURE'):
        if (cfg / 'daily' / stamp).exists():
            (cfg / 'daily' / stamp).unlink()
    result = subprocess.run(['bash', str(app / 'run_daily.sh'), str(cfg / 'experiments.yaml')],
                            env=env, capture_output=True, text=True)
    daily = cfg / 'daily'
    return (result.returncode, (daily / 'LAST_SUCCESS').exists(),
            (daily / 'LAST_FAILURE').read_text() if (daily / 'LAST_FAILURE').exists() else '',
            result.stdout)


def test_fresh_tarball_is_success(tmp_path):
    rc, success, _, out = run_daily(tmp_path)
    assert (rc, success) == (0, True), out
    assert 'page and tarball refreshed' in out
    assert (tmp_path / 'hooked').exists()


def test_no_tarball_is_failure_by_default(tmp_path):
    rc, success, failure, _ = run_daily(tmp_path, write_tar=False)
    assert (rc, success) == (1, False)
    assert 'tarball_refreshed=0' in failure
    assert not (tmp_path / 'hooked').exists()


@pytest.mark.parametrize('opts', ['--tar none', '--force --tar=none', '--tar full --tar none'])
def test_tar_none_needs_only_a_fresh_page(tmp_path, opts):
    rc, success, _, out = run_daily(tmp_path, build_opts=opts, write_tar=False)
    assert (rc, success) == (0, True), out
    assert 'page refreshed (no tarball: --tar none)' in out
    assert (tmp_path / 'hooked').exists()


def test_tar_none_still_fails_on_a_failed_job(tmp_path):
    rc, success, failure, _ = run_daily(tmp_path, build_opts='--tar none', write_tar=False, job_rc=1)
    assert (rc, success) == (1, False)
    assert 'exit=1 page_refreshed=1' in failure
