import fcntl
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[2]
DRIVER = ROOT / 'applications/letkf_verif/archive_and_verify.py'
sys.path.insert(0, str(ROOT / 'applications/display_diags'))
import get_hpss_arch  # noqa: E402


def write(path, text):
    path.write_text(text, encoding='utf-8')
    return path


def workflow(tmp_path):
    archive_root = tmp_path / 'archive'
    archive_root.mkdir()
    for name, last in [('one', '2024010112'), ('two', '2024010118')]:
        directory = archive_root / name
        directory.mkdir()
        write(directory / 'cycles.yaml', 'last_extracted_cycle: "%s"\n' % last)
    archive = write(tmp_path / 'archive.yaml', yaml.safe_dump({
        'local hpss root': str(archive_root),
        'experiments': [{'pslot': name} for name in ('one', 'two')],
    }))
    comparisons = []
    for name, experiments in [('first', ['one', 'two']), ('second', ['one'])]:
        directory = tmp_path / name
        directory.mkdir()
        roots = ''.join('  - name: %s\n    root: %s\n'
                        % (e, archive_root / e) for e in experiments)
        write(directory / 'experiments.yaml',
              'other:\n  stop: untouched\ncycles:\n  start: 2024010100\n'
              '  stop: "2024010106" # retain comment\n  step: 6\nexperiments:\n' + roots)
        write(directory / 'run_verif.sh', '')
        comparisons.append(directory)
    fake_archive = write(tmp_path / 'archive.py', 'print("archive complete")\n')
    fake_sbatch = write(tmp_path / 'sbatch',
                        '#!/bin/sh\nprintf "%s\\n" "$PWD $*" >> "$CALLS"\n'
                        'echo 12345\n')
    fake_sbatch.chmod(0o755)
    fake_squeue = write(tmp_path / 'squeue', '#!/bin/sh\nexit 0\n')
    fake_squeue.chmod(0o755)
    cycle_root = tmp_path / 'plots'
    for name in ('one', 'two'):
        run_dir = cycle_root / name / 'run'
        run_dir.mkdir(parents=True)
        write(run_dir / 'vrfy_config.yaml', yaml.safe_dump({
            'pslot': name, 'base_exp_path': str(archive_root / name),
            'vrfyout': str(cycle_root / name),
        }))
    fake_cycle = write(tmp_path / 'cycle.py',
                       'import os, pathlib, subprocess, sys\n'
                       'with open(os.environ["CYCLES"], "a") as f:\n'
                       '    print(pathlib.Path.cwd(), *sys.argv[1:], file=f)\n'
                       'code = int(os.environ.get("CYCLE_EXIT", "0"))\n'
                       'if code:\n'
                       '    sys.exit(code)\n'
                       'site = sys.argv[sys.argv.index("--site-script") + 1]\n'
                       'sys.exit(subprocess.call([sys.executable, site,\n'
                       '                          str(pathlib.Path.cwd().parent)]))\n')
    fake_site = write(tmp_path / 'site.py',
                      'import os, sys\n'
                      'with open(os.environ["SITES"], "a") as f:\n'
                      '    print(sys.argv[1], file=f)\n')
    args = [sys.executable, str(DRIVER), '--archive-config', str(archive),
            '--archive-script', str(fake_archive), '--sbatch', str(fake_sbatch),
            '--squeue', str(fake_squeue),
            '--cycle-root', str(cycle_root), '--cycle-script', str(fake_cycle),
            '--site-script', str(fake_site),
            '--lock', str(tmp_path / 'lock')]
    for directory in comparisons:
        args += ['--comparison', str(directory)]
    return args, comparisons, fake_archive


def run(args, tmp_path):
    env = os.environ.copy()
    env.update(CALLS=str(tmp_path / 'calls'), CYCLES=str(tmp_path / 'cycles'),
               SITES=str(tmp_path / 'sites'))
    env.pop('LETKF_VERIF_ROOT', None)
    return subprocess.run(args, text=True, capture_output=True, env=env)


def test_full_workflow_and_retry(tmp_path):
    args, comparisons, _ = workflow(tmp_path)
    result = run(args, tmp_path)
    assert result.returncode == 0, result.stderr
    for directory, expected in zip(comparisons, ['2024010118', '2024010112']):
        text = (directory / 'experiments.yaml').read_text()
        assert 'stop: untouched' in text
        assert 'stop: "%s" # retain comment' % expected in text
    calls = (tmp_path / 'calls').read_text().splitlines()
    assert len(calls) == 2
    for directory in comparisons:
        assert any(line.startswith('%s --parsable --job-name=archiveverif-' % directory)
                   and line.endswith(' run_verif.sh') for line in calls)
    assert '--wait' not in '\n'.join(calls)
    assert result.stdout.count('submitted job 12345') == 2
    # A previous failed build, or a lagging experiment, still gets a rerun.
    assert run(args, tmp_path).returncode == 0
    assert len((tmp_path / 'calls').read_text().splitlines()) == 4


def test_non_aligned_cycles_are_accepted(tmp_path):
    args, comparisons, _ = workflow(tmp_path)
    for directory in comparisons:
        config = directory / 'experiments.yaml'
        config.write_text(config.read_text().replace('step: 6', 'step: 24'))

    result = run(args, tmp_path)

    assert result.returncode == 0, result.stderr
    assert 'stop: "2024010118"' in (comparisons[0] / 'experiments.yaml').read_text()
    assert 'stop: "2024010112"' in (comparisons[1] / 'experiments.yaml').read_text()


def test_archive_failure_verifies_what_was_retrieved(tmp_path):
    """One experiment's archive is not ready: the rest goes ahead, and the
    exit status still says something failed."""
    args, comparisons, fake_archive = workflow(tmp_path)
    write(fake_archive, 'from pathlib import Path\n'
          'Path(%r).write_text("last_extracted_cycle: 2024010200\\n")\n'
          'raise SystemExit(1)\n' % str(tmp_path / 'archive/one/cycles.yaml'))
    result = run(args, tmp_path)
    assert result.returncode == 1
    assert 'Archive retrieval failed (exit 1' in result.stderr
    assert len((tmp_path / 'calls').read_text().splitlines()) == 2
    assert '2024010200' in (comparisons[0] / 'experiments.yaml').read_text()
    # the cycles that did arrive are plotted, and only those
    plots = (tmp_path / 'cycles').read_text().splitlines()
    assert len(plots) == 1
    assert '--after-cycle 2024010112 --through-cycle 2024010200' in plots[0]


def test_untracked_root_fails_only_that_comparison(tmp_path):
    args, comparisons, _ = workflow(tmp_path)
    config = comparisons[0] / 'experiments.yaml'
    config.write_text(config.read_text().replace('/archive/two', '/archive/missing'))
    result = run(args, tmp_path)
    assert result.returncode != 0
    assert 'not in the archive config' in result.stderr
    calls = (tmp_path / 'calls').read_text().splitlines()
    assert len(calls) == 1
    assert calls[0].startswith('%s --parsable ' % comparisons[1])


def test_submission_failure_continues_and_never_moves_stop_back(tmp_path):
    args, comparisons, _ = workflow(tmp_path)
    config = comparisons[0] / 'experiments.yaml'
    config.write_text(config.read_text().replace('2024010106', '2024010200'))
    sbatch = tmp_path / 'sbatch'
    write(sbatch, '#!/bin/sh\nprintf "%s\\n" "$PWD" >> "$CALLS"\n'
                  '[ "$(basename "$PWD")" != first ]\n')
    result = run(args, tmp_path)
    assert result.returncode != 0
    assert '2024010200' in config.read_text()
    assert sorted((tmp_path / 'calls').read_text().splitlines()) == sorted(
        str(d) for d in comparisons)


def test_submissions_run_concurrently(tmp_path):
    args, comparisons, _ = workflow(tmp_path)
    sbatch = tmp_path / 'sbatch'
    write(sbatch, '#!%s\n'
          'import os, pathlib, sys, time\n'
          'assert "SBATCH_WAIT" not in os.environ\n'
          'root = pathlib.Path(os.environ["CALLS"]).parent\n'
          '(root / pathlib.Path.cwd().name).with_suffix(".started").touch()\n'
          'deadline = time.monotonic() + 5\n'
          'while len(list(root.glob("*.started"))) < 2:\n'
          '    if time.monotonic() > deadline: sys.exit(1)\n'
          '    time.sleep(0.01)\n'
          'print("456")\n' % sys.executable)
    env = os.environ.copy()
    env.update(CALLS=str(tmp_path / 'calls'), SBATCH_WAIT='1',
               CYCLES=str(tmp_path / 'cycles'), SITES=str(tmp_path / 'sites'))
    env.pop('LETKF_VERIF_ROOT', None)
    result = subprocess.run(args, text=True, capture_output=True, env=env, timeout=10)
    assert result.returncode == 0, result.stderr
    assert result.stdout.count('submitted job 456') == len(comparisons)


def test_active_jobs_prevent_retrieval_and_resubmission(tmp_path):
    args, comparisons, fake_archive = workflow(tmp_path)
    write(fake_archive, 'raise SystemExit(1)\n')
    write(tmp_path / 'squeue', '#!/bin/sh\necho "123 archiveverif-test RUNNING"\n')
    result = run(args, tmp_path)
    assert result.returncode == 0
    assert 'still active' in result.stdout
    assert not (tmp_path / 'calls').exists()
    assert '2024010106' in (comparisons[0] / 'experiments.yaml').read_text()


def test_unselected_driver_job_prevents_retrieval(tmp_path):
    args, comparisons, fake_archive = workflow(tmp_path)
    write(fake_archive, 'raise SystemExit(1)\n')
    second_comparison = args.index('--comparison', args.index('--comparison') + 1)
    del args[second_comparison:second_comparison + 2]
    write(tmp_path / 'squeue', '#!/bin/sh\necho "123 archiveverif-other RUNNING"\n')
    result = run(args, tmp_path)
    assert result.returncode == 0
    assert 'archiveverif-other RUNNING' in result.stdout
    assert not (tmp_path / 'calls').exists()


def test_squeue_failure_prevents_retrieval(tmp_path):
    args, _, _ = workflow(tmp_path)
    write(tmp_path / 'squeue', '#!/bin/sh\necho unavailable >&2\nexit 1\n')
    result = run(args, tmp_path)
    assert result.returncode != 0
    assert 'unavailable' in result.stderr
    assert not (tmp_path / 'calls').exists()


def test_overlapping_run_does_not_retrieve_or_submit(tmp_path):
    args, _, fake_archive = workflow(tmp_path)
    write(fake_archive, 'raise SystemExit(1)\n')
    with (tmp_path / 'lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        result = run(args, tmp_path)
    assert result.returncode == 0
    assert 'skipping' in result.stdout
    assert not (tmp_path / 'calls').exists()


def test_failed_extraction_preserves_tracker(tmp_path, monkeypatch):
    tracker = write(tmp_path / 'cycles.yaml', "last_extracted_cycle: '2024010100'\n")
    listing = tmp_path / 'listing'

    def command(cmd, check, **kwargs):
        if cmd[0] == 'hsi':
            write(listing, '/archive/2024010106\n')
        else:
            raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(get_hpss_arch.subprocess, 'run', command)
    with pytest.raises(subprocess.CalledProcessError):
        get_hpss_arch.extract_last_dir('/archive', listing, tracker)
    assert yaml.safe_load(tracker.read_text())['last_extracted_cycle'] == '2024010100'


def test_htar_error_is_logged_and_other_experiments_go_on(tmp_path, monkeypatch, caplog):
    for name in ('late', 'fine'):
        (tmp_path / name).mkdir()
        write(tmp_path / name / 'cycles.yaml', "last_extracted_cycle: '2024010100'\n")
    config = write(tmp_path / 'archive.yaml', yaml.safe_dump({
        'local hpss root': str(tmp_path),
        'experiments': [{'pslot': n, 'HPSS root': '/hpss'} for n in ('late', 'fine')]}))

    def command(cmd, check, **kwargs):
        if cmd[0] == 'hsi':
            write(Path(cmd[2]), '/hpss/x/2024010106\n')
        elif '/late/' in cmd[2]:
            raise subprocess.CalledProcessError(
                72, cmd, output='ERROR: No such file: x.tar.idx\nHTAR: HTAR FAILED\n', stderr='')
        return subprocess.CompletedProcess(cmd, 0, stdout='', stderr='')

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(get_hpss_arch.subprocess, 'run', command)
    with pytest.raises(RuntimeError, match='failed for: late$'):
        get_hpss_arch.main(str(config))
    assert 'ERROR: No such file: x.tar.idx' in caplog.text
    last = {n: str(yaml.safe_load((tmp_path / n / 'cycles.yaml').read_text())
                   ['last_extracted_cycle']) for n in ('late', 'fine')}
    assert last == {'late': '2024010100', 'fine': '2024010106'}


# An excerpt of a real 'htar -tf' listing (gdasocean_analysis.tar, 2026010600)
HTAR_LISTING = """\
HTAR: -rw-rw-r--  user/da 4831489976 2026-11-25 02:58  gdas.20260106/00/analysis/ocean/gdas.t00z.mom6_increment.i006.nc
HTAR: -rw-rw-r--  user/da 4800000000 2026-11-25 02:58  gdas.20260106/00/analysis/ocean/gdas.t00z.jedi_analysis.a006.nc
HTAR: -rw-rw-r--  user/da 3800000000 2026-11-25 02:58  gdas.20260106/00/analysis/ocean/gdas.t00z.jedi_increment.i006.nc
HTAR: -rw-rw-r--  user/da 1979262976 2026-11-25 02:58  gdas.20260106/00/analysis/ice/20260105.210000.analysis.cice_model.res.nc
HTAR: -rw-rw-r--  user/da 174000000 2026-11-25 02:58  gdas.20260106/00/analysis/ice/gdas.t00z.jedi_analysis.a006.nc
HTAR: -rw-rw-r--  user/da 1185115479 2026-11-25 02:58  gdas.20260106/00/analysis/ocean/bmatrix/gdas.t00z.bkgerr_parametric_stddev.nc
HTAR: -rw-rw-r--  user/da 32967358 2026-11-25 02:58  gdas.20260106/00/analysis/ocean/diags/insitu_salt_profile_argo.nc
HTAR: -rw-rw-r--  user/da 12549454 2026-11-25 02:58  gdas.20260106/00/analysis/ocean/diags/rads_adt_sw.nc
HTAR: -rw-rw-r--  user/da 115473 2026-11-25 02:58  gdas.20260106/00/conf/var.yaml
HTAR: -rw-------  user/da 256 2026-11-25 02:58  /tmp/HTAR_CF_CHK_671128_1795578932
HTAR: HTAR SUCCESSFUL
"""


def test_only_used_members_are_extracted(monkeypatch, caplog):
    calls = []

    def command(cmd, check, **kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout=HTAR_LISTING, stderr='')

    monkeypatch.setattr(get_hpss_arch.subprocess, 'run', command)
    tarpath = '/archive/2026010600/gdasocean_analysis.tar'
    get_hpss_arch.extract_tarfile(
        tarpath, get_hpss_arch.CYCLE_TARFILES['gdasocean_analysis.tar'], 'test')

    assert calls[0] == ['htar', '-tf', tarpath]
    assert calls[1][:3] == ['htar', '-xf', tarpath]
    assert calls[1][3:] == [
        'gdas.20260106/00/analysis/ocean/gdas.t00z.mom6_increment.i006.nc',
        'gdas.20260106/00/analysis/ocean/gdas.t00z.jedi_analysis.a006.nc',
        'gdas.20260106/00/analysis/ocean/gdas.t00z.jedi_increment.i006.nc',
        'gdas.20260106/00/analysis/ice/gdas.t00z.jedi_analysis.a006.nc',
        'gdas.20260106/00/analysis/ocean/bmatrix/gdas.t00z.bkgerr_parametric_stddev.nc',
        'gdas.20260106/00/analysis/ocean/diags/insitu_salt_profile_argo.nc',
        'gdas.20260106/00/analysis/ocean/diags/rads_adt_sw.nc',
    ]
    # files missing from this excerpt are reported, not fatal
    assert 'analysis/ice/*jedi_increment*.nc' in caplog.text


def test_tarball_with_no_used_members_is_not_extracted(monkeypatch):
    calls = []

    def command(cmd, check, **kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout=HTAR_LISTING, stderr='')

    monkeypatch.setattr(get_hpss_arch.subprocess, 'run', command)
    get_hpss_arch.extract_tarfile('/archive/x.tar', ['*/model/atmos/history/*sfc.f006.nc'])
    assert calls == [['htar', '-tf', '/archive/x.tar']]


@pytest.mark.parametrize('root', ['archive', '~/archive', '$ARCHIVE_ROOT'])
def test_archive_root_is_expanded_before_retrieval(tmp_path, monkeypatch, root):
    archive_root = tmp_path / 'archive'
    destination = archive_root / 'one'
    destination.mkdir(parents=True)
    config = write(tmp_path / 'archive.yaml', yaml.safe_dump({
        'local hpss root': root,
        'experiments': [{'pslot': 'one', 'HPSS root': '/hpss'}],
    }))
    retrieved = []
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.setenv('ARCHIVE_ROOT', str(archive_root))
    monkeypatch.setattr(get_hpss_arch, 'extract_last_dir',
                        lambda hpss_root, **kwargs: retrieved.append(
                            (Path.cwd(), hpss_root)))

    get_hpss_arch.main(str(config))

    assert retrieved == [(destination, '/hpss/one')]


def test_new_cycles_are_retried_and_gallery_follows_success(tmp_path):
    args, _, fake_archive = workflow(tmp_path)
    write(fake_archive, 'from pathlib import Path\n'
          'Path(%r).write_text("last_extracted_cycle: 2024010200\\n")\n'
          % str(tmp_path / 'archive/one/cycles.yaml'))
    env = os.environ.copy()
    env.update(CALLS=str(tmp_path / 'calls'), CYCLES=str(tmp_path / 'cycles'),
               SITES=str(tmp_path / 'sites'), CYCLE_EXIT='1')
    env.pop('LETKF_VERIF_ROOT', None)
    failed = subprocess.run(args, text=True, capture_output=True, env=env)
    assert failed.returncode != 0
    assert str(tmp_path / 'plots/one') not in (tmp_path / 'sites').read_text()
    calls = (tmp_path / 'cycles').read_text()
    assert '--after-cycle 2024010112 --through-cycle 2024010200 --wait' in calls
    assert '--sbatch %s' % (tmp_path / 'sbatch') in calls
    assert '--site-script %s' % (tmp_path / 'site.py') in calls
    env['CYCLE_EXIT'] = '0'
    success = subprocess.run(args, text=True, capture_output=True, env=env)
    assert success.returncode == 0, success.stderr
    assert len((tmp_path / 'cycles').read_text().splitlines()) == 2
    assert str(tmp_path / 'plots/one') in (tmp_path / 'sites').read_text()
    assert run(args, tmp_path).returncode == 0
    assert len((tmp_path / 'cycles').read_text().splitlines()) == 2


def test_missing_cycle_config_reports_failure_and_continues(tmp_path):
    args, _, _ = workflow(tmp_path)
    (tmp_path / 'plots/one/run/vrfy_config.yaml').unlink()
    result = run(args, tmp_path)
    assert result.returncode != 0
    assert 'one: cycle verification failed' in result.stderr
    assert str(tmp_path / 'plots/two') in (tmp_path / 'sites').read_text()


def test_partial_retrieval_and_failed_gallery_are_retried(tmp_path):
    args, _, fake_archive = workflow(tmp_path)
    write(fake_archive, 'from pathlib import Path\n'
          'Path(%r).write_text("last_extracted_cycle: 2024010200\\n")\n'
          'raise SystemExit(1)\n' % str(tmp_path / 'archive/one/cycles.yaml'))
    site = tmp_path / 'site.py'
    original_site = site.read_text()
    write(site, 'import sys\n'
          'sys.exit(1 if sys.argv[1].endswith("/one") else 0)\n')
    # plotted though another archive failed, but its gallery update failed
    assert run(args, tmp_path).returncode != 0
    write(fake_archive, 'print("archive complete")\n')
    assert len((tmp_path / 'cycles').read_text().splitlines()) == 1
    write(site, original_site)
    result = run(args, tmp_path)
    assert result.returncode == 0, result.stderr
    assert len((tmp_path / 'cycles').read_text().splitlines()) == 2
    assert str(tmp_path / 'plots/one') in (tmp_path / 'sites').read_text()
