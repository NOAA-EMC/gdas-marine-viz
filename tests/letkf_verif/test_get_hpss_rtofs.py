import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'applications/display_diags'))
import get_hpss_rtofs  # noqa: E402

HPSS = '/NCEPPROD/1year/hpssprod/runhistory'


def archive(day, version='2.5'):
    return '%s/rh%s/%s/%s/com_rtofs_v%s_rtofs.%s.nc.tar' % (
        HPSS, day[:4], day[:6], day, version, day)


def fakes(tmp_path, days, missing_member=None, fail_day=None):
    """Fake hsi (lists `days`) and htar (writes the requested members)."""
    listing = tmp_path / 'listing.txt'
    listing.write_text(''.join(archive(d) + '\n' for d in days))
    hsi = tmp_path / 'hsi'
    hsi.write_text(
        '#!/bin/sh\n'
        '# hsi -q -O FILE ls -1 PATTERN\n'
        'out=$3\n'
        'case "$6" in\n'
        '  *rh2026*) cp "%s" "$out" ;;\n'
        '  *) echo "*** Warning: No matching names located for $6" > "$out"; exit 64 ;;\n'
        'esac\n' % listing)
    htar = tmp_path / 'htar'
    htar.write_text(
        '#!/bin/sh\n'
        'echo "$*" >> "%s"\n'
        'case "$2" in *%s*) exit 72 ;; esac\n'
        'shift 2\n'
        'for m in "$@"; do\n'
        '  case "$m" in *%s) continue ;; esac\n'
        '  echo data > "$m"\n'
        'done\n' % (tmp_path / 'htar.calls', fail_day or 'NONE',
                    missing_member or 'NONE'))
    hsi.chmod(0o755)
    htar.chmod(0o755)
    return ['--hsi', str(hsi), '--htar', str(htar), '--hpss-root', HPSS]


def test_parse_listing_prefers_newest_version_and_checks_dates():
    lines = [archive('20260101', '2.5'), archive('20260101', '2.10'),
             archive('20260102'), 'junk',
             '%s/rh2026/202601/20260103/com_rtofs_v2.5_rtofs.20260104.nc.tar' % HPSS]
    found = get_hpss_rtofs.parse_listing(lines)
    assert found == {date(2026, 1, 1): archive('20260101', '2.10'),
                     date(2026, 1, 2): archive('20260102')}


def test_downloads_only_new_days(tmp_path):
    dest = tmp_path / 'rtofs'
    (dest / '20260101').mkdir(parents=True)
    args = fakes(tmp_path, ['20251231', '20260101', '20260102', '20260103'])
    rc = get_hpss_rtofs.main(args + ['--dest', str(dest), '--start', '20260101',
                                     '--end', '20271231'])
    assert rc == 0
    calls = (tmp_path / 'htar.calls').read_text().splitlines()
    assert len(calls) == 2
    assert 'rtofs.20260102.nc.tar' in calls[0]
    assert './rtofs_glo_2ds_n018_prog.nc' in calls[0]
    for day in ('20260102', '20260103'):
        names = sorted(p.name for p in (dest / day).iterdir())
        assert names == sorted(get_hpss_rtofs.members())
        assert len(names) == 12
    assert not list(dest.glob('.partial.*'))
    assert not (dest / '20251231').exists()

    # a second run finds nothing new
    (tmp_path / 'htar.calls').unlink()
    assert get_hpss_rtofs.main(args + ['--dest', str(dest), '--end', '20261231']) == 0
    assert not (tmp_path / 'htar.calls').exists()


def test_missing_member_leaves_day_for_retry(tmp_path):
    dest = tmp_path / 'rtofs'
    args = fakes(tmp_path, ['20260101', '20260102'],
                 missing_member='rtofs_glo_2ds_n012_ice.nc')
    rc = get_hpss_rtofs.main(args + ['--dest', str(dest), '--end', '20261231'])
    assert rc == 1
    assert not (dest / '20260101').exists()
    assert not list(dest.glob('.partial.*'))


def test_failed_day_does_not_stop_later_days(tmp_path):
    dest = tmp_path / 'rtofs'
    args = fakes(tmp_path, ['20260101', '20260102', '20260103'], fail_day='20260102')
    rc = get_hpss_rtofs.main(args + ['--dest', str(dest), '--end', '20261231'])
    assert rc == 1
    assert (dest / '20260101').is_dir()
    assert not (dest / '20260102').exists()
    assert (dest / '20260103').is_dir()


def test_max_days_and_dry_run(tmp_path, capsys):
    dest = tmp_path / 'rtofs'
    args = fakes(tmp_path, ['20260101', '20260102', '20260103'])
    base = args + ['--dest', str(dest), '--end', '20261231', '--max-days', '2']
    assert get_hpss_rtofs.main(base + ['--dry-run']) == 0
    out = capsys.readouterr().out
    assert '20260102 ' in out and '20260103 ' not in out
    assert not (tmp_path / 'htar.calls').exists()
    assert get_hpss_rtofs.main(base) == 0
    assert sorted(p.name for p in dest.iterdir() if not p.name.startswith('.')) == [
        '20260101', '20260102']
