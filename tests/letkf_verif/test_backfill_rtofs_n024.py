"""backfill_rtofs_n024.py: add n024 to day directories downloaded before
get_hpss_rtofs.py pulled it, with the same fake hsi/htar."""

import fcntl
import sys

from .test_get_hpss_rtofs import ROOT, fakes

sys.path.insert(0, str(ROOT / 'applications/display_diags'))
import backfill_rtofs_n024 as B  # noqa: E402

OLD = ['rtofs_glo_2ds_%s_%s.nc' % (n, k)
       for n in ('n000', 'n006', 'n012', 'n018') for k in ('diag', 'ice', 'prog')]


def old_days(dest, days):
    """Day directories as the old downloader left them."""
    for day in days:
        d = dest / day
        d.mkdir(parents=True)
        for name in OLD:
            (d / name).write_text('old')


def test_adds_n024_only_where_missing(tmp_path):
    dest = tmp_path / 'rtofs'
    old_days(dest, ['20260101', '20260102'])
    for name in B.N024:                       # already done
        (dest / '20260102' / name).write_text('x')
    args = fakes(tmp_path, ['20260101', '20260102'])
    assert B.main(args + ['--dest', str(dest)]) == 0
    calls = (tmp_path / 'htar.calls').read_text().splitlines()
    assert len(calls) == 1 and 'rtofs.20260101.nc.tar' in calls[0]
    assert sorted(c for c in calls[0].split() if c.startswith('./')) == \
        sorted('./' + n for n in B.N024)
    names = {p.name for p in (dest / '20260101').iterdir()}
    assert names == set(OLD) | set(B.N024)    # nothing else touched
    assert not list(dest.glob('.partial*'))
    # a second run has nothing to do
    (tmp_path / 'htar.calls').unlink()
    assert B.main(args + ['--dest', str(dest)]) == 0
    assert not (tmp_path / 'htar.calls').exists()


def test_a_failed_day_is_left_as_it_was(tmp_path):
    dest = tmp_path / 'rtofs'
    old_days(dest, ['20260101', '20260102'])
    args = fakes(tmp_path, ['20260101', '20260102'],
                 missing_member='rtofs_glo_2ds_n024_ice.nc')
    assert B.main(args + ['--dest', str(dest)]) == 1
    for day in ('20260101', '20260102'):
        assert {p.name for p in (dest / day).iterdir()} == set(OLD)
    assert not list(dest.glob('.partial*'))


def test_prune_intraday_and_days_gone_from_hpss(tmp_path, capsys):
    dest = tmp_path / 'rtofs'
    old_days(dest, ['20260101', '20260102'])
    args = fakes(tmp_path, ['20260102'])      # 20260101 has aged off HPSS
    assert B.main(args + ['--dest', str(dest), '--prune-intraday', '--dry-run']) == 0
    assert 'would free' in capsys.readouterr().out
    assert {p.name for p in (dest / '20260101').iterdir()} == set(OLD)
    assert B.main(args + ['--dest', str(dest), '--prune-intraday']) == 0
    keep = {n for n in OLD if '_n000_' in n}
    assert {p.name for p in (dest / '20260101').iterdir()} == keep
    assert {p.name for p in (dest / '20260102').iterdir()} == keep | set(B.N024)


def test_start_end_max_days(tmp_path):
    dest = tmp_path / 'rtofs'
    days = ['20260101', '20260102', '20260103', '20260104']
    old_days(dest, days)
    args = fakes(tmp_path, days)
    assert B.main(args + ['--dest', str(dest), '--start', '20260102',
                          '--max-days', '2']) == 0
    done = [d for d in days if not B.lacks_n024(dest / d)]
    assert done == ['20260102', '20260103']


def test_skips_while_the_download_holds_the_lock(tmp_path):
    dest = tmp_path / 'rtofs'
    old_days(dest, ['20260101'])
    args = fakes(tmp_path, ['20260101'])
    with (dest / '.get_hpss_rtofs.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert B.main(args + ['--dest', str(dest)]) == 0
    assert not (tmp_path / 'htar.calls').exists()
