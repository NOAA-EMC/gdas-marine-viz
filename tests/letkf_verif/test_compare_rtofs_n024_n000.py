"""compare_rtofs_n024_n000.py on a tiny synthetic RTOFS archive."""

import sys
from datetime import datetime

import numpy as np
from netCDF4 import Dataset

from .test_get_hpss_rtofs import ROOT

sys.path.insert(0, str(ROOT / 'applications/display_diags'))
import compare_rtofs_n024_n000 as C  # noqa: E402

LAT, LON = np.meshgrid(np.linspace(-60, 80, 8), np.linspace(-179, 179, 12),
                       indexing='ij')


def write(root, day, hour, valid, fields):
    """One day's prog/diag/ice files for one hour, fields {var: 2-D}."""
    mt = (datetime.strptime(valid, '%Y%m%d%H')
          - datetime(1900, 12, 31)).total_seconds() / 86400.0
    (root / day).mkdir(exist_ok=True)
    for kind, names in (('prog', ('sst', 'sss')), ('diag', ('ssh',)),
                        ('ice', ('ice_coverage',))):
        with Dataset(root / day / ('rtofs_glo_2ds_%s_%s.nc' % (hour, kind)),
                     'w') as ds:
            ds.createDimension('MT', 1)
            ds.createDimension('Y', LAT.shape[0])
            ds.createDimension('X', LAT.shape[1])
            ds.createVariable('MT', 'f8', ('MT',))[:] = [0.0 if kind == 'ice' else mt]
            ds.createVariable('Latitude', 'f4', ('Y', 'X'))[:] = LAT
            ds.createVariable('Longitude', 'f4', ('Y', 'X'))[:] = LON
            for n in names:
                v = ds.createVariable(n, 'f4', ('MT', 'Y', 'X'),
                                      fill_value=np.float32(1.2676506e+30))
                v[:] = np.ma.masked_invalid(fields[n][None])


def archive(root, increment):
    """D = 20260101: n000 (D-1 00Z) and n024 (D 00Z); D+1: n000 (D 00Z),
    which is n024 plus `increment`."""
    rng = np.random.default_rng(0)
    base = {n: rng.normal(size=LAT.shape) for n in ('sst', 'sss', 'ssh', 'ice_coverage')}
    base['sst'][0, 0] = np.nan                        # land
    day_before = {n: v + rng.normal(size=v.shape) for n, v in base.items()}
    write(root, '20260101', 'n000', '2025123100', day_before)
    write(root, '20260101', 'n024', '2026010100', base)
    write(root, '20260102', 'n000', '2026010100',
          {n: v + increment for n, v in base.items()})


def test_a_restart_shows_as_identical(tmp_path, capsys):
    archive(tmp_path, 0.0)
    out = C.compare_day(str(tmp_path), '20260101')
    assert out['sst']['identical'] == 1.0 and out['sst']['ratio'] == 0.0
    assert out['sst']['n'] == LAT.size - 1
    assert out['ssh']['day_rms'] > 0.5
    text = capsys.readouterr().out
    assert 'n024 2026010100, next n000 2026010100 -- same' in text


def test_an_increment_shows_and_maps_are_drawn(tmp_path, capsys):
    archive(tmp_path, 0.3)
    root = tmp_path / 'rtofs'
    root.mkdir()
    for d in ('20260101', '20260102'):
        (tmp_path / d).rename(root / d)
    assert C.candidate_days(str(root), 3) == ['20260101']
    rc = C.main(['--dir', str(root), '--maps', '1', '--out', str(tmp_path / 'maps'),
                 '--fields', 'sst,ice'])
    assert rc == 0
    pngs = sorted(p.name for p in (tmp_path / 'maps').iterdir())
    assert pngs == ['rtofs_n024_vs_n000_ice_20260101.png',
                    'rtofs_n024_vs_n000_sst_20260101.png']
    out = C.compare_day(str(root), '20260101', fields={'sst': C.FIELDS['sst']})
    assert abs(out['sst']['inc_rms'] - 0.3) < 1e-5
    assert abs(out['sst']['inc_mean'] - 0.3) < 1e-5
    assert out['sst']['identical'] == 0.0


def test_no_complete_day_is_reported(tmp_path, capsys):
    (tmp_path / '20260101').mkdir()
    assert C.main(['--dir', str(tmp_path), '--maps', '0']) == 1
    assert 'backfill_rtofs_n024.py' in capsys.readouterr().out
