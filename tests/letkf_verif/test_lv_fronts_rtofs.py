"""Tests for putting the RTOFS nowcast on a frontal box's working grid
(lv_fronts.RtofsSurface), which the frontal figures draw beside the
experiments.

lv_fronts needs scipy (its KD-tree and interpolators), which CI does not
install, so the whole module is skipped there.
"""

from datetime import datetime, timedelta

import numpy as np
import pytest
from netCDF4 import Dataset

LF = pytest.importorskip('lv_fronts')       # imports scipy
import lv_verif as V  # noqa: E402

CYCLE = '2026010100'
STEP = 1.0 / 12                              # RTOFS spacing, degrees


def write_rtofs(path, var, values, lat, lon, valid=CYCLE):
    """One RTOFS 2-D file: MT in days since 1900-12-31, values masked where
    NaN, as the archive stores land."""
    mt = (datetime.strptime(valid, '%Y%m%d%H')
          - datetime(1900, 12, 31)).total_seconds() / 86400.0
    with Dataset(path, 'w') as ds:
        ds.createDimension('MT', 1)
        ds.createDimension('Y', lat.shape[0])
        ds.createDimension('X', lat.shape[1])
        ds.createVariable('MT', 'f8', ('MT',))[:] = [mt]
        ds.createVariable('Latitude', 'f4', ('Y', 'X'))[:] = lat
        ds.createVariable('Longitude', 'f4', ('Y', 'X'))[:] = lon
        v = ds.createVariable(var, 'f4', ('MT', 'Y', 'X'),
                              fill_value=np.float32(1.2676506e+30))
        v[:] = np.ma.masked_invalid(values[None])


def write_day(root, lat, lon, ssh, sst, cycle=CYCLE, valid=None):
    """The diag (ssh) and prog (sst) files of `cycle`'s nowcast, in the next
    day's directory as the archive keeps them."""
    day = (datetime.strptime(cycle[:8], '%Y%m%d')
           + timedelta(days=1)).strftime('%Y%m%d')
    d = root / day
    d.mkdir(exist_ok=True)
    hour = 'n0%s' % cycle[8:10]
    write_rtofs(d / ('rtofs_glo_2ds_%s_diag.nc' % hour), 'ssh', ssh, lat, lon,
                valid or cycle)
    write_rtofs(d / ('rtofs_glo_2ds_%s_prog.nc' % hour), 'sst', sst, lat, lon,
                valid or cycle)


def cfg_for(root):
    return {'verification': {'products': {'rtofs': str(root)}}}


def rotated_grid(lat0=40.0, lon0=-50.0, half=4.0, angle_deg=30.0):
    """An RTOFS-spaced grid turned by `angle_deg`: neither its rows nor its
    columns are lines of constant latitude or longitude, as north of ~47N in
    the real tripolar grid. Longitudes are stored the RTOFS way, east of 74E
    (so -50 is 310)."""
    s = np.arange(-half, half + 1e-9, STEP)
    y, x = np.meshgrid(s, s, indexing='ij')
    a = np.deg2rad(angle_deg)
    lat = lat0 + y * np.cos(a) - x * np.sin(a)
    lon = lon0 + (x * np.cos(a) + y * np.sin(a)) / np.cos(np.deg2rad(lat0))
    return lat, lon


def smooth_fields(lat, lon):
    """SSH and SST that vary linearly in both directions, so any error is
    the regridding's own."""
    return 0.05 * (lat - 40) + 0.03 * (lon + 50), 20.0 - 0.5 * (lat - 40)


def box(lat0=38.0, lat1=42.0, lon0=-52.0, lon1=-48.0):
    return (np.arange(lat0, lat1 + 1e-9, LF.GRID_STEP_DEG),
            np.arange(lon0, lon1 + 1e-9, LF.GRID_STEP_DEG))


# --------------------------------------------------------------------------
# which nowcast, if any
# --------------------------------------------------------------------------

def test_rtofs_is_drawn_only_at_00z_and_only_with_both_files(tmp_path):
    lat, lon = rotated_grid(half=1.0)
    ssh, sst = smooth_fields(lat, lon)
    write_day(tmp_path, lat, lon, ssh, sst)
    write_day(tmp_path, lat, lon, ssh, sst, cycle='2026010106')
    cfg = cfg_for(tmp_path)
    assert LF.rtofs_paths(cfg, CYCLE) == (
        str(tmp_path / '20260102' / 'rtofs_glo_2ds_n000_diag.nc'),
        str(tmp_path / '20260102' / 'rtofs_glo_2ds_n000_prog.nc'))
    # on disk, but 06Z is the nowcast's drift, not its analysis
    assert LF.rtofs_paths(cfg, '2026010106') is None
    # not configured
    assert LF.rtofs_paths({'verification': {'products': {}}}, CYCLE) is None
    # SSH without SST: the strong-current panels would have RTOFS and the
    # SST panel not, so neither does
    (tmp_path / '20260102' / 'rtofs_glo_2ds_n000_prog.nc').unlink()
    assert LF.rtofs_paths(cfg, CYCLE) is None


def test_a_file_valid_at_another_time_is_left_out(tmp_path, capsys):
    lat, lon = rotated_grid(half=1.0)
    ssh, sst = smooth_fields(lat, lon)
    write_day(tmp_path, lat, lon, ssh, sst, valid='2026010106')
    assert LF.rtofs_surface(cfg_for(tmp_path), CYCLE) is None
    assert 'not at the cycle' in capsys.readouterr().out


# --------------------------------------------------------------------------
# onto the working grid
# --------------------------------------------------------------------------

def test_a_smooth_field_is_recovered_on_a_rotated_grid(tmp_path, monkeypatch):
    # several chunks, the last one short, so their seams are covered too
    monkeypatch.setattr(LF, 'RTOFS_CHUNK', 100)
    lat, lon = rotated_grid()
    # really not separable, and in RTOFS's longitude convention
    assert np.ptp(lat[0]) > 1 and np.ptp(lon[:, 0]) > 1
    ssh, sst = smooth_fields(lat, lon)
    write_day(tmp_path, lat, lon + 360.0, ssh, sst)
    surface = LF.rtofs_surface(cfg_for(tmp_path), CYCLE)
    tlat, tlon = box()
    out = surface.on_box(tlat, tlon)
    lat2, lon2 = np.meshgrid(tlat, tlon, indexing='ij')
    want_ssh, want_sst = smooth_fields(lat2, lon2)
    assert np.isfinite(out['ssh']).all() and np.isfinite(out['sst']).all()
    # a plane is fitted, so a linear field comes back exactly (to the
    # file's float32 coordinates); an inverse-distance mean of the same
    # neighbours was off by up to 2 mm
    np.testing.assert_allclose(out['ssh'], want_ssh, atol=1e-5)
    np.testing.assert_allclose(out['sst'], want_sst, atol=1e-4)
    # and so is its geostrophic speed, which the strong-current mask is
    # drawn from unsmoothed: the inverse-distance mean put up to 16% of
    # speckle into it
    want = np.hypot(*LF.geostrophic(want_ssh, tlat, tlon))
    got = np.hypot(*LF.geostrophic(out['ssh'], tlat, tlon))
    np.testing.assert_allclose(got, want, rtol=1e-3)


def test_land_stays_land_and_the_coast_keeps_its_ocean(tmp_path):
    lat, lon = rotated_grid(angle_deg=0.0)
    ssh, sst = smooth_fields(lat, lon)
    land = lon < -50.0
    ssh[land] = sst[land] = np.nan
    write_day(tmp_path, lat, lon, ssh, sst)
    tlat, tlon = box()
    out = LF.rtofs_surface(cfg_for(tmp_path), CYCLE).on_box(tlat, tlon)
    lat2, lon2 = np.meshgrid(tlat, tlon, indexing='ij')
    # well inland: nothing within reach
    inland = lon2 < -50.0 - 2 * LF.RTOFS_REACH_DEG
    assert np.isnan(out['ssh'][inland]).all()
    assert np.isnan(out['sst'][inland]).all()
    # every ocean cell, the ones on the coast included, has a value, and it
    # is the ocean's: land neither leaks in nor pulls the coast down
    sea = lon2 >= -50.0
    assert np.isfinite(out['ssh'][sea]).all()
    want_ssh, _ = smooth_fields(lat2, lon2)
    np.testing.assert_allclose(out['ssh'][sea], want_ssh[sea], atol=4e-3)


def test_neighbours_that_cannot_fix_a_plane_give_their_mean():
    """A one-point-wide channel lines its points up, and two points or none
    are not a plane either: the weighted mean then, never a wild
    extrapolation along the missing direction."""
    w = np.array([[1.0, 1.0, 2.0, 0.0],      # collinear (dy = 0)
                  [1.0, 1.0, 0.0, 0.0],      # two points
                  [0.0, 0.0, 0.0, 0.0],      # none
                  [1.0, 1.0, 1.0, 1.0]])     # a proper plane
    dx = np.array([[-1.0, 1.0, 2.0, 0.0],
                   [-1.0, 1.0, 0.0, 0.0],
                   [0.0, 0.0, 0.0, 0.0],
                   [-1.0, 1.0, 0.0, 0.0]])
    dy = np.array([[0.0, 0.0, 0.0, 0.0],
                   [0.0, 0.0, 0.0, 0.0],
                   [0.0, 0.0, 0.0, 0.0],
                   [0.0, 0.0, -1.0, 1.0]])
    v = np.array([[1.0, 3.0, 5.0, 0.0],
                  [1.0, 3.0, 0.0, 0.0],
                  [0.0, 0.0, 0.0, 0.0],
                  [4.0, 6.0, 2.0, 8.0]])     # 5 + dx + 3 dy
    out = LF._plane_at_centre(w, dx, dy, v)
    np.testing.assert_allclose(out[:2], [(1 + 3 + 10) / 4.0, 2.0])
    assert np.isnan(out[2])
    np.testing.assert_allclose(out[3], 5.0)


def test_a_cell_beyond_the_files_edge_is_empty(tmp_path):
    lat, lon = rotated_grid(half=1.0, angle_deg=0.0)
    ssh, sst = smooth_fields(lat, lon)
    write_day(tmp_path, lat, lon, ssh, sst)
    tlat, tlon = box(lat0=36.0, lat1=44.0)
    out = LF.rtofs_surface(cfg_for(tmp_path), CYCLE).on_box(tlat, tlon)
    far = np.abs(tlat - 40.0) > 1.0 + LF.RTOFS_REACH_DEG
    assert np.isnan(out['ssh'][far]).all()
    assert np.isfinite(out['ssh'][~far][:, np.abs(tlon + 50.0) < 1.0]).all()
