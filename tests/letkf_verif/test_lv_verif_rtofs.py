"""Tests for the RTOFS nowcast as a gridded verification product, and for
rescoring a cached cycle when a product file turns up after it was cached.

Runs without scipy (as CI does): the KD-tree index is replaced by a stub
except in the one test that needs the real thing.
"""

import json
import os
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pytest
from netCDF4 import Dataset

import compute_cycle as CC
import lv_statespace
import lv_verif as V


def rtofs_cfg(path):
    return {'verification': {'products': {'rtofs': str(path)}}}


# --------------------------------------------------------------------------
# configuration and file location
# --------------------------------------------------------------------------

def test_rtofs_group_switches_on_all_four_in_product_order():
    got = V.configured({'verification': {'products': {
        'rtofs': '/data/rtofs', 'sst': '/data/ostia'}}})
    assert list(got) == ['sst', 'rtofs_ssh', 'rtofs_sss', 'rtofs_sst',
                         'rtofs_icec']
    assert got['rtofs_sst']['path'] == '/data/rtofs'
    assert got['rtofs_sst']['pattern'] == V.PRODUCTS['rtofs_sst']['pattern']


def test_a_product_named_on_its_own_overrides_its_group():
    got = V.configured({'verification': {'products': {
        'rtofs': '/data/rtofs', 'rtofs_ssh': {'path': '/elsewhere'}}}})
    assert got['rtofs_ssh']['path'] == '/elsewhere'
    assert got['rtofs_sss']['path'] == '/data/rtofs'


def test_a_group_without_a_path_switches_nothing_on():
    assert V.configured({'verification': {'products': {'rtofs': None}}}) == {}


@pytest.mark.parametrize('cycle,day,hour', [
    ('2026010100', '20260102', 'n000'),
    ('2026010118', '20260102', 'n018'),
    ('2026123106', '20270101', 'n006'),     # across the year end
])
def test_rtofs_file_is_in_the_next_days_directory(tmp_path, cycle, day, hour):
    """The archive written on day D holds the nowcast of D-1."""
    d = tmp_path / day
    d.mkdir()
    f = d / ('rtofs_glo_2ds_%s_prog.nc' % hour)
    f.write_bytes(b'')
    assert V.product_path(rtofs_cfg(tmp_path), 'rtofs_sst', cycle) == str(f)
    assert V.product_path(rtofs_cfg(tmp_path), 'rtofs_ssh', cycle) is None


def test_short_label():
    assert V.short_label('rtofs_sst') == 'RTOFS SST'
    assert V.short_label('adt') == 'ADT'


# --------------------------------------------------------------------------
# binning onto the model grid
# --------------------------------------------------------------------------

def grid2x2():
    lat, lon = np.meshgrid([0.0, 1.0], [10.0, 11.0], indexing='ij')
    return SimpleNamespace(lat=lat, lon=lon, shape=(2, 2),
                           mask=np.ones((2, 2), bool))


def test_bin_mean_averages_within_a_cell_and_skips_the_unmapped():
    g = grid2x2()
    index = np.array([0, 0, 3, -1, 3])
    vals = np.array([1.0, 3.0, 5.0, 100.0, np.nan])
    mean, cnt = V._bin_mean(g, index, vals)
    assert mean[0, 0] == 2.0 and cnt[0, 0] == 2
    assert mean[1, 1] == 5.0 and cnt[1, 1] == 1      # NaN not counted
    assert np.isnan(mean[0, 1]) and cnt[0, 1] == 0


def write_rtofs(path, cycle, var, values, lat, lon, mt=None):
    valid = datetime.strptime(cycle, '%Y%m%d%H')
    if mt is None:
        mt = (valid - datetime(1900, 12, 31)).total_seconds() / 86400.0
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


@pytest.fixture
def rtofs_day(tmp_path, monkeypatch):
    """A 2x4 RTOFS grid whose point pairs fall in the 2x2 model cells, with
    the stub index saying so, and the nowcast of 2026-01-01 12Z."""
    lat = np.array([[0, 0, 0, 0], [1, 1, 1, 1]], 'f4')
    lon = np.array([[10, 10, 11, 11], [10, 10, 11, 11]], 'f4')
    index = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    monkeypatch.setattr(V, '_curvilinear_index', lambda g, la, lo: index)
    d = tmp_path / '20260102'
    d.mkdir()
    sst = np.array([[10, 12, 20, np.nan], [-1.8, -1.8, 5, 7]], 'f8')
    ice = np.array([[0, 0, 0, 0], [0.9, 0.9, 0.1, 0.0]], 'f8')
    write_rtofs(d / 'rtofs_glo_2ds_n012_prog.nc', '2026010112', 'sst',
                sst, lat, lon)
    # as in the real archive: the ice file never sets its own time
    write_rtofs(d / 'rtofs_glo_2ds_n012_ice.nc', '2026010112',
                'ice_coverage', ice, lat, lon, mt=0.0)
    return tmp_path


def test_rtofs_sst_is_binned_and_screened_for_ice(rtofs_day):
    path = V.product_path(rtofs_cfg(rtofs_day), 'rtofs_sst', '2026010112')
    val, err, keep = V.load_product(grid2x2(), path, V.PRODUCTS['rtofs_sst'],
                                    '2026010112')
    assert err is None
    np.testing.assert_allclose(val, [[11.0, 20.0], [-1.8, 6.0]])
    # the cell under 0.9 ice is dropped from the SST score
    assert keep.tolist() == [[True, True], [False, True]]


def test_rtofs_ice_keeps_open_water(rtofs_day):
    path = V.product_path(rtofs_cfg(rtofs_day), 'rtofs_icec', '2026010112')
    val, _err, keep = V.load_product(grid2x2(), path,
                                     V.PRODUCTS['rtofs_icec'], '2026010112')
    np.testing.assert_allclose(val, [[0.0, 0.0], [0.9, 0.05]])
    assert keep.all()


def test_an_ice_file_without_a_time_takes_its_prog_files(rtofs_day):
    path = V.product_path(rtofs_cfg(rtofs_day), 'rtofs_icec', '2026010112')
    with pytest.raises(V.ProductTimeError, match='valid at 2026010112'):
        V.load_product(grid2x2(), path, V.PRODUCTS['rtofs_icec'],
                       '2026010118')
    os.remove(V._prog_sibling(path))
    with pytest.raises(V.ProductTimeError, match='no valid time of its own'):
        V.load_product(grid2x2(), path, V.PRODUCTS['rtofs_icec'],
                       '2026010112')


def test_a_file_valid_at_another_time_is_refused(rtofs_day):
    path = V.product_path(rtofs_cfg(rtofs_day), 'rtofs_sst', '2026010112')
    with pytest.raises(V.ProductTimeError):
        V.load_product(grid2x2(), path, V.PRODUCTS['rtofs_sst'], '2026010200')


def test_curvilinear_index_finds_the_nearest_cell_across_the_dateline():
    pytest.importorskip('scipy')
    lat, lon = np.meshgrid([-10.0, 0.0, 10.0], [-170.0, 0.0, 179.0],
                           indexing='ij')
    g = SimpleNamespace(lat=lat, lon=lon, shape=lat.shape)
    V._INDEX.clear()
    idx = V._curvilinear_index(
        g, np.array([[0.2, 9.0, 0.0]]),
        # 539 is 179E written as RTOFS writes some longitudes, past 360;
        # 170 is 11 deg from 179E and 170 from 0, so it is not in range
        np.array([[-181.0, 539.0, 170.0]]))
    assert idx.tolist() == [5, 8, -1]


# --------------------------------------------------------------------------
# rescoring a cached cycle
# --------------------------------------------------------------------------

def cached_cfg(tmp_path, products):
    cache = tmp_path / 'cache'
    cache.mkdir(exist_ok=True)
    return {'cache': str(cache), 'caches': [str(cache)],
            'experiments': [SimpleNamespace(name='exp', label='exp',
                                            kind='var')],
            'verification': {'products': products}, 'map_stride': 1}


def write_cache(cfg, cycle, verif):
    with open(os.path.join(cfg['cache'], '%s.json' % cycle), 'w') as f:
        json.dump({'cycle': cycle, 'map_stride': 1, 'obs': {},
                   'experiments': {'exp': {}},
                   'state': {'exp': {'ocean': {'verif': verif}}}}, f)
    np.savez(os.path.join(cfg['cache'], '%s_maps.npz' % cycle),
             **{'exp/ocean/verif/sst_bkg_k0': np.zeros(2),
                'exp/ocean/verif/rtofs_sst_bkg_k0': np.full(2, 9.0),
                'exp/ocean/bkg/Temp_k0': np.ones(2)})


def test_old_cycle_is_stale_only_for_a_product_whose_file_now_exists(
        tmp_path, monkeypatch):
    cfg = cached_cfg(tmp_path, {'sst': '/o', 'adt': '/a', 'rtofs': '/r'})
    write_cache(cfg, '2026010112', {'sst': {'file': 'ostia.nc'}})
    have = {'sst', 'rtofs_sst'}
    monkeypatch.setattr(V, 'product_path',
                        lambda c, p, cy: 'x' if p in have else None)
    assert CC.verif_stale(cfg, '2026010112') == ['exp']
    # the record inferred from the cache was written, and says sst was done
    rec = json.load(open(os.path.join(cfg['cache'], '2026010112_verif.json')))
    assert rec == {'exp': {'sst': 'ostia.nc'}}
    have = {'sst'}
    assert CC.verif_stale(cfg, '2026010112') == []


def test_refresh_rescores_and_keeps_what_it_could_not(tmp_path, monkeypatch):
    cfg = cached_cfg(tmp_path, {'sst': '/o', 'rtofs': '/r'})
    write_cache(cfg, '2026010112', {'sst': {'file': 'ostia.nc', 'n': 1}})
    monkeypatch.setattr(lv_statespace, 'verification', lambda *a, **k: (
        {'rtofs_sst': {'file': 'n012_prog.nc', 'n': 2}},
        {'ocean/verif/rtofs_sst_bkg_k0': np.full(2, 7.0)},
        {'sst': None, 'rtofs_sst': 'n012_prog.nc', 'rtofs_ssh': None,
         'rtofs_sss': None, 'rtofs_icec': ''}))
    grid = SimpleNamespace(regions=lambda cfg: {})
    done = CC.refresh_verif(cfg, '2026010112', grid, ['exp'], verbose=False)
    assert done == {'exp': ['rtofs_sst']}
    data = json.load(open(os.path.join(cfg['cache'], '2026010112.json')))
    verif = data['state']['exp']['ocean']['verif']
    assert verif['sst'] == {'file': 'ostia.nc', 'n': 1}     # kept
    assert verif['rtofs_sst']['n'] == 2
    with np.load(os.path.join(cfg['cache'], '2026010112_maps.npz')) as z:
        assert z['exp/ocean/verif/rtofs_sst_bkg_k0'].tolist() == [7.0, 7.0]
        assert z['exp/ocean/verif/sst_bkg_k0'].tolist() == [0.0, 0.0]
        assert 'exp/ocean/bkg/Temp_k0' in z.files
    rec = json.load(open(os.path.join(cfg['cache'], '2026010112_verif.json')))
    # sst was not rescored, but its old scores name their file: not stale
    assert rec['exp']['sst'] == 'ostia.nc'
    assert rec['exp']['rtofs_ssh'] is None


def test_verif_map_key():
    assert CC._verif_map_key('exp', 'exp/ocean/verif/rtofs_sst_ana_diff_k0') \
        == 'rtofs_sst'
    assert CC._verif_map_key('exp', 'exp/ice/verif/icec_obs_k0') == 'icec'
    assert CC._verif_map_key('exp', 'other/ocean/verif/sst_obs_k0') is None
    assert CC._verif_map_key('exp', 'exp/ocean/bkg/Temp_k0') is None


def test_rejoin_takes_state_from_the_sources_not_the_old_page_copy(
        tmp_path, monkeypatch):
    """The page cache's own copy of an experiment's state used to shadow the
    per-experiment cache for good, so a rescored cycle never reached the
    page."""
    page, src = tmp_path / 'page', tmp_path / 'src'
    page.mkdir()
    src.mkdir()
    for d, tag in ((page, 'old'), (src, 'new')):
        with open(d / '2026010112.json', 'w') as f:
            json.dump({'cycle': '2026010112', 'obs': {},
                       'experiments': {'exp': {}},
                       'state': {'exp': {'tag': tag}}}, f)
    os.utime(page / '2026010112.json', (1, 1))
    cfg = {'cache': str(page), 'caches': [str(page), str(src)],
           'experiments': [SimpleNamespace(name='exp', label='exp',
                                           kind='var')]}
    monkeypatch.setattr(CC, 'observation_block',
                        lambda *a, **k: ({'t': {}}, [], {}))
    monkeypatch.setattr(CC, 'write_obsbins', lambda *a, **k: None)
    status, _ = CC.rejoin_one(cfg, '2026010112', None, verbose=False)
    assert status == 'ok'
    data = json.load(open(page / '2026010112.json'))
    assert data['state']['exp']['tag'] == 'new'
