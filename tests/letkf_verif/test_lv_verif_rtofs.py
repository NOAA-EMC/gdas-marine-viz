"""Tests for scoring the RTOFS nowcast against the gridded products beside
the experiments, and for rescoring a cached cycle when a product file turns
up after it was cached.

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

def test_rtofs_is_not_a_product_but_is_scored_against_them():
    cfg = {'verification': {'products': {
        'rtofs': '/data/rtofs', 'sst': '/data/ostia', 'adt': '/data/adt'}}}
    assert list(V.configured(cfg)) == ['adt', 'sst']
    assert V.rtofs_dir(cfg) == '/data/rtofs'
    assert V.rtofs_products(cfg) == ['adt', 'sst']


def test_rtofs_takes_a_mapping_and_nothing_without_a_path():
    assert V.rtofs_dir({'verification': {'products': {
        'rtofs': {'path': '/r'}}}}) == '/r'
    cfg = {'verification': {'products': {'rtofs': None, 'sst': '/o'}}}
    assert V.rtofs_dir(cfg) is None
    assert V.rtofs_products(cfg) == []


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
    assert V.rtofs_path(rtofs_cfg(tmp_path), 'sst', cycle) == str(f)
    assert V.rtofs_path(rtofs_cfg(tmp_path), 'sss', cycle) == str(f)
    assert V.rtofs_path(rtofs_cfg(tmp_path), 'adt', cycle) is None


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
    the stub index saying so, and the nowcast of 2026-01-01 00Z."""
    lat = np.array([[0, 0, 0, 0], [1, 1, 1, 1]], 'f4')
    lon = np.array([[10, 10, 11, 11], [10, 10, 11, 11]], 'f4')
    index = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    monkeypatch.setattr(V, '_curvilinear_index', lambda g, la, lo: index)
    d = tmp_path / '20260102'
    d.mkdir()
    sst = np.array([[10, 12, 20, np.nan], [-1.8, -1.8, 5, 7]], 'f8')
    ice = np.array([[0, 0, 0, 0], [0.9, 0.9, 0.1, 0.0]], 'f8')
    write_rtofs(d / 'rtofs_glo_2ds_n000_prog.nc', '2026010100', 'sst',
                sst, lat, lon)
    # as in the real archive: the ice file never sets its own time
    write_rtofs(d / 'rtofs_glo_2ds_n000_ice.nc', '2026010100',
                'ice_coverage', ice, lat, lon, mt=0.0)
    return tmp_path


def test_rtofs_sst_is_binned_onto_the_model_cells(rtofs_day):
    path = V.rtofs_path(rtofs_cfg(rtofs_day), 'sst', '2026010100')
    val, err, keep = V.load_product(grid2x2(), path, V.RTOFS_FIELDS['sst'],
                                    '2026010100')
    assert err is None
    np.testing.assert_allclose(val, [[11.0, 20.0], [-1.8, 6.0]])
    # no ice screen of its own: the product's mask decides, as for a model
    assert keep.all()


def test_rtofs_ice_keeps_open_water(rtofs_day):
    path = V.rtofs_path(rtofs_cfg(rtofs_day), 'icec', '2026010100')
    val, _err, keep = V.load_product(grid2x2(), path, V.RTOFS_FIELDS['icec'],
                                     '2026010100')
    np.testing.assert_allclose(val, [[0.0, 0.0], [0.9, 0.05]])
    assert keep.all()


def test_an_ice_file_without_a_time_takes_its_prog_files(rtofs_day):
    path = V.rtofs_path(rtofs_cfg(rtofs_day), 'icec', '2026010100')
    with pytest.raises(V.ProductTimeError, match='valid at 2026010100'):
        V.load_product(grid2x2(), path, V.RTOFS_FIELDS['icec'], '2026010106')
    os.remove(V._prog_sibling(path))
    with pytest.raises(V.ProductTimeError, match='no valid time of its own'):
        V.load_product(grid2x2(), path, V.RTOFS_FIELDS['icec'], '2026010100')


def test_a_file_valid_at_another_time_is_refused(rtofs_day):
    path = V.rtofs_path(rtofs_cfg(rtofs_day), 'sst', '2026010100')
    with pytest.raises(V.ProductTimeError):
        V.load_product(grid2x2(), path, V.RTOFS_FIELDS['sst'], '2026010200')


# --------------------------------------------------------------------------
# scoring RTOFS against the products
# --------------------------------------------------------------------------

def scoring_grid():
    """grid2x2 with equal-area reducers, enough for _score."""
    g = grid2x2()
    g.wmean = lambda f, sel: float(np.mean(f[sel]))
    g.wrms = lambda f, sel: float(np.sqrt(np.mean(f[sel] ** 2)))
    g.wpercentile = lambda f, q, sel: float(np.percentile(f[sel], q))
    return g


def test_rtofs_is_scored_against_the_product_like_an_analysis(
        rtofs_day, monkeypatch):
    cfg = {'verification': {'products': {'rtofs': str(rtofs_day),
                                         'sst': '/ostia'}}}
    ostia = np.array([[10.0, 21.0], [np.nan, 5.0]])
    monkeypatch.setattr(V, '_reference', lambda *a: (
        '/ostia/20260101-OSTIA.nc', ostia, None, np.isfinite(ostia)))
    scores, maps, tried = V.verify_rtofs(scoring_grid(), '2026010100', cfg,
                                         {'global': np.ones((2, 2), bool)})
    assert tried == {'sst': {
        'rtofs_file': 'rtofs_glo_2ds_n000_prog.nc',
        'rtofs_bkg_file': None,                         # n024 not on disk
        'product': None}}
    s = scores['sst']
    assert set(s) == {'ana', 'file', 'rtofs_file'}      # no background
    assert s['file'] == '20260101-OSTIA.nc'
    # RTOFS 11, 20, 6 against 10, 21, 5 on the three shared cells
    assert s['ana']['global']['n'] == 3
    assert s['ana']['global']['rms'] == pytest.approx(1.0)
    assert s['ana']['global']['bias'] == pytest.approx(1.0 / 3)
    np.testing.assert_allclose(maps['ocean/verif/sst_ana_diff_k0'],
                               [[1.0, -1.0], [np.nan, 1.0]])
    assert 'ocean/verif/sst_obs_k0' not in maps   # each experiment has it


def test_rtofs_is_tried_again_when_its_file_is_missing(tmp_path):
    cfg = {'verification': {'products': {'rtofs': str(tmp_path),
                                         'sst': '/ostia'}}}
    scores, maps, tried = V.verify_rtofs(scoring_grid(), '2026010100', cfg,
                                         {})
    assert scores == {} and maps == {} and tried == {'sst': None}


def test_rtofs_background_is_n024_in_the_cycles_own_directory(tmp_path):
    """n024 of the archive written on day D is the run that started at
    D-1 00Z, 24 h on: valid at D 00Z, beside n000 of the archive of D+1."""
    cfg = rtofs_cfg(tmp_path)
    for day, name in (('20260101', 'n024'), ('20260102', 'n000')):
        (tmp_path / day).mkdir()
        (tmp_path / day / ('rtofs_glo_2ds_%s_prog.nc' % name)).write_bytes(b'')
    assert V.rtofs_state_paths(cfg, 'sst', '2026010100') == {
        'bkg': str(tmp_path / '20260101' / 'rtofs_glo_2ds_n024_prog.nc'),
        'ana': str(tmp_path / '20260102' / 'rtofs_glo_2ds_n000_prog.nc')}
    assert V.rtofs_bkg_path(cfg, 'adt', '2026010100') is None


def add_n024(root, day='20260101', cycle='2026010100', sst=None, mt=None):
    lat = np.array([[0, 0, 0, 0], [1, 1, 1, 1]], 'f4')
    lon = np.array([[10, 10, 11, 11], [10, 10, 11, 11]], 'f4')
    d = root / day
    d.mkdir(exist_ok=True)
    sst = (np.array([[12, 12, 23, 23], [0, 0, 5, 5]], 'f8')
           if sst is None else sst)
    write_rtofs(d / 'rtofs_glo_2ds_n024_prog.nc', cycle, 'sst', sst, lat, lon,
                mt=mt)


def test_rtofs_background_is_scored_beside_its_analysis(rtofs_day, monkeypatch):
    add_n024(rtofs_day)
    cfg = {'verification': {'products': {'rtofs': str(rtofs_day),
                                         'sst': '/ostia'}}}
    ostia = np.array([[10.0, 21.0], [np.nan, 5.0]])
    monkeypatch.setattr(V, '_reference', lambda *a: (
        '/ostia/20260101-OSTIA.nc', ostia, None, np.isfinite(ostia)))
    scores, maps, tried = V.verify_rtofs(scoring_grid(), '2026010100', cfg,
                                         {'global': np.ones((2, 2), bool)})
    s = scores['sst']
    assert set(s) == {'bkg', 'ana', 'file', 'rtofs_file', 'rtofs_bkg_file'}
    assert s['rtofs_bkg_file'] == 'rtofs_glo_2ds_n024_prog.nc'
    assert tried['sst']['rtofs_bkg_file'] == 'rtofs_glo_2ds_n024_prog.nc'
    # background 12, 23, 5 against 10, 21, 5; analysis as before
    assert s['bkg']['global']['bias'] == pytest.approx(4.0 / 3)
    assert s['ana']['global']['rms'] == pytest.approx(1.0)
    np.testing.assert_allclose(maps['ocean/verif/sst_bkg_diff_k0'],
                               [[2.0, 2.0], [np.nan, 0.0]])
    assert 'ocean/verif/sst_ana_diff_k0' in maps


def test_rtofs_background_alone_is_scored_before_the_analysis_arrives(
        rtofs_day, monkeypatch):
    """n024 reaches disk a day before the n000 valid at the same time."""
    (rtofs_day / '20260102' / 'rtofs_glo_2ds_n000_prog.nc').unlink()
    add_n024(rtofs_day)
    cfg = {'verification': {'products': {'rtofs': str(rtofs_day),
                                         'sst': '/ostia'}}}
    ostia = np.array([[10.0, 21.0], [np.nan, 5.0]])
    monkeypatch.setattr(V, '_reference', lambda *a: (
        '/ostia/x.nc', ostia, None, np.isfinite(ostia)))
    scores, _maps, tried = V.verify_rtofs(scoring_grid(), '2026010100', cfg,
                                          {'global': np.ones((2, 2), bool)})
    assert set(scores['sst']) == {'bkg', 'file', 'rtofs_bkg_file'}
    assert tried['sst']['rtofs_file'] is None       # looked for again


def test_a_misdated_rtofs_background_is_refused_not_retried(
        rtofs_day, monkeypatch):
    add_n024(rtofs_day, cycle='2025123100')         # a day off
    cfg = {'verification': {'products': {'rtofs': str(rtofs_day),
                                         'sst': '/ostia'}}}
    ostia = np.array([[10.0, 21.0], [np.nan, 5.0]])
    monkeypatch.setattr(V, '_reference', lambda *a: (
        '/ostia/x.nc', ostia, None, np.isfinite(ostia)))
    scores, _maps, tried = V.verify_rtofs(scoring_grid(), '2026010100', cfg,
                                          {'global': np.ones((2, 2), bool)})
    assert set(scores['sst']) == {'ana', 'file', 'rtofs_file'}
    assert tried['sst']['rtofs_bkg_file'].startswith('refused:')
    assert CC._is_final(tried['sst']['rtofs_bkg_file'])


def test_rtofs_is_scored_only_at_00z(rtofs_day, monkeypatch):
    """06/12/18Z are the nowcast run drifting from its 00Z analysis."""
    cfg = {'verification': {'products': {'rtofs': str(rtofs_day),
                                         'sst': '/ostia'}}}
    monkeypatch.setattr(V, '_reference', lambda *a: pytest.fail('looked'))
    for cycle in ('2026010106', '2026010112', '2026010118'):
        assert not V.rtofs_scored_at(cycle)
        assert V.verify_rtofs(scoring_grid(), cycle, cfg, {}) == ({}, {}, {})
    assert V.rtofs_scored_at('2026010100')


def test_ssh_is_scored_as_an_anomaly_like_the_models():
    g = scoring_grid()
    fld = np.array([[1.0, 2.0], [3.0, 4.0]])
    obs = fld + 10.0                      # the same field about another datum
    stats, f, d, o = V._score(g, fld, obs, None, np.ones((2, 2), bool),
                              V.PRODUCTS['adt'], {'global': g.mask})
    assert stats['global']['rms'] == pytest.approx(0.0)
    np.testing.assert_allclose(f, fld - 2.5)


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
                'exp/ocean/verif/adt_bkg_k0': np.full(2, 9.0),
                'exp/ocean/bkg/Temp_k0': np.ones(2)})


def test_old_cycle_is_stale_only_for_a_product_whose_file_now_exists(
        tmp_path, monkeypatch):
    cfg = cached_cfg(tmp_path, {'sst': '/o', 'adt': '/a'})
    write_cache(cfg, '2026010112', {'sst': {'file': 'ostia.nc'}})
    have = {'sst', 'adt'}
    monkeypatch.setattr(V, 'product_path',
                        lambda c, p, cy:
                        ('/o/ostia.nc' if p == 'sst'
                         else '/a/adt.nc') if p in have else None)
    assert CC.verif_stale(cfg, '2026010112') == ['exp']
    # the record inferred from the cache was written, and says sst was done
    rec = json.load(open(os.path.join(cfg['cache'], '2026010112_verif.json')))
    assert rec == {'exp': {'sst': [['ostia.nc', 1.0]]}}
    have = {'sst'}
    assert CC.verif_stale(cfg, '2026010112') == []


def test_verif_stale_tracks_interpolation_neighbours(tmp_path, monkeypatch):
    cfg = cached_cfg(tmp_path, {'sst': '/o'})
    cycle = '2026010106'
    write_cache(cfg, cycle, {'sst': {'file': 'ostia.nc'}})
    record = {
        'exp': {'sst': [['2026010112.nc', 0.75],
                        ['2025123112.nc', 0.25]]}}
    CC._write_verif_record(cfg, cycle, record)

    def product_path(_cfg, name, cycle):
        if cycle == '2026010106':
            return '/o/2026010112.nc'
        if cycle == '2026010112':
            return '/o/2026010112.nc'
        if cycle == '2025123112':
            return '/o/2025123112.nc'
        return None

    monkeypatch.setattr(V, 'product_path', product_path)
    assert CC.verif_stale(cfg, cycle) == []

    def neighbour_arrived(_cfg, name, cycle):
        if cycle == '2026010106':
            return '/o/2026010112.nc'
        if cycle == '2026010112':
            return '/o/2026010112.nc'
        if cycle == '2025123112':
            return '/o/new-neighbour.nc'
        return None

    monkeypatch.setattr(V, 'product_path', neighbour_arrived)
    assert CC.verif_stale(cfg, cycle) == ['exp']


def test_rtofs_is_stale_until_scored_where_both_files_exist(
        tmp_path, monkeypatch):
    cfg = cached_cfg(tmp_path, {'sst': '/o', 'rtofs': '/r'})
    write_cache(cfg, '2026010100', {'sst': {'file': 'ostia.nc'}})
    have = {'sst'}
    monkeypatch.setattr(V, 'product_path',
                        lambda c, p, cy: 'x' if p in have else None)
    monkeypatch.setattr(V, 'rtofs_path', lambda c, p, cy: 'n000_prog.nc')
    # cached before RTOFS was configured: scored once
    assert CC.verif_stale(cfg, '2026010100') == [V.RTOFS]
    # no product file to score it against: nothing to do yet
    have = set()
    assert CC.verif_stale(cfg, '2026010100') == []


def test_rtofs_is_stale_once_its_background_or_analysis_turns_up(
        tmp_path, monkeypatch):
    cfg = cached_cfg(tmp_path, {'sst': '/o', 'rtofs': '/r'})
    cycle = '2026010100'
    write_cache(cfg, cycle, {})
    monkeypatch.setattr(V, 'product_path', lambda c, p, cy: '/o/%s.nc' % cy)
    on_disk = {'bkg': '/r/20260101/n024_prog.nc', 'ana': None}
    monkeypatch.setattr(V, 'rtofs_state_paths', lambda c, p, cy: dict(on_disk))
    product = V.reference_signature(cfg, 'sst', cycle)
    # the background scored alone, the day before the analysis reached disk
    CC._write_verif_record(cfg, cycle, {V.RTOFS: {'sst': {
        'rtofs_file': None, 'rtofs_bkg_file': 'n024_prog.nc',
        'product': product}}})
    assert CC.verif_stale(cfg, cycle) == []
    on_disk['ana'] = '/r/20260102/n000_prog.nc'
    assert CC.verif_stale(cfg, cycle) == [V.RTOFS]
    # scored before backgrounds were: once n024 is on disk, rescored once
    CC._write_verif_record(cfg, cycle, {V.RTOFS: {'sst': {
        'rtofs_file': 'n000_prog.nc', 'product': product}}})
    assert CC.verif_stale(cfg, cycle) == [V.RTOFS]
    CC._write_verif_record(cfg, cycle, {V.RTOFS: {'sst': {
        'rtofs_file': 'n000_prog.nc', 'rtofs_bkg_file': 'n024_prog.nc',
        'product': product}}})
    assert CC.verif_stale(cfg, cycle) == []
    # a refused background is not retried
    CC._write_verif_record(cfg, cycle, {V.RTOFS: {'sst': {
        'rtofs_file': 'n000_prog.nc', 'rtofs_bkg_file': 'refused: off',
        'product': product}}})
    assert CC.verif_stale(cfg, cycle) == []


def test_refresh_rescores_and_keeps_what_it_could_not(tmp_path, monkeypatch):
    cfg = cached_cfg(tmp_path, {'sst': '/o', 'adt': '/a'})
    write_cache(cfg, '2026010100', {'sst': {'file': 'ostia.nc', 'n': 1}})
    monkeypatch.setattr(lv_statespace, 'verification', lambda *a, **k: (
        {'adt': {'file': 'adt.nc', 'n': 2}},
        {'ocean/verif/adt_bkg_k0': np.full(2, 7.0)},
        {'sst': None, 'adt': 'adt.nc'}))
    grid = SimpleNamespace(regions=lambda cfg: {})
    done = CC.refresh_verif(cfg, '2026010100', grid, ['exp'], verbose=False)
    assert done == {'exp': ['adt']}
    data = json.load(open(os.path.join(cfg['cache'], '2026010100.json')))
    verif = data['state']['exp']['ocean']['verif']
    assert verif['sst'] == {'file': 'ostia.nc', 'n': 1}     # kept
    assert verif['adt']['n'] == 2
    assert V.RTOFS not in data['state']
    with np.load(os.path.join(cfg['cache'], '2026010100_maps.npz')) as z:
        assert z['exp/ocean/verif/adt_bkg_k0'].tolist() == [7.0, 7.0]
        assert z['exp/ocean/verif/sst_bkg_k0'].tolist() == [0.0, 0.0]
        assert 'exp/ocean/bkg/Temp_k0' in z.files
    rec = json.load(open(os.path.join(cfg['cache'], '2026010100_verif.json')))
    # sst was not rescored, but its old scores name their file: not stale
    assert rec['exp']['sst'] == 'ostia.nc'


def test_refresh_adds_rtofs_beside_the_experiments(tmp_path, monkeypatch):
    cfg = cached_cfg(tmp_path, {'sst': '/o', 'rtofs': '/r'})
    write_cache(cfg, '2026010100', {'sst': {'file': 'ostia.nc', 'n': 1}})
    monkeypatch.setattr(lv_statespace, 'rtofs_verification', lambda *a, **k: (
        {'sst': {'ana': {'global': {'rms': 0.4}}, 'file': 'ostia.nc',
                 'rtofs_file': 'n000_prog.nc'}},
        {'ocean/verif/sst_ana_k0': np.full(2, 3.0)},
        {'sst': {'rtofs_file': 'n000_prog.nc', 'product': None}}))
    grid = SimpleNamespace(regions=lambda cfg: {})
    done = CC.refresh_verif(cfg, '2026010100', grid, [V.RTOFS], verbose=False)
    assert done == {V.RTOFS: ['sst']}
    data = json.load(open(os.path.join(cfg['cache'], '2026010100.json')))
    assert data['state'][V.RTOFS]['ocean']['verif']['sst']['ana'] == \
        {'global': {'rms': 0.4}}
    assert data['state']['exp']['ocean']['verif']['sst']['n'] == 1  # untouched
    assert list(data['experiments']) == ['exp']    # not an experiment
    with np.load(os.path.join(cfg['cache'], '2026010100_maps.npz')) as z:
        assert z['RTOFS/ocean/verif/sst_ana_k0'].tolist() == [3.0, 3.0]
    rec = json.load(open(os.path.join(cfg['cache'], '2026010100_verif.json')))
    assert rec[V.RTOFS] == {'sst': {
        'rtofs_file': 'n000_prog.nc',
        'product': None}}


def test_rtofs_cached_off_00z_is_dropped(tmp_path, monkeypatch):
    """A cycle scored for RTOFS before it was limited to 00Z loses it."""
    cfg = cached_cfg(tmp_path, {'sst': '/o', 'rtofs': '/r'})
    write_cache(cfg, '2026010112', {'sst': {'file': 'ostia.nc'}})
    jpath = os.path.join(cfg['cache'], '2026010112.json')
    data = json.load(open(jpath))
    data['state'][V.RTOFS] = {'ocean': {'verif': {'sst': {'file': 'o.nc'}}}}
    json.dump(data, open(jpath, 'w'))
    mpath = os.path.join(cfg['cache'], '2026010112_maps.npz')
    with np.load(mpath) as z:
        maps = {k: z[k] for k in z.files}
    maps['RTOFS/ocean/verif/sst_ana_k0'] = np.ones(2)
    np.savez(mpath, **maps)
    monkeypatch.setattr(V, 'product_path', lambda c, p, cy: 'x')
    monkeypatch.setattr(V, 'rtofs_path', lambda c, p, cy: 'n012_prog.nc')
    monkeypatch.setattr(lv_statespace, 'rtofs_verification',
                        lambda *a, **k: pytest.fail('rescored'))
    assert CC.verif_stale(cfg, '2026010112') == [V.RTOFS]
    grid = SimpleNamespace(regions=lambda cfg: {})
    assert CC.refresh_verif(cfg, '2026010112', grid, [V.RTOFS],
                            verbose=False) == {V.RTOFS: []}
    assert V.RTOFS not in json.load(open(jpath))['state']
    with np.load(mpath) as z:
        assert not any(k.startswith('RTOFS/') for k in z.files)
        assert 'exp/ocean/verif/sst_bkg_k0' in z.files
    # and it stays dropped
    assert CC.verif_stale(cfg, '2026010112') == []


def test_an_experiment_named_like_rtofs_is_refused():
    cfg = {'experiments': [SimpleNamespace(name=V.RTOFS)]}
    with pytest.raises(ValueError, match='rename it'):
        CC._check_rtofs_name(cfg)


def test_verif_map_key():
    assert CC._verif_map_key(V.RTOFS, 'RTOFS/ocean/verif/sst_ana_diff_k0') \
        == 'sst'
    assert CC._verif_map_key('exp', 'exp/ice/verif/icec_obs_k0') == 'icec'
    assert CC._verif_map_key('exp', 'other/ocean/verif/sst_obs_k0') is None
    assert CC._verif_map_key('exp', 'exp/ocean/bkg/Temp_k0') is None


def test_load_maps_prefers_the_source_caches_to_the_page(tmp_path):
    """A source cache's refreshed map wins over the page's old copy, as its
    state does in the rejoin; a key only the page has is still read."""
    import lv_plot
    page, src = tmp_path / 'page', tmp_path / 'src'
    page.mkdir()
    src.mkdir()
    np.savez(page / '2026010112_maps.npz',
             **{'exp/ocean/verif/sst_bkg_k0': np.full(2, 1.0),
                'exp/ocean/bkg/Temp_k0': np.full(2, 5.0)})
    np.savez(src / '2026010112_maps.npz',
             **{'exp/ocean/verif/sst_bkg_k0': np.full(2, 7.0)})
    maps = lv_plot.load_maps({'cache': str(page),
                              'caches': [str(page), str(src)]}, '2026010112')
    assert maps['exp/ocean/verif/sst_bkg_k0'].tolist() == [7.0, 7.0]
    assert maps['exp/ocean/bkg/Temp_k0'].tolist() == [5.0, 5.0]


def interp_paths(tmp_path, cycle_day, neighbour):
    """product_path for an interpolated sst: the cycle's own 12Z file, and
    the neighbouring day's when ``neighbour`` exists on disk."""
    def product_path(_cfg, name, cy):
        if cy[:8] == cycle_day:
            return str(tmp_path / ('%s12.nc' % cycle_day))
        return str(neighbour) if neighbour.exists() else None
    return product_path


def test_record_format_change_alone_does_not_rescore(tmp_path, monkeypatch):
    """A record from before signatures names only the principal file; it
    stands while no neighbouring day's file has arrived since the cycle
    was cached, and is rescored once one has."""
    cfg = cached_cfg(tmp_path, {'sst': '/o'})
    cycle = '2026010118'
    neighbour = tmp_path / '2026010212.nc'
    neighbour.write_text('x')
    os.utime(neighbour, (1e9, 1e9))                 # long before the cache
    write_cache(cfg, cycle, {'sst': {'file': '2026010112.nc'}})
    CC._write_verif_record(cfg, cycle, {'exp': {'sst': '2026010112.nc'}})
    monkeypatch.setattr(V, 'product_path',
                        interp_paths(tmp_path, '20260101', neighbour))
    assert CC.verif_stale(cfg, cycle) == []
    os.utime(neighbour, None)                       # it arrives now
    os.utime(os.path.join(cfg['cache'], '%s.json' % cycle), (1e9, 1e9))
    assert CC.verif_stale(cfg, cycle) == ['exp']


@pytest.mark.parametrize('final', ['', 'refused: valid at 2026-01-02'])
def test_final_records_are_not_retried(tmp_path, monkeypatch, final):
    cfg = cached_cfg(tmp_path, {'sst': '/o', 'rtofs': '/r'})
    cycle = '2026010100'
    write_cache(cfg, cycle, {})
    CC._write_verif_record(cfg, cycle, {'exp': {'sst': final},
                                        V.RTOFS: {'sst': final}})
    monkeypatch.setattr(V, 'product_path', lambda c, p, cy: '/o/%s.nc' % cy)
    monkeypatch.setattr(V, 'rtofs_path', lambda c, p, cy: '/r/n000_prog.nc')
    assert CC.verif_stale(cfg, cycle) == []


def test_legacy_rtofs_record_stands_and_none_is_retried(
        tmp_path, monkeypatch):
    cfg = cached_cfg(tmp_path, {'sst': '/o', 'rtofs': '/r'})
    cycle = '2026010100'
    write_cache(cfg, cycle, {})
    monkeypatch.setattr(V, 'product_path', lambda c, p, cy: '/o/%s.nc' % cy)
    monkeypatch.setattr(V, 'rtofs_path', lambda c, p, cy: '/r/n000_prog.nc')
    # a record from before signatures named only the RTOFS file
    CC._write_verif_record(cfg, cycle, {V.RTOFS: {'sst': 'n000_prog.nc'}})
    assert CC.verif_stale(cfg, cycle) == []
    CC._write_verif_record(cfg, cycle, {V.RTOFS: {'sst': None}})
    assert CC.verif_stale(cfg, cycle) == [V.RTOFS]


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


def test_rejoin_drops_rtofs_the_page_cached_off_00z(tmp_path, monkeypatch):
    """The per-experiment caches lost RTOFS off 00Z, but the page cache's
    copy filled in for it (no source had it) and kept it in every plot; a
    page newer than its sources was not even rejoined."""
    page, src = tmp_path / 'page', tmp_path / 'src'
    page.mkdir()
    src.mkdir()
    rtofs = {'ocean': {'verif': {'sst': {'file': 'o.nc'}}}}
    for cycle in ('2026010100', '2026010112'):
        with open(src / ('%s.json' % cycle), 'w') as f:
            json.dump({'cycle': cycle, 'obs': {}, 'experiments': {'exp': {}},
                       'state': {'exp': {}, **({V.RTOFS: rtofs}
                                               if cycle.endswith('00')
                                               else {})}}, f)
        with open(page / ('%s.json' % cycle), 'w') as f:
            json.dump({'cycle': cycle, 'obs': {}, 'experiments': {'exp': {}},
                       'state': {'exp': {}, V.RTOFS: rtofs}}, f)
        os.utime(src / ('%s.json' % cycle), (1, 1))     # page is newer
    cfg = {'cache': str(page), 'caches': [str(page), str(src)],
           'experiments': [SimpleNamespace(name='exp', label='exp',
                                           kind='var')]}
    monkeypatch.setattr(CC, '_obsbins_current', lambda p: True)
    monkeypatch.setattr(CC, '_tsdiag_current', lambda p: True)
    monkeypatch.setattr(CC, 'observation_block',
                        lambda *a, **k: ({'t': {}}, [], {}))
    monkeypatch.setattr(CC, 'write_obsbins', lambda *a, **k: None)
    assert CC.rejoin_current(cfg, '2026010100')       # 00Z: fine as it is
    assert not CC.rejoin_current(cfg, '2026010112')
    assert CC.rejoin_one(cfg, '2026010112', None, verbose=False)[0] == 'ok'
    assert V.RTOFS not in json.load(open(page / '2026010112.json'))['state']
    assert CC.rejoin_current(cfg, '2026010112')       # and stays dropped
    # 00Z keeps it, from the source
    assert CC.rejoin_one(cfg, '2026010100', None, verbose=False,
                         force=True)[0] == 'ok'
    assert json.load(open(page / '2026010100.json'))['state'][V.RTOFS] == rtofs
