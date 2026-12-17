"""Verification of surface state fields against independent gridded analyses.

The rest of the suite scores the DA in observation space and against itself.
This scores it against three daily L4 products that sit outside the system:

    adt   CMEMS SEALEVEL NRT L4      sea surface height
    sss   CMEMS SSS daily            sea surface salinity
    sst   OSTIA L4 SSTfnd            sea surface temperature

Two of them are genuinely independent of this DA: the assimilated observation
list holds ice concentration, Argo profiles, drifter SST and AVHRR/VIIRS L3U
SST -- no altimetry and no satellite salinity. OSTIA is built from the same
AVHRR and VIIRS radiances the system assimilates, so SST is a consistency
check rather than independent validation. The number is reported the same way;
read it knowing that.

OSTIA's analysed_sst is a FOUNDATION temperature -- below the diurnal warm
layer -- delivered once a day and nominally valid at 12Z. It is interpolated
linearly in time between the two days bracketing each cycle
(product_paths_in_time) and scored at every cycle against the model's own
surface temperature at that time. The model's surface layer does carry a
diurnal cycle, so the 06Z and 18Z scores include a few tenths of a degree of
it in the tropics; the cycle-to-cycle series should be read with that in
mind, and the daily march of the score is not a DA signal.

The L4 products are regular lat/lon grids on -180..180, which is what
`Grid.lon180` already provides, so a model point is placed in a product by
index arithmetic rather than by interpolation. The result lands on the model
grid, so the existing area-weighted reducers, region masks and map builders
all apply unchanged.

The operational RTOFS nowcast (`rtofs:` in the config) is scored the same
way, as one more SYSTEM beside the experiments rather than as a reference:
its surface height, salinity, temperature and ice concentration against the
same L4 products, so the report can show whether the experiments fit them
better or worse than the operational system does. It is HYCOM's state on its
1/12 degree tripolar grid, valid exactly at the cycle; its points are
averaged into the model cell whose centre is nearest (`_curvilinear_index`,
a KD-tree, so RTOFS alone needs scipy), and it is then scored by the very
code that scores an experiment (`_score`). It is cached as the pseudo-
experiment RTOFS with the experiments' two states: 'ana' is the 00Z nowcast
(n000) that starts each daily run, and 'bkg' is the previous day's run
carried 24 h to the same 00Z (n024) -- the model state that the analysis
then corrects, so the pair reads as a background and an analysis.
"""

import glob
import hashlib
import os
import re
from datetime import datetime, timedelta

import numpy as np
from netCDF4 import Dataset

# SST and sea ice come out of the same OSTIA file. The last entry is for
# Jan-Jun 2022, which the shared archive holds loose in the year directory
# rather than under its month.
OSTIA_PATTERN = [
    '{Y}/{m}/{Ymd}*-UKMO-L4_GHRSST-SSTfnd-OSTIA-GLOB_REP-*.nc',
    '{Y}/{m}/{Ymd}*-UKMO-L4_GHRSST-SSTfnd-OSTIA-GLOB-*.nc',
    '{Y}/{Ymd}*-UKMO-L4_GHRSST-SSTfnd-OSTIA-GLOB*.nc',
]

# Per product: what to read and how it differs from the model. The base
# directory is NOT here -- the three products come from unrelated archives, so
# each one's path is given in the config (see `product_path`).
#
#   pattern       date-templated glob BELOW the configured path; the filenames
#                 carry a production date that cannot be predicted, hence a
#                 glob rather than a format string. Overridable per product.
#                 A list is tried in order, first match wins: every archive
#                 here switched from its reprocessed stream to its NRT one
#                 (ADT dt_global_twosat -> nrt_global_allsat on 2024-07-01,
#                 OSTIA GLOB_REP -> GLOB on 2024-10-01, SSS rep -> nrt on
#                 2024-12-01), so no single glob resolves at every date. The
#                 reprocessed name comes first, so it wins wherever an archive
#                 later back-fills it over days it already holds as NRT.
#   idx           leading index into the variable (time, or time+depth)
#   offset        added to the product to reach the model's units
#   ice/ice_max   product's own ice field, and the value above which a point
#                 is dropped
#   remove_mean   subtract each field's mean over the SHARED valid points --
#                 ADT is referenced to a mean dynamic topography and the model
#                 to its own geoid, so the raw difference is dominated by a
#                 constant offset that says nothing about the ocean
PRODUCTS = {
    'adt': dict(
        pattern=['{Y}/{m}/dt_global_*_phy_l4_{Ymd}_*.nc',
                 '{Y}/{m}/nrt_global_*_phy_l4_{Ymd}_*.nc'],
        var='adt', lat='latitude', lon='longitude', idx=(0,),
        model_var='ave_ssh', units='m', label='ADT (CMEMS)',
        ice='flag_ice', ice_max=0.5, err='err_sla', remove_mean=True),
    'sss': dict(
        pattern=['{Y}/{m}/dataset-sss-ssd-rep-daily_{Ymd}T*.nc',
                 '{Y}/{m}/dataset-sss-ssd-nrt-daily_{Ymd}T*.nc'],
        var='sos', lat='lat', lon='lon', idx=(0, 0),
        model_var='Salt', units='psu', label='SSS (CMEMS)',
        ice='sea_ice_fraction', ice_max=15.0, err='sos_error'),
    'sst': dict(
        pattern=OSTIA_PATTERN,
        var='analysed_sst', lat='lat', lon='lon', idx=(0,),
        model_var='Temp', units='degC', label='SST (OSTIA)',
        offset=-273.15, mask='mask', err='analysis_error',
        # a daily field nominally at 12Z: interpolated in time between the
        # two bracketing days to every cycle's hour, and scored at every
        # cycle against the model's own surface temperature at that time.
        # OSTIA is a FOUNDATION temperature (free of the diurnal warm
        # layer); the model's surface layer is not, so the 06Z/18Z scores
        # carry a diurnal component of a few tenths of a degree in the
        # tropics -- read the daily march of the score with that in mind.
        interp_time=True),
    # OSTIA's own sea-ice concentration, against the sea-ice background
    # (aice_h) -- the one product here on the ICE realm. Scored at every
    # cycle against the day's field: ice moves slowly enough that a daily
    # analysis is a fair reference at any hour. Both water and ice points
    # are kept (keep_ice): open water is a real zero, not a missing value.
    'icec': dict(
        pattern=OSTIA_PATTERN,
        var='sea_ice_fraction', lat='lat', lon='lon', idx=(0,),
        model_var='aice_h', units='fraction',
        label='Sea-ice concentration (OSTIA)', mask='mask', keep_ice=True,
        realm='ice'),
}

# The RTOFS nowcast, as downloaded from the HPSS run history by
# display_diags/get_hpss_rtofs.py: <path>/YYYYMMDD/rtofs_glo_2ds_nHHH_*.nc,
# where the day directory is the day the archive was written and holds the
# nowcast of the day BEFORE it: n000 is 00Z of that previous day and n024
# the same run 24 h on, 00Z of the archive's own day (the file's own MT/Date
# say so, and valid_time checks it). So at a 00Z cycle the analysis is n000
# in {next}, the day after the cycle, and the background is n024 in {Ymd},
# the cycle's own day: the run that started a day earlier, reaching the
# cycle with nothing from that cycle's analysis in it.
#
# Configured as `rtofs: <dir>` among `verification: products:`, though it is
# not a product: it is scored against them. Keyed by the L4 product each
# field is scored against; SSH goes against ADT with the mean removed, as
# the model's does (PRODUCTS['adt']['remove_mean']).
#
#   curvilinear   2-D Latitude/Longitude; binned onto the model grid rather
#                 than placed by index arithmetic
#   valid_time    the file's MT must be the cycle, or it is not scored
RTOFS = 'RTOFS'                      # its name in the cache, maps and legends
RTOFS_LABEL = 'RTOFS nowcast'
RTOFS_STATES = ('bkg', 'ana')        # in STATES order
# Only the 00Z nowcast is scored. Each archived day is one 24-h nowcast run
# that starts from that day's analysis at 00Z; 06/12/18Z are the same run
# carried forward by the model, so their error grows through the day and
# drops back at the next 00Z -- a daily sawtooth that is the run's drift,
# not skill. 00Z alone is the analysis-to-analysis comparison.
RTOFS_HOURS = ('00',)
_RTOFS = dict(lat='Latitude', lon='Longitude', idx=(0,), curvilinear=True,
              valid_time=True)
_RTOFS_FILE = '{next}/rtofs_glo_2ds_n0{H}_%s.nc'
# the background: the 24-h point of the run started the day before
_RTOFS_BKG_FILE = '{Ymd}/rtofs_glo_2ds_n024_%s.nc'


def _rtofs_field(kind, var):
    return dict(_RTOFS, pattern=_RTOFS_FILE % kind,
                bkg_pattern=_RTOFS_BKG_FILE % kind, var=var)


RTOFS_FIELDS = {
    'adt': _rtofs_field('diag', 'ssh'),
    'sss': _rtofs_field('prog', 'sss'),
    'sst': _rtofs_field('prog', 'sst'),
    # 0 over open water and finite on every ocean point, so the product's
    # own mask alone decides, as it does for the model's aice_h
    'icec': _rtofs_field('ice', 'ice_coverage'),
}
# the verification record's key for each state's RTOFS file
RTOFS_FILE_KEYS = {'ana': 'rtofs_file', 'bkg': 'rtofs_bkg_file'}


class ProductTimeError(ValueError):
    """A product file whose own valid time is not the cycle it was found for."""


def product_realm(name):
    return PRODUCTS.get(name, {}).get('realm', 'ocean')


def short_label(name):
    """The product's name in menus, captions and colour-bar labels."""
    return PRODUCTS.get(name, {}).get('short') or name.upper()


STATES = ('bkg', 'ana')


def configured(cfg):
    """{name: {path, pattern}} for every product the config asks for.

    `products:` maps a product name to the directory holding it -- everything
    above the YYYY/MM/file layout -- because the three come from unrelated
    archives and share no common root. A product may instead give a mapping
    with `path` and an optional `pattern` (one glob or a list tried in
    order), for an archive that names its files differently from the default
    in PRODUCTS. Listed in PRODUCTS order, whatever the order in the config.
    The `rtofs` entry is not a product and is not listed: see rtofs_dir.
    """
    entries = (cfg.get('verification') or {}).get('products') or {}
    out = {}
    for name in PRODUCTS:
        if name not in entries:
            continue
        spec, entry = PRODUCTS[name], entries[name]
        if isinstance(entry, str):
            entry = {'path': entry}
        path = (entry or {}).get('path')
        if not path:
            continue
        out[name] = {'path': path,
                     'pattern': entry.get('pattern') or spec['pattern']}
    return out


def product_path(cfg, name, cycle):
    """The product file for this cycle's day, or None.

    Patterns may use {Y}, {m}, {Ymd} (the cycle's day), {next} (the day
    after it) and {H} (the cycle's hour).
    """
    e = configured(cfg).get(name)
    if e is None:
        return None
    return _resolve(e['path'], e['pattern'], cycle)


def _resolve(path, pats, cycle):
    nxt = (datetime.strptime(cycle[:8], '%Y%m%d')
           + timedelta(days=1)).strftime('%Y%m%d')
    hour = cycle[8:10] or '00'
    for pat in pats if isinstance(pats, (list, tuple)) else [pats]:
        pat = pat.format(Y=cycle[:4], m=cycle[4:6], Ymd=cycle[:8],
                         next=nxt, H=hour)
        hits = sorted(glob.glob(os.path.join(path, pat)))
        if hits:
            return hits[0]
    return None


def rtofs_dir(cfg):
    """The RTOFS download directory, from `rtofs:` among the products (a
    path, or a mapping with `path`), or None when RTOFS is not configured."""
    entry = ((cfg.get('verification') or {}).get('products') or {}).get('rtofs')
    path = entry if isinstance(entry, str) else (entry or {}).get('path')
    return path or None


def rtofs_scored_at(cycle):
    """Whether the RTOFS nowcast is scored at this cycle (see RTOFS_HOURS)."""
    return (cycle[8:10] or '00') in RTOFS_HOURS


def rtofs_products(cfg):
    """The configured products RTOFS is scored against, in PRODUCTS order."""
    if rtofs_dir(cfg) is None:
        return []
    return [p for p in configured(cfg) if p in RTOFS_FIELDS]


def rtofs_path(cfg, prod, cycle):
    """The RTOFS nowcast (n000) valid at this cycle holding the field scored
    against `prod`, or None."""
    d = rtofs_dir(cfg)
    if d is None or prod not in RTOFS_FIELDS:
        return None
    return _resolve(d, RTOFS_FIELDS[prod]['pattern'], cycle)


def rtofs_bkg_path(cfg, prod, cycle):
    """The RTOFS background (n024 of the previous day's run) valid at this
    cycle holding the field scored against `prod`, or None."""
    d = rtofs_dir(cfg)
    if d is None or prod not in RTOFS_FIELDS:
        return None
    return _resolve(d, RTOFS_FIELDS[prod]['bkg_pattern'], cycle)


def rtofs_state_paths(cfg, prod, cycle):
    """{state: RTOFS file or None} for both states (RTOFS_STATES)."""
    return {'bkg': rtofs_bkg_path(cfg, prod, cycle),
            'ana': rtofs_path(cfg, prod, cycle)}


def product_paths_in_time(cfg, name, cycle):
    """[(path, weight)] to interpolate a daily 12Z product to the cycle.

    Linear in time between the day's file and the neighbouring day's on
    the side of the cycle hour: 00Z takes the previous day with weight 1/2,
    06Z with 1/4, 12Z the day itself alone, 18Z the next day with 1/4. A
    missing neighbour leaves the day's file alone with weight 1, so a gap
    in the archive degrades to the nearest-day score rather than to none.
    """
    day = product_path(cfg, name, cycle)
    if day is None:
        return []
    hour = int(cycle[8:10])
    dt = hour - 12
    if dt == 0:
        return [(day, 1.0)]
    from datetime import datetime, timedelta
    other_day = (datetime.strptime(cycle[:8], '%Y%m%d')
                 + timedelta(days=1 if dt > 0 else -1)).strftime('%Y%m%d')
    other = product_path(cfg, name, other_day + '12')
    w_other = abs(dt) / 24.0
    if other is None:
        return [(day, 1.0)]
    return [(day, 1.0 - w_other), (other, w_other)]


def reference_signature(cfg, name, cycle, spec=None):
    """The complete inputs used to resolve a gridded reference.

    The basename and weight of every interpolation source are significant:
    a neighbour arriving or changing can change a score even when the
    principal day's basename was already recorded.
    """
    spec = spec or PRODUCTS[name]
    if spec.get('interp_time'):
        parts = product_paths_in_time(cfg, name, cycle)
        if not parts:
            return None
        return [[os.path.basename(path), w] for path, w in parts]
    path = product_path(cfg, name, cycle)
    return os.path.basename(path) if path else None


def load_product_in_time(grid, cfg, name, cycle, spec):
    """load_product() blended across product_paths_in_time(); where only
    one file is valid at a point, that one is used unblended."""
    parts = product_paths_in_time(cfg, name, cycle)
    if not parts:
        return None
    acc = wsum = err_acc = None
    keep = None
    for path, w in parts:
        val, err, k = load_product(grid, path, spec)
        ok = np.isfinite(val) & k
        if acc is None:
            acc = np.zeros_like(val)
            wsum = np.zeros_like(val)
            err_acc = np.zeros_like(val) if err is not None else None
            keep = np.zeros_like(k)
        acc[ok] += w * val[ok]
        wsum[ok] += w
        if err is not None and err_acc is not None:
            e_ok = ok & np.isfinite(err)
            err_acc[e_ok] += w * err[e_ok]
        keep |= k
    with np.errstate(invalid='ignore', divide='ignore'):
        val = np.where(wsum > 0, acc / wsum, np.nan)
        err = (np.where(wsum > 0, err_acc / wsum, np.nan)
               if err_acc is not None else None)
    return val, err, keep & np.isfinite(val)


def _axis(ds, name):
    return np.asarray(ds[name][:], dtype='f8')


def _spacing(a):
    """Grid spacing from the endpoints.

    Not from ``a[1] - a[0]``, and never from an equality test: OSTIA's axes are
    float32 and drift up to 1.2e-5 deg from a perfect 0.05 deg grid, which is
    1.4 m at the equator against a 5.5 km cell. Endpoint-derived spacing is
    exact for a uniform axis and robust to that rounding.
    """
    return (a[-1] - a[0]) / (a.size - 1)


def sample_to_grid(grid, arr, lat, lon, half=0):
    """Place a regular lat/lon field on the model grid by index arithmetic.

    ``half`` averages a (2*half+1)^2 window, for products finer than the model
    cell: sampling a 0.05 deg product at a 0.25 deg model point otherwise
    carries the product's sub-grid noise into the score. Longitude is periodic;
    latitudes outside the product's range come back NaN rather than clamped to
    the edge row, which would silently fabricate polar values.
    """
    dla, dlo = _spacing(lat), _spacing(lon)
    j = np.rint((grid.lat - lat[0]) / dla).astype(int)
    i = np.rint((grid.lon180 - lon[0]) / dlo).astype(int)
    inside = (j >= 0) & (j < lat.size)
    j = np.clip(j, 0, lat.size - 1)
    i = np.mod(i, lon.size)
    if half <= 0:
        out = arr[j, i].astype('f8', copy=True)
    else:
        acc = np.zeros(grid.shape)
        cnt = np.zeros(grid.shape)
        for dj in range(-half, half + 1):
            jj = np.clip(j + dj, 0, lat.size - 1)
            for di in range(-half, half + 1):
                v = arr[jj, np.mod(i + di, lon.size)]
                ok = np.isfinite(v)
                acc[ok] += v[ok]
                cnt[ok] += 1
        with np.errstate(invalid='ignore'):
            out = np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan)
    out[~inside] = np.nan
    return out


def _window(grid, lon):
    """Half-width that averages a product cell up to the model cell size.

    Takes the model cell as 360/nx degrees of longitude. That holds for the
    tripolar grid away from the Arctic bipolar cap, where the columns converge
    and the real cell is smaller; there the window is a little wide, which
    smooths slightly more than necessary rather than aliasing.
    """
    model_dlon = 360.0 / grid.shape[1]
    return max(0, int(model_dlon / abs(_spacing(lon)) / 2))


def _read(ds, name, idx):
    a = ds[name][idx + (slice(None), slice(None))]
    return np.ma.filled(a.astype('f8'), np.nan)


# {(model grid digest, product grid digest): flat index of each product point
# into the flattened model grid, -1 where none}. One build per process, which
# a worker then reuses for every cycle and product it scores.
_INDEX = {}
# no model cell centre within this of a product point: the point is outside
# the model grid (a quarter-degree cell's centre is never more than ~0.2 deg
# from a point inside it)
_MAX_DIST_DEG = 1.0


def _digest(*arrays):
    h = hashlib.sha1()
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(str((a.shape, a.dtype.str)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def _unit_xyz(lat, lon):
    la, lo = np.deg2rad(lat).ravel(), np.deg2rad(lon).ravel()
    c = np.cos(la)
    return np.stack([c * np.cos(lo), c * np.sin(lo), np.sin(la)], axis=-1)


def _curvilinear_index(grid, lat, lon):
    """For each product point, the model cell whose centre is nearest.

    Nearest on the sphere (as unit vectors), so any longitude convention and
    the tripolar caps of both grids need no special handling. A product finer
    than the model (RTOFS has ~9 points per quarter-degree cell) is then
    averaged within each cell -- the same purpose `_window` serves for the
    regular products.
    """
    key = (_digest(grid.lat, grid.lon), _digest(lat, lon))
    if key not in _INDEX:
        try:
            from scipy.spatial import cKDTree
        except ImportError:
            raise RuntimeError('a curvilinear product (RTOFS) needs scipy '
                               'for its KD-tree; it is not installed')
        tree = cKDTree(_unit_xyz(grid.lat, grid.lon))
        n = int(np.prod(grid.shape))
        bound = 2.0 * np.sin(np.deg2rad(_MAX_DIST_DEG) / 2.0)   # chord
        flat_lat, flat_lon = np.ravel(lat), np.ravel(lon)
        out = np.empty(flat_lat.size, dtype='i4')
        step = 2000000          # bounds the query's temporaries (~200 MB)
        for s in range(0, flat_lat.size, step):
            _d, i = tree.query(_unit_xyz(flat_lat[s:s + step],
                                         flat_lon[s:s + step]),
                               distance_upper_bound=bound)
            out[s:s + step] = np.where(i < n, i, -1)
        _INDEX.clear()          # one grid pair per run; never accumulate
        _INDEX[key] = out
    return _INDEX[key]


def _bin_mean(grid, index, values):
    """Mean of the product points that fall in each model cell, and their
    count; NaN where a cell has none."""
    v = np.asarray(values, dtype='f8').ravel()
    ok = (index >= 0) & np.isfinite(v)
    n = int(np.prod(grid.shape))
    cnt = np.bincount(index[ok], minlength=n)
    tot = np.bincount(index[ok], weights=v[ok], minlength=n)
    with np.errstate(invalid='ignore', divide='ignore'):
        mean = np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)
    return mean.reshape(grid.shape), cnt.reshape(grid.shape)


def _prog_sibling(path):
    """The same RTOFS nowcast's prog file."""
    head, tail = os.path.split(path)
    return os.path.join(head, re.sub(r'_(diag|prog|ice)\.nc$', '_prog.nc',
                                     tail))


def _check_valid_time(ds, path, cycle):
    """RTOFS files carry MT in days since 1900-12-31 00Z; refuse a file
    valid at any other time than the cycle, which a wrong day-directory
    convention would otherwise score silently six or 24 hours off.

    The _ice.nc files never set it (MT 0, Date 19001230 in every one seen,
    though the field itself changes from hour to hour), so for a file with
    no time of its own the same nowcast's _prog.nc vouches for it.
    """
    if 'MT' not in ds.variables:
        raise ProductTimeError('%s: no MT variable to check its valid time'
                               % path)
    mt = float(np.ravel(ds['MT'][:])[0])
    if mt <= 0:
        prog = _prog_sibling(path)
        if prog == path or not os.path.exists(prog):
            raise ProductTimeError('%s has no valid time of its own (MT %g) '
                                   'and no %s to take it from'
                                   % (path, mt, os.path.basename(prog)))
        with Dataset(prog) as sib:
            _check_valid_time(sib, prog, cycle)
        return
    valid = datetime(1900, 12, 31) + timedelta(days=mt)
    want = datetime.strptime(cycle[:10], '%Y%m%d%H')
    if abs((valid - want).total_seconds()) > 60:
        raise ProductTimeError('%s is valid at %s, not at the cycle %s'
                               % (path, valid.strftime('%Y%m%d%H'), cycle))


def _load_curvilinear(grid, path, spec, cycle=None):
    with Dataset(path) as ds:
        if cycle and spec.get('valid_time'):
            _check_valid_time(ds, path, cycle)
        lat = np.asarray(ds[spec['lat']][:], dtype='f8')
        lon = np.asarray(ds[spec['lon']][:], dtype='f8')
        raw = _read(ds, spec['var'], spec['idx'])
    if raw.shape != lat.shape:
        raise ValueError('%s: %s is %s on a %s grid'
                         % (path, spec['var'], raw.shape, lat.shape))
    index = _curvilinear_index(grid, lat, lon)
    val, _cnt = _bin_mean(grid, index, raw)
    return val + spec.get('offset', 0.0), None, np.isfinite(val)


def load_product(grid, path, spec, cycle=None):
    """Product value, its error estimate and its valid mask, on the model grid.

    ``cycle`` is needed only by a product that checks its file's own valid
    time (RTOFS); it raises ProductTimeError when that is not the cycle.
    """
    if spec.get('curvilinear'):
        return _load_curvilinear(grid, path, spec, cycle)
    with Dataset(path) as ds:
        lat, lon = _axis(ds, spec['lat']), _axis(ds, spec['lon'])
        half = _window(grid, lon)
        val = sample_to_grid(grid, _read(ds, spec['var'], spec['idx']),
                             lat, lon, half)
        err = (sample_to_grid(grid, _read(ds, spec['err'], spec['idx']),
                              lat, lon, half)
               if spec.get('err') in ds.variables else None)
        keep = np.isfinite(val)
        if spec.get('ice') in ds.variables:
            # nearest, not averaged: a fractional ice value straddling the
            # threshold should not admit the cell
            ice = sample_to_grid(grid, _read(ds, spec['ice'], spec['idx']),
                                 lat, lon, 0)
            # A fill value means "no ice information", not "ice". Requiring a
            # finite flag dropped 1941 of 967789 wet cells that carried a
            # perfectly good ADT, for no reason.
            keep &= ~(np.isfinite(ice) & (ice > spec['ice_max']))
        if spec.get('mask') in ds.variables:
            # GHRSST: bit 1 water, 2 land, 4 lake, 8 ice
            m = sample_to_grid(grid, _read(ds, spec['mask'], spec['idx']),
                               lat, lon, 0)
            mi = np.where(np.isfinite(m), m, 0).astype(int)
            if spec.get('keep_ice'):
                keep &= ((mi & 1) > 0) | ((mi & 8) > 0)
            else:
                keep &= ((mi & 1) > 0) & ((mi & 8) == 0)
    return val + spec.get('offset', 0.0), err, keep


def _stats(grid, diff, sel, err=None):
    n = int(np.count_nonzero(sel))
    if not n:
        return None
    out = {'n': n,
           'bias': grid.wmean(diff, sel),
           'rms': grid.wrms(diff, sel),
           # RMS is a poor summary where a handful of cells dominate: for SSS
           # the median |difference| is 0.15 psu while the RMS is 0.69, carried
           # by river plumes a quarter-degree model cannot resolve. The
           # percentile says which of the two is being read -- area-weighted,
           # like the two above it, or it would not be comparable with them.
           'p90': grid.wpercentile(np.abs(diff), 90, sel)}
    if err is not None:
        m = grid.wmean(err, sel & np.isfinite(err))
        if np.isfinite(m):
            out['obs_err'] = m
    return out


def verify(grid, exp, cycle, cfg, regions, model_level, realm='ocean',
           tried=None):
    """Score this experiment's background and analysis against each product
    on ``realm`` (PRODUCTS[...]['realm'], ocean unless said otherwise).

    ``model_level`` is a callable (variable, state) -> 2-D field or None, so
    this module does not need to know how a state is assembled.

    Returns {product: {state: {region: {...}}}} and the maps. ``tried``, if
    given, is filled with {product: file name} for every product of this
    realm it looked for: None where no file resolved (so a later run may
    find one -- see compute_cycle.verif_stale), the reason where the file was
    refused.

    Three map kinds per product, all carrying the same treatment the score
    does -- masked to the shared valid points, and for ADT with the mean
    removed:

        <product>_obs_k0          the product
        <product>_<state>_k0      the model field
        <product>_<state>_diff_k0 model minus product

    Both the fields and their difference are kept because they answer different
    questions: the fields show whether the model reproduces the product at all,
    and at global scale a 0.45 degC error is invisible against a 0..30 degC
    ramp, so the difference is the only place the error is legible.
    """
    scores, maps = {}, {}
    tried = {} if tried is None else tried
    for name, entry in configured(cfg).items():
        spec = PRODUCTS[name]
        if spec.get('realm', 'ocean') != realm:
            continue
        ref = _reference(grid, cfg, name, entry, cycle, tried)
        if ref is None:
            continue
        path, obs, err, keep = ref
        per_state = {}
        for state in STATES:
            got = _score(grid, model_level(spec['model_var'], state),
                         obs, err, keep, spec, regions)
            if got is None:
                continue
            per_state[state], fld, diff, obs_s = got
            maps['%s_%s_k0' % (name, state)] = fld
            maps['%s_%s_diff_k0' % (name, state)] = diff
            # The product is one field, not one per state. Keep the LAST
            # state's version rather than setdefault's first: the two differ
            # only where one state has a value the other lacks, and for ADT in
            # the mean removed, and taking whichever happened to run first
            # made the panel silently experiment-dependent. Either way it is
            # the product masked to the points actually compared, which is
            # what the figure caption says.
            maps['%s_obs_k0' % name] = obs_s
        if per_state:
            scores[name] = per_state
            scores[name]['file'] = os.path.basename(path)
    return scores, maps


def verify_rtofs(grid, cycle, cfg, regions):
    """Score RTOFS against each configured product, exactly as `verify`
    scores an experiment: its background (n024 of the previous day's run)
    and its analysis (the n000 nowcast), each where its file is on disk.

    Returns (scores, maps, tried) shaped as an experiment's: scores
    {product: {'bkg'/'ana': {region: {...}}, 'file': product file,
    'rtofs_file' / 'rtofs_bkg_file': the RTOFS file each state came from}},
    maps keyed '<realm>/verif/<product>_<state>[_diff]_k0' (the product
    itself is not repeated: each experiment caches it), and tried {product:
    None where no RTOFS file, or no product file, resolved, so a later run
    looks again; else {'rtofs_file', 'rtofs_bkg_file': the file scored, None
    where it is not on disk yet, or the reason it was refused; 'product':
    the product's signature}}.
    """
    scores, maps, tried = {}, {}, {}
    if not rtofs_scored_at(cycle):
        return scores, maps, tried
    conf = configured(cfg)
    for name in rtofs_products(cfg):
        spec, rspec = PRODUCTS[name], RTOFS_FIELDS[name]
        paths = rtofs_state_paths(cfg, name, cycle)
        if not any(paths.values()):
            tried[name] = None
            print('  ! verification %s: no RTOFS file for %s under %s'
                  % (name, cycle, rtofs_dir(cfg)))
            continue
        fields, files = {}, {}
        for state in RTOFS_STATES:
            rpath = paths[state]
            if rpath is None:
                files[state] = None
                continue
            try:
                fields[state] = load_product(grid, rpath, rspec, cycle)[0]
                files[state] = os.path.basename(rpath)
            except ProductTimeError as exc:
                print('  ! verification %s: %s -- RTOFS %s not scored'
                      % (name, exc, state))
                files[state] = 'refused: %s' % exc
        product_tried = {}
        ref = None
        if fields:
            ref = _reference(grid, cfg, name, conf[name], cycle,
                             product_tried)
        if fields and ref is None:
            tried[name] = None
            continue
        tried[name] = dict(((RTOFS_FILE_KEYS[st], files[st])
                            for st in RTOFS_STATES),
                           product=product_tried.get(name))
        if ref is None:
            continue                        # every file present was refused
        path, obs, err, keep = ref
        realm = spec.get('realm', 'ocean')
        per_state = {}
        for state, fld in fields.items():
            got = _score(grid, fld, obs, err, keep, spec, regions)
            if got is None:
                continue
            per_state[state], fmap, dmap, _obs = got
            maps['%s/verif/%s_%s_k0' % (realm, name, state)] = fmap
            maps['%s/verif/%s_%s_diff_k0' % (realm, name, state)] = dmap
            per_state[RTOFS_FILE_KEYS[state]] = files[state]
        if per_state:
            per_state['file'] = os.path.basename(path)
            scores[name] = per_state
    return scores, maps, tried


def _reference(grid, cfg, name, entry, cycle, tried):
    """(path, value, error, valid mask) of a product at this cycle, or None;
    records in ``tried`` the file it resolved to or why it has none."""
    spec = PRODUCTS[name]
    path = product_path(cfg, name, cycle)
    tried[name] = reference_signature(cfg, name, cycle, spec)
    if path is None:
        # Say so. A configured product that resolves to nothing used to be
        # skipped in silence, so the report simply came out without the
        # section and the mistake -- usually a path that does not exist --
        # was only discovered by noticing an absent figure.
        print('  ! verification %s: no file for %s under %s (pattern %s)'
              % (name, cycle, entry['path'], entry['pattern']))
        return None
    if spec.get('interp_time'):
        return (path,) + tuple(load_product_in_time(grid, cfg, name, cycle,
                                                    spec))
    try:
        return (path,) + tuple(load_product(grid, path, spec, cycle))
    except ProductTimeError as exc:
        print('  ! verification %s: %s -- not scored' % (name, exc))
        tried[name] = 'refused: %s' % exc
        return None


def _score(grid, fld, obs, err, keep, spec, regions):
    """One field against one product: ({region: stats}, field map, field-
    minus-product map, product map), each masked to the shared valid points
    and, for a remove_mean product, as anomalies; None where none are
    shared."""
    if fld is None:
        return None
    sel = grid.mask & keep & np.isfinite(fld)
    if not np.any(sel):
        return None
    if spec.get('remove_mean'):
        # Both means over the SHARED points. ADT is only ~66% finite,
        # and its mean over its own domain (+0.300 m here) differs from
        # its mean over the points the model also has (+0.569 m) by
        # more than half the signal being measured.
        fld = fld - grid.wmean(fld, sel)
        obs = obs - grid.wmean(obs, sel)
    diff = fld - obs
    stats = {r: s for r, s in ((r, _stats(grid, diff, sel & m, err))
                               for r, m in regions.items()) if s}
    return (stats, np.where(sel, fld, np.nan), np.where(sel, diff, np.nan),
            np.where(sel, obs, np.nan))
