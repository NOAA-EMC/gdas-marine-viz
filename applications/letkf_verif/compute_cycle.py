#!/usr/bin/env python3
"""Compute every verification diagnostic for one or more cycles.

This is the only expensive step: it reads the multi-GB ensemble-variance and
increment files and the full observation diagnostics, and reduces them to a
small JSON (scalars, profiles, histograms) plus an NPZ of subsampled maps.
Everything downstream reads only the cache, so re-plotting is instant.

    python3 compute_cycle.py                 # every cycle in experiments.yaml
    python3 compute_cycle.py --cycle 2026042206
    python3 compute_cycle.py --force         # recompute cached cycles
"""

import argparse
import json
import os
import re
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import lv_atmos  # noqa: E402
import lv_obsbins  # noqa: E402
import lv_obsspace  # noqa: E402
import lv_plot  # noqa: E402
import lv_statespace  # noqa: E402
import lv_tsdiag  # noqa: E402
import lv_verif  # noqa: E402
from lv_common import (Grid, ObsSet, join_obs, load_config,  # noqa: E402
                       open_workdir, release_workdir,
                       select_experiments)


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return None if f != f else f          # NaN is not valid JSON
    if isinstance(o, (np.integer, int)):
        return int(o)
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    return o


def cycle_is_present(cfg, cycle):
    """Report which experiments have a usable directory for this cycle.

    Over a week of cycles some will be absent or half-written; those must be
    skipped without leaving a hollow cache file that later poisons the plots
    and the scorecard.
    """
    missing = [e.name for e in cfg['experiments']
               if not os.path.isdir(e.dir_for(cycle))]
    return missing


def observation_block(cfg, cycle, work, verbose=True):
    """Join every experiment's observations and reduce them.

    Shared by a full pass and by --rejoin, which needs exactly this and
    nothing else.

    An obs type is joined across whichever experiments PRESENT this cycle
    actually have it, not every experiment registered in the config, and not
    every experiment present this cycle either. Requiring every present
    experiment to share an obs type would silently drop it from the cache
    the moment even one experiment lacks it (a different QC config, a sensor
    one system doesn't assimilate) -- exactly the obs types most worth
    comparing. Each type's 'own' stats always cover whoever has it; its
    'common' stats cover the join across that same subset, so the sample is
    honest about who it actually spans (see common_experiments and
    lv_plot.type_sample, which reads it).
    """
    present = [e for e in cfg['experiments']
               if e.name not in cycle_is_present(cfg, cycle)]
    per_type = {}
    for e in present:
        try:
            files = e.obs_files(cycle, work)
        except FileNotFoundError as err:
            print('  ! %s: %s' % (e.name, err))
            continue
        for t, p in files.items():
            per_type.setdefault(t, {})[e.name] = p

    out, skipped, bins = {}, [], {}
    # the profile T and S types' common samples, kept (cut down to what the
    # pairing needs) until both of a platform's types have been read
    ts_parts = {}
    for obstype in sorted(per_type):
        paths = per_type[obstype]
        if verbose:
            print('  obs  %-32s' % obstype, end='', flush=True)
        own = {}
        for n, p in paths.items():
            try:
                own[n] = ObsSet(p, obstype)
            except (IndexError, KeyError, OSError) as err:
                # an empty or half-written diag (a glider file with no
                # locations and no ObsValue group has happened): that type
                # is dropped for this experiment and cycle, nothing else is
                print(' ! %s: unreadable (%s: %s) -- skipped'
                      % (n, type(err).__name__, err), flush=True)
        if not own:
            if verbose:
                print(' no readable file', flush=True)
            continue
        aligned, counts, common_pass = join_obs(own)
        out[obstype] = lv_obsspace.compute(
            obstype, aligned, counts, common_pass, own, cfg)
        # binned departures and obs-vs-model histograms on the same common
        # sample; the arrays go to '<cycle>_obsbins.npz', the fits to the
        # JSON beside the scalar metrics
        arrays, fits = lv_obsbins.compute(obstype, aligned, common_pass, cfg)
        for k, v in arrays.items():
            bins['obsbins/%s/%s' % (obstype, k)] = v
        out[obstype]['regression'] = fits
        if lv_tsdiag.is_pair_type(obstype):
            ts_parts[obstype] = lv_tsdiag.extract(aligned, common_pass)
        if verbose:
            n = list(counts.values())[0]['n_matched']
            missing = {e.name for e in present} - set(paths)
            note = ('  (missing from %s)' % sorted(missing)) if missing else ''
            print(' matched %8d  common-pass %8d%s'
                  % (n, common_pass.sum(), note))
        del own, aligned
    # T-S pairs: they travel with the bins and are split off into their own
    # file by write_obsbins
    for plat, (t, s) in lv_tsdiag.pairs(ts_parts).items():
        arrays = lv_tsdiag.compute(plat, ts_parts[t], ts_parts[s])
        bins.update(arrays)
        if verbose and arrays:
            print('  T-S  %-32s paired %8d'
                  % (plat, arrays['tsdiag/%s/obs/theta' % plat].size))
    return out, skipped, bins


def write_obsbins(cfg, cycle, bins):
    """'<cycle>_obsbins.npz' and '<cycle>_tsdiag.npz' from observation_block's
    arrays. The T-S file is written even when it holds nothing but its
    version, so rejoin_current can tell 'no pairs' from 'not computed'."""
    ts = {k: v for k, v in bins.items() if k.startswith('tsdiag/')}
    bins = {k: v for k, v in bins.items() if not k.startswith('tsdiag/')}
    if bins:
        bins['obsbins/version'] = np.array(lv_obsbins.VERSION)
        bp = os.path.join(cfg['cache'], '%s_obsbins.npz' % cycle)
        np.savez_compressed(bp + '.tmp.npz', **bins)
        os.replace(bp + '.tmp.npz', bp)
    ts['tsdiag/version'] = np.array(lv_tsdiag.VERSION)
    tp = os.path.join(cfg['cache'], '%s_tsdiag.npz' % cycle)
    np.savez_compressed(tp + '.tmp.npz', **ts)
    os.replace(tp + '.tmp.npz', tp)


def compute_cycle(cfg, cycle, grid, work, verbose=True):
    t0 = time.time()
    out = {'cycle': cycle,
           'experiments': {e.name: {'label': e.label, 'kind': e.kind}
                           for e in cfg['experiments']},
           'reference': cfg.get('reference'),
           # recorded so the plot layer subsamples the grid exactly the way
           # the cached maps were written, even if the config changes later
           'map_stride': int(cfg.get('map_stride', 2)),
           'obs': {}, 'state': {}}
    maps = {}
    verif_files = {}

    out['obs'], _, bins = observation_block(cfg, cycle, work, verbose)

    for e in cfg['experiments']:
        if verbose:
            print('  state %-32s' % e.name, end='', flush=True)
        res, m = lv_statespace.compute(grid, e, cycle, cfg)
        tried = res.pop(lv_statespace.VERIF_FILES_KEY, None)
        if tried is not None:
            verif_files[e.name] = tried
        # the forcing the ocean/ice background was driven by, when the
        # coupled atmosphere's surface history is archived
        atm, am = lv_atmos.compute(grid, e, cycle, cfg, grid.regions(cfg),
                                   int(cfg.get('map_stride', 2)))
        if atm:
            res['atmos'] = atm
            m.update(am)
        out['state'][e.name] = res
        for k, v in m.items():
            maps['%s/%s' % (e.name, k)] = v
        if verbose:
            realms = [k for k in res if isinstance(res[k], dict)
                      and k != 'atmos']
            bkg = [k for k in realms if res[k].get('has_background')]
            print(' %d realms, %d maps%s%s'
                  % (len(realms), len(m),
                     (', bkg %s' % '+'.join(bkg)) if bkg else ', no background',
                     ', atmos' if atm else ''))

    # the RTOFS nowcast against the same gridded products, beside the
    # experiments: once per day, at 00Z, not per experiment
    if lv_verif.rtofs_products(cfg) and lv_verif.rtofs_scored_at(cycle):
        if verbose:
            print('  state %-32s' % lv_verif.RTOFS, end='', flush=True)
        _check_rtofs_name(cfg)
        scores, m, tried = lv_statespace.rtofs_verification(grid, cycle, cfg)
        if scores:
            out['state'][lv_verif.RTOFS] = {'ocean': {'verif': scores}}
        for k, v in m.items():
            maps['%s/%s' % (lv_verif.RTOFS, k)] = v
        verif_files[lv_verif.RTOFS] = tried
        if verbose:
            print(' scored against %s' % (', '.join(sorted(scores)) or 'nothing'))

    out['elapsed_sec'] = round(time.time() - t0, 1)
    # carried out of band and written by run_one to its own file
    out[VERIF_FILES_KEY] = verif_files
    return out, maps, bins


# -- gridded products that arrive after their cycle was cached ---------------
#
# A cycle is cached once and never recomputed, but a product file can turn up
# later: the RTOFS nowcast for a cycle reaches HPSS a day or two after it, so
# a realtime run caches the newest cycles before their RTOFS files exist, and
# a product newly added to the config has nothing in the cycles cached before
# it. '<cycle>_verif.json' records, per experiment, the file each configured
# product was scored from (None: there was none); a cycle whose record lacks
# a product that now resolves is "stale", and run_one rescores just the
# verification for it -- the level-0 background and increment and the
# product files, seconds against minutes for a full pass. A cycle cached
# before this record existed counts as having tried nothing, so it is
# backfilled once.

VERIF_FILES_KEY = '_verif_files'


def _check_rtofs_name(cfg):
    """RTOFS is cached beside the experiments under lv_verif.RTOFS; an
    experiment of that name would be overwritten by it."""
    if any(e.name == lv_verif.RTOFS for e in cfg['experiments']):
        raise ValueError('an experiment is named %r, which the RTOFS nowcast '
                         'is cached as; rename it' % lv_verif.RTOFS)


def _verif_record_path(cfg, cycle):
    return os.path.join(cfg['cache'], '%s_verif.json' % cycle)


def _read_verif_record(cfg, cycle):
    try:
        with open(_verif_record_path(cfg, cycle)) as f:
            rec = json.load(f)
        return rec if isinstance(rec, dict) else {}
    except (OSError, ValueError):
        return {}


def _write_verif_record(cfg, cycle, rec):
    p = _verif_record_path(cfg, cycle)
    with open(p + '.tmp', 'w') as f:
        json.dump(rec, f, indent=1, sort_keys=True)
    os.replace(p + '.tmp', p)


def _record_from_cache(cfg, cycle):
    """The record a cycle cached before records existed would have had:
    a product with scores was tried (from the file its scores name), any
    other was not. Written out, so the cache JSON is read for this once."""
    try:
        with open(os.path.join(cfg['cache'], '%s.json' % cycle)) as f:
            state = json.load(f).get('state') or {}
    except (OSError, ValueError):
        return None
    rec = {}
    for name, st in state.items():
        verif = ((st or {}).get('ocean') or {}).get('verif') or {}
        if name == lv_verif.RTOFS:
            rec[name] = {}
            for p, s in verif.items():
                if isinstance(s, dict):
                    rec[name][p] = {
                        'rtofs_file': s.get('rtofs_file') or '',
                        # None, not '': a background scored before n024
                        # was is looked for again
                        'rtofs_bkg_file': s.get('rtofs_bkg_file'),
                        'product': lv_verif.reference_signature(
                            cfg, p, cycle, lv_verif.PRODUCTS[p]),
                    }
        else:
            rec[name] = {}
            for p, s in verif.items():
                if not isinstance(s, dict):
                    continue
                spec = lv_verif.PRODUCTS[p]
                if spec.get('interp_time'):
                    rec[name][p] = lv_verif.reference_signature(
                        cfg, p, cycle, spec)
                else:
                    rec[name][p] = s.get('file') or ''
    _write_verif_record(cfg, cycle, rec)
    return rec


def _is_final(old):
    """A record that is not to be retried: '' (the product does not apply
    to this experiment) or 'refused: ...' (its file failed the valid-time
    check, which a rerun would only repeat)."""
    return isinstance(old, str) and (old == '' or old.startswith('refused:'))


def _neighbour_arrived(cfg, cycle, p):
    """For a time-interpolated product: whether the neighbouring day's file
    is newer than the cycle's cache, i.e. arrived after it was scored."""
    if not lv_verif.PRODUCTS[p].get('interp_time'):
        return False
    parts = lv_verif.product_paths_in_time(cfg, p, cycle)
    try:
        scored = os.path.getmtime(os.path.join(cfg['cache'],
                                               '%s.json' % cycle))
    except OSError:
        return True
    for path, _w in parts[1:]:
        try:
            if os.path.getmtime(path) > scored:
                return True
        except OSError:
            pass
    return False


def _reference_current(cfg, cycle, p, old, current):
    """Whether the recorded reference ``old`` still stands against the
    inputs the product resolves to now (``current``, reference_signature).

    None was never resolved, so is retried once a file exists; '' and
    'refused: ...' are final. A plain file name from before signatures
    is current when it names the same principal file and, for a
    time-interpolated product, no neighbouring day's file has arrived
    since the cycle was cached -- so the change of record format does not
    by itself rescore every cached cycle.
    """
    if current is None or old == current or _is_final(old):
        return True
    if old is None:
        return False
    if isinstance(old, str) and isinstance(current, list) and current:
        return (old == current[0][0]
                and not _neighbour_arrived(cfg, cycle, p))
    return False


def verif_stale(cfg, cycle):
    """Experiments whose cached cycle could now be scored against a
    configured product it was not scored against when it was cached."""
    conf = lv_verif.configured(cfg)
    if not conf or not is_cached(cfg, cycle):
        return []
    if os.path.exists(_verif_record_path(cfg, cycle)):
        rec = _read_verif_record(cfg, cycle)
    else:
        rec = _record_from_cache(cfg, cycle)
        if rec is None:
            return []
    out = []
    signatures = {}

    def signature(p):
        # globs: resolved once per product, not once per experiment
        if p not in signatures:
            signatures[p] = lv_verif.reference_signature(
                cfg, p, cycle, lv_verif.PRODUCTS[p])
        return signatures[p]

    # only experiments this cache holds: another experiment's cycle, or one
    # added to the registry since, has nothing here to rescore
    for e in cfg['experiments']:
        if e.name not in rec:
            continue
        tried = rec[e.name] or {}
        if any(not _reference_current(cfg, cycle, p, tried.get(p),
                                      signature(p)) for p in conf):
            out.append(e.name)
    # RTOFS needs its own files and the product's; a cycle cached before RTOFS
    # was configured has no record of it and is scored once
    rprods = lv_verif.rtofs_products(cfg)
    if rprods and not lv_verif.rtofs_scored_at(cycle):
        # scored here before RTOFS was limited to 00Z: dropped once
        if lv_verif.RTOFS in rec:
            out.append(lv_verif.RTOFS)
    elif rprods:
        tried = rec.get(lv_verif.RTOFS) or {}
        for p in rprods:
            if not _rtofs_current(cfg, cycle, p, tried.get(p), signature(p)):
                out.append(lv_verif.RTOFS)
                break
    return out


def _rtofs_current(cfg, cycle, p, old, current):
    """Whether RTOFS's record for product ``p`` still stands: each of its
    files on disk now (the n000 analysis, and the n024 background, which
    reaches disk a day before it) was scored or refused, and the product's
    inputs are the ones scored against. ``current`` is the product's
    signature now; with none, or no RTOFS file, there is nothing to score."""
    paths = lv_verif.rtofs_state_paths(cfg, p, cycle)
    if current is None or not any(paths.values()):
        return True
    if isinstance(old, dict):
        for state, path in paths.items():
            got = old.get(lv_verif.RTOFS_FILE_KEYS[state])
            if path is not None and got != os.path.basename(path) \
                    and not _is_final(got):
                return False
        # the product's inputs, as scored
        return _reference_current(cfg, cycle, p, old.get('product'), current)
    if isinstance(old, str) and not _is_final(old):
        # a record from before product signatures and backgrounds: the n000
        # file alone; the product is judged as a legacy record of it
        return (old == os.path.basename(paths['ana'] or '')
                and paths['bkg'] is None
                and not _neighbour_arrived(cfg, cycle, p))
    return old is not None


def _verif_map_key(name, key):
    """The product a '<exp>/<realm>/verif/<key>' map belongs to, or None."""
    parts = key.split('/', 3)
    if len(parts) != 4 or parts[0] != name or parts[2] != 'verif':
        return None
    m = re.match(r'(.+?)_(obs|bkg|ana)(_diff)?_k\d+$', parts[3])
    return m.group(1) if m else None


def refresh_verif(cfg, cycle, grid, names, verbose=True):
    """Rescore only the gridded-product verification of a cached cycle.

    New scores replace a product's old ones; a product not rescored this
    time (its file since removed, say) keeps what the cache already had.
    Returns the products newly scored, per experiment.
    """
    jpath = os.path.join(cfg['cache'], '%s.json' % cycle)
    mpath = os.path.join(cfg['cache'], '%s_maps.npz' % cycle)
    with open(jpath) as f:
        data = json.load(f)
    maps = {}
    if os.path.exists(mpath):
        with np.load(mpath) as z:
            maps = {k: z[k] for k in z.files}
    rec = _read_verif_record(cfg, cycle)
    regions = grid.regions(cfg)
    stride = int(data.get('map_stride', cfg.get('map_stride', 2)))
    done = {}
    jobs = [
        (e.name, lambda e=e: lv_statespace.verification(
            grid, e, cycle, cfg, regions, stride))
        for e in cfg['experiments']
        if e.name in names and e.name in data.get('state', {})]
    if lv_verif.RTOFS in names and not lv_verif.rtofs_scored_at(cycle):
        _check_rtofs_name(cfg)
        # RTOFS is scored only at 00Z: drop what an older run cached here
        data.get('state', {}).pop(lv_verif.RTOFS, None)
        maps = {k: v for k, v in maps.items()
                if not k.startswith(lv_verif.RTOFS + '/')}
        rec.pop(lv_verif.RTOFS, None)
        done[lv_verif.RTOFS] = []
        if verbose:
            print('  verif %-32s dropped (scored at 00Z only)' % lv_verif.RTOFS)
    elif lv_verif.RTOFS in names:
        _check_rtofs_name(cfg)
        jobs.append((lv_verif.RTOFS, lambda: lv_statespace.rtofs_verification(
            grid, cycle, cfg, regions, stride)))
    for name, score in jobs:
        scores, vmaps, tried = score()
        blk = data.setdefault('state', {}).setdefault(name, {}) \
                  .setdefault('ocean', {})
        old = blk.get('verif') or {}
        for p, s in old.items():
            if p not in scores:
                scores[p] = s
                if tried.get(p) is None:
                    tried[p] = (s or {}).get('file', '') if isinstance(s, dict) else ''
        if scores:
            blk['verif'] = scores
        new = set(scores) - set(old) | {p for p in scores if p in old
                                        and scores[p] is not old[p]}
        for k in [k for k in maps if _verif_map_key(name, k) in new]:
            del maps[k]
        for k, v in vmaps.items():
            maps['%s/%s' % (name, k)] = v
        rec[name] = tried
        done[name] = sorted(new)
        if verbose:
            print('  verif %-32s %s' % (name, ', '.join(sorted(new)) or '-'))
    if not (data['state'].get(lv_verif.RTOFS) or {}).get('ocean', {}).get('verif'):
        data['state'].pop(lv_verif.RTOFS, None)
    tmp = jpath + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(_jsonable(data), f, indent=1)
    os.replace(tmp, jpath)
    if maps:
        np.savez_compressed(mpath + '.tmp.npz', **maps)
        os.replace(mpath + '.tmp.npz', mpath)
    _write_verif_record(cfg, cycle, rec)
    return done


def _obsbins_current(bpath):
    """The cycle's bins exist and were written by this version of
    lv_obsbins (its VERSION is bumped when the contents change)."""
    if not os.path.exists(bpath):
        return False
    try:
        with np.load(bpath) as z:
            return ('obsbins/version' in z.files
                    and int(z['obsbins/version']) >= lv_obsbins.VERSION)
    except (OSError, ValueError):
        return False


def _tsdiag_current(tpath):
    """The cycle's T-S pairs exist and were written by this version of
    lv_tsdiag."""
    if not os.path.exists(tpath):
        return False
    try:
        with np.load(tpath) as z:
            return ('tsdiag/version' in z.files
                    and int(z['tsdiag/version']) >= lv_tsdiag.VERSION)
    except (OSError, ValueError):
        return False


def is_cached(cfg, cycle):
    """The cycle already has a cache file (what run_one skips on)."""
    return os.path.exists(os.path.join(cfg['cache'], '%s.json' % cycle))


def rejoin_current(cfg, cycle):
    """The cycle's join in the page cache is still the right answer (what
    rejoin_one skips on).

    The join only changes when a source cache does: a page-cache file newer
    than every per-experiment file it merges is still the right answer, and
    re-reading 650 MB of observations to reproduce it was the one part of a
    rerun that scaled with the cycle count for nothing. (With the page cache
    as the only cache there is nothing to merge from, and the existing file
    is the answer by definition.)
    """
    jpath = os.path.join(cfg['cache'], '%s.json' % cycle)
    sources = [p for p in (os.path.join(root, '%s.json' % cycle)
                           for root in cfg['caches'][1:]) if os.path.exists(p)]
    bpath = os.path.join(cfg['cache'], '%s_obsbins.npz' % cycle)
    tpath = os.path.join(cfg['cache'], '%s_tsdiag.npz' % cycle)
    return (os.path.exists(jpath)
            and _obsbins_current(bpath)    # an older join predates the bins
            and _tsdiag_current(tpath)     # ... or the T-S pairs
            and (not sources or os.path.getmtime(jpath)
                 > max(map(os.path.getmtime, sources)))
            and not _page_has_stale_rtofs(cycle, jpath))


def _page_rtofs_unwanted(cfg, cycle):
    """RTOFS in the page cache's own copy of a cycle is not to be kept:
    there are source caches (which carry RTOFS wherever it belongs) or the
    cycle is not one RTOFS is scored at."""
    return bool(cfg['caches'][1:]) or not lv_verif.rtofs_scored_at(cycle)


def _page_has_stale_rtofs(cycle, jpath):
    """The page cache holds RTOFS at a cycle RTOFS is no longer scored at
    (cached before the 00Z-only rule), so the join must be redone to drop
    it. A source newer than the page is caught by the mtime test already."""
    if lv_verif.rtofs_scored_at(cycle):
        return False
    with open(jpath, 'rb') as f:
        if ('"%s"' % lv_verif.RTOFS).encode() not in f.read():
            return False                   # cheap: most pages never had it
    try:
        with open(jpath) as f:
            return lv_verif.RTOFS in (json.load(f).get('state') or {})
    except (OSError, ValueError):
        return False


def rejoin_one(cfg, cycle, work, verbose=True, force=False):
    """Recompute only the observation block, for every registered experiment.

    Merging caches from separate runs cannot rebuild the common sample, because
    each run only ever joined its own experiment. This re-reads the observation
    files (~650 MB per cycle against ~14 GB for a full pass) and rewrites the
    obs block with a genuine cross-experiment join, leaving the cached state
    and maps untouched.
    """
    jpath = os.path.join(cfg['cache'], '%s.json' % cycle)
    if not force and rejoin_current(cfg, cycle):
        return 'cached', 'join newer than its sources (--force to redo)'
    merged = None
    # The source caches first, the page cache (cfg['caches'][0], which this
    # writes) last. merge_cycle keeps the FIRST copy of each experiment's
    # state, and the obs block is rebuilt below whatever the order, so the
    # page cache's own copy must only fill in for an experiment no source
    # has: read first, it shadowed every source for good once written, and a
    # recomputed or rescored cycle never reached the page.
    for root in cfg['caches'][1:] + cfg['caches'][:1]:
        p = os.path.join(root, '%s.json' % cycle)
        if os.path.exists(p):
            with open(p) as f:
                data = json.load(f)
            if root == cfg['caches'][0] and _page_rtofs_unwanted(cfg, cycle):
                # the sources alone decide RTOFS: the page's copy filling in
                # would carry one scored before the 00Z-only rule forever
                data.get('state', {}).pop(lv_verif.RTOFS, None)
            merged = lv_plot.merge_cycle(merged, data)
    if merged is None:
        return 'absent', 'nothing cached for this cycle'

    obs, _, bins = observation_block(cfg, cycle, work, verbose)
    if not obs:
        return 'empty', 'no observation types resolved'
    merged['obs'] = obs
    write_obsbins(cfg, cycle, bins)
    merged['experiments'] = {e.name: {'label': e.label, 'kind': e.kind}
                             for e in cfg['experiments']}
    merged['reference'] = cfg.get('reference')
    tmp = jpath + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(_jsonable(merged), f, indent=1)
    os.replace(tmp, jpath)
    return 'ok', '%s (obs block rejoined)' % jpath


def run_one(cfg, cycle, grid, work, force=False, verbose=True,
            keep_work=False):
    """Compute and cache one cycle. Returns (status, detail)."""
    jpath = os.path.join(cfg['cache'], '%s.json' % cycle)
    if not force and is_cached(cfg, cycle):
        stale = verif_stale(cfg, cycle)
        if not stale:
            return 'cached', 'already computed (--force to redo)'
        done = refresh_verif(cfg, cycle, grid, stale, verbose)
        return 'ok', '%s (verification rescored: %s)' % (jpath, '; '.join(
            '%s %s' % (n, ','.join(p) or 'nothing new')
            for n, p in done.items()))

    # NOT gated on cycle_is_present() here: that only checks each
    # experiment's OWN analysis directory for this cycle, but a var-kind
    # experiment's background is looked up under a DIFFERENT (earlier)
    # cycle's directory entirely (see Experiment.background). An experiment
    # with no analysis of its own this cycle can still have a real
    # background -- 3dvar-rt fetched only 00Z, so 06/12/18Z have no analysis
    # directory, but DO have a background whenever the previous 00Z cycle's
    # forecast is on disk. compute_cycle() already handles a missing
    # directory per lookup (each returns None, nothing crashes); gating the
    # whole cycle up front on analysis-directory presence discarded that
    # background before it was ever looked for.
    out, maps, bins = compute_cycle(cfg, cycle, grid, work, verbose)
    verif_files = out.pop(VERIF_FILES_KEY, {})
    has_state = any(r.get('has_background') or r.get('has_increment')
                    for exp_state in out['state'].values()
                    for r in exp_state.values() if isinstance(r, dict))
    if not out['obs'] and not has_state:
        missing = cycle_is_present(cfg, cycle)
        if missing:
            return 'absent', 'no directory for %s' % ', '.join(missing)
        return 'empty', 'no observation types resolved; nothing cached'

    tmp = jpath + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(_jsonable(out), f, indent=1)
    os.replace(tmp, jpath)                 # never leave a half-written cache
    if maps:
        mp = os.path.join(cfg['cache'], '%s_maps.npz' % cycle)
        np.savez_compressed(mp + '.tmp.npz', **maps)
        os.replace(mp + '.tmp.npz', mp)
    write_obsbins(cfg, cycle, bins)
    # after the cache it describes, so a record never names a cycle that
    # is not cached; without one the cycle is simply rescored once
    _write_verif_record(cfg, cycle, verif_files)
    if not keep_work:
        # the extracted observations are ~1 GB per cycle and nothing
        # downstream reads them; only the cache is needed from here on
        release_workdir(work, cycle, [e.name for e in cfg['experiments']])
    return 'ok', '%s (%.0fs)' % (jpath, out['elapsed_sec'])


def _rejoin_worker(args):
    """Top-level so it pickles; each process loads its own config and workdir.

    Mirrors _worker()'s reasoning below: every option that shapes the config
    must be carried here explicitly -- a parallel --rejoin silently dropping
    --experiment would rejoin the full registry instead of the requested
    subset -- and each process needs its own workdir handle rather than
    sharing the parent's (not picklable, and the observation extraction it
    manages is per-process scratch space anyway).
    """
    config, root, outdir, cache, experiment, cycle, keep_work, force = args
    cfg = load_config(config, root, outdir, cache)
    cfg = select_experiments(cfg, experiment)
    work = open_workdir(cfg)
    try:
        status, detail = rejoin_one(cfg, cycle, work, verbose=False,
                                    force=force)
    except Exception as e:                 # one bad cycle must not kill the run
        status, detail = 'failed', '%s: %s' % (type(e).__name__, str(e)[:120])
    if status == 'ok' and not keep_work:
        release_workdir(work, cycle, [e.name for e in cfg['experiments']])
    return cycle, status, detail


def _worker(args):
    """Top-level so it pickles; each process loads its own config and grid.

    Every option that shapes the config must be carried here explicitly. It
    used to take neither `cache` nor `experiment`, so `--jobs > 1` silently
    dropped both: a per-experiment precompute computed every experiment into
    what was meant to be one experiment's cache. The parallel branch needs more
    than one cycle, so a single-cycle test never reaches it.
    """
    (config, root, outdir, cache, experiment,
     cycle, force, no_maps, keep_work) = args
    cfg = load_config(config, root, outdir, cache)
    cfg = select_experiments(cfg, experiment)
    if no_maps:
        cfg['map_levels'] = []
    grid = Grid(cfg['grid'])
    work = open_workdir(cfg)
    try:
        return (cycle,) + run_one(cfg, cycle, grid, work, force,
                                  verbose=False, keep_work=keep_work)
    except Exception as e:                 # one bad cycle must not kill the run
        return cycle, 'failed', '%s: %s' % (type(e).__name__, str(e)[:120])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('config', nargs='?', default=None,
                    help='path to the experiments yaml (or use --config)')
    ap.add_argument('--config', dest='config_opt', default=None,
                    help='same as the positional argument')
    ap.add_argument('--root', default=None,
                    help='override every experiment root (or $LETKF_VERIF_ROOT)')
    ap.add_argument('--outdir', default=None,
                    help='send cache/figs/report/scorecard here '
                         '(or $LETKF_VERIF_OUTDIR)')
    ap.add_argument('--cache', action='append', default=None,
                    help='extra cache directory to read and merge (repeatable); '
                         'the first is where new results are written')
    ap.add_argument('--cycle', action='append', default=None,
                    help='cycle YYYYMMDDHH (repeatable); default: all in config')
    ap.add_argument('--force', action='store_true',
                    help='recompute cycles that are already cached')
    ap.add_argument('--no-maps', action='store_true',
                    help='skip the 2-D map extraction (faster)')
    ap.add_argument('--keep-work', action='store_true',
                    help='keep the extracted observations after caching '
                         '(~1 GB per cycle); they are removed by default')
    ap.add_argument('--rejoin', action='store_true',
                    help='recompute only the observation block for the full '
                         'registry and merge it into the cache; use after '
                         'merging caches from separate runs')
    ap.add_argument('--experiment', action='append', default=None,
                    help='restrict to this experiment (repeatable); the whole '
                         'registry is used when omitted')
    ap.add_argument('--jobs', type=int, default=1,
                    help='cycles to compute in parallel (also applies to '
                         '--rejoin); they are independent, and the work is '
                         'I/O bound')
    a = ap.parse_args(argv)
    a.config = a.config or a.config_opt

    cfg = load_config(a.config, a.root, a.outdir, a.cache)
    cfg = select_experiments(cfg, a.experiment)
    cycles = [str(c) for c in a.cycle] if a.cycle else cfg['cycles']
    os.makedirs(cfg['cache'], exist_ok=True)
    print('%d cycle(s), cache %s' % (len(cycles), cfg['cache']))

    results = []
    parallel = a.jobs > 1 and len(cycles) > 1
    if a.rejoin and parallel:
        # rejoin re-reads observation files (~650 MB/cycle) but touches
        # neither the grid nor cached state/maps -- the same
        # independent-and-I/O-bound reasoning --jobs already applies to a
        # full compute, just against rejoin_one() instead of run_one().
        from concurrent.futures import ProcessPoolExecutor
        tasks = [(a.config, a.root, a.outdir, a.cache, a.experiment,
                  c, a.keep_work, a.force) for c in cycles]
        with ProcessPoolExecutor(max_workers=a.jobs) as ex:
            for cycle, status, detail in ex.map(_rejoin_worker, tasks):
                results.append((cycle, status, detail))
                print('  %-11s %-8s %s' % (cycle, status, detail))
    elif a.rejoin:
        work = open_workdir(cfg)
        for cycle in cycles:
            print('%s:' % cycle)
            try:
                status, detail = rejoin_one(cfg, cycle, work, force=a.force)
            except Exception as e:
                status, detail = 'failed', '%s: %s' % (type(e).__name__, e)
            if status == 'ok' and not a.keep_work:
                release_workdir(work, cycle, [e.name for e in cfg['experiments']])
            results.append((cycle, status, detail))
            print('  %s: %s' % (status, detail))
    elif parallel:
        from concurrent.futures import ProcessPoolExecutor
        tasks = [(a.config, a.root, a.outdir, a.cache, a.experiment,
                  c, a.force, a.no_maps, a.keep_work) for c in cycles]
        with ProcessPoolExecutor(max_workers=a.jobs) as ex:
            for cycle, status, detail in ex.map(_worker, tasks):
                results.append((cycle, status, detail))
                print('  %-11s %-8s %s' % (cycle, status, detail))
    else:
        grid = Grid(cfg['grid'])
        work = open_workdir(cfg)
        if a.no_maps:
            cfg['map_levels'] = []
        for cycle in cycles:
            print('%s:' % cycle)
            try:
                status, detail = run_one(cfg, cycle, grid, work, a.force,
                                         keep_work=a.keep_work)
            except Exception as e:
                status, detail = 'failed', '%s: %s' % (type(e).__name__, e)
            results.append((cycle, status, detail))
            print('  %s: %s' % (status, detail))

    tally = {}
    for _, s, _d in results:
        tally[s] = tally.get(s, 0) + 1
    print('\nsummary: ' + ', '.join('%d %s' % (v, k)
                                    for k, v in sorted(tally.items())))
    bad = [(c, d) for c, s, d in results if s in ('failed', 'empty')]
    for c, d in bad:
        print('  ! %s %s' % (c, d))
    return 1 if any(s == 'failed' for _, s, _d in results) else 0


if __name__ == '__main__':
    raise SystemExit(main())
