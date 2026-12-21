#!/usr/bin/env python3
"""Build the comparison page from caches precomputed per experiment.

The cheap half of the suite: it reads only the caches that
precompute_experiment.py wrote, so it re-runs in about a minute and can be
re-run freely while tuning what the page shows.

    python3 build_comparison.py experiments.yaml \\
            --cache /scratch/me/verif/3dvar/cache \\
            --cache /scratch/me/verif/letkf/cache \\
            --outdir /scratch/me/verif/page

Stages: rejoin the observations, render the figure sets, write the
scorecard, then assemble the HTML report.

Why the rejoin comes first
--------------------------
A cache precomputed for one experiment alone has no cross-experiment common
sample -- for it, "common" is just its own observations. Merging two such caches
and comparing them would score each experiment on a different set of
observations, which is exactly what the common sample exists to prevent: at the
sample cycle the LETKF thins sea-ice observations to ~9% of the 3DVar sample,
and the subset it keeps is the easier one, so an own-sample comparison
understates its disadvantage roughly five-fold.

So this re-reads only the observation files and rebuilds a genuine join across
every experiment on show -- seconds per cycle, against minutes for a full pass.
`--no-rejoin` skips it when those files are not reachable; the scorecard and the
report then say plainly that they are own-sample numbers.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import build_report  # noqa: E402
import compute_cycle  # noqa: E402
import plot_bkgerr  # noqa: E402
import plot_fronts  # noqa: E402
import plot_grep  # noqa: E402
import plot_obsbins  # noqa: E402
import plot_stability  # noqa: E402
import plot_obsspace  # noqa: E402
import plot_statespace  # noqa: E402
import plot_timeseries  # noqa: E402
import plot_tsdiag  # noqa: E402
import scorecard  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(
        description='Build the comparison page from precomputed caches.')
    ap.add_argument('config', nargs='?', default=None,
                    help='path to the experiments yaml (or use --config)')
    ap.add_argument('--config', dest='config_opt', default=None,
                    help='same as the positional argument')
    ap.add_argument('--cache', action='append', default=None,
                    help='a precomputed cache directory (repeatable); all are '
                         'read and merged')
    ap.add_argument('--outdir', default=None,
                    help='where the figures, scorecard and report go')
    ap.add_argument('--root', default=None,
                    help='override the experiment root (or $LETKF_VERIF_ROOT)')
    ap.add_argument('--no-rejoin', action='store_true',
                    help='do not rebuild the cross-experiment observation '
                         'join; scores fall back to each experiment\'s own '
                         'sample and are confounded by thinning and QC')
    ap.add_argument('--jobs', type=int, default=1,
                    help='cycles to process in parallel: passed to the '
                         'rejoin (compute_cycle.py --rejoin) and to the '
                         'binned, state-space, frontal, SSH-stability '
                         'and GREP figure stages; '
                         'the other figure, scorecard and report stages '
                         'have no --jobs option')
    ap.add_argument('--cycle', action='append', default=None,
                    help='rejoin only this cycle (repeatable), so the rejoin '
                         'can be split across nodes; the figure, scorecard '
                         'and report stages ignore it and read every cached '
                         'cycle')
    ap.add_argument('--hours', default='00',
                    help='UTC hours of the cycles to draw per-date state, '
                         'background, gridded-product and frontal-current '
                         'figures for (the '
                         'report puts a date menu over them); the latest '
                         'cycle is always included. Default "00"; "all" for '
                         'every cached cycle')
    ap.add_argument('--force', action='store_true',
                    help='redo the rejoin and redraw every figure; by default '
                         'a cycle whose cache has not changed since it was '
                         'joined or drawn is skipped')
    ap.add_argument('--tar', choices=('update', 'full', 'none'),
                    default='update',
                    help='the report tarball: append only what changed '
                         '(default), rewrite it whole, or skip it')
    ap.add_argument('--skip', action='append', default=None,
                    choices=['rejoin', 'obsspace', 'obsbins', 'statespace',
                             'timeseries', 'fronts', 'stability', 'grep',
                             'bkgerr', 'tsdiag',
                             'scorecard', 'report'],
                    help='skip a stage (repeatable)')
    a = ap.parse_args(argv)
    cfg_path = a.config or a.config_opt
    skip = set(a.skip or [])
    if a.no_rejoin:
        skip.add('rejoin')

    common = []
    if cfg_path:
        common.append(cfg_path)
    force = ['--force'] if a.force else []
    for flag, val in (('--outdir', a.outdir), ('--root', a.root)):
        if val:
            common += [flag, val]
    # The page's own cache goes FIRST, because the first entry is where new
    # results are written and the rejoin writes a merged cycle. Passing the
    # per-experiment caches first would overwrite one experiment's precomputed
    # cache with a merged one, quietly destroying the input to this step.
    if a.outdir:
        common += ['--cache', os.path.join(a.outdir, 'cache')]
    for c in a.cache or []:
        common += ['--cache', c]
    cycles = []
    for c in a.cycle or []:
        cycles += ['--cycle', c]

    stages = [
        ('rejoin', 'rejoining observations across experiments',
         lambda: compute_cycle.main(
             common + ['--rejoin', '--jobs', str(a.jobs)] + cycles + force)),
        ('obsspace', 'observation-space figures',
         lambda: plot_obsspace.main(common + ['--hours', a.hours] + force)),
        # --hours: the per-cycle state-space figures (cartopy maps, the most
        # expensive of the figure stages, about a minute per cycle) are drawn
        # for one cycle a day by default plus the latest; build_report.py
        # puts a date menu over the background-state and gridded-product
        # views and shows the latest cycle in section 03. The across-date
        # sequence figures (seq_*, hovmoller, 2-D increment) are unaffected:
        # that block reads the cache directly for every cycle regardless.
        ('obsbins', 'binned-departure and regression figures',
         lambda: plot_obsbins.main(
             common + ['--hours', a.hours, '--jobs', str(a.jobs)] + force)),
        ('statespace', 'state-space figures',
         lambda: plot_statespace.main(
             common + ['--hours', a.hours, '--jobs', str(a.jobs)] + force)),
        ('timeseries', 'cycling figures',
         lambda: plot_timeseries.main(common + force)),
        ('fronts', 'frontal-current figures',
         lambda: plot_fronts.main(
             common + ['--hours', a.hours, '--jobs', str(a.jobs)] + force)),
        ('stability', 'SSH cycling-stability diagnostics',
         lambda: plot_stability.main(common + ['--jobs', str(a.jobs)] + force)),
        # No-ops without a `grep:` block, and skips any month outside GREP's
        # 2020-2024 range, so it costs nothing on a realtime config.
        ('grep', 'monthly means against the GREP reanalysis ensemble',
         lambda: plot_grep.main(common + ['--jobs', str(a.jobs)] + force)),
        # Reads the D files directly, not the cache; nothing to draw (and no
        # error) where an archive keeps no *bkgerr_parametric_stddev.nc.
        ('bkgerr', 'parametric background-error (D) figures',
         lambda: plot_bkgerr.main(common + ['--hours', a.hours] + force)),
        # Argo (and any other profile platform with both T and S) on a
        # theta-S diagram, from '<cycle>_tsdiag.npz'; every cached cycle
        # pooled, and per month.
        ('tsdiag', 'T-S diagrams',
         lambda: plot_tsdiag.main(common + force)),
        ('scorecard', 'scorecard', lambda: scorecard.main(common)),
        ('report', 'HTML report',
         lambda: build_report.main(common + ['--tar', a.tar])),
    ]
    todo = [s for s in stages if s[0] not in skip]
    for i, (name, label, run) in enumerate(todo, 1):
        print('\n== [%d/%d] %s ==' % (i, len(todo), label), flush=True)
        rc = run()
        if rc:
            print('\n%s failed (exit %s)' % (name, rc))
            return rc

    if 'rejoin' in skip:
        print('\nNote: the observation join was skipped, so the scores are on '
              'each experiment\'s OWN sample and are confounded by differences '
              'in thinning and QC. Re-run without --no-rejoin where the '
              'observation files are reachable.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
