# LETKF Verification

## TL;DR

```bash
# One directory per comparison: the config plus a symlink to the driver
mkdir /my/verifs/realtime && cd /my/verifs/realtime
cp /path/to/letkf_verif/experiments.yaml .                          # edit it
ln -s /path/to/letkf_verif/run_verif.sh .

# Precompute every experiment, then build the comparison page
sbatch run_verif.sh                       # sbatch --time=02:00:00 run_verif.sh to resize
#   -> precompute-<exp>/, page/letkf_verification.html, letkf_verification.tar, slurm-<jobid>.log
```

Env knobs: `PRECOMPUTE_OPTS=--force`, `BUILD_OPTS`, `HOURS`, `GRIDSPEC`, `VENV`.
Details in [Running it](#running-it-one-directory-per-comparison); cron-driven
updates in [Daily updates](#daily-updates).

Scores any number of marine DA experiments — LETKF or 3DVar, in any mix —
against a chosen reference, per 6-hourly cycle, and assembles a single
self-contained HTML report. Three kinds of evidence go into it:

- **Observation space** — O&minus;B and O&minus;A per obs type, on a *common
  sample* so thinning and QC differences cannot flatter one experiment; plus
  Desroziers ratios, rank histograms, CRPS and spread&ndash;skill.
- **State space** — increment magnitude and ensemble spread against depth,
  globally and by region; increment, spread-reduction and applied-inflation
  maps; the three stages of the ensemble spread (background, analysis,
  post-inflation).
- **Gridded analyses** — the surface state against three daily L4 products
  produced outside the system: CMEMS ADT, CMEMS SSS and OSTIA SST.
- **Monthly means against GREP** — optional. Three independent ocean
  reanalyses of the *same month*, full depth: heat and salt content through
  time, monthly-mean T/S/u/v sections and difference maps. The spread between
  the members is the yardstick a model&minus;GREP difference is read against.
  2020&ndash;2024 only.
- **Frontal-current placement** — optional, single-cycle regional maps of
  geostrophic speed against Copernicus ADT. A common absolute speed threshold
  within each box shows broad and branching-current footprints without forcing
  them into one artificial axis.

## Two stages

The expensive work is per experiment and is done once; everything the page needs
afterwards is read from that cache.

```bash
# 1. Precompute, one experiment per job. Give each its own --outdir so they
#    can run in parallel.
python3 precompute_experiment.py my_experiments.yaml \
        --experiment 3dvar_ctl --outdir /scratch/me/verif/3dvar &
python3 precompute_experiment.py my_experiments.yaml \
        --experiment letkf_v1  --outdir /scratch/me/verif/letkf &
wait

# 2. Build the comparison page across the caches.
python3 build_comparison.py my_experiments.yaml \
        --cache /scratch/me/verif/3dvar/cache \
        --cache /scratch/me/verif/letkf/cache \
        --outdir /scratch/me/verif/page
```

`preflight.py my_experiments.yaml` checks the python stack, the grid file, the
cartopy coastline data and whether every experiment's files actually resolve,
before you commit to a long job. `--experiment` scopes it to one.

**The config is always explicit**, and every relative path inside it — `grid:`,
an experiment `root:`, `outdir:` — resolves against the config file's own
directory. Nothing is ever relative to this application directory, so nothing is
ever written into the checkout. Copy `experiments.example.yaml` somewhere of
your own and edit it.

### Why step 2 re-reads the observations

A cache precomputed for one experiment alone has no cross-experiment common
sample: for it, "common" is just its own observations. Comparing two such caches
directly would score each experiment on a *different* set of observations —
which is the confound the common sample exists to remove. At the sample cycle
the LETKF thins sea-ice observations to ~9% of the 3DVar sample, and the subset
it keeps is the easier one, so the own-sample comparison reports **+0.9%** where
the like-for-like one reports **+5.5%**.

So `build_comparison.py` first rebuilds a genuine join across every experiment on
show. That re-reads only the observation files — seconds per cycle, against
minutes for a full pass. `--no-rejoin` skips it when those files are not
reachable; the scorecard and report then say plainly that the numbers are
own-sample. The per-experiment caches are never modified: the rejoined cycle is
written into the page's own output directory.

## Outputs

Everything lands under `--outdir`.

| File | Description |
|---|---|
| `letkf_verification.html` | The report, thirteen linked pages (`_02_usage` … `_13_ts`); figures are linked from `figs/`, not embedded (`build_report.py --embed` inlines them) |
| `letkf_verification.tar` | The pages plus every figure they link, laid out so the links hold once unpacked; written on every run |
| `scorecard.md` | Every experiment against the reference, with a paired Wilcoxon test over cycles |
| `figs/obs_*.png` | Departures, consistency, rank histograms, spread&ndash;skill, profiles by region |
| `figs/atmos_maps_<cycle>.png`, `figs/atmos_region_<region>.png` | Atmospheric forcing over the ocean (10 m wind, stress, net heat flux, precipitation, 2 m temperature) from the coupled atmosphere history: per-cycle maps and regional means against cycle (section 10) |
| `figs/obsbins_{map,reg,sec}_<type>_<cycle\|all>.png` | Binned O&minus;B / O&minus;A / count / obs-error maps, observation-vs-model regressions, depth&times;latitude sections; per `--hours` cycle and pooled over every cycle |
| `figs/state_*.png` | Increment and spread profiles, increment / spread-reduction / inflation maps, vertical sections of the increment |
| `figs/verif_maps_<product>_<cycle>.png` | Product beside each experiment's background and analysis, one per rendered cycle (`--hours`, 00z plus the latest by default; the background-state and WOA figures are tagged the same way and the report puts a date menu over them) |
| `figs/verif_diff_<product>.png` | Model minus product |
| `figs/front_strong_<region>_<cycle>.png` | Optional geostrophic-speed footprint for one configured current box, one per rendered cycle (`--hours`) |
| `figs/seq_<realm>_incr_<field>_<cycle\|all>.png` | One increment map per field and cached cycle, all dates of a field on one colour scale; `_all` is the mean increment over every cached cycle (the systematic correction) on its own scale, the default in the report's date menu |
| `figs/cycle_*.png` | Everything against cycle: obs fit, obs counts, gridded-analysis scores, background drift |
| `figs/grep_content_<band>_region_<region>.png` | Heat and salt content through time over a depth band: the model at every cycle against each GREP reanalysis member's monthly mean, as the equivalent band-mean temperature and salinity (section 11) |
| `figs/grep_sections_<var>[_0-Nm]_<YYYYMM>.png`, `figs/grep_bias_{heat,salt}_<band>_<YYYYMM>.png` | Monthly-mean T/S/u/v sections with one column per GREP member beside each experiment, and the model-minus-member band-mean difference maps |
| `grep_content_<exp>.csv`, `grep_content_grep.csv`, `grep/*.npz`, `grep/cycles/<exp>/<cycle>.npz` | The content series behind those figures, the cached monthly reductions, and each background's own reduction for a month still filling (so a daily run reads only the new cycles; removed once the month is complete). The backgrounds are reduced `--jobs`-way in parallel |
| `figs/ts_{density,contour,bias}_<platform>_<region>_<depth>_<all\|YYYYMM>.png` | T&ndash;S diagrams (section 13): for every profile platform with both temperature and salinity (Argo, gliders, moorings, ...), potential temperature against salinity on the common sample, observations, background and analysis side by side per experiment, as log-density histograms (`density`) and as contours over the observed density (`contour`), and model&minus;observed &theta; and S averaged in &sigma;<sub>0</sub> classes; per region and `ts_diagram:` depth range, pooled over every cycle and per calendar month |
| `figs/cycle_ssh_stability_<exp>.png`, `ssh_stability_<exp>.{csv,json}` | SSH cycling-stability metrics per cycle and region (increment size, persistence, rejection, small/grid-scale variance, shock, on-track index) with fitted trends and a flagged verdict (section 07) |
| `cache/` | The per-cycle reductions (`<cycle>.json`, `_maps.npz`, `_obsbins.npz`, `_tsdiag.npz`); the report never re-reads model output. `_tsdiag.npz` keeps every paired T/S level rather than a reduction (~10 MB a cycle with Argo and three experiments), so depth range, region and period stay plot-time choices. A cache from before it existed is backfilled by the next rejoin, which treats a cycle without one as out of date |
| `figs/.fresh-<stage>.json` | What each plot stage drew from which inputs; a rerun skips units whose inputs have not changed (`--force` redraws) |

## Configuration

`experiments.example.yaml` is the template. The parts worth knowing:

| Key | What it does |
|---|---|
| `experiments:` | The registry. `kind: var` or `kind: letkf`; `stem` is a template in `{Ymd}` and `{HH}` and the suite globs beneath it |
| `cycles:` | An explicit list, or `{start, stop, step}` with an inclusive stop |
| `grid:` | soca gridspec, or a ~7 MB slim copy made by `make_gridfile.py` |
| `regions:` | Named lat/lon boxes for the regional profiles; `global` is always included |
| `verification:` | One directory per gridded product — they come from unrelated archives, so each names its own. `adt`, `sss`, `sst` and `icec` (OSTIA sea-ice fraction against `aice_h`); an experiment with no ocean history is scored for SST/SSS from the `sst_h`/`sss_h` in its sea-ice history. `rtofs:` (the directory `display_diags/get_hpss_rtofs.py` downloads into) scores the operational RTOFS nowcast against the same products, drawn beside the experiments as a grey line and a last map column: its SSH, SSS, SST and ice concentration, binned from HYCOM's 1/12&deg; grid into the model cells (needs scipy), at 00Z cycles only (the analysis that starts each daily nowcast run; 06/12/18Z are the model's drift from it and score worse through the day) whose nowcast file is on disk, SSH with the mean removed as the model's is. Its analysis is that 00Z nowcast (`n000`) and its background the previous day's run 24 h on, valid at the same time (`n024`), so it fills the background and analysis rows and lines as an experiment does. That background is 24 h old where an experiment's is 6 h, so compare it with RTOFS's own analysis rather than with the experiments' backgrounds. RTOFS assimilates altimetry, SST and ice itself, so those three scores are not independent of the products |
| `obs_bins:` | `deg` (bin spacing), `insitu_deg` (the in situ types' spacing, never finer than `deg`; default 3), `limits` (colour-scale bounds per obs type or prefix), `layers` (depth layers the profile types' maps are also binned in; default 0–10 m, 0–300 m, 300 m–bottom) for the binned departures (section 09) |
| `frontal_analysis:` | Optional ADT-gradient diagnostic for the `--hours` cycles; configures current boxes and shared absolute speed thresholds. Each var experiment also needs `analysis_pattern:` for its written ocean analysis state; an LETKF without one falls back to its ensemble-mean prior + increment. |
| `ts_diagram:` | `depth_ranges` (m, `[[top, bottom], ...]`; default 0&ndash;6000, 0&ndash;500 and 500&ndash;2000 m) the T&ndash;S diagrams are drawn for (section 13); regions are `global` plus the basins and `regions:` boxes. A view setting, so it needs no recompute |
| `depth_max:` | Cut every depth panel at N metres; a view setting, so it needs no recompute |
| `sections:` | `zonal` latitudes and `meridional` longitudes to cut vertical sections of the increment and background along. A zonal line is one grid row, a true latitude circle only to ~64&deg;N; anything above 65&deg;N is drawn but flagged by `preflight.py`, by `plot_statespace.py` and on the panel |
| `grep:` | Optional. Monthly means against the GREP multi-reanalysis ensemble (section 11). Presence of the block turns it on; GREP covers **2020&ndash;2024 only**, and a run outside that window is skipped silently. The field averaged is the ocean background valid at each cycle (`Experiment.background()`, f006 of cycle&minus;6 for `kind: var`), so a per-experiment `background:` override is honoured. `bands` (default 0&ndash;300 m and 300&ndash;1000 m), `members`, `section_hour` (cycles entering the section means, default one a day), `min_cycles`/`min_coverage` (what counts as a month). Velocity panels need `cos_rot`/`sin_rot` in the grid file &mdash; without them they are limited to transects south of the tripolar fold |
| `map_limits:` | Fixed (vmin, vmax) per state variable/level, so a map figure's color scale holds across cycles and experiments instead of being recomputed per figure; optional, per-hemisphere override for ice thickness/snow depth |

## Running it: one directory per comparison

The code stays in this checkout; a comparison lives in a directory of its own
holding the config, the grid and two symlinks:

```bash
mkdir /my/verifs/realtime && cd /my/verifs/realtime
cp /path/to/letkf_verif/experiments.example.yaml experiments.yaml   # and edit it
ln -s /path/to/letkf_verif/run_verif.sh /path/to/letkf_verif/run_daily.sh .
sbatch run_verif.sh                       # one build; slurm-<jobid>.log lands here
```

`run_verif.sh` reads the `experiments.yaml` in the directory it was submitted
from and writes everything beside it (`precompute-<exp>/`, `page/`, the
tarball); it finds the application through the symlink, so no path needs
editing. Slurm sizing beyond its header goes on the command line
(`sbatch --nodes=4 --time=02:00:00 run_verif.sh`). `PRECOMPUTE_OPTS=--force`,
`BUILD_OPTS`, `HOURS`, `GRIDSPEC`, `WORKER_GB` and `VENV` are read from the
environment.

The job uses every node it is given (whole nodes: `--exclusive --mem=0`).
Each precompute chunk, rejoin chunk and figure stage is its own `srun` step,
placed on the node with the most room and held to `WORKER_GB` (default 5) of
memory per worker process plus one share for its parent; the cycles of each
experiment, and of the rejoin, are split into at least as many chunks as there
are nodes. A step that outgrows its memory is killed alone, with "oom-kill" in
its log and its peak in `sacct -j <jobid> --format=JobID,MaxRSS,MaxRSSNode,State`;
raise `WORKER_GB` or add nodes. Stage 1 runs in one wave while nodes &times;
(node memory / `WORKER_GB`) covers the cycles on disk; beyond that the chunks
queue for room.

### Daily updates

`./run_daily.sh` in that directory is the cron entry point. It advances the
config's cycle window to the newest complete cycle on disk (`newest_cycle.py`:
analysis directory, ocean increment and the following forecast all present, for
any configured experiment; `cycles:` must be the `{start, stop, step}` form,
`start` is yours, `stop` is what the script advances), submits `run_verif.sh`
with `sbatch --wait`, and on success stamps `daily/LAST_SUCCESS` and runs
`$RSYNC_HOOK` if set — the place for the rsync to the web server. A lock keeps
two runs from overlapping; logs and the Slurm output land under `daily/`.
`SBATCH_OPTS` carries per-comparison Slurm sizing; `SBATCH_CMD="echo sbatch"`
dry-runs the driver.

```
30 2 * * * cd /my/verifs/realtime && ./run_daily.sh >> daily/cron.log 2>&1
```

Because every stage caches per cycle and per figure, a daily run costs the new
cycles (about 4 min each in stage 1, in one parallel wave) plus a few minutes of
stage 2; a cycle that arrives late (an archive fetched afterwards) is picked up
by the next run, since absent cycles are never cached. A gridded-product file
that arrives late works the same way: each cycle's `<cycle>_verif.json`
records the file every product was scored from, and a cached cycle missing a
product whose file has since appeared (RTOFS reaches HPSS a day or two after
its cycle; a product newly added to the config has never been scored) gets
just its verification rescored, and then its page join is redone.

### HPSS retrieval followed by comparisons

On Ursa, `run_archive_verif.sh` combines the HPSS retrieval with the baseline,
realtime and stream2 comparisons under
`/scratch3/NCEPDEV/da/Andrew.Eichmann/vrfy/comparisons`. It uses the same EVA
module, archive config and destination as the existing HPSS cron job, but runs
the retrieval script from this checkout. Replace the old HPSS cron entry rather
than running both: the combined driver's lock only covers its own invocations.
For example, with cron output redirected to a writable log:

```cron
0 6 * * * bash -l /path/to/gdas-marine-viz/applications/letkf_verif/run_archive_verif.sh >> /path/to/archive-verif.log 2>&1
```

After a successful retrieval, each comparison's `cycles.stop` advances (never
backwards) to the latest `last_extracted_cycle` among its configured
experiments. Experiment roots must resolve to active entries in the HPSS YAML,
and each must have a valid `cycles.yaml`. Each comparison is submitted from its
own directory, even if the stop did not change, so a failed job or late-arriving
experiment can be retried. Submissions run concurrently; the driver reports
their job IDs without waiting for the comparison jobs. Extraction failures leave
the tracker at the last fully extracted cycle and prevent all submissions;
submission failures are reported after trying the others. Comparison job
failures cannot be reported by this driver after it exits; inspect Slurm status
and each comparison's `slurm-<jobid>.log`. Individual stage failures can be advisory.

The same cron invocation also generates cycle diagnostics for every active
`pslot` in the archive YAML. Each needs
`<cycle-root>/<pslot>/run/vrfy_config.yaml`, with matching `pslot`,
`base_exp_path` (the downloaded archive directory), and `vrfyout`
(`<cycle-root>/<pslot>`). The default cycle root is
`/scratch3/NCEPDEV/da/Andrew.Eichmann/vrfy`; set `--cycle-root` to override it.
Missing or mismatched configurations are reported as errors while the other
experiments continue.

On the first invocation, the driver saves each existing download tracker as
the plotting baseline **before** retrieval; it plots only cycles downloaded
after that baseline, filtered by the config's `cycs`. It retains a separate
checkpoint beside the lock (`.archive-verif.lock.cycles.yaml`, or
`--cycle-state PATH`), including when retrieval fails partway through. Preserve
this file to retry unfinished cycles; deleting it resets the baseline to the
current download trackers. All selected plotting jobs are submitted with
`sbatch --wait`; once they succeed, `run_vrfy.py` regenerates that
experiment's manifest and static gallery (`index.html`) itself, and the driver
waits for it. A failed submission, plotting job,
or gallery update leaves the checkpoint unchanged, so the batch is retried
on the next invocation. Galleries are also refreshed when there are no new
cycles. Unlike the external `update_all`, this does not delete logs, jobcards,
CSS, or intermediate YAML files.

A lock prevents simultaneous driver invocations. Before retrieval, `squeue`
checks for active jobs submitted by this driver and skips the run if any remain,
including jobs for comparisons not selected for this invocation, so a later
cron invocation cannot rewrite the configs or data while those jobs are pending
or running. Cycle plotting jobs use the same job-name prefix, so they are also
detected if the driver is interrupted. The check fails closed if Slurm cannot
be queried. Manual jobs, jobs from older versions of the driver, and
`run_daily.sh` are not covered by this check or the lock.

The driver accepts `--archive-config PATH`, repeated `--comparison DIR`,
`--lock PATH`, `--sbatch PATH`, and `--squeue PATH` for other installations.
Its default lock is in the comparisons directory. Existing per-cycle caches
are not invalidated when previously cached partial data is supplemented; use
the existing `PRECOMPUTE_OPTS=--force` when those caches need rebuilding.

#### RTOFS nowcasts

After `archive_and_verify.py` finishes, and even if it fails,
`run_archive_verif.sh` runs `../display_diags/get_hpss_rtofs.py`. That script
pulls two hours of the operational RTOFS 2D nowcast,
`rtofs_glo_2ds_{n000,n024}_{diag,ice,prog}.nc`, from the daily
`com_rtofs_v*_rtofs.YYYYMMDD.nc.tar` archives under
`/NCEPPROD/1year/hpssprod/runhistory/rhYYYY/YYYYMM/YYYYMMDD/`. The member
names have no date, so each day goes into its own
`/scratch3/NCEPDEV/da/Andrew.Eichmann/stmp/hpss/rtofs/YYYYMMDD/`. Each run
lists HPSS for every year from `--start` (default `20260101`) and downloads
every day without a local directory, so gaps are filled too. A day is extracted
into `.partial.YYYYMMDD`, checked for all six files (`htar` exits 0 even when
a member is missing), and only then renamed into place. A failed day is
reported, the script moves on to the next day, and the failed day is retried on
the next run. Three failures in a row end the run. The script has its own lock
in the destination directory. Pass options such as `--max-days N`, `--end
YYYYMMDD` or `--dest DIR` through `RTOFS_OPTS`; `--dry-run` lists the pending
days.

In an archive written on day D, `n000` is the nowcast at 00Z of D-1, which the
verification scores as RTOFS's analysis for that cycle. `n024` is the same run
24 h on, at 00Z of D, which it scores as the background for the D 00Z cycle.
The 06/12/18Z hours are not pulled, since RTOFS is scored at 00Z only.

Day directories downloaded before `n024` was pulled are not revisited by
`get_hpss_rtofs.py`. Fill them once with
`../display_diags/backfill_rtofs_n024.py`. It finds every day directory
without the `n024` files, extracts only those from that day's archive, and
moves them in. It takes the same lock as the download, accepts `--start`,
`--end`, `--max-days` and `--dry-run`, and is safe to stop and rerun. With
`--prune-intraday` it also deletes the `n006`/`n012`/`n018` files that are no
longer read. The run history keeps a year, so days older than that can no
longer be filled. Run it soon.

## Relationship to `statestats_ostia`

Both compare a model surface state to OSTIA, and both read the same
`ostia_raw/YYYY/MM/` layout. They answer different questions:

| | `statestats_ostia` | this application |
|---|---|---|
| source | GFS `sfc` f006 | soca ocean state |
| grid | regridded to 0.5° | model-native tripolar |
| fields | SST, ice concentration | SST, SSS, ADT |
| states | background | background **and** analysis |
| regions | RECCAP2 basins | config lat/lon boxes |
| also | IIEE, ice-edge maps | obs-space and state-space scoring in the same report |

Note that ADT and SSS are genuinely independent of a system assimilating ice
concentration, Argo profiles, drifter SST and AVHRR/VIIRS SST — no altimetry and
no satellite salinity go in. OSTIA is built from the same AVHRR and VIIRS
radiances that *are* assimilated, so the SST number here is a consistency check
rather than independent validation.

## Requirements

numpy, netCDF4, PyYAML, matplotlib, and **cartopy** for the maps; **scipy** is
optional and only the scorecard's significance test uses it, degrading to
reporting differences unmarked. On HPC these come from the EVA module
environment, as for the other applications in this repository.
