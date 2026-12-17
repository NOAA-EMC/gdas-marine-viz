#!/usr/bin/env python3
"""Is RTOFS's n024 a background distinct from the next day's n000?

The verification scores n024 of the archive written on day D (the run that
started at D-1 00Z, 24 h on) as RTOFS's background at D 00Z, and n000 of the
archive of D+1 as its analysis at the same time. That is only a background
and an analysis if the D+1 run does not simply restart from where the D run
ended: if the analysis increment enters after n000 (incremental analysis
update), the two files are nearly the same and the comparison says nothing.

For each day D given (default: the newest few with all the files), this
prints, per field (SSH, SST, SSS, ice concentration):

    increment   n000(D+1) - n024(D), both valid at D 00Z
    day change  n000(D+1) - n000(D), 24 h apart: the yardstick

with their cos(latitude)-weighted RMS and mean, the 99th percentile and
maximum of |increment|, the fraction of points where the two files are
bit-identical, and increment RMS / day-change RMS. A ratio near 0 with most
points identical says n000 is a restart from n024; a ratio of some tenths,
concentrated where altimetry and SST are assimilated, says it is a real
analysis.

It also checks that each pair of files carries the same valid time (MT; the
ice files have none) and, with --maps N, draws the increment beside the day
change for the first N days into --out, averaged into 0.25-degree boxes.

Run it where get_hpss_rtofs.py downloads, e.g.

    python compare_rtofs_n024_n000.py --maps 2 --out rtofs_n024_check
"""

import argparse
import os
import sys
from datetime import datetime, timedelta

import numpy as np
from netCDF4 import Dataset

DEFAULT_DIR = "/scratch3/NCEPDEV/da/Andrew.Eichmann/stmp/hpss/rtofs"
DAY_FMT = "%Y%m%d"
# field: (file kind, variable, units, label)
FIELDS = {
    "ssh": ("diag", "ssh", "m", "SSH"),
    "sst": ("prog", "sst", "degC", "SST"),
    "sss": ("prog", "sss", "psu", "SSS"),
    "ice": ("ice", "ice_coverage", "fraction", "Ice concentration"),
}
MAP_RES = 0.25          # degrees: the map boxes RTOFS points are averaged into


def path(root, day, hour, kind):
    return os.path.join(root, day, "rtofs_glo_2ds_%s_%s.nc" % (hour, kind))


def next_day(day, n=1):
    return (datetime.strptime(day, DAY_FMT) + timedelta(days=n)).strftime(DAY_FMT)


def files_for(root, day):
    """{name: path} of the three files each field needs for day D."""
    out = {}
    for kind in sorted({k for k, _v, _u, _l in FIELDS.values()}):
        out[("n024", kind)] = path(root, day, "n024", kind)
        out[("next_n000", kind)] = path(root, next_day(day), "n000", kind)
        out[("n000", kind)] = path(root, day, "n000", kind)
    return out


def complete(root, day):
    return all(os.path.isfile(p) for p in files_for(root, day).values())


def candidate_days(root, count):
    """The newest `count` days D with n024 and n000 in D, n000 in D+1."""
    days = sorted((d for d in os.listdir(root)
                   if len(d) == 8 and d.isdigit()), reverse=True)
    return [d for d in days if complete(root, d)][:count]


def valid_time(p):
    """The file's MT as YYYYMMDDHH, or None where it has none (ice)."""
    with Dataset(p) as ds:
        if "MT" not in ds.variables:
            return None
        mt = float(np.ravel(ds["MT"][:])[0])
    if mt <= 0:
        return None
    return (datetime(1900, 12, 31) + timedelta(days=mt)).strftime("%Y%m%d%H")


def read(p, var):
    """(values with NaN where masked, lat, lon) of a 2-D RTOFS field."""
    with Dataset(p) as ds:
        v = ds[var][:]
        v = np.ma.filled(np.ma.masked_invalid(v).astype("f8"), np.nan)
        lat = np.asarray(ds["Latitude"][:], dtype="f8")
        lon = np.asarray(ds["Longitude"][:], dtype="f8")
    while v.ndim > 2:
        v = v[0]
    # RTOFS's fill is 1.27e30; anything that large is missing
    v[np.abs(v) > 1e10] = np.nan
    return v, lat, lon


def stats(a, b, c, lat):
    """Increment a - b and day change a - c, as a dict of summary numbers.
    a is n000(D+1), b n024(D), c n000(D)."""
    ok = np.isfinite(a) & np.isfinite(b) & np.isfinite(c)
    n = int(ok.sum())
    if not n:
        return {"n": 0}
    w = np.cos(np.deg2rad(lat[ok]))
    w = w / w.sum()
    inc = (a - b)[ok]
    day = (a - c)[ok]
    rms_inc = float(np.sqrt(np.sum(w * inc ** 2)))
    rms_day = float(np.sqrt(np.sum(w * day ** 2)))
    return {
        "n": n,
        "inc_rms": rms_inc,
        "inc_mean": float(np.sum(w * inc)),
        "inc_p99": float(np.percentile(np.abs(inc), 99)),
        "inc_max": float(np.max(np.abs(inc))),
        "identical": float(np.mean(inc == 0)),
        "day_rms": rms_day,
        "ratio": rms_inc / rms_day if rms_day > 0 else float("nan"),
    }


def regrid(v, lat, lon, res=MAP_RES):
    """Mean of the RTOFS points in each res-degree lat/lon box (NaN where
    none): a gap-free map of the tripolar grid without cartopy."""
    ny, nx = int(round(180 / res)), int(round(360 / res))
    ok = np.isfinite(v)
    j = np.clip(((lat[ok] + 90.0) / res).astype(int), 0, ny - 1)
    i = np.clip((((lon[ok] + 180.0) % 360.0) / res).astype(int), 0, nx - 1)
    k = j * nx + i
    cnt = np.bincount(k, minlength=ny * nx)
    tot = np.bincount(k, weights=v[ok], minlength=ny * nx)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan).reshape(ny, nx)


def _limit(v):
    a = np.abs(v[np.isfinite(v)])
    lim = float(np.percentile(a, 99)) if a.size else 0.0
    return lim or (float(a.max()) if a.size and a.max() > 0 else 1.0)


def draw(out, day, name, inc, chg, lat, lon, st):
    """The increment beside the day change, each on its own symmetric scale
    (titles carry their RMS, so the sizes compare in numbers)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _kind, _var, units, label = FIELDS[name]
    panels = [(inc, "increment: n000(%s) - n024(%s), RMS %.3g"
               % (next_day(day), day, st["inc_rms"])),
              (chg, "24 h change: n000(%s) - n000(%s), RMS %.3g"
               % (next_day(day), day, st["day_rms"]))]
    fig, axes = plt.subplots(1, 2, figsize=(16, 4.4), sharey=True)
    for ax, (v, title) in zip(axes, panels):
        g = regrid(v, lat, lon)
        lim = _limit(g)
        im = ax.imshow(g, origin="lower", extent=(-180, 180, -90, 90),
                       cmap="RdBu_r", vmin=-lim, vmax=lim,
                       interpolation="nearest", aspect="auto")
        ax.set_facecolor("0.8")
        ax.set_ylim(-80, 90)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("longitude")
        fig.colorbar(im, ax=ax, shrink=0.9, pad=0.01,
                     label="%s (%s)" % (label, units))
    axes[0].set_ylabel("latitude")
    fig.suptitle("RTOFS %s at %s 00Z: increment / 24 h change RMS = %.3f, "
                 "%.1f%% of points identical (each panel on its own scale)"
                 % (label, day, st["ratio"], 100 * st["identical"]),
                 fontsize=11)
    os.makedirs(out, exist_ok=True)
    p = os.path.join(out, "rtofs_n024_vs_n000_%s_%s.png" % (name, day))
    fig.savefig(p, dpi=100, bbox_inches="tight")
    plt.close(fig)
    return p


def compare_day(root, day, maps_dir=None, fields=FIELDS):
    """Print the check for one day D; return {field: stats}."""
    f = files_for(root, day)
    print("\nDay %s: n024 of %s against n000 of %s (yardstick: n000 of %s)"
          % (day, day, next_day(day), day))
    for kind in ("prog", "diag"):
        t_bkg, t_ana = valid_time(f[("n024", kind)]), valid_time(f[("next_n000", kind)])
        flag = "same" if t_bkg == t_ana else "DIFFERENT"
        print("  valid time (%s): n024 %s, next n000 %s -- %s"
              % (kind, t_bkg, t_ana, flag))
    print("  %-5s %10s %10s %10s %10s %10s %9s %10s %7s"
          % ("field", "points", "inc RMS", "inc mean", "|inc| p99", "|inc| max",
             "identical", "day RMS", "ratio"))
    out = {}
    for name in fields:
        kind, var, _units, _label = FIELDS[name]
        a, lat, lon = read(f[("next_n000", kind)], var)
        b, _la, _lo = read(f[("n024", kind)], var)
        c, _la, _lo = read(f[("n000", kind)], var)
        if not (a.shape == b.shape == c.shape):
            print("  %-5s shapes differ: %s %s %s" % (name, a.shape, b.shape, c.shape))
            continue
        s = stats(a, b, c, lat)
        out[name] = s
        if not s["n"]:
            print("  %-5s no shared valid points" % name)
            continue
        print("  %-5s %10d %10.4g %10.3g %10.4g %10.4g %8.1f%% %10.4g %7.3f"
              % (name, s["n"], s["inc_rms"], s["inc_mean"], s["inc_p99"],
                 s["inc_max"], 100 * s["identical"], s["day_rms"], s["ratio"]))
        if maps_dir:
            png = draw(maps_dir, day, name, a - b, a - c, lat, lon, s)
            print("        wrote %s" % png)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("days", nargs="*",
                        help="days D (YYYYMMDD) whose n024 to compare; default: "
                             "the newest --count days with every file")
    parser.add_argument("--dir", default=DEFAULT_DIR,
                        help="the get_hpss_rtofs.py download directory "
                             "(default: %(default)s)")
    parser.add_argument("--count", type=int, default=3,
                        help="days to compare when none are given (default: 3)")
    parser.add_argument("--maps", type=int, default=1,
                        help="draw difference maps for the first N days "
                             "(default: 1; 0 for none)")
    parser.add_argument("--out", default="rtofs_n024_check",
                        help="directory for the maps (default: %(default)s)")
    parser.add_argument("--fields", default=",".join(FIELDS),
                        help="comma-separated subset of %s" % ",".join(FIELDS))
    args = parser.parse_args(argv)
    fields = [x for x in args.fields.split(",") if x]
    bad = [x for x in fields if x not in FIELDS]
    if bad:
        parser.error("unknown field(s): %s" % ", ".join(bad))

    days = args.days or candidate_days(args.dir, args.count)
    if not days:
        print("No day in %s has n024 and n000 with n000 of the next day "
              "(run backfill_rtofs_n024.py first?)" % args.dir)
        return 1
    missing = [d for d in days if not complete(args.dir, d)]
    for d in missing:
        print("Skipping %s: missing %s" % (d, ", ".join(
            p for p in files_for(args.dir, d).values() if not os.path.isfile(p))))
    days = [d for d in days if d not in missing]
    for i, day in enumerate(days):
        compare_day(args.dir, day, args.out if i < args.maps else None,
                    {k: FIELDS[k] for k in fields})
    print("\nratio = increment RMS / day-change RMS. Near 0 with most points "
          "identical: n000 restarts from n024 and is not a separate analysis. "
          "Some tenths, largest where altimetry/SST are assimilated: a real "
          "increment.")
    return 0 if days else 1


if __name__ == "__main__":
    sys.exit(main())
