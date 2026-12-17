#!/usr/bin/env python3
"""Add the n024 RTOFS files to days get_hpss_rtofs.py downloaded before it
pulled them.

get_hpss_rtofs.py counts a day as downloaded once its <dest>/YYYYMMDD
directory exists, so it never revisits the days it fetched when it pulled
n000/n006/n012/n018. This finds every such day directory that lacks any of
the n024 files, htars just those members out of that day's archive into
<dest>/.partial-n024.YYYYMMDD, checks them, and moves them into the day's
directory. A day that fails is left as it was and is tried again on the next
run, so the script can be stopped and rerun at will.

With --prune-intraday it also deletes the n006/n012/n018 files, which the
verification no longer reads (it scores RTOFS at 00Z only), from every day
directory it looks at, n024 present or not.

It takes the same lock as get_hpss_rtofs.py, so it does not run at the same
time as the cron download; if that holds the lock, this exits without
doing anything.
"""

import argparse
import fcntl
import logging
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import get_hpss_rtofs as G

logger = G.logger
N024 = G.members(("n024",))
INTRADAY = G.members(("n006", "n012", "n018"))


def day_dirs(dest, start=None, end=None):
    """{date: directory} of the downloaded days in dest, within start..end."""
    out = {}
    for d in dest.iterdir():
        if not d.is_dir() or len(d.name) != 8 or not d.name.isdigit():
            continue
        try:
            when = datetime.strptime(d.name, G.DAY_FMT).date()
        except ValueError:
            continue
        if (start is None or when >= start) and (end is None or when <= end):
            out[when] = d
    return out


def lacks_n024(day):
    return [n for n in N024
            if not (day / n).is_file() or (day / n).stat().st_size == 0]


def add_n024(when, tarpath, day, dest, htar="htar"):
    """Extract the n024 members into a staging directory, then move them
    into the day's directory; raise, leaving the day untouched, on failure."""
    staging = dest / (".partial-n024." + when.strftime(G.DAY_FMT))
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir()
    try:
        G.extract(tarpath, N024, staging, htar=htar)
        for name in N024:
            (staging / name).replace(day / name)
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def prune(day):
    """Delete the day's n006/n012/n018 files; return the bytes freed."""
    freed = 0
    for name in INTRADAY:
        f = day / name
        if f.is_file():
            freed += f.stat().st_size
            f.unlink()
    return freed


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dest", type=Path, default=G.DEFAULT_DEST,
                        help="the get_hpss_rtofs.py download directory "
                             "(default: %(default)s)")
    parser.add_argument("--hpss-root", default=G.DEFAULT_HPSS_ROOT,
                        help="HPSS run-history root (default: %(default)s)")
    parser.add_argument("--start", type=G.parse_day,
                        help="first day directory to fill, YYYYMMDD (default: the oldest)")
    parser.add_argument("--end", type=G.parse_day,
                        help="last day directory to fill, YYYYMMDD (default: the newest)")
    parser.add_argument("--max-days", type=int,
                        help="fill at most this many days in this run")
    parser.add_argument("--prune-intraday", action="store_true",
                        help="also delete the n006/n012/n018 files, no longer used")
    parser.add_argument("--dry-run", action="store_true",
                        help="list the days that would be filled (and the space "
                             "--prune-intraday would free) and exit")
    parser.add_argument("--hsi", default="hsi", help="hsi executable")
    parser.add_argument("--htar", default="htar", help="htar executable")
    parser.add_argument("--debug", action="store_true",
                        help="also log the exact hsi/htar commands being run")
    args = parser.parse_args(argv)
    G.setup_logging(logging.DEBUG if args.debug else logging.INFO)
    if args.start and args.end and args.end < args.start:
        parser.error("--end is before --start")

    dest = args.dest.resolve()
    if not dest.is_dir():
        parser.error("no download directory %s" % dest)
    with (dest / ".get_hpss_rtofs.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            logger.info("An RTOFS download holds the lock in %s; try again "
                        "once it has finished.", dest)
            return 0

        days = day_dirs(dest, args.start, args.end)
        if args.prune_intraday:
            if args.dry_run:
                size = sum((d / n).stat().st_size for d in days.values()
                           for n in INTRADAY if (d / n).is_file())
                print("--prune-intraday would free %.1f GB" % (size / 1e9))
            else:
                freed = sum(prune(d) for d in days.values())
                logger.info("Deleted the n006/n012/n018 files: %.1f GB freed",
                            freed / 1e9)
        pending = sorted(w for w, d in days.items() if lacks_n024(d))
        logger.info("%d day director%s in %s, %d without n024",
                    len(days), "y" if len(days) == 1 else "ies", dest,
                    len(pending))
        if not pending:
            return 0

        available = {}
        last = (args.end or datetime.now(timezone.utc).date()).year
        for year in range(pending[0].year, min(pending[-1].year, last) + 1):
            logger.info("Listing RTOFS archives for %d under %s", year, args.hpss_root)
            available.update(G.list_year(args.hpss_root, year, hsi=args.hsi))
        gone = [w for w in pending if w not in available]
        if gone:
            # the run history is kept a year: these will never have n024
            logger.warning("No archive on HPSS (any more) for %d day(s): %s",
                           len(gone), " ".join(w.strftime(G.DAY_FMT) for w in gone))
        pending = [w for w in pending if w in available]
        if args.max_days is not None and len(pending) > args.max_days:
            logger.info("Limiting this run to the first %d day(s)", args.max_days)
            pending = pending[:args.max_days]
        if args.dry_run:
            for when in pending:
                print(when.strftime(G.DAY_FMT), available[when])
            return 0

        failed = []
        consecutive = 0
        for i, when in enumerate(pending, start=1):
            stamp = when.strftime(G.DAY_FMT)
            logger.info("Day %s (%d of %d): %s", stamp, i, len(pending),
                        available[when])
            started = time.monotonic()
            try:
                add_n024(when, available[when], days[when], dest, htar=args.htar)
            except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
                logger.error("Day %s failed: %s", stamp, exc)
                failed.append(stamp)
                consecutive += 1
                if consecutive >= G.MAX_CONSECUTIVE_FAILURES:
                    logger.error("%d failures in a row; stopping this run",
                                 consecutive)
                    break
                continue
            consecutive = 0
            logger.info("Day %s done in %.1f s", stamp, time.monotonic() - started)

        if failed:
            logger.error("n024 not added for: %s (retried next run)",
                         " ".join(failed))
            return 1
        logger.info("n024 added to every day still on HPSS in %s", dest)
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
