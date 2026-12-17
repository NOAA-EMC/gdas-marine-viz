#!/usr/bin/env python3
"""Download operational RTOFS nowcast files from the HPSS run history.

Every day of production RTOFS output is archived on HPSS as

    <hpss root>/rhYYYY/YYYYMM/YYYYMMDD/com_rtofs_vX.Y_rtofs.YYYYMMDD.nc.tar

and two of each day's 2D files are pulled out of that tar with htar: n000,
the nowcast at 00Z of the day before the archive's, which the verification
scores as RTOFS's analysis, and n024, the same run 24 h on, which it scores
as the background for the next 00Z (see letkf_verif/lv_verif.py). Days
downloaded before n024 was are given it by backfill_rtofs_n024.py. The member
names carry no date, so each day is extracted into its own directory,
<dest>/YYYYMMDD/. A day counts as downloaded once that directory exists: the
files are first extracted into <dest>/.partial.YYYYMMDD, checked, and only
then renamed into place, so an interrupted or failed run leaves nothing that
looks complete and the day is retried next time.

Every run lists what HPSS holds for each year from --start onward and
downloads every day not yet on disk, including gaps left by earlier failures
or days archived late.
"""

import argparse
import fcntl
import logging
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger("get_hpss_rtofs")

DEFAULT_DEST = Path("/scratch3/NCEPDEV/da/Andrew.Eichmann/stmp/hpss/rtofs")
DEFAULT_HPSS_ROOT = "/NCEPPROD/1year/hpssprod/runhistory"
DEFAULT_START = "20260101"
# n000 is the analysis and n024 the background; the 06/12/18Z hours between
# are not scored (RTOFS is verified at 00Z only), so they are not pulled
NOWCASTS = ("n000", "n024")
KINDS = ("diag", "ice", "prog")
DAY_FMT = "%Y%m%d"
# give up on a run after this many days fail in a row (HPSS is probably down)
MAX_CONSECUTIVE_FAILURES = 3

ARCHIVE_RE = re.compile(
    r"/rh(?P<year>\d{4})/(?P<month>\d{6})/(?P<day>\d{8})/"
    r"com_rtofs_v(?P<version>\d+(?:\.\d+)*)_rtofs\.(?P<stamp>\d{8})\.nc\.tar$")


def setup_logging(level=logging.INFO):
    """Send timestamped log messages to stdout."""
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    ))
    logger.handlers[:] = [handler]
    logger.setLevel(level)
    logger.propagate = False


def parse_day(value):
    """Validate a YYYYMMDD string and return it as a date."""
    value = str(value)
    if len(value) != 8 or not value.isdigit():
        raise argparse.ArgumentTypeError("invalid day %r (expected YYYYMMDD)" % value)
    try:
        return datetime.strptime(value, DAY_FMT).date()
    except ValueError as exc:
        raise argparse.ArgumentTypeError("invalid day %r: %s" % (value, exc))


def members(nowcasts=NOWCASTS):
    """Names of the files pulled from each daily tar, as stored in it."""
    return ["rtofs_glo_2ds_%s_%s.nc" % (n, k) for n in nowcasts for k in KINDS]


def parse_listing(lines):
    """Map each day to its archive path from `hsi ls` output.

    If a day were archived under more than one RTOFS version, the highest
    version wins.
    """
    found = {}
    directory = None
    for line in lines:
        path = line.strip()
        if path.startswith("/") and path.endswith(":"):
            directory = path[:-1]
            continue
        if directory is not None and "/" not in path:
            path = directory.rstrip("/") + "/" + path
        match = ARCHIVE_RE.search(path)
        if not match:
            continue
        day = match.group("day")
        if (match.group("stamp") != day or match.group("month") != day[:6]
                or match.group("year") != day[:4]):
            logger.warning("Skipping archive with inconsistent dates: %s", path)
            continue
        try:
            when = datetime.strptime(day, DAY_FMT).date()
        except ValueError:
            logger.warning("Skipping archive with invalid date: %s", path)
            continue
        version = tuple(int(v) for v in match.group("version").split("."))
        if when not in found or version > found[when][0]:
            found[when] = (version, path)
    return {when: path for when, (version, path) in found.items()}


def list_year(hpss_root, year, hsi="hsi"):
    """Return {date: archive path} for every RTOFS netCDF tar of one year."""
    pattern = ("%s/rh%04d/%04d*/%04d*/com_rtofs_v*_rtofs.%04d*.nc.tar"
               % (hpss_root.rstrip("/"), year, year, year, year))
    with tempfile.TemporaryDirectory(prefix="get_hpss_rtofs.") as tmp:
        out = Path(tmp) / "ls.txt"
        cmd = [hsi, "-q", "-O", str(out), "ls", "-1", pattern]
        logger.debug("Running: %s", " ".join(cmd))
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True)
        text = out.read_text(errors="replace") if out.exists() else ""
    if proc.returncode:
        # a year with nothing archived yet is not an error
        if "No matching names" in text or "HPSS_ENOENT" in text:
            logger.info("Nothing archived on HPSS for %d yet", year)
            return {}
        raise RuntimeError("hsi ls failed (exit %d) for %s:\n%s"
                           % (proc.returncode, pattern, (text + proc.stdout).strip()))
    return parse_listing(text.splitlines())


def download_day(when, tarpath, dest, htar="htar"):
    """Extract one day's files into dest/YYYYMMDD; raise on any failure."""
    stamp = when.strftime(DAY_FMT)
    final = dest / stamp
    staging = dest / (".partial." + stamp)
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir()
    try:
        extract(tarpath, members(), staging, htar=htar)
        staging.rename(final)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def extract(tarpath, names, where, htar="htar"):
    """htar the named members of tarpath into the directory `where`; raise
    unless every one of them arrived non-empty."""
    cmd = [htar, "-xf", tarpath] + ["./" + name for name in names]
    logger.debug("Running: %s", " ".join(cmd))
    subprocess.run(cmd, cwd=where, check=True)
    # htar exits 0 even when a requested member is not in the tar
    missing = [n for n in names
               if not (where / n).is_file() or (where / n).stat().st_size == 0]
    if missing:
        raise RuntimeError("%s: missing or empty after extraction: %s"
                           % (tarpath, ", ".join(missing)))


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST,
                        help="local directory for the per-day subdirectories "
                             "(default: %(default)s)")
    parser.add_argument("--hpss-root", default=DEFAULT_HPSS_ROOT,
                        help="HPSS run-history root (default: %(default)s)")
    parser.add_argument("--start", type=parse_day, default=parse_day(DEFAULT_START),
                        help="first day to download, YYYYMMDD (default: %s)"
                             % DEFAULT_START)
    parser.add_argument("--end", type=parse_day,
                        help="last day to download, YYYYMMDD (default: newest on HPSS)")
    parser.add_argument("--max-days", type=int,
                        help="download at most this many days in this run")
    parser.add_argument("--dry-run", action="store_true",
                        help="list the days that would be downloaded and exit")
    parser.add_argument("--hsi", default="hsi", help="hsi executable")
    parser.add_argument("--htar", default="htar", help="htar executable")
    parser.add_argument("--debug", action="store_true",
                        help="also log the exact hsi/htar commands being run")
    args = parser.parse_args(argv)
    setup_logging(logging.DEBUG if args.debug else logging.INFO)
    if args.end is not None and args.end < args.start:
        parser.error("--end is before --start")

    dest = args.dest.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / ".get_hpss_rtofs.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            logger.info("Another RTOFS download holds the lock in %s; skipping.", dest)
            return 0

        last_year = (args.end or datetime.now(timezone.utc).date()).year
        available = {}
        for year in range(args.start.year, last_year + 1):
            logger.info("Listing RTOFS archives for %d under %s", year, args.hpss_root)
            available.update(list_year(args.hpss_root, year, hsi=args.hsi))
        wanted = sorted(d for d in available
                        if d >= args.start and (args.end is None or d <= args.end))
        pending = [d for d in wanted if not (dest / d.strftime(DAY_FMT)).is_dir()]
        logger.info("%d day(s) on HPSS from %s, %d already in %s, %d to download",
                    len(wanted), args.start.strftime(DAY_FMT),
                    len(wanted) - len(pending), dest, len(pending))
        if args.max_days is not None and len(pending) > args.max_days:
            logger.info("Limiting this run to the first %d day(s)", args.max_days)
            pending = pending[:args.max_days]
        if args.dry_run:
            for when in pending:
                print(when.strftime(DAY_FMT), available[when])
            return 0

        failed = []
        consecutive = 0
        for i, when in enumerate(pending, start=1):
            stamp = when.strftime(DAY_FMT)
            logger.info("Day %s (%d of %d): %s", stamp, i, len(pending), available[when])
            started = time.monotonic()
            try:
                download_day(when, available[when], dest, htar=args.htar)
            except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
                logger.error("Day %s failed: %s", stamp, exc)
                failed.append(stamp)
                consecutive += 1
                if consecutive >= MAX_CONSECUTIVE_FAILURES:
                    logger.error("%d failures in a row; stopping this run",
                                 consecutive)
                    break
                continue
            consecutive = 0
            logger.info("Day %s done in %.1f s", stamp, time.monotonic() - started)

        if failed:
            logger.error("RTOFS download failed for: %s (retried next run)",
                         " ".join(failed))
            return 1
        logger.info("RTOFS files up to date in %s", dest)
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
