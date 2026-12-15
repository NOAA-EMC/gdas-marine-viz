#!/usr/bin/env python3
"""Delete the files in a local HPSS pull that no diagnostic reads.

get_hpss_arch.py now extracts only the files that cycle_diagnostics and
letkf_verif read (CYCLE_TARFILES). Older pulls extracted whole tarballs. This
script removes the extra files from those older pulls.

Each file under a cycle directory (gdas.YYYYMMDD/HH/) falls into one of three
groups:
  keep          matches a CYCLE_TARFILES pattern: always kept
  delete        matches a DELETE_PATTERNS entry and is not in 'keep'
  unclassified  matches neither: kept, and listed in the summary so that a
                new kind of file is looked at before anyone deletes it
Nothing outside the cycle directories (cycles.yaml, logs/) is touched.

By default the script only reports what it would delete (a dry run). Pass
--delete to remove the files. The originals stay on HPSS.

    prune_local_archive.py /path/to/stmp/hpss/EXP [EXP ...]
    prune_local_archive.py --list deletions.txt /path/to/stmp/hpss/*
    prune_local_archive.py --delete /path/to/stmp/hpss/EXP
"""

import argparse
import collections
import fnmatch
import os
import re
import sys

from get_hpss_arch import CYCLE_TARFILES

KEEP_PATTERNS = [p for patterns in CYCLE_TARFILES.values() for p in patterns]

# Files that no code in this repository reads. As in CYCLE_TARFILES, a pattern
# matches the path relative to the experiment root, and '*' also matches '/'.
DELETE_PATTERNS = [
    "*/analysis/atmos/*",                      # atmosphere analysis
    "*/analysis/snow/*",                       # snow analysis
    "*/model/atmos/master/*",
    "*/model/atmos/history/*",                 # except sfc.f006 (kept above)
    "*/products/*",                            # grib2, minmon, oznmon, radmon
    "*/conf/*",
    "*/analysis/ice/*cice_model.res.nc",       # ice restart
    "*/model/ice/history/*.ic.nc",
    "*/analysis/ocean/*ioda_hofx*.tar*",       # read only for LETKF experiments
]

CYCLE_DIR = re.compile(r"^gdas\.\d{8}$")
HOUR_DIR = re.compile(r"^\d\d$")


def classify(relpath):
    """'keep', 'delete' or 'unclassified', and the pattern that decided it."""
    for p in KEEP_PATTERNS:
        if fnmatch.fnmatch(relpath, p):
            return "keep", p
    for p in DELETE_PATTERNS:
        if fnmatch.fnmatch(relpath, p):
            return "delete", p
    return "unclassified", None


def cycle_dirs(root):
    """The gdas.YYYYMMDD/HH directories of one experiment, in order."""
    for day in sorted(os.listdir(root)):
        if not CYCLE_DIR.match(day):
            continue
        for hour in sorted(os.listdir(os.path.join(root, day))):
            path = os.path.join(root, day, hour)
            if HOUR_DIR.match(hour) and os.path.isdir(path):
                yield path


def cycle_files(root):
    """(relpath, size) for every regular file under the cycle directories."""
    for cycdir in cycle_dirs(root):
        for dirpath, _, filenames in os.walk(cycdir):
            for name in filenames:
                path = os.path.join(dirpath, name)
                st = os.lstat(path)
                if os.path.isfile(path) and not os.path.islink(path):
                    yield os.path.relpath(path, root), st.st_size


def generic(relpath):
    """The path with its cycle, hour and dates replaced, for grouping."""
    g = re.sub(r"^gdas\.\d{8}/\d\d/", "<cyc>/", relpath)
    g = re.sub(r"\.t\d\dz\.", ".tHHz.", g)
    g = re.sub(r"\d{8}\.\d{6}", "YYYYMMDD.HHMMSS", g)
    return g


def size(nbytes):
    for unit in ("B", "K", "M", "G"):
        if nbytes < 1024:
            return f"{nbytes:.1f}{unit}"
        nbytes /= 1024
    return f"{nbytes:.1f}T"


def remove_empty_dirs(root):
    """Remove directories left empty, but never a cycle directory itself."""
    for cycdir in cycle_dirs(root):
        for dirpath, _, _ in os.walk(cycdir, topdown=False):
            if dirpath != cycdir and not os.listdir(dirpath):
                os.rmdir(dirpath)


def prune(root, delete=False, listing=None, out=sys.stdout):
    """Report (and with delete=True remove) one experiment's unused files.

    Returns the totals {group: [files, bytes]}.
    """
    totals = {g: [0, 0] for g in ("keep", "delete", "unclassified")}
    by_pattern = collections.defaultdict(lambda: [0, 0])
    unclassified = collections.defaultdict(lambda: [0, 0])
    doomed = []
    for relpath, nbytes in cycle_files(root):
        group, pattern = classify(relpath)
        totals[group][0] += 1
        totals[group][1] += nbytes
        if group == "delete":
            by_pattern[pattern][0] += 1
            by_pattern[pattern][1] += nbytes
            doomed.append(relpath)
        elif group == "unclassified":
            unclassified[generic(relpath)][0] += 1
            unclassified[generic(relpath)][1] += nbytes

    print(f"== {root}", file=out)
    for group, (n, b) in totals.items():
        print(f"  {group:13s} {n:8d} files {size(b):>9s}", file=out)
    for pattern, (n, b) in sorted(by_pattern.items(), key=lambda x: -x[1][1]):
        print(f"    delete  {n:8d} files {size(b):>9s}  {pattern}", file=out)
    for g, (n, b) in sorted(unclassified.items(), key=lambda x: -x[1][1]):
        print(f"    kept?   {n:8d} files {size(b):>9s}  {g}", file=out)

    if listing is not None:
        for relpath in doomed:
            listing.write(os.path.join(root, relpath) + "\n")

    if delete:
        for relpath in doomed:
            os.remove(os.path.join(root, relpath))
        remove_empty_dirs(root)
        print(f"  deleted {len(doomed)} files, {size(totals['delete'][1])}", file=out)
    return totals


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiments", nargs="+",
                        help="experiment directories (each holds gdas.YYYYMMDD/HH/)")
    parser.add_argument("--delete", action="store_true",
                        help="remove the files; without it, only report")
    parser.add_argument("--list", metavar="FILE",
                        help="write the full path of every file to delete")
    args = parser.parse_args(argv)

    roots = []
    for root in args.experiments:
        root = os.path.abspath(root)
        if not os.path.isdir(root):
            parser.error(f"{root}: not a directory")
        if next(cycle_dirs(root), None) is None:
            print(f"== {root}\n  no gdas.YYYYMMDD/HH directories; skipped")
            continue
        roots.append(root)

    listing = open(args.list, "w") if args.list else None
    grand = [0, 0]
    try:
        for root in roots:
            totals = prune(root, delete=args.delete, listing=listing)
            grand[0] += totals["delete"][0]
            grand[1] += totals["delete"][1]
    finally:
        if listing is not None:
            listing.close()

    verb = "Deleted" if args.delete else "Would delete (dry run; pass --delete)"
    print(f"\n{verb}: {grand[0]} files, {size(grand[1])}")


if __name__ == "__main__":
    main()
