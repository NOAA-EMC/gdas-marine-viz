#!/usr/bin/env python3

import argparse
import fnmatch
import logging
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import yaml

logger = logging.getLogger("get_hpss_arch")

# Tar files pulled from each cycle directory in HPSS, in extraction order, and
# the members to extract from each one. Each pattern is an fnmatch pattern on
# the member path, which starts with "gdas.YYYYMMDD/HH/"; '*' also matches '/'.
# These are the files that cycle_diagnostics and letkf_verif read. The rest of
# each tarball is skipped: atmosphere analyses and products, model restarts,
# conf/ and the ioda_hofx tarball (EVA only).
CYCLE_TARFILES = {
    "gdasocean_analysis.tar": [
        "*/analysis/ocean/*jedi_analysis*.nc",
        "*/analysis/ocean/*jedi_increment*.nc",
        "*/analysis/ocean/*mom6_increment*.nc",                    # plot_stability

        "*/analysis/ice/*jedi_analysis*.nc",
        "*/analysis/ice/*jedi_increment*.nc",
        # B-matrix files: parametric stddev (every run), and the ensemble-B
        # diagnostics of hybrid runs. Older archives keep them in
        # <cyc>/bmatrix/<realm>/, newer ones in <cyc>/analysis/<realm>/bmatrix/.
        "*/analysis/ocean/bmatrix/*bkgerr_parametric_stddev.nc",
        "*/analysis/ice/bmatrix/*bkgerr_parametric_stddev.nc",
        "*/bmatrix/ocean/*bkgerr_parametric_stddev.nc",
        "*/bmatrix/ice/*bkgerr_parametric_stddev.nc",
        "*/analysis/ocean/bmatrix/*recentering_error.nc",
        "*/bmatrix/ocean/*recentering_error.nc",
        "*/analysis/ocean/bmatrix/*ssh_*_stddev.nc",
        "*/bmatrix/ocean/*ssh_*_stddev.nc",
        "*/analysis/ocean/bmatrix/*steric_explained_variance.nc",
        "*/bmatrix/ocean/*steric_explained_variance.nc",
        "*/analysis/ocean/diags/*.nc",                             # obs space
        "*/analysis/ocean/diags/*.stats.csv",                      # obsstats_ts
    ],
    "gdasocean.tar": [
        "*/model/ocean/history/*inst.f006.nc",                     # background
    ],
    "gdasice.tar": [
        "*/model/ice/history/*inst.f006.nc",
    ],
    "gdas.tar": [
        "*/model/atmos/history/*sfc.f006.nc",                      # surface fluxes
    ],
}

CYCLE_FMT = "%Y%m%d%H"
CYCLE_STEP = timedelta(hours=6)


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


def _parse_cycle(cycle_str):
    """Validate a YYYYMMDDHH string and return it as a datetime (UTC assumed)."""
    if len(cycle_str) != 10 or not cycle_str.isdigit():
        raise ValueError(f"Invalid cycle string '{cycle_str}'; expected YYYYMMDDHH")
    return datetime.strptime(cycle_str, CYCLE_FMT)


def _size(nbytes):
    """Human-readable size, e.g. 1.2G."""
    for unit in ("B", "K", "M"):
        if nbytes < 1024:
            return f"{nbytes:.1f}{unit}"
        nbytes /= 1024
    return f"{nbytes:.1f}G"


def list_members(tarpath):
    """Return [(path, size)] for the regular files in an HPSS tarball.

    'htar -tf' only reads the tarball's index file, so this is cheap.
    """
    result = subprocess.run(["htar", "-tf", tarpath], check=True,
                            capture_output=True, text=True)
    members = []
    for line in result.stdout.splitlines():
        # HTAR: -rw-r--r--  owner/group  SIZE  YYYY-MM-DD HH:MM  path
        fields = line.split()
        if len(fields) >= 7 and fields[0] == "HTAR:" and fields[1].startswith("-"):
            try:
                members.append((fields[-1], int(fields[3])))
            except ValueError:
                continue
    return members


def select_members(members, patterns, label=""):
    """Return the members that match any pattern, and warn for each pattern
    that matches nothing (that file may not exist in every experiment)."""
    selected = [(path, size) for path, size in members
                if any(fnmatch.fnmatch(path, p) for p in patterns)]
    for p in patterns:
        if not any(fnmatch.fnmatch(path, p) for path, _ in members):
            logger.warning("%s: nothing matches %s", label, p)
    return selected


def extract_tarfile(tarpath, patterns, label=""):
    """Extract only the members of tarpath that match patterns."""
    members = list_members(tarpath)
    selected = select_members(members, patterns, label)
    logger.info("%s: extracting %d of %d files (%s of %s)",
                label, len(selected), len(members),
                _size(sum(s for _, s in selected)), _size(sum(s for _, s in members)))
    if not selected:
        return
    cmd = ["htar", "-xf", tarpath] + [path for path, _ in selected]
    logger.debug("Running: %s", " ".join(cmd))
    subprocess.run(cmd, check=True)


def extract_last_dir(HPSS_root, hsi_output=None, result_file=None):
    """
    Extract and process cycle directories from HPSS archive.

    Args:
        HPSS_root: Root path in HPSS to search for cycle directories
        hsi_output: Path to temporary file for hsi output (default: "hsi_ls_out.txt")
        result_file: Path to YAML file tracking the last extracted cycle (default: "cycles.yaml")
    """
    hsi_output = Path(hsi_output) if hsi_output is not None else Path("hsi_ls_out.txt")
    result_file = Path(result_file) if result_file is not None else Path("cycles.yaml")
    HPSS_dir = Path(HPSS_root)

    # Verify result_file exists before reading
    if not result_file.exists():
        raise FileNotFoundError(f"{result_file} not found - this file should contain the last extracted cycle")

    with result_file.open("r", encoding="utf-8") as f:
        cycles_data = yaml.safe_load(f)

    last_extracted_cycle_str = str(cycles_data["last_extracted_cycle"])
    logger.info("Last extracted cycle (from %s): %s",
                result_file.resolve(), last_extracted_cycle_str)

    # Start on the cycle after the last one extracted
    first_cycle = _parse_cycle(last_extracted_cycle_str) + CYCLE_STEP
    logger.info("First cycle to extract: %s", first_cycle.strftime(CYCLE_FMT))

    # List cycle directories in HPSS (output written to hsi_output file)
    cmd = ["hsi", "-O", str(hsi_output), "ls", "-1", str(HPSS_dir)]
    logger.info("Listing HPSS directory %s", HPSS_dir)
    logger.debug("Running: %s", " ".join(cmd))
    subprocess.run(cmd, check=True)

    # Verify hsi created the output file
    if not hsi_output.exists():
        raise FileNotFoundError(f"{hsi_output} was not created by hsi")

    # Read the paths from the file written by hsi
    lines = [line.strip() for line in hsi_output.read_text().splitlines() if line.strip()]
    if not lines:
        raise RuntimeError(f"No paths found in {hsi_output}")

    # The last listed path is the most recent cycle in HPSS
    last_cycle_str = Path(lines[-1].rstrip("/")).name
    last_cycle = _parse_cycle(last_cycle_str)
    logger.info("Found %d entries in HPSS; latest archived cycle: %s",
                len(lines), last_cycle_str)

    if first_cycle > last_cycle:
        logger.info("Nothing to do: already up to date through %s", last_extracted_cycle_str)
        return

    n_cycles = int((last_cycle - first_cycle) / CYCLE_STEP) + 1
    logger.info("Will extract %d cycle(s): %s through %s into %s",
                n_cycles, first_cycle.strftime(CYCLE_FMT), last_cycle_str, os.getcwd())

    # Loop over cycles
    cycle = first_cycle
    icycle = 0
    while cycle <= last_cycle:
        icycle += 1
        cycle_str = cycle.strftime(CYCLE_FMT)
        logger.info("========== Cycle %s (%d of %d) ==========", cycle_str, icycle, n_cycles)
        cycle_start = time.monotonic()

        for ifile, (tarfile, patterns) in enumerate(CYCLE_TARFILES.items(), start=1):
            tarpath = f"{HPSS_dir}/{cycle_str}/{tarfile}"
            logger.info("Cycle %s: downloading file %d of %d: %s",
                        cycle_str, ifile, len(CYCLE_TARFILES), tarpath)
            file_start = time.monotonic()
            try:
                extract_tarfile(tarpath, patterns, label=f"Cycle {cycle_str}: {tarfile}")
            except subprocess.CalledProcessError as e:
                logger.error("Cycle %s: failed to extract %s (exit code %s): %s",
                             cycle_str, tarpath, e.returncode, " ".join(e.cmd[:3]))
                # the listing's output is captured, so its reason shows only here
                for line in ((e.stdout or "") + (e.stderr or "")).splitlines():
                    if "ERROR" in line.upper() or "FAILED" in line.upper():
                        logger.error("Cycle %s:   %s", cycle_str, line.strip())
                logger.error("Stopping; %s left at last successful cycle", result_file)
                raise
            logger.info("Cycle %s: finished %s in %.1f s",
                        cycle_str, tarfile, time.monotonic() - file_start)

        # Record progress immediately so a later failure doesn't lose completed work
        result_file.write_text(
            yaml.dump({"last_extracted_cycle": cycle_str}, default_flow_style=False)
        )
        logger.info("Cycle %s complete in %.1f s; updated %s",
                    cycle_str, time.monotonic() - cycle_start, result_file)

        cycle += CYCLE_STEP

    logger.info("All %d cycle(s) extracted through %s", n_cycles, last_cycle_str)


def main(yaml_file):
    with open(yaml_file) as f:
        expconfigs = yaml.safe_load(f)

    local_hpss_root = Path(os.path.expandvars(
        os.path.expanduser(expconfigs['local hpss root']))).resolve()

    failed = []
    for experiment in expconfigs['experiments']:
        pslot = experiment['pslot']
        local_hpss_dir = os.path.join(local_hpss_root, pslot)
        HPSS_root = experiment['HPSS root']
        hpss_dir = os.path.join(HPSS_root, pslot)

        logger.info("##### Experiment %s #####", pslot)
        logger.info("HPSS source: %s", hpss_dir)
        logger.info("Local destination: %s", local_hpss_dir)

        if os.path.isdir(local_hpss_dir):
            os.chdir(local_hpss_dir)
        else:
            raise FileNotFoundError(f"Directory does not exist: {local_hpss_dir}")

        try:
            extract_last_dir(hpss_dir, hsi_output='out.txt', result_file='cycles.yaml')
        except (subprocess.CalledProcessError, OSError, RuntimeError, ValueError) as e:
            # the others are still retrieved
            logger.error("Experiment %s: retrieval stopped: %s", pslot, e)
            failed.append(pslot)
        else:
            logger.info("Finished experiment %s", pslot)

    if failed:
        raise RuntimeError("Archive retrieval failed for: " + ", ".join(failed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process HPSS archive.")
    parser.add_argument(
        "--yaml_file",
        type=str,
        default="get_hpss_arch.yaml",
        help="Path to the YAML configuration file (default: get_hpss_arch.yaml)"
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Also log the exact hsi/htar commands being run"
    )
    args = parser.parse_args()
    setup_logging(logging.DEBUG if args.debug else logging.INFO)
    main(args.yaml_file)
