"""Find the input files of a cycle's verification plots, and drop the plots
whose inputs are missing, so that one missing input does not fail the cycle.

Kept apart from soca_vrfy.py so that it can be tested without cartopy.
"""

import glob
import os


def first_match(pattern):
    """The first path matching pattern (which may hold wildcards), or None."""
    if not pattern:
        return None
    matches = sorted(glob.glob(pattern))
    return matches[0] if matches else None


def existing_file(directory, name):
    """directory/name if directory is set and the file exists, else None."""
    if not directory:
        return None
    path = os.path.join(directory, name)
    return path if os.path.exists(path) else None


def drop_depth_sections(configs):
    """Keep only the horizontal maps of configs that have no layer file.

    The zonal and meridional sections need the layer thicknesses ('h') from the
    previous cycle's ocean history, which an experiment's first downloaded cycle
    does not have. A config whose 'layer file' is None loses its sections and
    keeps its maps. Returns the number of configs changed.
    """
    changed = 0
    for config in configs:
        if config['layer file'] is None and (config['zonal variables'] or config['meridional variables']):
            print(f"Warning: no layer thicknesses, so no depth sections of {config['fields file']}")
            config['zonal variables'] = {}
            config['meridional variables'] = {}
            changed += 1
    return changed
