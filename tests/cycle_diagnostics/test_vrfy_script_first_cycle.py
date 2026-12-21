"""vrfy_script.py on an experiment's first downloaded cycle, whose previous cycle
was never downloaded: it should draw the maps it can and exit 0, not fail the
cycle (needs cartopy and xarray, as on HPC)."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip('cartopy')
xr = pytest.importorskip('xarray')

import numpy as np  # noqa: E402

SCRIPT_DIR = Path(__file__).resolve().parents[2] / 'applications' / 'cycle_diagnostics'

# Run the script as the jobcard does, but with each plotting "process" run in
# place (the script has no __main__ guard, so spawned workers would rerun it, and
# forked ones crash on macOS) and without coastlines (no Natural Earth data).
RUNNER = """
import multiprocessing, runpy, sys, traceback
import cartopy.mpl.geoaxes


class InlineProcess:
    def __init__(self, target, args=()):
        self.target, self.args, self.pid, self.exitcode = target, args, 0, None

    def start(self):
        try:
            self.target(*self.args)
            self.exitcode = 0
        except Exception:
            traceback.print_exc()
            self.exitcode = 1

    def join(self):
        pass


multiprocessing.Process = InlineProcess
cartopy.mpl.geoaxes.GeoAxes.coastlines = lambda self, *args, **kwargs: None
runpy.run_path(sys.argv[1], run_name='__main__')
"""


def _write_cycle(comout, ice_analysis):
    ny, nx, nz = 24, 36, 3
    lon, lat = np.meshgrid(np.linspace(-280, 80, nx), np.linspace(-80, 88, ny))
    field = np.cos(np.radians(lon)) * np.cos(np.radians(lat))
    xr.Dataset({'lon': (('y', 'x'), lon), 'lat': (('y', 'x'), lat)}).to_netcdf(
        comout / 'gdas.t09z.ocngrid.nc')
    ocean = xr.Dataset({
        'Temp': (('time', 'z', 'y', 'x'), np.broadcast_to(10 + 5 * field, (1, nz, ny, nx)).copy()),
        'Salt': (('time', 'z', 'y', 'x'), np.broadcast_to(35 + field, (1, nz, ny, nx)).copy()),
        'ave_ssh': (('time', 'y', 'x'), 0.5 * field[None])})
    ocean.to_netcdf(comout / 'gdas.t12z.jedi_analysis.a006.nc')
    (0.01 * ocean).to_netcdf(comout / 'gdas.t12z.jedi_increment.i006.nc')
    ice = xr.Dataset({name: (('time', 'y', 'x'), np.abs(field)[None])
                      for name in ('aice_h', 'hi_div_aice_h', 'hs_div_aice_h')})
    ice.to_netcdf(ice_analysis / 'gdas.t12z.jedi_analysis.a006.nc')
    (0.1 * ice).to_netcdf(ice_analysis / 'gdas.t12z.jedi_increment.i006.nc')


def test_first_cycle_without_previous_history(tmp_path):
    cycle = tmp_path / 'gdas.20251213' / '12' / 'analysis'
    comout, ice_analysis = cycle / 'ocean', cycle / 'ice'
    comout.mkdir(parents=True)
    ice_analysis.mkdir()
    _write_cycle(comout, ice_analysis)
    previous = tmp_path / 'gdas.20251213' / '06' / 'model'   # never downloaded
    vrfyout = tmp_path / 'vrfyout'

    env = {k: v for k, v in os.environ.items() if k != 'DISPLAY'}
    env.update({
        'COM_OCEAN_ANALYSIS': str(comout), 'COM_ICE_ANALYSIS': str(ice_analysis),
        'COM_CONF': str(tmp_path / 'conf'),
        'COM_ICE_HISTORY_PREV': str(previous / 'ice' / 'history'),
        'COM_OCEAN_HISTORY_PREV': str(previous / 'ocean' / 'history'),
        'PLOT_ANALYSIS': 'ON', 'PLOT_INCREMENT': 'ON', 'PLOT_BACKGROUND': 'ON',
        'PLOT_PARAMETRIC_B': 'OFF', 'PLOT_ENSEMBLE_B': 'OFF', 'PLOT_LETKF_ENSEMBLE': 'OFF',
        'EVA_PLOTS': 'OFF', 'EVA_LETKF_PLOTS': 'OFF',
        'cyc': '12', 'PDY': '20251213', 'RUN': 'gdas', 'PSLOT': 'test', 'HPCname': 'ursa',
        'VRFYOUT': str(vrfyout), 'MPLBACKEND': 'Agg',
        'PYTHONPATH': os.pathsep.join([str(SCRIPT_DIR), env.get('PYTHONPATH', '')]),
    })
    result = subprocess.run([sys.executable, '-c', RUNNER, str(SCRIPT_DIR / 'vrfy_script.py')],
                            env=env, cwd=tmp_path, capture_output=True, text=True)

    assert result.returncode == 0, result.stdout + result.stderr
    assert 'skipping the background plots' in result.stdout
    assert 'no depth sections of' in result.stdout
    plots = {p.relative_to(vrfyout / 'vrfy').as_posix() for p in vrfyout.rglob('*.png')}
    assert 'ana/Temp/Temp_Level_1.png' in plots
    assert 'ana/aice_h/aice_h_North.png' in plots
    assert 'incr/ave_ssh/ave_ssh_Global.png' in plots
    assert 'incr/aice_h/aice_h_South.png' in plots
    assert not any(p.startswith('bkg/') for p in plots)
    assert not any('zonal' in p or 'meridional' in p for p in plots)
