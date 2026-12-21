"""Contour lines on the maps must not fail a cycle (needs cartopy, as on HPC)."""
import pytest

pytest.importorskip('cartopy')
pytest.importorskip('xarray')

import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import cartopy.crs as ccrs  # noqa: E402

from applications.cycle_diagnostics.soca_vrfy import add_map_contours  # noqa: E402

CARTOPY_ERROR = TypeError("'MultiPolygon' object is not subscriptable")


def _polar_map():
    lon, lat = np.meshgrid(np.linspace(-280, 80, 72), np.linspace(40, 89, 30))
    data = np.cos(np.radians(lon)) * (lat - 40) / 50
    fig, ax = plt.subplots(subplot_kw={'projection': ccrs.NorthPolarStereo()})
    ax.pcolormesh(lon, lat, data, transform=ccrs.PlateCarree())
    return fig, ax, lon, lat, data


def _contour_failing(ax, when):
    """Make ax.contour add its lines and then raise, like cartopy does, whenever
    when(transform_first) is true. Returns the transform_first of each call."""
    real, calls = ax.contour, []

    def contour(*args, **kwargs):
        calls.append(kwargs.get('transform_first', False))
        result = real(*args, **kwargs)
        if when(calls[-1]):
            raise CARTOPY_ERROR
        return result
    ax.contour = contour
    return calls


def test_contours_drawn(tmp_path):
    fig, ax, lon, lat, data = _polar_map()
    assert add_map_contours(ax, lon, lat, data, np.linspace(-1, 1, 5))
    fig.savefig(tmp_path / 'map.png')


def test_retries_with_transform_first(tmp_path):
    fig, ax, lon, lat, data = _polar_map()
    calls = _contour_failing(ax, lambda transform_first: not transform_first)
    assert add_map_contours(ax, lon, lat, data, np.linspace(-1, 1, 5))
    assert calls == [False, True]
    fig.savefig(tmp_path / 'map.png')


def test_leaves_lines_off_when_both_fail(tmp_path, capsys):
    fig, ax, lon, lat, data = _polar_map()
    before = set(ax.get_children())
    calls = _contour_failing(ax, lambda transform_first: True)
    assert not add_map_contours(ax, lon, lat, data, np.linspace(-1, 1, 5), label='aice_h_North')
    assert calls == [False, True]
    assert set(ax.get_children()) == before   # no half-built lines left behind
    assert "contour lines left off aice_h_North" in capsys.readouterr().out
    fig.savefig(tmp_path / 'map.png')
