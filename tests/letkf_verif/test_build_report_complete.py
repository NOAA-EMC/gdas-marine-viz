"""build_report.main writes <report>.complete only after every page (and the
tarball) is written, and removes a stale one first, so run_daily.sh never
publishes a partly written report."""

import os

import pytest

pytest.importorskip('cartopy')          # build_report imports plot_statespace

import build_report as BR  # noqa: E402


def run_main(tmp_path, monkeypatch, pages, argv=()):
    page = tmp_path / 'page'
    cfg = {'report': str(page / 'letkf_verification.html'), 'figs': str(page / 'figs')}
    monkeypatch.setattr(BR, 'load_config', lambda *args: cfg)
    monkeypatch.setattr(BR.P, 'load_cycles', lambda cfg: [])
    monkeypatch.setattr(BR, 'build', lambda cfg, cycles, out: pages(page))
    monkeypatch.setattr(BR, '_USED', {})
    monkeypatch.setattr(BR, '_MISSING', [])
    return BR.main(['experiments.yaml'] + list(argv)), page


def two_pages(page):
    return [(str(page / 'letkf_verification.html'), 'main'),
            (str(page / 'letkf_verification_02_usage.html'), 'usage')]


@pytest.mark.parametrize('tar', ['none', 'update'])
def test_marker_written_after_all_pages(tmp_path, monkeypatch, tar):
    rc, page = run_main(tmp_path, monkeypatch, two_pages, ['--tar', tar])
    assert rc == 0
    marker = page / 'letkf_verification.complete'
    assert marker.exists()
    text = marker.read_text()
    assert 'letkf_verification_02_usage.html' in text
    assert ('tarball: none' in text) == (tar == 'none')
    assert (page / 'letkf_verification.tar').exists() == (tar != 'none')
    assert os.path.getmtime(marker) >= os.path.getmtime(page / 'letkf_verification_02_usage.html')


def test_no_marker_when_a_page_fails(tmp_path, monkeypatch):
    page = tmp_path / 'page'
    page.mkdir()
    (page / 'letkf_verification.complete').write_text('from an earlier run\n')

    def first_page_then_a_bad_path(page):
        return [(str(page / 'letkf_verification.html'), 'main'),
                (str(page / 'no-such-dir' / 'letkf_verification_02_usage.html'), 'usage')]

    with pytest.raises(OSError):
        run_main(tmp_path, monkeypatch, first_page_then_a_bad_path, ['--tar', 'none'])
    assert (page / 'letkf_verification.html').exists()        # the main page is fresh,
    assert not (page / 'letkf_verification.complete').exists()  # but the report is not complete
