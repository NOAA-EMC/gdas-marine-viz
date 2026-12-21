import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'applications/display_diags'))
import prune_local_archive as prune  # noqa: E402

CYC = 'gdas.20260106/00/'
KEEP = [
    'analysis/ocean/gdas.t00z.jedi_analysis.a006.nc',
    'analysis/ocean/gdas.t00z.jedi_increment.i006.nc',
    'analysis/ocean/gdas.t00z.mom6_increment.i006.nc',
    'analysis/ocean/bmatrix/gdas.t00z.bkgerr_parametric_stddev.nc',
    'analysis/ocean/diags/rads_adt_sw.nc',
    'analysis/ocean/diags/gdas.t00z.ocn.rads_adt_sw.stats.csv',
    'bmatrix/ocean/gdas.t00z.bkgerr_parametric_stddev.nc',     # older layout
    'bmatrix/ice/gdas.t00z.bkgerr_parametric_stddev.nc',
    'bmatrix/ocean/gdas.t00z.recentering_error.nc',
    'bmatrix/ocean/gdas.t00z.ssh_steric_stddev.nc',
    'bmatrix/ocean/gdas.t00z.steric_explained_variance.nc',
    'analysis/ice/gdas.t00z.jedi_analysis.a006.nc',
    'model/ocean/history/gdas.t00z.inst.f006.nc',
    'model/ice/history/gdas.t00z.inst.f006.nc',
    'model/atmos/history/gdas.t00z.sfc.f006.nc',
]
DELETE = [
    'analysis/atmos/gdas.t00z.atmanl.nc',
    'analysis/snow/20260106.000000.snow_increment.sfc_data.tile1.nc',
    'model/atmos/master/gdas.t00z.master.grb2f006',
    'model/atmos/history/gdas.t00z.atm.f006.nc',
    'model/atmos/history/gdas.t00z.sfc.f003.nc',
    'products/atmos/grib2/0p25/gdas.t00z.pgrb2.0p25.f006',
    'conf/var.yaml',
    'analysis/ice/20260105.210000.analysis.cice_model.res.nc',
    'model/ice/history/gdas.t00z.ic.nc',
    'analysis/ocean/gdas.t00z.marine_analysis.ioda_hofx.tar.gz',
]
UNCLASSIFIED = ['analysis/ocean/something_new.nc',
                'bmatrix/ocean/gdas.t00z.ens_weights.nc']


def archive(tmp_path):
    exp = tmp_path / 'exp'
    for rel in KEEP + DELETE + UNCLASSIFIED:
        path = exp / CYC / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'x' * 10)
    (exp / 'cycles.yaml').write_text("last_extracted_cycle: '2026010600'\n")
    (exp / 'logs/2026010600').mkdir(parents=True)
    (exp / 'logs/2026010600/gdas_anal.log').write_text('log')
    return exp


def remaining(exp):
    return sorted(str(p.relative_to(exp)) for p in exp.rglob('*') if p.is_file())


def test_classify():
    for rel in KEEP:
        assert prune.classify(CYC + rel)[0] == 'keep', rel
    for rel in DELETE:
        assert prune.classify(CYC + rel)[0] == 'delete', rel
    for rel in UNCLASSIFIED:
        assert prune.classify(CYC + rel)[0] == 'unclassified', rel


def test_dry_run_deletes_nothing(tmp_path):
    exp = archive(tmp_path)
    before = remaining(exp)
    listing = io.StringIO()
    totals = prune.prune(str(exp), listing=listing, out=io.StringIO())
    assert remaining(exp) == before
    assert totals['delete'] == [len(DELETE), 10 * len(DELETE)]
    assert sorted(listing.getvalue().split()) == sorted(
        str(exp / CYC / rel) for rel in DELETE)


def test_delete_keeps_used_and_unknown_files(tmp_path):
    exp = archive(tmp_path)
    prune.prune(str(exp), delete=True, out=io.StringIO())
    assert remaining(exp) == sorted(
        [CYC + rel for rel in KEEP + UNCLASSIFIED]
        + ['cycles.yaml', 'logs/2026010600/gdas_anal.log'])
    # emptied directories go, the cycle directory stays
    assert not (exp / CYC / 'products').exists()
    assert not (exp / CYC / 'conf').exists()
    assert (exp / CYC).is_dir()


def test_main_skips_directory_without_cycles(tmp_path, capsys):
    (tmp_path / 'empty').mkdir()
    prune.main([str(tmp_path / 'empty')])
    assert 'skipped' in capsys.readouterr().out
