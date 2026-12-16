from applications.cycle_diagnostics.vrfy_inputs import (
    drop_depth_sections,
    existing_file,
    first_match,
)


def test_first_match_resolves_wildcards(tmp_path):
    (tmp_path / 'gdas.20251213').mkdir()
    assert first_match(str(tmp_path / 'gdas.2025121*')) == str(tmp_path / 'gdas.20251213')


def test_first_match_is_none_when_nothing_matches(tmp_path):
    assert first_match(str(tmp_path / 'gdas.20251213' / '06' / 'model')) is None
    assert first_match(None) is None
    assert first_match('') is None


def test_existing_file(tmp_path):
    (tmp_path / 'gdas.t06z.inst.f006.nc').write_text('')
    assert existing_file(str(tmp_path), 'gdas.t06z.inst.f006.nc') == str(tmp_path / 'gdas.t06z.inst.f006.nc')
    assert existing_file(str(tmp_path), 'gdas.t00z.inst.f006.nc') is None
    assert existing_file(None, 'gdas.t06z.inst.f006.nc') is None


def _config(layer_file):
    return {'fields file': 'incr.nc',
            'layer file': layer_file,
            'zonal variables': {'Temp': [-0.5, 0.5]},
            'meridional variables': {'Temp': [-0.5, 0.5]},
            'horiz variables': {'Temp': [-0.5, 0.5]}}


def test_drop_depth_sections_only_without_a_layer_file(capsys):
    no_layer = _config(None)
    with_layer = _config('prev.nc')
    maps_only = {'fields file': 'ice.nc', 'layer file': [], 'zonal variables': {},
                 'meridional variables': {}, 'horiz variables': {'aice_h': [0, 1]}}

    assert drop_depth_sections([no_layer, with_layer, maps_only]) == 1

    assert no_layer['zonal variables'] == {} and no_layer['meridional variables'] == {}
    assert no_layer['horiz variables'] == {'Temp': [-0.5, 0.5]}
    assert with_layer == _config('prev.nc')
    assert maps_only['horiz variables'] == {'aice_h': [0, 1]}
    assert 'no depth sections of incr.nc' in capsys.readouterr().out
