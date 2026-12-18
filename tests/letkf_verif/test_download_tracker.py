"""A cycle past an experiment's download tracker is not computed: a var
experiment could find its background, kept under the previous cycle, and be
cached without its analysis for good."""

import json
import os
import subprocess
import sys

import pytest
import yaml

import compute_cycle as CC
from lv_common import Experiment


def experiment(root):
    return Experiment({'name': 'exp', 'root': str(root),
                       'stem': 'gdas.{Ymd}/{HH}/analysis'}, str(root))


def cfg_for(tmp_path):
    (tmp_path / 'cache').mkdir()
    return {'experiments': [experiment(tmp_path)], 'cache': str(tmp_path / 'cache')}


@pytest.mark.parametrize('tracker,expected', [
    ("last_extracted_cycle: '2026010106'\n", [True, True, False]),
    ('last_extracted_cycle: 2026010106\n', [True, True, False]),
    (None, [True, True, True]),              # an archive without a tracker
    ('', [True, True, True]),
    ('last_extracted_cycle: soon\n', [True, True, True]),
])
def test_downloaded_goes_by_the_tracker(tmp_path, tracker, expected):
    if tracker is not None:
        (tmp_path / 'cycles.yaml').write_text(tracker)
    e = experiment(tmp_path)
    assert [e.downloaded(c) for c in ('2026010100', '2026010106', '2026010112')] == expected


def test_late_cycle_waits_for_its_analysis(tmp_path, monkeypatch):
    cfg = cfg_for(tmp_path)
    tracker = tmp_path / 'cycles.yaml'
    tracker.write_text('last_extracted_cycle: 2026010100\n')
    # what it would have cached: the background alone
    out = {'obs': {}, 'state': {'exp': {'ocean': {'has_background': True}}},
           'elapsed_sec': 1.0}
    monkeypatch.setattr(CC, 'compute_cycle', lambda *a, **k: (dict(out), {}, {}))
    monkeypatch.setattr(CC, 'write_obsbins', lambda *a: None)
    monkeypatch.setattr(CC, '_write_verif_record', lambda *a: None)
    for force in (False, True):
        status, detail = CC.run_one(cfg, '2026010106', None, None, force=force, keep_work=True)
        assert status == 'absent' and 'not fully downloaded' in detail
    assert os.listdir(cfg['cache']) == []
    tracker.write_text('last_extracted_cycle: 2026010106\n')
    assert CC.run_one(cfg, '2026010106', None, None, keep_work=True)[0] == 'ok'
    with open(os.path.join(cfg['cache'], '2026010106.json')) as f:
        assert json.load(f)['state']['exp']['ocean']['has_background']


def test_run_verif_leaves_late_cycles_for_a_later_run(tmp_path):
    """The cycle selection embedded in run_verif.sh."""
    app = os.path.dirname(os.path.abspath(CC.__file__))
    with open(os.path.join(app, 'run_verif.sh')) as f:
        code = next(b.split('\nPY\n')[0] for b in f.read().split("<<'PY'\n")[1:]
                    if 'TODO_FOR' in b.split('\nPY\n')[0])
    experiments = []
    for name, last in (('ahead', '2026010112'), ('late', '2026010100')):
        (tmp_path / name).mkdir()
        (tmp_path / name / 'cycles.yaml').write_text('last_extracted_cycle: %s\n' % last)
        experiments.append({'name': name, 'root': str(tmp_path / name),
                            'stem': 'gdas.{Ymd}/{HH}/analysis'})
    config = tmp_path / 'experiments.yaml'
    config.write_text(yaml.safe_dump({
        'grid': 'grid.nc', 'experiments': experiments,
        'cycles': {'start': 2026010100, 'stop': 2026010112, 'step': 6}}))
    cache = tmp_path / 'precompute-ahead' / 'cache'
    cache.mkdir(parents=True)
    (cache / '2026010100.json').write_text('{}')
    for force, ahead in (('0', '2026010106 2026010112'),
                         ('1', '2026010100 2026010106 2026010112')):
        out = subprocess.run([sys.executable, '-c', code, str(config), str(tmp_path), force],
                             cwd=app, capture_output=True, text=True, check=True).stdout
        assert 'TODO_FOR[ahead]="%s"' % ahead in out
        assert 'TODO_FOR[late]="2026010100"' in out
        assert 'WAITING_FOR[ahead]=0' in out and 'WAITING_FOR[late]=2' in out
