"""Tests for the plot stages' skip-if-unchanged records (lv_common.Fresh):
a code change has to redraw a stage's figures, including a change to a
module the stage only imports (lv_fronts for plot_fronts), not just to the
stage script itself.
"""

import os
from types import SimpleNamespace

import lv_common as C

HERE = os.path.dirname(os.path.abspath(C.__file__))


def write(path, text):
    path.write_text(text)
    return str(path)


def app(tmp_path):
    """A stage script `plot_x.py` beside the modules it imports: one at the
    top, one only inside a function, one through another, and a cycle."""
    write(tmp_path / 'lv_a.py', 'import os\nfrom lv_b import thing\n')
    write(tmp_path / 'lv_b.py', 'thing = 1\nimport lv_a  # a cycle\n')
    write(tmp_path / 'lv_late.py', 'import numpy as np\n')
    write(tmp_path / 'lv_unused.py', 'x = 1\n')
    return write(tmp_path / 'plot_x.py',
                 'import sys\nimport lv_a as A\n'
                 'def draw():\n    import lv_late\n')


def test_code_deps_follows_imports_through_modules_and_functions(tmp_path):
    script = app(tmp_path)
    assert [os.path.basename(p) for p in C.code_deps(script)] == [
        'lv_a.py', 'lv_b.py', 'lv_late.py', 'plot_x.py']


def test_every_plot_stage_counts_its_computation_module():
    """The bug this fixes: plot_fronts' figures stayed as they were after a
    change to lv_fronts, where their computation is."""
    want = {'plot_fronts.py': 'lv_fronts.py', 'plot_grep.py': 'lv_grep.py',
            'plot_tsdiag.py': 'lv_tsdiag.py', 'plot_bkgerr.py': 'lv_bkgerr.py',
            'plot_stability.py': 'lv_bke.py',
            'plot_obsbins.py': 'lv_obsbins.py'}
    for script, module in want.items():
        deps = C.code_deps(os.path.join(HERE, script))
        assert os.path.join(HERE, module) in deps, script


def fresh(tmp_path, script):
    figs = tmp_path / 'figs'
    figs.mkdir(exist_ok=True)
    cfg = {'figs': str(figs), 'experiments': [
        SimpleNamespace(name='exp', label='exp', kind='var')]}
    return C.Fresh(cfg, 'x', script=script)


def test_a_change_to_an_imported_module_redraws(tmp_path):
    script = app(tmp_path)
    out = write(tmp_path / 'figs_out.png', '')
    f = fresh(tmp_path, script)
    f.record('cycle:1', [], {}, [out])
    f.save()
    assert fresh(tmp_path, script).ok('cycle:1', [], {})
    # an edit to a module imported only inside a function, two levels down
    # from nothing the stage passes as an input
    late = str(tmp_path / 'lv_late.py')
    st = os.stat(late)
    os.utime(late, (st.st_atime, st.st_mtime + 10))
    assert not fresh(tmp_path, script).ok('cycle:1', [], {})
    # a module the stage does not import changes nothing
    f = fresh(tmp_path, script)
    f.record('cycle:1', [], {}, [out])
    f.save()
    unused = str(tmp_path / 'lv_unused.py')
    st = os.stat(unused)
    os.utime(unused, (st.st_atime, st.st_mtime + 10))
    assert fresh(tmp_path, script).ok('cycle:1', [], {})
