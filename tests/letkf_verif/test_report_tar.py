"""The report tarball is appended to, not rewritten, and always unpacks to the
newest pages and figures (report_tar.update_tarball)."""

import os
import shutil
import subprocess
import tarfile

import pytest

from report_tar import index_path, update_tarball


def put(path, text, mtime):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    os.utime(path, ns=(mtime, mtime))
    return str(path)


def site(tmp_path, n=4):
    """A page and n figures, as (path, arcname) pairs."""
    src = tmp_path / 'page'
    files = [(put(src / 'report.html', 'page v1', 10**18), 'report.html')]
    for i in range(n):
        files.append((put(src / 'figs' / ('f%d.png' % i), 'fig%d v1' % i, 10**18),
                      'figs/f%d.png' % i))
    return src, files


def unpacked(tar, dest):
    """What a reader gets: {arcname: text} after a full extraction."""
    with tarfile.open(tar) as tf:
        for m in tf.getmembers():     # in order, so later copies win
            dest_path = dest / m.name
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            dest_path.write_bytes(tf.extractfile(m).read())
    return {str(p.relative_to(dest)): p.read_text()
            for p in dest.rglob('*') if p.is_file()}


def test_first_run_writes_everything(tmp_path):
    _, files = site(tmp_path)
    tar = str(tmp_path / 'report.tar')
    r = update_tarball(tar, files)
    assert (r['mode'], r['why'], r['written']) == ('full', 'no tarball yet', 5)
    assert os.path.exists(index_path(tar))
    assert unpacked(tar, tmp_path / 'x') == {
        'report.html': 'page v1', **{'figs/f%d.png' % i: 'fig%d v1' % i for i in range(4)}}


def test_nothing_changed_writes_nothing(tmp_path):
    _, files = site(tmp_path)
    tar = str(tmp_path / 'report.tar')
    update_tarball(tar, files)
    size = os.path.getsize(tar)
    os.utime(tar, ns=(10**18, 10**18))
    r = update_tarball(tar, files)
    assert (r['mode'], r['written']) == ('unchanged', 0)
    assert os.path.getsize(tar) == size
    # still marked current: run_daily.sh judges success by the tarball's mtime
    assert os.stat(tar).st_mtime_ns > 10**18
    assert update_tarball(tar, files)['mode'] == 'unchanged'   # index still valid


def test_changed_and_new_members_are_appended(tmp_path):
    src, files = site(tmp_path)
    tar = str(tmp_path / 'report.tar')
    update_tarball(tar, files)
    put(src / 'report.html', 'page v2, longer', 2 * 10**18)
    files.append((put(src / 'figs' / 'new.png', 'new fig', 2 * 10**18), 'figs/new.png'))

    r = update_tarball(tar, files)

    assert (r['mode'], r['written']) == ('append', 2)
    assert r['dead_bytes'] == len('page v1')
    with tarfile.open(tar) as tf:
        names = tf.getnames()
    assert names.count('report.html') == 2 and names[-2:] == ['report.html', 'figs/new.png']
    got = unpacked(tar, tmp_path / 'x')
    assert got['report.html'] == 'page v2, longer'
    assert got['figs/new.png'] == 'new fig'
    assert got['figs/f0.png'] == 'fig0 v1'
    assert len(got) == 6


@pytest.mark.skipif(shutil.which('tar') is None, reason='no tar command')
def test_system_tar_unpacks_the_newest_copy(tmp_path):
    src, files = site(tmp_path)
    tar = str(tmp_path / 'report.tar')
    update_tarball(tar, files)
    put(src / 'report.html', 'page v2', 2 * 10**18)
    update_tarball(tar, files)
    put(src / 'report.html', 'page v3', 3 * 10**18)
    update_tarball(tar, files)
    dest = tmp_path / 'x'
    dest.mkdir()
    subprocess.run(['tar', '-xf', tar, '-C', str(dest)], check=True)
    assert (dest / 'report.html').read_text() == 'page v3'
    assert (dest / 'figs' / 'f3.png').read_text() == 'fig3 v1'


def test_rewritten_in_full_when_dead_weight_grows(tmp_path):
    src, files = site(tmp_path, n=2)
    tar = str(tmp_path / 'report.tar')
    update_tarball(tar, files, max_dead=0.5)
    # a big figure no page links any more is dead weight once dropped
    big = (put(src / 'figs' / 'big.png', 'x' * 1000, 10**18), 'figs/big.png')
    update_tarball(tar, files + [big], max_dead=0.5)
    r = update_tarball(tar, files, max_dead=0.5)
    assert r['mode'] == 'full' and 'superseded copies' in r['why']
    assert r['dead_bytes'] == 0
    with tarfile.open(tar) as tf:
        assert sorted(tf.getnames()) == sorted(arc for _, arc in files)


def test_killed_job_leaves_a_tarball_that_is_rewritten(tmp_path):
    src, files = site(tmp_path)
    tar = str(tmp_path / 'report.tar')
    update_tarball(tar, files)
    with open(tar, 'r+b') as f:      # as if cancelled halfway through
        f.truncate(os.path.getsize(tar) // 2)
    put(src / 'report.html', 'page v2', 2 * 10**18)
    r = update_tarball(tar, files)
    assert r['mode'] == 'full'
    assert unpacked(tar, tmp_path / 'x')['report.html'] == 'page v2'


def test_missing_index_means_a_full_rewrite(tmp_path):
    _, files = site(tmp_path)
    tar = str(tmp_path / 'report.tar')
    update_tarball(tar, files)
    os.remove(index_path(tar))
    r = update_tarball(tar, files)
    assert r['mode'] == 'full' and 'index' in r['why']


def test_full_rewrite_can_be_forced(tmp_path):
    _, files = site(tmp_path)
    tar = str(tmp_path / 'report.tar')
    update_tarball(tar, files)
    r = update_tarball(tar, files, full=True)
    assert (r['mode'], r['why'], r['written']) == ('full', 'asked for', 5)
    assert not os.path.exists(tar + '.tmp')
