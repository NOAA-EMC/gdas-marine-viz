"""Keep the report tarball current by appending only what changed.

Rewriting the tarball on every run reads and writes every figure the report
links: tens of GB for a long comparison such as stream2, to change a few
hundred MB of pages and new figures. Instead, a sidecar index
(<tarball>.index.json) records each member's size and mtime, and the byte
offset where the archive's data ends. A run appends only the members that
are new or changed since then.

A tarball can hold more than one copy of a path. GNU tar, bsdtar and Python's
tarfile all extract in order, so the last copy, which is the newest, is the
one left on disk. `tar -tf` lists every copy. Superseded copies, and figures
that no page links any more, are dead weight. When they pass `max_dead` of
the live size, the tarball is rewritten in full.

It is also rewritten in full when the index does not match the tarball, for
example after a job was killed while writing it. A full rewrite goes to a
temporary file that replaces the old tarball only once it is complete, so a
killed rewrite leaves the previous tarball intact.
"""

import json
import os
import tarfile

INDEX_VERSION = 1
MAX_DEAD = 0.5


def index_path(tar_path):
    return tar_path + '.index.json'


def _stat(path):
    st = os.stat(path)
    return [st.st_size, st.st_mtime_ns]


def _load_index(tar_path):
    """The index, or None if it is missing, unreadable or not this tarball's."""
    try:
        with open(index_path(tar_path)) as f:
            idx = json.load(f)
        if idx.get('version') != INDEX_VERSION:
            return None
        if os.path.getsize(tar_path) != idx['tar_size']:
            return None
        return idx
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _save_index(tar_path, members, data_end, dead):
    idx = {'version': INDEX_VERSION, 'tar_size': os.path.getsize(tar_path),
           'data_end': data_end, 'dead': dead, 'members': members}
    tmp = index_path(tar_path) + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(idx, f)
    os.replace(tmp, index_path(tar_path))


def _drop_index(tar_path):
    try:
        os.remove(index_path(tar_path))
    except FileNotFoundError:
        pass


def _add(tf, todo):
    """Add (path, arcname, stat) members; returns {arcname: stat}."""
    added = {}
    for path, arc, st in todo:
        tf.add(path, arcname=arc, recursive=False)
        added[arc] = st
    return added


def _write_full(tar_path, todo):
    tmp = tar_path + '.tmp'
    with open(tmp, 'wb') as f:
        with tarfile.open(fileobj=f, mode='w') as tf:
            added = _add(tf, todo)
            data_end = tf.offset
    # Without its index the old tarball is never appended to again, so a
    # crash between the two steps below costs one more full rewrite.
    _drop_index(tar_path)
    os.replace(tmp, tar_path)
    _save_index(tar_path, added, data_end, 0)


def _append(tar_path, idx, todo, members, dead):
    # The index goes first: an append killed halfway must not be trusted.
    _drop_index(tar_path)
    with open(tar_path, 'r+b') as f:
        f.seek(idx['data_end'])
        f.truncate()                  # the end-of-archive blocks
        with tarfile.open(fileobj=f, mode='w') as tf:
            members.update(_add(tf, todo))
            data_end = tf.offset
    _save_index(tar_path, members, data_end, dead)


def update_tarball(tar_path, sources, full=False, max_dead=MAX_DEAD):
    """Bring tar_path up to date with sources, a list of (path, arcname).

    Returns a summary dict: mode ('full', 'append' or 'unchanged'), why a full
    rewrite was needed, how many members and bytes were written, the live
    and dead byte counts, and the tarball's size.
    """
    want = {}
    for path, arc in sources:
        want[arc] = (path, _stat(path))
    live = sum(st[0] for _, st in want.values())
    idx = None if full else _load_index(tar_path)

    why = None
    if full:
        why = 'asked for'
    elif idx is None:
        why = ('no tarball yet' if not os.path.exists(tar_path)
               else 'its index is missing or does not match it')
    else:
        members = dict(idx['members'])
        dead = idx['dead']
        todo = []
        for arc, (path, st) in want.items():
            old = members.get(arc)
            if old != st:
                todo.append((path, arc, st))
                if old is not None:
                    dead += old[0]
        for arc in set(members) - set(want):
            dead += members.pop(arc)[0]
        if dead > max_dead * live:
            why = 'superseded copies are %.0f%% of the live size' % (
                100.0 * dead / max(live, 1))

    if why is not None:
        todo = [(path, arc, st) for arc, (path, st) in want.items()]
        _write_full(tar_path, todo)
        mode, dead = 'full', 0
    elif not todo:
        if members != idx['members'] or dead != idx['dead']:
            _save_index(tar_path, members, idx['data_end'], dead)
        # run_daily.sh counts a run as a success only if the tarball is
        # newer than the job, so mark it current even with nothing to add.
        os.utime(tar_path)
        mode = 'unchanged'
    else:
        _append(tar_path, idx, todo, members, dead)
        mode = 'append'
    return {'mode': mode, 'why': why, 'written': len(todo),
            'written_bytes': sum(st[0] for _, _, st in todo),
            'members': len(want), 'live_bytes': live, 'dead_bytes': dead,
            'tar_bytes': os.path.getsize(tar_path)}
