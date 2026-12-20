"""Small file, hashing and atomic-write helpers shared by the point benchmark."""
from __future__ import annotations

import contextlib
import csv
import datetime
import fcntl
import hashlib
import json
import os
import time
import uuid
from pathlib import Path

import numpy as np


def utc() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text())


def sha(path) -> str:
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def array_sha(x) -> str:
    x = np.ascontiguousarray(x)
    return hashlib.sha256(str(x.shape).encode() + x.dtype.str.encode() + x.tobytes()).hexdigest()


def atomic_json(path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name('.' + path.name + '.' + uuid.uuid4().hex + '.part')
    try:
        tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def match(a, b) -> None:
    if digest(a) != digest(b):
        raise ValueError('Identity mismatch; use a separate run directory')


def load_npz(path, expected=None, timeout: float = 2.0):
    """Read an ``.npz`` written with an embedded ``_meta`` identity, verifying payload hashes."""
    path = Path(path)
    end = time.monotonic() + timeout
    while not path.exists():
        if time.monotonic() >= end:
            raise TimeoutError('File unavailable: ' + str(path))
        time.sleep(min(0.03, max(0.0, end - time.monotonic())))
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z['_meta'].item()))
        if expected is not None:
            match(meta['identity'], expected)
        arrays = {k: np.array(z[k], copy=True) for k in z.files if k != '_meta'}
    if set(arrays) != set(meta['payload']):
        raise ValueError('Array set mismatch')
    for k, a in arrays.items():
        if array_sha(a) != meta['payload'][k]:
            raise ValueError('Payload changed: ' + k)
    return arrays, meta['identity']


def terminal(path, identity, plan, fn):
    """Run ``fn`` once and atomically record its result under ``path``.

    A lock file serialises concurrent attempts at the same terminal path; an
    existing terminal is returned only when its identity matches and its status
    is ``complete``.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(path.suffix + '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if path.exists():
            row = read(path)
            match(row['identity'], identity)
            if row['status'] != 'complete':
                raise RuntimeError('Retained non-complete terminal; start a new attempt at a new path')
            return row
        row = dict(identity=identity, plan=plan, status='running', metrics=None,
                   started_utc=utc(),
                   owner=dict(pid=os.getpid(), uid=os.getuid(),
                              start_ticks=Path('/proc/self/stat').read_text().split(') ')[1].split()[19]))
        atomic_json(path, row)
        tic = time.monotonic()
        try:
            row.update(fn())
            row['status'] = 'complete'
        except BaseException as exc:
            row.update(status='cache_timeout' if isinstance(exc, TimeoutError) else 'failed',
                       metrics=None, error=repr(exc))
            raise
        finally:
            row.update(wall_seconds=time.monotonic() - tic, completed_utc=utc())
            atomic_json(path, row)
        return row


def csvwrite(path, rows) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in rows:
            w.writerow({k: '' if v is None else json.dumps(v) if isinstance(v, (list, dict)) else v
                        for k, v in row.items()})
