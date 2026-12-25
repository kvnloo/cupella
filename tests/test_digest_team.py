"""Digest slices are logical work, not a promise about the OpenMP team size."""

import os
import subprocess
import sys


def test_digest_smaller_team():
    # The thread limit is read at process startup. Requesting more threads
    # must still process every form in both passes of the mass sort.
    code = r"""
from itertools import product
import numpy as np
from cupella import _cupella_ext as ext

seqs = ['TSYS' + ''.join(x) + 'MSATYK' for x in product('CDEFGHNP', repeat=3)]

def build(n):
    db = ext.build_digest_db(seqs, seqs, 7, 35, 0, 3, True, True, True, 2, True, True, n)
    assert db.n_peptidoforms() > 65536
    return (*db.peptidoform_summary(), *db.peptidoform_modifications())

serial = build(1)
limited = build(4)
assert np.all(limited[4] > 0)
for a, b in zip(serial, limited):
    np.testing.assert_array_equal(a, b, strict=True)
"""
    env = dict(os.environ, OMP_THREAD_LIMIT='1')
    subprocess.run([sys.executable, '-c', code], check=True, env=env)
