"""runGDR's first stage on a store runs the batches side by side in threads; each batch's SVD must run on
one BLAS thread there too (found 2026-11-30, before the 1.2.9 tag).

The SVD's dense steps hold one BLAS thread (``_blas.one_blas_thread``) so that their bits do not depend on the
machine. The limit used to be set by each batch's SVD from inside its worker thread, and the OpenBLAS that PyPI's
numpy and scipy ship (0.3.31 and 0.3.34 measured) ignores a limit set from a thread other than the main one: there
the SVD ran on the process's BLAS thread count, and its last bits (up to 2.2e-12) followed the machine. runGDR now
sets the limit in its own thread before the batches start, so every BLAS build sees it.

The check runs in a fresh Python: the batches run in threads only under a thread-safe numba layer, which the test
suite does not use (it pins NUMBA_THREADING_LAYER=workqueue), and the BLAS limits of the suite's environment
(OPENBLAS_NUM_THREADS=1) would make it pass for the wrong reason. It records the BLAS thread count each batch's SVD
starts with, under a limit of 4 set by the caller; before the change it read 4 in every environment.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap

import pytest

_CHILD = textwrap.dedent(r'''
    import json, sys, warnings
    warnings.simplefilter("ignore")
    import numpy as np
    import scipy.sparse as sp
    import anndata, cytome, threadpoolctl, piaso
    from piaso.tools._runGDR import _numba_threading_is_safe

    def blas_threads():
        return [i["num_threads"] for i in threadpoolctl.threadpool_info() if i.get("user_api") == "blas"]

    safe, layer = _numba_threading_is_safe()
    if not safe:
        print(json.dumps({"skip": f"numba's layer here is {layer!r}: runGDR runs one batch at a time"}))
        sys.exit(0)
    if not blas_threads():
        print(json.dumps({"skip": "no BLAS library visible to threadpoolctl"}))
        sys.exit(0)
    rng = np.random.default_rng(0)
    n_per, n_genes = 300, 200
    types = rng.integers(0, 4, 3 * n_per)
    means = rng.gamma(0.5, 1.0, (4, n_genes))
    for t in range(4):
        means[t, t * 10:(t + 1) * 10] += 3.0
    a = anndata.AnnData(X=sp.csr_matrix(rng.poisson(means[types]).astype(np.float32)))
    a.obs["batch"] = np.repeat(["a", "b", "c"], n_per)
    d = cytome.from_anndata(a, output=sys.argv[1])
    piaso.tl.infog(d, n_top_genes=100, save_layer=True, verbosity=0)
    seen = []
    real = piaso.tl.runSVD

    def spy(*args, **kwargs):          # the count each batch's SVD starts with, in its own thread
        seen.append(max(blas_threads()))
        return real(*args, **kwargs)

    piaso.tl.runSVD = spy
    with threadpoolctl.threadpool_limits(limits=4, user_api="blas"):
        piaso.tl.runGDR(d, batch_key="batch", groupby=None, n_gene=5, layer="infog", key_added="X_gdr",
                        n_svd_dims=10, verbosity=0, stage1_workers=3)
        after = max(blas_threads())
    d.close()
    print(json.dumps({"seen": seen, "after": after, "layer": layer}))
''')


def test_batches_side_by_side_run_their_svd_on_one_blas_thread(tmp_path):
    pytest.importorskip("anndata")
    pytest.importorskip("cytome")
    pytest.importorskip("threadpoolctl")
    env = {k: v for k, v in os.environ.items()
           if k not in ("NUMBA_THREADING_LAYER", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")}
    r = subprocess.run([sys.executable, "-c", _CHILD, str(tmp_path / "t.cytome")],
                       capture_output=True, text=True, env=env, timeout=900)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-4000:]
    out = json.loads(r.stdout.strip().splitlines()[-1])
    if "skip" in out:
        pytest.skip(out["skip"])
    assert len(out["seen"]) == 3, out          # one SVD per batch, the three batches side by side
    assert out["seen"] == [1, 1, 1], out        # each started under the one-thread limit
    assert out["after"] == 4, out               # and the caller's limit is back when runGDR returns
