"""1.2.9: the thread setting of leiden_local and runGDR reaches their neighbour searches.

With the deterministic search as ``neighbors()``' default (``backend='auto'``), a caller's thread setting has to reach
it, as it already reaches the SVD and Leiden steps around it:

- ``leiden_local(n_threads=k)`` hands ``k`` to every ``neighbors()`` call of its groups: on an AnnData (the INFOG-first
  methods, ``'X_svd'``, ``use_rep``) and on a store (the per-group streaming path).
- runGDR's parallel per-batch paths give each batch's ``neighbors()`` the share of the cores its Leiden already gets,
  so that several all-core searches never run at once: the AnnData worker (``_runCOSGParallel_single_batch``'s
  ``n_threads``) and the store's stage-1 batches (``max_workers`` divided by the batches run at once).
- runGDR's serial paths have no thread setting (their SVD and Leiden use every core), so their ``neighbors()`` keeps 0.

The neighbours, and so the labels, do not depend on the thread count; only the argument is checked here.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("piaso._piaso")

from test_leiden_local_infog_first import _counts  # noqa: E402


def _recorder(monkeypatch, module, name):
    """Wrap ``module.name`` (a neighbors function) to record the n_threads of each call, then run it."""
    seen = []
    real = getattr(module, name)

    def recorded(*args, **kw):
        seen.append(kw.get("n_threads"))
        return real(*args, **kw)

    monkeypatch.setattr(module, name, recorded)
    return seen


@pytest.mark.parametrize("dr_method", ["X_svd", "X_pca", "X_gdr"])
def test_leiden_local_hands_n_threads_to_each_groups_neighbors(monkeypatch, dr_method):
    import piaso
    import piaso.tools._clustering as cl
    seen = _recorder(monkeypatch, cl, "_piaso_neighbors")
    a = _counts()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        piaso.tl.leiden_local(a, groupby="coarse", dr_method=dr_method, key_added="ll", verbosity=0, n_threads=3)
    assert seen and all(t == 3 for t in seen), seen


def test_leiden_local_with_use_rep_hands_n_threads_to_neighbors(monkeypatch):
    import piaso
    import piaso.tools._clustering as cl
    seen = _recorder(monkeypatch, cl, "_piaso_neighbors")
    a = _counts()
    a.obsm["X_emb"] = np.random.default_rng(1).standard_normal((a.n_obs, 8)).astype(np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        piaso.tl.leiden_local(a, groupby="coarse", use_rep="X_emb", key_added="ll", verbosity=0, n_threads=3)
    assert seen and all(t == 3 for t in seen), seen


def test_leiden_local_on_a_store_hands_n_threads_to_each_groups_neighbors(monkeypatch, tmp_path):
    pytest.importorskip("cytome")
    import piaso
    import piaso.tools._clustering as cl
    # the helper's file is held from the public tree (publish.sh drops every test file that names a held
    # module, so none is named here): skip there
    _structured_atac_cytome = pytest.importorskip(
        "test_leiden_local_atac_streaming", reason="the store helper's file is not in the public tree")._structured_atac_cytome
    seen = _recorder(monkeypatch, cl, "_piaso_neighbors")
    ds = _structured_atac_cytome(tmp_path / "atac.cytome")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            piaso.tl.leiden_local(ds, clustering_type="each", groupby="coarse", groups=None, resolution=1.0,
                                  key_added="Leiden_local", dr_method="X_svd", modality="ATAC", cytome_layer="counts",
                                  max_nnz_percentile=20.0, n_components=20, n_iter=7, n_neighbors=15,
                                  random_state=10, n_threads=3)
    finally:
        ds.close()
    assert seen and all(t == 3 for t in seen), seen


def test_rungdr_batch_worker_hands_its_share_to_neighbors(monkeypatch):
    from scipy.sparse import csr_matrix
    from piaso.tools import _runGDR
    seen = _recorder(monkeypatch, _runGDR, "_piaso_neighbors")
    rng = np.random.default_rng(4)
    X = csr_matrix(rng.poisson(1.0, size=(200, 60)).astype(np.float32))
    payload = _runGDR._setup_shared_memory_sparse(X)
    try:
        payload["obs"] = pd.DataFrame({"batch": ["big"] * 200})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _runGDR._runCOSGParallel_single_batch(
                "batch", payload, "big", None, 10, 2, 40, 0, 1.0, 1.0, 10, True, None, 0, 0.1, False, 3)
    finally:
        for key in ("shm_data", "shm_indices", "shm_indptr"):
            if key in payload:
                payload[key].close()
                payload[key].unlink()
    assert seen == [3], seen


def test_rungdr_store_batches_hand_their_share_to_neighbors(monkeypatch, tmp_path):
    anndata = pytest.importorskip("anndata")
    cytome = pytest.importorskip("cytome")
    import scipy.sparse as sp
    import piaso
    rng = np.random.default_rng(0)
    a = anndata.AnnData(X=sp.csr_matrix(rng.poisson(1.0, size=(120, 40)).astype(np.float32)))
    a.obs["batch"] = ["a"] * 60 + ["b"] * 60
    d = cytome.from_anndata(a, output=str(tmp_path / "t.cytome"))
    try:
        piaso.tl.infog(d, n_top_genes=20, save_layer=True)
        seen = _recorder(monkeypatch, piaso.tl, "neighbors")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # stage1_workers=1: the batches one after another, so each search's share is the whole budget
            piaso.tl.runGDR(d, batch_key="batch", groupby=None, n_gene=5, layer="infog", key_added="X_gdr",
                            verbosity=0, max_workers=4, stage1_workers=1)
    finally:
        d.close()
    assert len(seen) >= 2 and all(t == 4 for t in seen), seen   # one search per batch at least
