"""1.2.9: stitchSpace, predictCellTypeByGDR and the pipeline's clustering step take the neighbour search's own
settings too, as leiden_local and runGDR do (test_release_129_neighbors_kwargs.py; the user's yes of 2026-11-30).

1.2.9's default search is the deterministic one; ``{'backend': 'pynndescent', 'graph_backend': 'umap-learn',
'n_threads': 0}`` is the search of 1.2.8 and earlier.

- ``stitchSpace(neighbors_kwargs=...)``: every batch's search for its clusters (the graph between the batches is
  BBKNN's, which has its own ``filter_bbknn_computation``); recorded with the run's parameters when given.
- ``predictCellTypeByGDR(neighbors_kwargs=...)``: the search of the integration map it returns
  (``return_integration=True``); its predictions use no search.
- The pipeline's clustering step: tests/test_workflow_neighbors_kwargs.py (the workflow is not in the public tree).
- A wrong value is refused before any work, naming where it was given.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("piaso._piaso")
pytest.importorskip("pynndescent")
pytest.importorskip("umap")

from test_audit_20261027_stitchspace import _KW, _data, fake_bbknn  # noqa: E402,F401  (fake_bbknn: a fixture)

WAY_BACK = {"backend": "pynndescent", "graph_backend": "umap-learn", "n_threads": 0}


def _recorder(monkeypatch, module, name):
    """Wrap ``module.name`` to record the keyword arguments of each call, then run it."""
    seen = []
    real = getattr(module, name)

    def recorded(*args, **kw):
        seen.append(dict(kw))
        return real(*args, **kw)

    monkeypatch.setattr(module, name, recorded)
    return seen


def _all_way_back(seen):
    return bool(seen) and all({k: kw.get(k) for k in WAY_BACK} == WAY_BACK for kw in seen)


# ------------------------------------------------------------------------------------------------- stitchSpace
def test_stitchspace_hands_neighbors_kwargs_to_each_batchs_search(monkeypatch, fake_bbknn):
    import piaso
    import piaso.tools._neighbors as nb
    seen = _recorder(monkeypatch, nb, "neighbors")
    a = _data()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        piaso.tl.stitchSpace(a, neighbors_kwargs=WAY_BACK, **_KW)
    assert len(seen) == 2 and _all_way_back(seen), seen          # one search per batch
    assert dict(a.uns["X_stitch_params"]["filter_params"]["neighbors_kwargs"]) == WAY_BACK


def test_stitchspace_without_neighbors_kwargs_calls_the_search_as_before(monkeypatch, fake_bbknn):
    import piaso
    import piaso.tools._neighbors as nb
    seen = _recorder(monkeypatch, nb, "neighbors")
    a = _data()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        piaso.tl.stitchSpace(a, **_KW)
    assert seen and all("backend" not in kw and "graph_backend" not in kw and "n_threads" not in kw
                        for kw in seen), seen
    assert "neighbors_kwargs" not in a.uns["X_stitch_params"]["filter_params"]


@pytest.mark.parametrize("bad,error", [({"n_neighbors": 5}, ValueError), ({"use_rep": "X"}, ValueError),
                                       ({"bogus": 1}, TypeError), ({"backend": "nope"}, ValueError)])
def test_stitchspace_refuses_a_wrong_neighbors_kwargs_before_any_work(monkeypatch, fake_bbknn, bad, error):
    import piaso
    import piaso.tools._neighbors as nb
    seen = _recorder(monkeypatch, nb, "neighbors")
    a = _data()
    with pytest.raises(error, match="stitchSpace"):
        piaso.tl.stitchSpace(a, neighbors_kwargs=bad, **_KW)
    assert seen == [] and fake_bbknn == [] and "X_stitch" not in a.obsm


# ------------------------------------------------------------------------------------------ predictCellTypeByGDR
def _query_reference(n=240, g=120, k=3, seed=0):
    import anndata as ad
    import scipy.sparse as sp
    rng = np.random.default_rng(seed)

    def one(n, shift):
        ct = rng.integers(0, k, n)
        lam = np.full((n, g), 0.3)
        for t in range(k):
            lam[np.ix_(ct == t, np.arange(t * 20, (t + 1) * 20))] *= 10.0
        X = sp.csr_matrix(rng.poisson(lam * shift).astype(np.float32))
        a = ad.AnnData(X, obs=pd.DataFrame({"CellTypes": [f"T{t}" for t in ct], "Leiden": ct.astype(str)},
                                           index=[f"c{i}" for i in range(n)]),
                       var=pd.DataFrame(index=[f"G{i}" for i in range(g)]))
        a.layers["log1p"] = a.X.copy()
        a.layers["log1p"].data = np.log1p(a.layers["log1p"].data)
        return a

    return one(n, 1.0), one(n, 1.2)


@pytest.fixture
def no_gdr_no_harmony(monkeypatch):
    """runGDR and Harmony replaced by stand-ins (fixed embeddings): what is tested is the search of the
    integration map, after them."""
    import piaso.tools._predictCellType as pc
    import piaso.tools.external as ext
    calls = []

    def fake_rungdr(adata, **kw):
        calls.append(kw.get("neighbors_kwargs"))
        rng = np.random.default_rng(1)
        adata.obsm["X_gdr"] = rng.standard_normal((adata.n_obs, 8))

    def fake_harmony(adata, batch_key, use_rep, key_added, **kw):
        adata.obsm[key_added] = np.asarray(adata.obsm[use_rep])

    monkeypatch.setattr(pc, "runGDR", fake_rungdr)
    monkeypatch.setattr(ext, "runHarmony", fake_harmony)
    return calls


def test_predict_hands_neighbors_kwargs_to_the_integration_maps_search(monkeypatch, no_gdr_no_harmony):
    import piaso
    import piaso.tools._neighbors as nb
    seen = _recorder(monkeypatch, nb, "neighbors")
    q, r = _query_reference()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        combined = piaso.tl.predictCellTypeByGDR(q, r, return_integration=True, neighbors_kwargs=WAY_BACK)
    assert len(seen) == 1 and _all_way_back(seen), seen
    assert "X_umap" in combined.obsm and "CellTypes_gdr" in q.obs


def test_predict_without_neighbors_kwargs_calls_the_search_as_before(monkeypatch, no_gdr_no_harmony):
    import piaso
    import piaso.tools._neighbors as nb
    seen = _recorder(monkeypatch, nb, "neighbors")
    q, r = _query_reference()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        piaso.tl.predictCellTypeByGDR(q, r, return_integration=True)
    assert len(seen) == 1 and "backend" not in seen[0] and "graph_backend" not in seen[0], seen


@pytest.mark.parametrize("bad,error", [({"n_neighbors": 5}, ValueError), ({"bogus": 1}, TypeError),
                                       ("pynndescent", TypeError)])
def test_predict_refuses_a_wrong_neighbors_kwargs_before_any_work(monkeypatch, no_gdr_no_harmony, bad, error):
    import piaso
    import piaso.tools._neighbors as nb
    seen = _recorder(monkeypatch, nb, "neighbors")
    q, r = _query_reference()
    with pytest.raises(error, match="predictCellTypeByGDR"):
        piaso.tl.predictCellTypeByGDR(q, r, return_integration=True, neighbors_kwargs=bad)
    assert seen == [] and no_gdr_no_harmony == [] and "CellTypes_gdr" not in q.obs


def test_the_way_back_is_named_in_the_docstrings():
    import piaso
    for fn in (piaso.tl.stitchSpace, piaso.tl.predictCellTypeByGDR):
        doc = fn.__doc__ or ""
        assert "neighbors_kwargs" in doc and "'pynndescent'" in doc and "'umap-learn'" in doc, fn.__name__
