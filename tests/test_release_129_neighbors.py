"""1.2.9: ``piaso.tl.neighbors`` takes ``n_threads`` for its nearest-neighbour search, and a graph of another
modality is no longer replaced without a word.

- ``n_threads`` (new, default ``0``) is handed to pynndescent's ``NNDescent`` as its ``n_jobs``. Left at 0, the
  search is called exactly as before (no thread count is passed). NNDescent's neighbours depend on the number of
  threads it runs on, so a graph reproduces at a fixed thread count: ``n_threads=1``, or the same
  ``NUMBA_NUM_THREADS``. The name is the one ``leiden``, ``runSVD`` and ``runGDR`` use, so that a later search
  backend takes the same setting; the branch's first name, ``n_jobs``, was never released and is not taken.
  These tests are about pynndescent's thread setting, so they name ``backend='pynndescent'``: since the merge of
  the deterministic search (0abc2c5), the default is ``backend='auto'``, which takes the Rust search.
- On a store, the graph's names do not carry the modality (``connectivities`` / ``distances``; a tested
  contract, ``test_round12_neighbors_key_added``, which ``umap`` and ``runGDR`` read). Running ``neighbors``
  for a second modality without ``key_added`` replaced the first modality's graph, and nothing said so (found
  by the audit of 2026-11-29). The graph's modality is now recorded beside it
  (``<connectivities key>_modality``), and replacing a graph of another modality warns, naming ``key_added``.
  Where the graph is written does not change.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

pynndescent = pytest.importorskip("pynndescent")


def _adata(n=60, d=5, seed=0):
    import anndata as ad
    rng = np.random.default_rng(seed)
    a = ad.AnnData(np.zeros((n, 3), np.float32), obs=pd.DataFrame(index=[f"c{i}" for i in range(n)]))
    a.obsm["X_svd"] = rng.standard_normal((n, d)).astype(np.float32)
    return a


@pytest.fixture
def nndescent_calls(monkeypatch):
    """The keyword arguments of every NNDescent the call makes.

    Recorded through a subclass of the real class, with umap imported first. umap binds ``pynndescent.NNDescent``
    when it is first imported; with a recording function in its place, a umap import during this file left umap
    holding the function, and a later umap call failed ("isinstance() arg 2 must be a type") when this file ran
    before tests/test_audit_20261027_clustering.py (found by the independent check of 2026-11-29). A subclass is
    still the class wherever it ends up.
    """
    try:
        import umap.umap_  # noqa: F401  (binds the real NNDescent before the patch)
    except Exception:
        pass
    calls = []
    real = pynndescent.NNDescent

    class Recorded(real):
        def __init__(self, *args, **kw):
            calls.append(dict(kw))
            super().__init__(*args, **kw)

    monkeypatch.setattr(pynndescent, "NNDescent", Recorded)
    return calls


def test_n_threads_reaches_the_search(nndescent_calls):
    import piaso
    piaso.tl.neighbors(_adata(), use_rep="X_svd", n_neighbors=10, n_threads=1, backend="pynndescent")
    assert nndescent_calls and nndescent_calls[-1].get("n_jobs") == 1


@pytest.mark.parametrize("kw", [{}, {"n_threads": 0}, {"n_threads": None}])
def test_without_n_threads_the_search_is_called_as_before(nndescent_calls, kw):
    import piaso
    piaso.tl.neighbors(_adata(), use_rep="X_svd", n_neighbors=10, backend="pynndescent", **kw)
    assert nndescent_calls and "n_jobs" not in nndescent_calls[-1]


def test_n_threads_one_gives_the_same_graph_twice():
    import piaso
    a, b = _adata(seed=3), _adata(seed=3)
    piaso.tl.neighbors(a, use_rep="X_svd", n_neighbors=10, n_threads=1, random_state=5, backend="pynndescent")
    piaso.tl.neighbors(b, use_rep="X_svd", n_neighbors=10, n_threads=1, random_state=5, backend="pynndescent")
    assert (a.obsp["connectivities"] != b.obsp["connectivities"]).nnz == 0


def test_n_threads_above_numbas_limit_is_capped(nndescent_calls):
    """numba refuses more threads than it was started with (NUMBA_NUM_THREADS, "The number of threads must be
    between 1 and ..."), and a caller's share of the cores can exceed it: leiden_local's n_threads, a runGDR
    batch's share of os.cpu_count(), on a machine where NUMBA_NUM_THREADS is set below the core count. The
    search then runs on numba's limit instead of stopping (found by the pass-through tests of 2026-11-30)."""
    import numba
    import piaso
    limit = int(numba.config.NUMBA_NUM_THREADS)
    piaso.tl.neighbors(_adata(), use_rep="X_svd", n_neighbors=10, n_threads=limit + 5, backend="pynndescent")
    assert nndescent_calls and nndescent_calls[-1].get("n_jobs") == limit


@pytest.mark.parametrize("bad", [-1, 1.5, "2", True])
def test_n_threads_must_be_a_whole_number_from_zero(bad, nndescent_calls):
    import piaso
    with pytest.raises(ValueError, match="n_threads"):
        piaso.tl.neighbors(_adata(), use_rep="X_svd", n_neighbors=10, n_threads=bad)
    assert nndescent_calls == []   # refused before any search


def test_the_unreleased_name_n_jobs_is_not_taken():
    import piaso
    with pytest.raises(TypeError):
        piaso.tl.neighbors(_adata(), use_rep="X_svd", n_neighbors=10, n_jobs=1)


def _store(path, n=80, seed=0):
    import cytome
    rng = np.random.default_rng(seed)
    ds = cytome.create(str(path))
    ds.set_entity("cells", pd.DataFrame({"cell_idx": np.arange(n), "barcode": [f"BC{i}" for i in range(n)]}))
    ds.add_embedding("RNA_svd", rng.standard_normal((n, 6)).astype(np.float32))
    ds.add_embedding("ATAC_svd", rng.standard_normal((n, 6)).astype(np.float32))
    ds.flush()
    return ds


def _replaced(records):
    return [str(w.message) for w in records if "was built for modality" in str(w.message)]


def test_a_graph_of_another_modality_is_not_replaced_silently(tmp_path):
    import piaso
    pytest.importorskip("cytome")
    ds = _store(tmp_path / "s.cytome")
    try:
        piaso.tl.neighbors(ds, use_rep="X_svd", modality="RNA", n_neighbors=10)
        assert ds.metadata.get("connectivities_modality") == "RNA"
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            piaso.tl.neighbors(ds, use_rep="X_svd", modality="ATAC", n_neighbors=10)
        said = _replaced(rec)
        assert len(said) == 1 and "'RNA'" in said[0] and "key_added" in said[0]
        # where the graph is written is unchanged; its modality is now ATAC
        assert ds.metadata.get("connectivities_modality") == "ATAC"
        assert "connectivities" in set(ds.graphs.keys())
    finally:
        ds.close()


def test_the_same_modality_again_says_nothing(tmp_path):
    import piaso
    pytest.importorskip("cytome")
    ds = _store(tmp_path / "s.cytome")
    try:
        piaso.tl.neighbors(ds, use_rep="X_svd", modality="ATAC", n_neighbors=10)
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            piaso.tl.neighbors(ds, use_rep="X_svd", modality="ATAC", n_neighbors=10)
            piaso.tl.neighbors(ds, use_rep="X_svd", modality="RNA", n_neighbors=10, key_added="RNAg")
        assert _replaced(rec) == []
        assert ds.metadata.get("RNAg_connectivities_modality") == "RNA"
    finally:
        ds.close()
