"""1.2.9: ``leiden_local`` and ``runGDR`` pass ``neighbors_kwargs`` to every neighbour search they run.

1.2.9 changes the default of ``neighbors()`` to the deterministic search (``backend='auto'``,
``graph_backend='auto'``). A user calling ``neighbors()`` can ask for the search of 1.2.8 and earlier
(``backend='pynndescent'``, ``graph_backend='umap-learn'``); ``leiden_local`` and ``runGDR`` call
``neighbors()`` themselves, so without a way to choose its search their 1.2.8 results could not be made
again in 1.2.9. ``neighbors_kwargs`` (new, default ``None``) is that way:

- it reaches every search they run: ``leiden_local`` on an AnnData (the ``'X_svd'`` and INFOG-first methods,
  the group's temporary clustering of ``'X_gdr'``, ``use_rep``) and on a store (each group's streaming path);
  ``runGDR`` on an AnnData (the single-batch clustering; each batch's worker of the parallel path) and on a
  store (the single-batch clustering; each batch of stage 1);
- its keys are added to the ones the function sets itself, and win over them: ``'n_threads': 0`` gives the
  search no thread count, as in 1.2.8, where the functions passed none;
- only ``neighbors()``' own parameters are taken, and not those the function sets itself (the data, the
  embedding, ``n_neighbors``, the modality, the seed, the graph's name, the cell mask); a wrong key, a wrong
  value or not a dict is refused before any work;
- left unset, every call is the one 1.2.9 makes without it.

That the way back gives 1.2.8's output bit for bit is checked outside this suite, against a 1.2.8 install, on
data large enough for the two searches to differ (the record names the check).
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("piaso._piaso")
pytest.importorskip("pynndescent")
pytest.importorskip("umap")

from test_leiden_local_infog_first import _counts  # noqa: E402

WAY_BACK = {"backend": "pynndescent", "graph_backend": "umap-learn", "n_threads": 0}


def _recorder(monkeypatch, module, name):
    """Wrap ``module.name`` (a neighbors function) to record the keyword arguments of each call, then run it."""
    seen = []
    real = getattr(module, name)

    def recorded(*args, **kw):
        seen.append(dict(kw))
        return real(*args, **kw)

    monkeypatch.setattr(module, name, recorded)
    return seen


def _all_way_back(seen):
    return bool(seen) and all({k: kw.get(k) for k in WAY_BACK} == WAY_BACK for kw in seen)


# ------------------------------------------------------------------------------------------------ leiden_local
@pytest.mark.parametrize("dr_method", ["X_svd", "X_pca", "X_gdr"])
def test_leiden_local_hands_neighbors_kwargs_to_each_groups_search(monkeypatch, dr_method):
    import piaso
    import piaso.tools._clustering as cl
    seen = _recorder(monkeypatch, cl, "_piaso_neighbors")
    a = _counts()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        piaso.tl.leiden_local(a, groupby="coarse", dr_method=dr_method, key_added="ll", verbosity=0,
                              n_threads=3, neighbors_kwargs=WAY_BACK)
    # every search: the group's own (and, for 'X_gdr', its temporary clustering's); n_threads=0 wins over 3
    n_groups = a.obs["coarse"].nunique()
    assert len(seen) == (2 * n_groups if dr_method == "X_gdr" else n_groups), seen
    assert _all_way_back(seen), seen


def test_leiden_local_with_use_rep_hands_neighbors_kwargs_to_the_search(monkeypatch):
    import piaso
    import piaso.tools._clustering as cl
    seen = _recorder(monkeypatch, cl, "_piaso_neighbors")
    a = _counts()
    a.obsm["X_emb"] = np.random.default_rng(1).standard_normal((a.n_obs, 8)).astype(np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        piaso.tl.leiden_local(a, groupby="coarse", use_rep="X_emb", key_added="ll", verbosity=0,
                              neighbors_kwargs=WAY_BACK)
    assert _all_way_back(seen), seen


def test_leiden_local_on_a_store_hands_neighbors_kwargs_to_each_groups_search(monkeypatch, tmp_path):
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
                                  random_state=10, n_threads=3, neighbors_kwargs=WAY_BACK)
        labels = np.asarray(ds.cells["Leiden_local"]).astype(str)
    finally:
        ds.close()
    assert _all_way_back(seen), seen
    # every group was clustered (a failed group is kept as "<group>-0" with a warning, and would hide a bad call)
    assert len(set(labels)) > len({lab.split("-")[0] for lab in labels}), sorted(set(labels))


def test_leiden_local_without_neighbors_kwargs_calls_the_search_as_before(monkeypatch):
    import piaso
    import piaso.tools._clustering as cl
    seen = _recorder(monkeypatch, cl, "_piaso_neighbors")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        piaso.tl.leiden_local(_counts(), groupby="coarse", key_added="ll", verbosity=0, n_threads=3)
    assert seen and all("backend" not in kw and "graph_backend" not in kw and kw.get("n_threads") == 3
                        for kw in seen), seen


def test_leiden_local_keeps_its_own_n_threads_for_the_search_unless_told(monkeypatch):
    import piaso
    import piaso.tools._clustering as cl
    seen = _recorder(monkeypatch, cl, "_piaso_neighbors")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        piaso.tl.leiden_local(_counts(), groupby="coarse", key_added="ll", verbosity=0, n_threads=3,
                              neighbors_kwargs={"backend": "pynndescent", "graph_backend": "umap-learn"})
    assert seen and all(kw.get("n_threads") == 3 and kw.get("backend") == "pynndescent" for kw in seen), seen


# ------------------------------------------------------------------------------------------------------ runGDR
def test_rungdr_single_batch_clustering_takes_neighbors_kwargs(monkeypatch):
    import piaso
    from piaso.tools import _runGDR
    seen = _recorder(monkeypatch, _runGDR, "_piaso_neighbors")
    a = _counts()
    piaso.tl.infog(a)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        piaso.tl.runGDR(a, groupby=None, n_gene=5, n_svd_dims=10, n_highly_variable_genes=40,
                        verbosity=0, neighbors_kwargs=WAY_BACK)
    assert len(seen) == 1 and _all_way_back(seen), seen
    # the record names the search, so that the embedding can be made again
    assert dict(a.uns["gdr"]["params"]["neighbors_kwargs"]) == WAY_BACK


def test_rungdr_records_no_neighbors_kwargs_when_none_given():
    import piaso
    a = _counts()
    piaso.tl.infog(a)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        piaso.tl.runGDR(a, groupby="coarse", n_gene=5, verbosity=0)
    assert "neighbors_kwargs" not in a.uns["gdr"]["params"]


def test_rungdr_batch_worker_takes_neighbors_kwargs_over_its_share(monkeypatch):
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
                "batch", payload, "big", None, 10, 2, 40, 0, 1.0, 1.0, 10, True, None, 0, 0.1, False, 3,
                neighbors_kwargs=WAY_BACK)
    finally:
        for key in ("shm_data", "shm_indices", "shm_indptr"):
            if key in payload:
                payload[key].close()
                payload[key].unlink()
    assert len(seen) == 1 and _all_way_back(seen), seen        # n_threads 0, not the worker's share of 3


class _InProcess:
    """runCOSGParallel's process pool, run in this process (one thread), so that a test can watch its calls."""

    def __init__(self, max_workers=None, mp_context=None):
        from concurrent.futures import ThreadPoolExecutor
        self._pool = ThreadPoolExecutor(max_workers=1)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._pool.shutdown(wait=True)
        return False

    def submit(self, fn, *args, **kw):
        return self._pool.submit(fn, *args, **kw)


def test_rungdr_parallel_batches_hand_neighbors_kwargs_to_their_workers(monkeypatch):
    import piaso
    from piaso.tools import _runGDR
    monkeypatch.setattr(_runGDR, "ProcessPoolExecutor", _InProcess)
    seen = _recorder(monkeypatch, _runGDR, "_piaso_neighbors")
    a = _counts()
    a.obs["batch"] = np.where(np.arange(a.n_obs) % 2 == 0, "b1", "b2")
    piaso.tl.infog(a)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        piaso.tl.runGDR(a, batch_key="batch", groupby=None, n_gene=5, n_svd_dims=10, n_highly_variable_genes=40,
                        verbosity=0, max_workers=2, neighbors_kwargs=WAY_BACK)
    assert len(seen) == 2 and _all_way_back(seen), seen        # one search per batch


def _rna_store(tmp_path, n=120, batches=("a", "b")):
    anndata = pytest.importorskip("anndata")
    cytome = pytest.importorskip("cytome")
    import scipy.sparse as sp
    import piaso
    rng = np.random.default_rng(0)
    a = anndata.AnnData(X=sp.csr_matrix(rng.poisson(1.0, size=(n, 40)).astype(np.float32)))
    a.obs["batch"] = np.repeat(np.asarray(batches), n // len(batches))
    d = cytome.from_anndata(a, output=str(tmp_path / "t.cytome"))
    piaso.tl.infog(d, n_top_genes=20, save_layer=True)
    return d


def test_rungdr_store_single_batch_clustering_takes_neighbors_kwargs(monkeypatch, tmp_path):
    import piaso
    d = _rna_store(tmp_path)
    try:
        seen = _recorder(monkeypatch, piaso.tl, "neighbors")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            piaso.tl.runGDR(d, groupby=None, n_gene=5, layer="infog", key_added="X_gdr", verbosity=0,
                            neighbors_kwargs=WAY_BACK)
    finally:
        d.close()
    assert len(seen) == 1 and _all_way_back(seen), seen


def test_rungdr_store_batches_take_neighbors_kwargs_over_their_share(monkeypatch, tmp_path):
    import piaso
    d = _rna_store(tmp_path)
    try:
        seen = _recorder(monkeypatch, piaso.tl, "neighbors")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            piaso.tl.runGDR(d, batch_key="batch", groupby=None, n_gene=5, layer="infog", key_added="X_gdr",
                            verbosity=0, max_workers=4, stage1_workers=1, neighbors_kwargs=WAY_BACK)
    finally:
        d.close()
    assert len(seen) >= 2 and _all_way_back(seen), seen       # n_threads 0, not the batch's share of 4


# ------------------------------------------------------------------------------------------------- refusals
_REFUSED = [
    ({"n_neighbors": 5}, ValueError, "n_neighbors"),
    ({"use_rep": "X_emb"}, ValueError, "use_rep"),
    ({"key_added": "k"}, ValueError, "key_added"),
    ({"modality": "RNA"}, ValueError, "modality"),
    ({"random_state": 1}, ValueError, "random_state"),
    ({"cell_mask": None}, ValueError, "cell_mask"),
    ({"data": None}, ValueError, "data"),
    ({"bogus": 1}, TypeError, "bogus"),
    ("pynndescent", TypeError, "dict"),
    ({"backend": "nope"}, ValueError, "backend"),
    ({"graph_backend": "nope"}, ValueError, "graph_backend"),
    ({"n_threads": -1}, ValueError, "n_threads"),
    ({"n_threads": 1.5}, ValueError, "n_threads"),
    ({"n_threads": True}, ValueError, "n_threads"),
]


@pytest.mark.parametrize("bad,error,word", _REFUSED)
def test_leiden_local_refuses_a_wrong_neighbors_kwargs_before_any_work(monkeypatch, bad, error, word):
    import piaso
    import piaso.tools._clustering as cl
    seen = _recorder(monkeypatch, cl, "_piaso_neighbors")
    a = _counts()
    with pytest.raises(error, match=word) as info:
        piaso.tl.leiden_local(a, groupby="coarse", key_added="ll", verbosity=0, neighbors_kwargs=bad)
    assert "leiden_local" in str(info.value)
    assert seen == [] and "ll" not in a.obs


@pytest.mark.parametrize("bad,error,word", _REFUSED)
def test_rungdr_refuses_a_wrong_neighbors_kwargs_before_any_work(monkeypatch, bad, error, word):
    import piaso
    from piaso.tools import _runGDR
    seen = _recorder(monkeypatch, _runGDR, "_piaso_neighbors")
    a = _counts()
    piaso.tl.infog(a)
    with pytest.raises(error, match=word) as info:
        piaso.tl.runGDR(a, groupby=None, n_gene=5, verbosity=0, neighbors_kwargs=bad)
    assert "runGDR" in str(info.value)
    assert seen == [] and "X_gdr" not in a.obsm


def test_rungdr_on_a_store_refuses_a_wrong_neighbors_kwargs_before_any_work(monkeypatch, tmp_path):
    import piaso
    d = _rna_store(tmp_path)
    try:
        seen = _recorder(monkeypatch, piaso.tl, "neighbors")
        with pytest.raises(ValueError, match="n_neighbors"):
            piaso.tl.runGDR(d, groupby=None, n_gene=5, layer="infog", verbosity=0,
                            neighbors_kwargs={"n_neighbors": 30})
        assert seen == [] and "X_gdr" not in set(d.embeddings.keys())
    finally:
        d.close()


def test_the_way_back_is_named_in_the_docstrings():
    import piaso
    for fn in (piaso.tl.leiden_local, piaso.tl.runGDR):
        doc = fn.__doc__ or ""
        assert "neighbors_kwargs" in doc and "'pynndescent'" in doc and "'umap-learn'" in doc, fn.__name__
