"""leiden_local: a group's AnnData starts without the caller's embeddings and graphs.

A group's AnnData is a subset of the caller's object, so it used to carry
every embedding (``obsm``), every graph (``obsp``) and the neighbors records
(``uns``) of the whole dataset. A step inside the group that read a name which
no step inside the group had written then read the caller's array, and nothing
said so: that is how the INFOG-first methods clustered each group on the
caller's ``obsm['X_pca']`` in versions up to 1.2.8
(``tests/test_leiden_local_infog_first.py``).

The group's copy now drops them before anything is computed, for every
``dr_method``. What is pinned here:

- the group's AnnData reaches its embedding step with an empty ``obsm`` and
  ``obsp`` and without the neighbors records of ``uns``; the whole dataset's
  selection (``var['highly_variable']``), the layers and the other entries of
  ``uns`` stay;
- a step that reads a name nobody wrote inside the group stops with a
  ``KeyError``, also when the caller's object has an array of that name;
- stale arrays under every name a method uses, in the caller's ``obsm``, change
  no method's labels;
- the caller's object is left as it was.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest
import scipy.sparse as sp

pytest.importorskip("piaso._piaso")

from test_leiden_local_infog_first import _counts, _random_embedding  # noqa: E402

#: every name a ``dr_method`` writes or reads in a group's ``obsm``
EMBEDDING_NAMES = ("X_svd", "X_svd_full", "X_pca", "X_gdr", "X_pca_harmony", "X_svd_full_harmony")

ALL_METHODS = [
    pytest.param("X_svd", {}, id="X_svd"),
    pytest.param("X_svd_full", {}, id="X_svd_full"),
    pytest.param("X_pca", {}, id="X_pca"),
    pytest.param("X_gdr", {}, id="X_gdr"),
    pytest.param("X_pca_harmony", {"batch_key": "batch"}, id="X_pca_harmony"),
    pytest.param("X_svd_full_harmony", {"batch_key": "batch"}, id="X_svd_full_harmony"),
]


def _needs(dr_method):
    if dr_method == "X_gdr":
        pytest.importorskip("cosg")
    if dr_method.endswith("harmony"):
        pytest.importorskip("harmonypy")


def _labels(adata, dr_method, **kw):
    import piaso
    a = adata.copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        piaso.tl.leiden_local(a, groupby="coarse", dr_method=dr_method, key_added="ll",
                              verbosity=0, n_threads=1, **kw)
    return np.asarray(a.obs["ll"]).astype(str)


def _with_stale_embeddings(adata):
    """A copy whose ``obsm`` holds random numbers under every name a method uses."""
    a = adata.copy()
    for k, name in enumerate(EMBEDDING_NAMES):
        a.obsm[name] = _random_embedding(a.n_obs, seed=20 + k)
    return a


def _with_everything_a_dataset_carries(adata):
    """Stale embeddings, two neighbors graphs with their records (the plain one
    and one under a name of its own), a selection, a layer and a note."""
    import piaso
    a = _with_stale_embeddings(adata)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        piaso.tl.neighbors(a, use_rep="X_pca", n_neighbors=15, random_state=0)
        piaso.tl.neighbors(a, use_rep="X_svd", n_neighbors=15, random_state=0, key_added="SVD")
    a.var["highly_variable"] = True
    a.layers["counts"] = a.X.copy()
    a.uns["note"] = "kept"
    return a


@pytest.mark.parametrize("dr_method, kw", ALL_METHODS)
def test_stale_arrays_under_every_method_name_change_nothing(dr_method, kw):
    """Random numbers under 'X_svd', 'X_svd_full', 'X_pca', 'X_gdr',
    'X_pca_harmony' and 'X_svd_full_harmony' in the caller's ``obsm``: each
    method's labels are those of an object without them."""
    _needs(dr_method)
    adata = _counts()
    assert np.array_equal(_labels(_with_stale_embeddings(adata), dr_method, **kw),
                          _labels(adata, dr_method, **kw))


@pytest.mark.parametrize("dr_method, kw", ALL_METHODS)
def test_a_group_reaches_its_embedding_step_without_the_callers_arrays(dr_method, kw, monkeypatch):
    """What the group's AnnData holds when ``_embed_group`` gets it."""
    _needs(dr_method)
    from piaso.tools import _clustering
    seen = []
    embed = _clustering._embed_group

    def spy(adata_i, *args, **kwargs):
        # anndata 0.13 lists X itself among the layers, under the key None (layers[None] is X):
        # not a layer anyone carried, and None does not sort with names
        seen.append(dict(obsm=sorted(adata_i.obsm.keys()), obsp=sorted(adata_i.obsp.keys()),
                         uns=sorted(adata_i.uns.keys()), var=sorted(adata_i.var.columns),
                         layers=sorted(k for k in adata_i.layers.keys() if k is not None)))
        return embed(adata_i, *args, **kwargs)

    monkeypatch.setattr(_clustering, "_embed_group", spy)
    carried = _with_everything_a_dataset_carries(_counts())
    assert {"neighbors", "SVD", "_neighbors_knn_indices", "_SVD_knn_dists"} <= set(carried.uns.keys())
    assert {"connectivities", "SVD_connectivities"} <= set(carried.obsp.keys())
    _labels(carried, dr_method, **kw)

    assert len(seen) == 2                                   # the two coarse groups
    for group in seen:
        assert group["obsm"] == [], f"the group's AnnData carries the caller's embeddings: {group['obsm']}"
        assert group["obsp"] == [], f"the group's AnnData carries the caller's graphs: {group['obsp']}"
        assert group["uns"] == ["note"], f"neighbors records left in the group's uns: {group['uns']}"
        assert "highly_variable" in group["var"]            # the whole dataset's selection stays
        assert group["layers"] == ["counts"]


@pytest.mark.parametrize("dr_method, kw", [p for p in ALL_METHODS if p.id in ("X_pca", "X_gdr", "X_pca_harmony")])
def test_a_name_nobody_wrote_inside_the_group_stops_the_call(dr_method, kw, monkeypatch):
    """The fault of versions up to 1.2.8, made again on purpose: the group's
    INFOG embedding is written under a name the later steps do not read. With
    an ``obsm['X_pca']`` on the caller's object the call used to run on it;
    now it stops."""
    _needs(dr_method)
    from piaso.tools import _clustering
    infog_svd = _clustering.infog_svd

    def writes_elsewhere(adata_i, **kwargs):
        kwargs["key_added"] = "X_elsewhere"
        return infog_svd(adata_i, **kwargs)

    monkeypatch.setattr(_clustering, "infog_svd", writes_elsewhere)
    adata = _counts()
    adata.obsm["X_pca"] = _random_embedding(adata.n_obs, seed=1)
    with pytest.raises(KeyError, match="X_pca"):
        _labels(adata, dr_method, **kw)


def test_the_callers_object_is_left_as_it_was():
    """The arrays are dropped from the group's copy, not from the caller's object."""
    import piaso
    carried = _with_everything_a_dataset_carries(_counts())
    before = dict(obsm={k: np.array(v) for k, v in carried.obsm.items()},
                  obsp={k: sp.csr_matrix(v).copy() for k, v in carried.obsp.items()},
                  uns=sorted(carried.uns.keys()))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        piaso.tl.leiden_local(carried, groupby="coarse", dr_method="X_pca", key_added="ll",
                              verbosity=0, n_threads=1)
    assert sorted(carried.obsm.keys()) == sorted(before["obsm"])
    assert all(np.array_equal(carried.obsm[k], v) for k, v in before["obsm"].items())
    assert sorted(carried.obsp.keys()) == sorted(before["obsp"])
    assert all((sp.csr_matrix(carried.obsp[k]) != v).nnz == 0 for k, v in before["obsp"].items())
    assert sorted(carried.uns.keys()) == before["uns"]
