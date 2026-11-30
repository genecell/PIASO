"""leiden_local(use_rep=...): cluster each group on an embedding the object already has.

Every ``dr_method`` embeds a group again, on the group's own cells. With
``use_rep`` no embedding is computed: the group is clustered on the rows of an
existing embedding of the whole object (``obsm[use_rep]`` of an AnnData, the
embedding of that name of a store), neighbors and then Leiden. It is the one
place where an embedding of the caller's object is read, and it is read on
purpose.

It is also what ``dr_method='X_pca'`` (the default up to 1.2.4) did without
being asked, in versions up to 1.2.8, on an object that had an
``obsm['X_pca']``: with ``use_rep='X_pca'`` such labels can be made again.
The reference of these tests does those versions' steps with the public
functions: for each group, ``piaso.tl.neighbors`` on the group's rows of the
embedding and ``piaso.tl.leiden`` on that graph, the sub-labels zero-padded.
(The labels of the unfixed code itself were compared once, outside the suite;
see the review of 2026-11-28.)
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("piaso._piaso")

from test_leiden_local_infog_first import _counts, _purity, _random_embedding  # noqa: E402

RESOLUTIONS = (0.25, 1.0)


def _with_dataset_embedding(seed=0):
    """The test counts with an embedding of the whole dataset in ``obsm['X_pca']``
    (INFOG and SVD of all 400 cells), as an analysis that then calls leiden_local has."""
    import piaso
    adata = _counts(seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        piaso.tl.infog_svd(adata, n_components=20, key_added="X_pca", random_state=0)
    del adata.layers["infog"]
    return adata


def _as_versions_up_to_128(adata, rep, masks_and_prefixes, resolution, n_neighbors=15, random_state=10):
    """What ``dr_method='X_pca'`` returned in versions up to 1.2.8 on an object
    carrying ``obsm[rep]``: neighbors of the group's rows, Leiden, ``<prefix>-<k>``."""
    import piaso
    out = np.asarray(adata.obs["coarse"]).astype("U").astype(object)
    for mask, prefix in masks_and_prefixes:
        sub = adata[mask].copy()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            knn = piaso.tl.neighbors(sub, use_rep=rep, n_neighbors=n_neighbors, random_state=random_state)
            piaso.tl.leiden(sub, resolution=resolution, key_added="k", knn_result=knn,
                            random_state=random_state)
        labels = sub.obs["k"].astype(str)
        width = max(len(x) for x in labels)
        out[mask] = [f"{prefix}-{x.zfill(width)}" for x in labels]
    return out.astype(str)


def _each(adata):
    coarse = np.asarray(adata.obs["coarse"]).astype(str)
    return [(coarse == g, g) for g in np.unique(coarse)]


def _run(data, **kw):
    """leiden_local on a copy of an AnnData (or on a store); the labels, and what
    the call said about ``use_rep`` or ``batch_key`` (its UserWarnings)."""
    import piaso
    target = data.copy() if hasattr(data, "obsm") else data
    kw.setdefault("groupby", "coarse")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        piaso.tl.leiden_local(target, key_added="ll", verbosity=0, n_threads=1, **kw)
    labels = target.obs["ll"] if hasattr(target, "obsm") else target.cells["ll"]
    said = [str(w.message) for w in caught if issubclass(w.category, UserWarning)
            and ("use_rep" in str(w.message) or "batch_key" in str(w.message))]
    return np.asarray(labels).astype(str), said, target


@pytest.mark.parametrize("resolution", RESOLUTIONS)
def test_each_group_is_clustered_on_the_objects_embedding(resolution):
    adata = _with_dataset_embedding()
    labels, said, done = _run(adata, use_rep="X_pca", resolution=resolution)
    assert said == []
    assert np.array_equal(labels, _as_versions_up_to_128(adata, "X_pca", _each(adata), resolution))
    # a sensible clustering on this data, and the object's embedding is left as it was
    if resolution == 0.25:
        assert _purity(labels, np.asarray(adata.obs["truth"])) >= 0.95
    assert np.array_equal(done.obsm["X_pca"], adata.obsm["X_pca"])
    assert sorted(done.obsm.keys()) == ["X_pca"] and len(done.obsp) == 0


def test_the_embedding_named_is_the_one_read():
    """Another embedding of the object under another name gives its own labels."""
    adata = _with_dataset_embedding()
    decoy = np.arange(adata.n_obs) % 4
    emb = np.zeros((adata.n_obs, 10), dtype=np.float32)
    emb[np.arange(adata.n_obs), decoy] = 10.0
    adata.obsm["X_other"] = emb + 0.1 * _random_embedding(adata.n_obs, seed=3)

    labels, _, _ = _run(adata, use_rep="X_other")
    assert np.array_equal(labels, _as_versions_up_to_128(adata, "X_other", _each(adata), 0.25))
    coarse = np.asarray(adata.obs["coarse"]).astype(str)
    for group in ("A", "B"):                                # the four clusters of 'X_other', per group
        cells = coarse == group
        assert pd.crosstab(decoy[cells], labels[cells]).gt(0).sum(axis=1).eq(1).all()
        assert len(set(labels[cells])) == 4


def test_no_embedding_is_computed_and_the_matrix_is_not_needed(monkeypatch):
    from piaso.tools import _clustering

    def must_not_run(*args, **kwargs):
        raise AssertionError("an embedding step ran inside a group although use_rep was given")

    for name in ("_embed_group", "infog_svd", "runSVD", "runGDR", "_piaso_harmony"):
        monkeypatch.setattr(_clustering, name, must_not_run)
    adata = _with_dataset_embedding()
    expected = _as_versions_up_to_128(adata, "X_pca", _each(adata), 0.25)
    labels, _, _ = _run(adata, use_rep="X_pca")
    assert np.array_equal(labels, expected)

    # values INFOG would refuse (not integers) are no obstacle: X is not read
    scaled = adata.copy()
    scaled.X = scaled.X * 0.37
    assert np.array_equal(_run(scaled, use_rep="X_pca")[0], expected)


def test_clustering_type_all_pools_the_groups_as_without_use_rep():
    adata = _with_dataset_embedding()
    everything = np.ones(adata.n_obs, dtype=bool)
    labels, _, _ = _run(adata, use_rep="X_pca", clustering_type="all")
    assert np.array_equal(labels, _as_versions_up_to_128(adata, "X_pca", [(everything, "M")], 0.25))
    assert all(lab.startswith("M-") for lab in labels)

    # one group named: clustered alone under its own name, the other left as it was
    coarse = np.asarray(adata.obs["coarse"]).astype(str)
    for clustering_type in ("each", "all"):
        labels, _, _ = _run(adata, use_rep="X_pca", clustering_type=clustering_type, groups=["A"])
        assert np.array_equal(labels, _as_versions_up_to_128(adata, "X_pca", [(coarse == "A", "A")], 0.25))
        assert set(labels[coarse == "B"]) == {"B"}


def test_min_cells_is_not_used_as_in_the_other_in_memory_runs():
    """``min_cells`` belongs to the streaming of a store. In memory no group is
    kept whole for being small, with ``use_rep`` or without: a group of 18
    cells is clustered like any other, whatever ``min_cells`` is."""
    adata = _with_dataset_embedding()
    coarse = np.asarray(adata.obs["coarse"]).astype(object)
    small = np.flatnonzero(coarse == "B")[:18]
    coarse[small] = "S"
    adata.obs["coarse"] = pd.Categorical(coarse)
    expected = _as_versions_up_to_128(adata, "X_pca", _each(adata), 1.0)
    assert len(set(expected[small])) > 1                     # the reference splits the small group
    for min_cells in (5, 20, 300):
        labels, _, _ = _run(adata, use_rep="X_pca", resolution=1.0, min_cells=min_cells)
        assert np.array_equal(labels, expected), f"min_cells={min_cells} changed the labels"


def test_a_missing_name_is_an_error_that_lists_the_embeddings():
    adata = _with_dataset_embedding()
    adata.obsm["X_other"] = _random_embedding(adata.n_obs, seed=1)
    with pytest.raises(KeyError, match="X_missing") as err:
        _run(adata, use_rep="X_missing")
    assert "X_pca" in str(err.value) and "X_other" in str(err.value)
    assert "ll" not in adata.obs.columns

    bare = _counts()
    with pytest.raises(KeyError, match="X_pca") as err:
        _run(bare, use_rep="X_pca")
    assert "no embedding" in str(err.value)


def test_dr_method_is_not_used_and_a_named_one_is_told_so_once():
    pytest.importorskip("cosg")
    adata = _with_dataset_embedding()
    plain, said, _ = _run(adata, use_rep="X_pca")
    assert said == []                                        # the default dr_method: nothing to say

    for dr_method, kw in (("X_gdr", {"batch_key": "batch"}), ("X_pca", {}), ("X_svd_full", {})):
        labels, said, _ = _run(adata, use_rep="X_pca", dr_method=dr_method, **kw)
        assert np.array_equal(labels, plain)
        assert len(said) == 1, said                          # once a call, not once a group;
        #                                                      and nothing about 'X_gdr' and batch_key
        assert "use_rep" in said[0] and dr_method in said[0] and "not used" in said[0]


def test_feature_selection_is_refused_with_use_rep():
    """``feature_selection`` chooses the features a group is embedded on; with
    ``use_rep`` no group is embedded, and the choice would do nothing."""
    adata = _with_dataset_embedding()
    adata.var["highly_variable"] = True
    with pytest.raises(ValueError, match="use_rep"):
        _run(adata, use_rep="X_pca", feature_selection="dataset")
    with pytest.raises(ValueError, match="use_rep"):
        _run(adata, use_rep="X_pca", max_nnz_percentile=20.0)


def _embedding_store(path, adata, embeddings, coarse=None):
    """A store with the cells, their coarse labels and embeddings: no matrix at all."""
    cytome = pytest.importorskip("cytome")
    n = adata.n_obs
    ds = cytome.create(str(path))
    ds.set_entity("cells", pd.DataFrame({
        "cell_idx": np.arange(n), "barcode": list(adata.obs_names),
        "coarse": np.asarray(adata.obs["coarse"] if coarse is None else coarse).astype(str)}))
    for name, values in embeddings.items():
        ds.add_embedding(name, values)
    ds.flush()
    return ds


@pytest.mark.parametrize("clustering_type", ["each", "all"])
def test_a_store_is_clustered_on_its_own_embedding_without_its_matrix(tmp_path, clustering_type):
    """On a store the embedding is read by its name and the labels are written
    to the cells; nothing else of the store is read (this one has no matrix)."""
    adata = _with_dataset_embedding()
    ds = _embedding_store(tmp_path / "e.cytome", adata, {"X_pca": np.asarray(adata.obsm["X_pca"])})
    try:
        on_store, said, _ = _run(ds, use_rep="X_pca", clustering_type=clustering_type, resolution=1.0)
    finally:
        ds.close()
    in_memory, _, _ = _run(adata, use_rep="X_pca", clustering_type=clustering_type, resolution=1.0)
    assert said == []
    assert np.array_equal(on_store, in_memory)
    assert len(set(on_store)) > 2


def test_a_stores_embedding_is_found_as_neighbors_finds_it(tmp_path):
    """``use_rep='X_svd'`` with ``modality='ATAC'`` is the store's 'ATAC_svd', as for
    ``piaso.tl.neighbors``; a name the store does not have lists what it has."""
    import piaso
    adata = _with_dataset_embedding()
    emb = np.asarray(adata.obsm["X_pca"])
    ds = _embedding_store(tmp_path / "a.cytome", adata, {"ATAC_svd": emb, "X_other": emb[:, :5]})
    try:
        on_store, _, _ = _run(ds, use_rep="X_svd", modality="ATAC")
        assert np.array_equal(on_store, _run(adata, use_rep="X_pca")[0])
        with pytest.raises(KeyError, match="X_missing") as err:
            piaso.tl.leiden_local(ds, groupby="coarse", use_rep="X_missing", key_added="never",
                                  verbosity=0)
        assert "ATAC_svd" in str(err.value) and "X_other" in str(err.value)
        assert "never" not in ds.cells
    finally:
        ds.close()
