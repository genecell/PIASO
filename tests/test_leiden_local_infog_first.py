"""leiden_local's INFOG-first methods embed each group on the group's own INFOG.

``dr_method`` 'X_pca', 'X_gdr' and 'X_pca_harmony' normalise each group's raw
counts with INFOG, select its genes and take the SVD (``infog_svd``). The steps
after it (the neighbors of 'X_pca', the temporary clustering GDR is built on,
Harmony) read ``obsm['X_pca']`` of the group's AnnData.

The fault (found 2026-11-28): ``infog_svd`` was called without a name for its
embedding and stored it under its default, ``obsm['X_svd']``, which nothing
read. The group's AnnData is a subset of the caller's object, so:

- with no ``obsm['X_pca']`` on the caller's object, the call stopped with
  ``KeyError: 'X_pca'``;
- with one (a PCA of the whole dataset, or an embedding of that name carried
  out of a store), every group was clustered on the caller's embedding, and
  nothing said so. The group's own INFOG embedding was computed and dropped.

What is pinned here, on raw integer counts with planted subtypes:

- each of the three methods runs on an object that carries no embedding, and
  separates the planted subtypes;
- the labels are the same whatever ``obsm['X_pca']`` the caller's object
  carries (random numbers, or an embedding with a structure of its own), and
  the caller's embedding is left as it was;
- nothing else the caller's object carries under a name the group's steps
  write (the INFOG layer, the selection, other embeddings, label columns)
  changes the labels;
- the same on a store, whose embeddings ``to_anndata`` carries into ``obsm``.

Also here: 'X_gdr' does not use ``batch_key`` (each group's GDR is built on
all the group's cells together), and a call that gives both is told so once.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

pytest.importorskip("piaso._piaso")

N_GENES, N_BLOCK = 300, 20
# Two coarse groups; three planted subtypes in the first, two in the second.
SUBTYPES = {"A": (70, 70, 70), "B": (95, 95)}

METHODS = [
    pytest.param("X_pca", {}, id="X_pca"),
    pytest.param("X_gdr", {}, id="X_gdr"),
    pytest.param("X_pca_harmony", {"batch_key": "batch"}, id="X_pca_harmony"),
]


def _counts(seed=0):
    """400 cells of raw integer counts. Every coarse group has a block of genes
    of its own, and every subtype inside it another; the cells differ in depth
    and are in random order, in two batches."""
    import anndata as ad
    rng = np.random.default_rng(seed)
    rates, coarse, truth = [], [], []
    block = 0
    for group, sizes in SUBTYPES.items():
        group_genes = slice(block * N_BLOCK, (block + 1) * N_BLOCK)
        block += 1
        for k, n in enumerate(sizes):
            subtype_genes = slice(block * N_BLOCK, (block + 1) * N_BLOCK)
            block += 1
            lam = np.full((n, N_GENES), 0.5)
            lam[:, group_genes] = 4.0
            lam[:, subtype_genes] = 5.0
            lam *= rng.uniform(0.6, 1.6, size=(n, 1))          # depth
            rates.append(lam)
            coarse += [group] * n
            truth += [f"{group}{k}"] * n
    X = rng.poisson(np.vstack(rates)).astype(np.float32)
    order = rng.permutation(X.shape[0])
    X, coarse, truth = X[order], np.array(coarse)[order], np.array(truth)[order]
    n = X.shape[0]
    obs = pd.DataFrame({"coarse": pd.Categorical(coarse), "truth": truth,
                        "batch": pd.Categorical(np.where(np.arange(n) % 2 == 0, "b1", "b2"))},
                       index=[f"c{i}" for i in range(n)])
    return ad.AnnData(sp.csr_matrix(X), obs=obs,
                      var=pd.DataFrame(index=[f"g{j}" for j in range(N_GENES)]))


def _needs(dr_method):
    if dr_method == "X_gdr":
        pytest.importorskip("cosg")
    if dr_method == "X_pca_harmony":
        pytest.importorskip("harmonypy")


def _run(adata, dr_method, **kw):
    """leiden_local on a copy of ``adata``; the copy, with the labels in obs['ll']."""
    import piaso
    a = adata.copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        piaso.tl.leiden_local(a, groupby="coarse", dr_method=dr_method, key_added="ll",
                              verbosity=0, n_threads=1, **kw)
    return a


def _labels(adata, dr_method, **kw):
    return np.asarray(_run(adata, dr_method, **kw).obs["ll"]).astype(str)


def _purity(labels, truth):
    """1.0 when no cluster mixes two planted subtypes (a subtype may be split)."""
    from sklearn.metrics import homogeneity_score
    return homogeneity_score(truth, labels)


def _random_embedding(n_cells, seed, n_dims=10):
    return np.random.default_rng(seed).standard_normal((n_cells, n_dims)).astype(np.float32)


@pytest.mark.parametrize("dr_method, kw", METHODS)
def test_runs_on_an_object_without_an_embedding(dr_method, kw):
    """No ``obsm['X_pca']`` on the caller's object: the call stopped with
    ``KeyError: 'X_pca'``, although the method computes its own embedding."""
    _needs(dr_method)
    adata = _counts()
    assert len(adata.obsm) == 0
    labels = _labels(adata, dr_method, **kw)

    coarse = np.asarray(adata.obs["coarse"]).astype(str)
    assert all(lab.startswith(f"{g}-") for lab, g in zip(labels, coarse))
    truth = np.asarray(adata.obs["truth"])
    assert _purity(labels, truth) >= 0.95, (
        f"{dr_method}: the groups' own embeddings do not separate the planted subtypes "
        f"({len(set(labels))} sub-clusters)")
    assert len(set(labels)) >= len(set(truth))


@pytest.mark.parametrize("dr_method, kw", METHODS)
def test_the_callers_embedding_is_not_read(dr_method, kw):
    """An ``obsm['X_pca']`` of random numbers on the caller's object: every
    group was clustered on it. The labels must not depend on it."""
    _needs(dr_method)
    adata = _counts()
    truth = np.asarray(adata.obs["truth"])
    first, second = adata.copy(), adata.copy()
    first.obsm["X_pca"] = _random_embedding(adata.n_obs, seed=1)
    second.obsm["X_pca"] = _random_embedding(adata.n_obs, seed=2)

    done = _run(first, dr_method, **kw)
    with_first = np.asarray(done.obs["ll"]).astype(str)
    with_second = _labels(second, dr_method, **kw)

    if dr_method != "X_gdr":
        # GDR scores genes, so it keeps some structure whatever it is built on;
        # for it the two comparisons below are the test.
        assert _purity(with_first, truth) >= 0.95, (
            f"{dr_method}: with random numbers in the caller's obsm['X_pca'] the planted subtypes "
            f"are not separated ({len(set(with_first))} sub-clusters, purity "
            f"{_purity(with_first, truth):.2f}): the groups were clustered on the caller's "
            f"embedding, not on their own")
    assert np.array_equal(with_first, with_second), (
        f"{dr_method}: the labels change with the random numbers in the caller's obsm['X_pca'] "
        f"({int((with_first != with_second).sum())} of {adata.n_obs} cells differ)")
    assert np.array_equal(with_first, _labels(adata, dr_method, **kw)), (
        f"{dr_method}: the labels with and without an obsm['X_pca'] on the caller's object differ")
    # the caller's embedding is left as it was
    assert np.array_equal(done.obsm["X_pca"], _random_embedding(adata.n_obs, seed=1))


def test_an_embedding_with_structure_does_not_set_the_labels():
    """The same with an ``obsm['X_pca']`` that has four clear clusters of its
    own, unrelated to the planted subtypes: the labels were those clusters."""
    from sklearn.metrics import adjusted_rand_score
    adata = _counts()
    truth = np.asarray(adata.obs["truth"])
    decoy = np.arange(adata.n_obs) % 4
    emb = np.zeros((adata.n_obs, 10), dtype=np.float32)
    emb[np.arange(adata.n_obs), decoy] = 10.0
    adata.obsm["X_pca"] = emb + 0.1 * _random_embedding(adata.n_obs, seed=3)

    labels = _labels(adata, "X_pca")
    coarse = np.asarray(adata.obs["coarse"]).astype(str)
    for group in SUBTYPES:                       # inside each group, where the clustering is
        cells = coarse == group
        with_decoy = adjusted_rand_score(decoy[cells], labels[cells])
        with_truth = adjusted_rand_score(truth[cells], labels[cells])
        assert with_decoy < 0.1 and with_truth >= 0.95, (
            f"group {group}: the sub-clusters are the clusters of the caller's obsm['X_pca'] "
            f"(adjusted Rand index {with_decoy:.2f} with them, {with_truth:.2f} with the planted "
            f"subtypes)")


@pytest.mark.parametrize("dr_method, kw", METHODS)
def test_nothing_else_of_the_caller_is_read(dr_method, kw):
    """INFOG writes the group's layer, variances and selection, and the steps
    after it their embeddings and label columns. Whatever the caller's object
    carries under those names is replaced in the group's AnnData, not read."""
    _needs(dr_method)
    adata = _counts()
    rng = np.random.default_rng(4)
    carried = adata.copy()
    carried.layers["infog"] = sp.csr_matrix(rng.random(adata.shape).astype(np.float32))
    selected = np.zeros(adata.n_vars, dtype=bool)
    selected[-10:] = True                                   # ten background genes
    carried.var["highly_variable"] = selected
    carried.var["infog_var"] = rng.random(adata.n_vars)
    for key in ("X_svd", "X_gdr", "X_pca_harmony"):
        carried.obsm[key] = _random_embedding(adata.n_obs, seed=5)
    for key in ("leiden_tmp", "leiden_local"):
        carried.obs[key] = pd.Categorical(rng.integers(0, 3, adata.n_obs).astype(str))

    assert np.array_equal(_labels(carried, dr_method, **kw), _labels(adata, dr_method, **kw))


def test_a_store_embedding_is_not_read(tmp_path):
    """A store converted for these methods (``to_anndata``) carries its
    embeddings into ``obsm``: one named 'X_pca' was what the groups were
    clustered on."""
    cytome = pytest.importorskip("cytome")
    import piaso
    adata = _counts()
    truth = np.asarray(adata.obs["truth"])
    n, m = adata.shape

    def _store(path, with_embedding):
        ds = cytome.create(str(path))
        ds.set_entity("cells", pd.DataFrame({"cell_idx": np.arange(n), "barcode": list(adata.obs_names),
                                             "coarse": np.asarray(adata.obs["coarse"]).astype(str)}))
        ds.set_entity("genes", pd.DataFrame({"gene_idx": np.arange(m), "gene_id": list(adata.var_names),
                                             "symbol": list(adata.var_names)}))
        ds.add_matrix("RNA_counts", adata.X)
        if with_embedding:
            ds.add_embedding("X_pca", _random_embedding(n, seed=6))
        ds.flush()
        return ds

    labels = {}
    for name, with_embedding in (("with", True), ("without", False)):
        ds = _store(tmp_path / f"{name}.cytome", with_embedding)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                piaso.tl.leiden_local(ds, groupby="coarse", dr_method="X_pca", modality="RNA",
                                      cytome_layer="counts", key_added="ll", verbosity=0, n_threads=1)
            labels[name] = np.asarray(ds.cells["ll"]).astype(str)
        finally:
            ds.close()
        assert _purity(labels[name], truth) >= 0.95, (
            f"store {name} an 'X_pca' embedding: the planted subtypes are not separated "
            f"({len(set(labels[name]))} sub-clusters)")
    assert np.array_equal(labels["with"], labels["without"])
    assert np.array_equal(labels["with"], _labels(adata, "X_pca"))


def _run_and_record(adata, dr_method, **kw):
    """The labels, and the messages of the UserWarnings that name batch_key."""
    import piaso
    a = adata.copy()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        piaso.tl.leiden_local(a, groupby="coarse", dr_method=dr_method, key_added="ll",
                              verbosity=0, n_threads=1, **kw)
    said = [str(w.message) for w in caught
            if issubclass(w.category, UserWarning) and "batch_key" in str(w.message)]
    return np.asarray(a.obs["ll"]).astype(str), said


def test_x_gdr_says_once_that_it_does_not_use_the_batch_key():
    """'X_gdr' builds each group's GDR on all the group's cells together. A
    ``batch_key`` given with it changes nothing, and the call says so: once,
    not once per group, and whatever ``verbosity`` is."""
    pytest.importorskip("cosg")
    adata = _counts()
    with_key, said = _run_and_record(adata, "X_gdr", batch_key="batch")
    assert len(said) == 1, said
    assert "does not use batch_key" in said[0] and "'batch'" in said[0]
    assert "X_pca_harmony" in said[0]                      # where a batch key is used

    without_key, said = _run_and_record(adata, "X_gdr")
    assert said == []
    assert np.array_equal(with_key, without_key)


def test_the_harmony_method_is_not_told_so():
    pytest.importorskip("harmonypy")
    _, said = _run_and_record(_counts(), "X_pca_harmony", batch_key="batch")
    assert said == []


@pytest.mark.parametrize("dr_method, kw", METHODS)
def test_random_state_seeds_the_groups_infog_embedding(dr_method, kw, monkeypatch):
    """``random_state`` is "the seed for the SVD, the graph and Leiden". The
    SVD of the INFOG-first methods ran with ``infog_svd``'s own seed (1927)
    whatever ``random_state`` was. It now gets ``random_state``: the same value
    gives the group's embedding again, bit for bit, and another value can
    change it (the components past the group's structure are noise, and their
    basis follows the seed)."""
    _needs(dr_method)
    from piaso.tools import _clustering
    seeds, embeddings = [], []
    infog_svd = _clustering.infog_svd

    def infog_svd_spy(adata_i, **kwargs):
        seeds.append(kwargs.get("random_state", "infog_svd's own"))
        infog_svd(adata_i, **kwargs)
        embeddings.append(np.array(adata_i.obsm[kwargs["key_added"]]))

    monkeypatch.setattr(_clustering, "infog_svd", infog_svd_spy)
    adata = _counts()
    labels = [_labels(adata, dr_method, random_state=seed, **kw) for seed in (1, 1, 2)]

    first, again, other = embeddings[0:2], embeddings[2:4], embeddings[4:6]   # two groups a call
    assert all(np.array_equal(a, b) for a, b in zip(first, again))
    assert np.array_equal(labels[0], labels[1])            # one seed, one result
    assert any(not np.array_equal(a, b) for a, b in zip(first, other)), (
        "random_state 1 and 2 give the same INFOG embedding in every group, bit for bit: "
        f"the seed does not reach the group's SVD (infog_svd was given {seeds})")
    assert seeds == [1, 1, 1, 1, 2, 2], seeds
