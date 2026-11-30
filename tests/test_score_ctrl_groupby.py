"""score(ctrl_groupby=...) and kamon(ctrl_groupby=...): control genes matched on a subsample that weighs the cells'
groups alike (2026-11-22).

Why: a set's control genes are matched to its genes in mean and variance over all cells. Where one cell type is most
of the cells, those statistics are that cell type's, so the controls of its markers are themselves high in it. With
a grouping, the statistics for the MATCHING only are taken on a subsample with at most `ctrl_group_cap` cells from
each group of at least `ctrl_group_min` cells. Nothing else changes, and without the option nothing changes at all.

- the default is unchanged, score for score, on an AnnData and on a cytome;
- the option is exactly "the statistics of the subsample's rows, handed in as precomputed_knn" (the route of the test
  that motivated it), and the subsample is drawn exactly as that test drew it;
- an AnnData and a cytome (row-major and column-major) give the same scores with the option, with and without a
  cell mask, with the grouping as an array or as a column;
- kamon passes it through; the combinations that make no sense are refused; groups that are all too small fall back
  to the usual matching with a warning.
"""
import warnings

import anndata as ad
import numpy as np
import pytest
import scipy.sparse as sp

import piaso
from piaso.tools._normalization import (_balanced_control_rows, _gene_list_feature_indices, _gene_set_query_rows,
                                        _name_to_indices, _precompute_stats)

K, N_CTRL, SEED = 10, 20, 1927


def toy(n_cells=1500, n_genes=500, seed=0):
    """One group holds 80% of the cells; each of the four groups has its own block of high genes."""
    rng = np.random.default_rng(seed)
    sizes = [int(0.8 * n_cells), int(0.1 * n_cells), int(0.06 * n_cells)]
    sizes.append(n_cells - sum(sizes))
    groups = np.repeat(np.array(["a", "b", "c", "d"]), sizes)
    perm = rng.permutation(n_cells)                 # the groups' cells are not contiguous
    groups = groups[perm]
    lam = rng.gamma(0.5, 1.0, size=(1, n_genes)) * rng.gamma(2.0, 0.5, size=(n_cells, 1))
    for k, g in enumerate("abcd"):
        lam[np.ix_(groups == g, np.arange(50 * k, 50 * k + 50))] *= 5.0
    X = sp.csr_matrix(rng.poisson(lam).astype(np.float32))
    a = ad.AnnData(X=X)
    a.var_names = [f"g{i}" for i in range(n_genes)]
    a.obs_names = [f"c{i}" for i in range(n_cells)]
    a.obs["grp"] = groups
    sets = {"A": [f"g{i}" for i in range(0, 20)], "B": [f"g{i}" for i in range(50, 75)],
            "C": [f"g{i}" for i in range(100, 112)], "D": [f"g{i}" for i in range(150, 190)]}
    return a, sets, groups


def literal_rows(groups, cap, min_cells, seed=0):
    """The draw of the test that motivated the option (s113's `balanced_rows`), word for word."""
    rng = np.random.default_rng(seed)
    keep = []
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        if len(idx) >= min_cells:
            keep.append(rng.choice(idx, min(cap, len(idx)), replace=False))
    return np.sort(np.concatenate(keep))


def score(data, sets, **kw):
    kw.setdefault("layer", None)
    return piaso.tl.score(data, gene_list=sets, random_seed=SEED, n_nearest_neighbors=K, n_ctrl_set=N_CTRL, **kw)


def knn_of(a, sets, rows=None):
    X = a.X if rows is None else a.X[rows]
    q = _gene_set_query_rows(_gene_list_feature_indices(sets, _name_to_indices(a.var_names)), a.n_vars)
    return _precompute_stats(X, 2 * K, 40, query_rows=q)


def store_of(a, path, column_major=False):
    import cytome
    from cytome.core.measurement import MeasurementLayer
    ds = cytome.from_anndata(a, modality="RNA", output=str(path))
    if column_major:
        MeasurementLayer(ds._conn, "RNA_counts").build_feature_index(chunk_size=128)
        ds._conn.execute("DELETE FROM matrix_chunks WHERE matrix_name='RNA_counts'")
        ds._conn.execute("UPDATE matrix_meta SET n_chunks = 0 WHERE matrix_name='RNA_counts'")
        ds._conn.commit()
    ds.close()
    return str(path)


# ------------------------------------------------------------------------------------------------ the subsample
@pytest.mark.parametrize("cap,min_cells,seed", [(300, 20, 0), (50, 20, 0), (40, 100, 3), (1000, 1, 7)])
def test_the_subsample_is_drawn_as_the_motivating_test_drew_it(cap, min_cells, seed):
    _, _, groups = toy()
    rows, n_groups, n_used = _balanced_control_rows(groups, cap, min_cells, seed)
    assert np.array_equal(rows, literal_rows(groups, cap, min_cells, seed))
    assert n_groups == 4 and n_used == sum((groups == g).sum() >= min_cells for g in "abcd")
    # integer groups, and groups named like a clustering ('0', '1', '10', '2': np.unique's text order)
    ints = np.unique(groups, return_inverse=True)[1]
    assert np.array_equal(_balanced_control_rows(ints, cap, min_cells, seed)[0], literal_rows(ints, cap, min_cells, seed))
    text = np.array(["0", "1", "10", "2"])[ints]
    assert np.array_equal(_balanced_control_rows(text, cap, min_cells, seed)[0],
                          literal_rows(text, cap, min_cells, seed))


def test_the_subsample_weighs_the_groups_alike_and_skips_cells_without_a_group():
    _, _, groups = toy()
    rows, _, _ = _balanced_control_rows(groups, 60, 20, 0)
    counts = {g: int((groups[rows] == g).sum()) for g in "abcd"}
    assert counts == {"a": 60, "b": 60, "c": 60, "d": 60}             # 80% of the cells, a quarter of the subsample
    assert np.all(np.diff(rows) > 0)
    g2 = groups.astype(object)
    g2[::7] = None                                                    # cells in no group
    rows2, n_groups, _ = _balanced_control_rows(g2, 60, 20, 0)
    assert n_groups == 4 and not np.any(np.arange(len(g2))[::7][:, None] == rows2[None, :])
    keep = np.flatnonzero(np.arange(len(g2)) % 7 != 0)
    assert np.array_equal(rows2, keep[literal_rows(groups[keep], 60, 20, 0)])
    import pandas as pd
    assert np.array_equal(_balanced_control_rows(pd.Categorical(groups), 60, 20, 0)[0], rows)


# ------------------------------------------------------------------------------------------------ the default
def test_without_the_option_nothing_changes_on_an_anndata_and_on_a_cytome(tmp_path):
    import cytome
    a, sets, _ = toy()
    s0, names, p0 = score(a, sets, compute_pvalues=True)
    # today's definition, spelled out: the statistics of every cell
    s_ref, _, p_ref = score(a, sets, compute_pvalues=True, precomputed_knn=knn_of(a, sets))
    assert np.array_equal(s0, s_ref) and np.array_equal(p0, p_ref)
    s_none, _, _ = score(a, sets, ctrl_groupby=None, ctrl_group_cap=7, ctrl_group_min=3, ctrl_group_seed=9)
    assert np.array_equal(s0, s_none)                                 # the other three arguments do nothing alone
    ds = cytome.open(store_of(a, tmp_path / "t.cytome"), mode="r")
    try:
        s_cy, names_cy, _ = score(ds, sets, modality="RNA")
        s_cy_none, _, _ = score(ds, sets, modality="RNA", ctrl_groupby=None)
    finally:
        ds.close()
    assert list(names) == list(names_cy)
    assert np.abs(s0 - s_cy).max() < 1e-10 and np.array_equal(s_cy, s_cy_none)


# ------------------------------------------------------------------------------------------------ the option
def test_the_option_is_the_subsamples_statistics_handed_in_as_precomputed_knn():
    a, sets, groups = toy()
    for cap, min_cells, seed in ((60, 20, 0), (300, 20, 0), (25, 100, 5)):
        rows = literal_rows(groups, cap, min_cells, seed)
        want, names, pw = score(a, sets, compute_pvalues=True, precomputed_knn=knn_of(a, sets, rows))
        got, names2, pg = score(a, sets, compute_pvalues=True, ctrl_groupby=groups, ctrl_group_cap=cap,
                                ctrl_group_min=min_cells, ctrl_group_seed=seed)
        assert list(names) == list(names2)
        assert np.array_equal(got, want) and np.array_equal(pg, pw)
        by_column, _, _ = score(a, sets, ctrl_groupby="grp", ctrl_group_cap=cap, ctrl_group_min=min_cells,
                                ctrl_group_seed=seed)
        assert np.array_equal(by_column, want)
    usual, _, _ = score(a, sets)
    assert not np.array_equal(usual, want)                            # and it is not the usual matching


def test_only_the_control_genes_change():
    """The same cells are scored on the same layer: a set's own mean is untouched, only its controls' mean moves."""
    a, sets, groups = toy()
    usual, names, _ = score(a, sets)
    bal, _, _ = score(a, sets, ctrl_groupby=groups, ctrl_group_cap=60)
    assert usual.shape == bal.shape == (a.n_obs, len(sets))
    X = a.X.toarray().astype(np.float64)
    for j, n in enumerate(names):
        own = X[:, [int(g[1:]) for g in sets[n]]].mean(axis=1)
        # score = the set's mean - the controls' mean, so both controls' means are recovered from the same own mean
        c_usual, c_bal = own - usual[:, j], own - bal[:, j]
        assert np.all(c_usual > -1e-9) and np.all(c_bal > -1e-9)
    # the dominant group's set: its controls are lower in its own cells once the groups weigh alike
    dom = groups == "a"
    jA = list(names).index("A")
    ownA = X[:, :20].mean(axis=1)
    assert (ownA - bal[:, jA])[dom].mean() < (ownA - usual[:, jA])[dom].mean()
    assert (bal.argmax(axis=1)[dom] == jA).mean() >= (usual.argmax(axis=1)[dom] == jA).mean()


def test_single_set_mode_takes_the_option_too():
    a, sets, groups = toy()
    multi, names, _ = score(a, sets, ctrl_groupby=groups, ctrl_group_cap=60)
    piaso.tl.score(a, gene_list=sets["B"], layer=None, random_seed=SEED, n_nearest_neighbors=K, n_ctrl_set=N_CTRL,
                   key_added="single_B", ctrl_groupby="grp", ctrl_group_cap=60)
    assert np.allclose(a.obs["single_B"].to_numpy(), multi[:, list(names).index("B")], atol=1e-10)


@pytest.mark.parametrize("column_major", [False, True])
def test_an_anndata_and_a_cytome_give_the_same_scores_with_the_option(tmp_path, column_major):
    import cytome
    a, sets, groups = toy()
    want, names, pw = score(a, sets, compute_pvalues=True, ctrl_groupby=groups, ctrl_group_cap=60)
    mask = np.zeros(a.n_obs, dtype=bool)
    mask[::3] = True
    want_m, _, _ = score(a, sets, ctrl_groupby=groups, ctrl_group_cap=60, cell_mask=mask)
    path = store_of(a, tmp_path / "t.cytome", column_major=column_major)
    ds = cytome.open(path, mode="r")
    try:
        assert "grp" in ds.cells.columns
        from piaso.utils._cytome_compat import column_major_layer
        assert (column_major_layer(ds, "RNA", "counts") is not None) == column_major     # the layout under test
        got, names2, pg = score(ds, sets, modality="RNA", compute_pvalues=True, ctrl_groupby=groups,
                                ctrl_group_cap=60)
        by_column, _, _ = score(ds, sets, modality="RNA", ctrl_groupby="grp", ctrl_group_cap=60)
        got_m, _, _ = score(ds, sets, modality="RNA", ctrl_groupby="grp", ctrl_group_cap=60, cell_mask=mask)
    finally:
        ds.close()
    from_path, _, _ = score(path, sets, modality="RNA", ctrl_groupby="grp", ctrl_group_cap=60)
    assert list(names) == list(names2)
    assert np.abs(got - want).max() < 1e-10 and np.allclose(pg, pw)
    assert np.array_equal(by_column, got) and np.array_equal(from_path, got)
    assert got_m.shape == want_m.shape == (int(mask.sum()), len(sets))
    assert np.abs(got_m - want_m).max() < 1e-10


def test_with_a_cell_mask_the_subsample_is_drawn_among_the_cells_scored():
    a, sets, groups = toy()
    mask = np.zeros(a.n_obs, dtype=bool)
    mask[1::2] = True
    got, _, _ = score(a, sets, ctrl_groupby=groups, ctrl_group_cap=60, cell_mask=mask)
    sub = a[mask].copy()
    want, _, _ = score(sub, sets, ctrl_groupby=groups[mask], ctrl_group_cap=60)
    assert np.array_equal(got, want)


# ------------------------------------------------------------------------------------------------ kamon
def test_kamon_passes_it_through(tmp_path):
    import cytome
    a, sets, groups = toy()
    a.obsm["X_svd"] = np.random.default_rng(1).normal(size=(a.n_obs, 5)).astype(np.float32)
    want, names, _ = piaso.tl.score(a, gene_list=sets, layer=None, random_seed=SEED, ctrl_groupby=groups,
                                    ctrl_group_cap=60)
    usual, _, _ = piaso.tl.score(a, gene_list=sets, layer=None, random_seed=SEED)
    for alias in (piaso.tl.kamon, piaso.tl.predictCellTypeByMarker):
        alias(a, marker_gene_set=sets, score_layer=None, smooth_prediction=False, key_added="p", random_seed=SEED,
              verbosity=0, ctrl_groupby="grp", ctrl_group_cap=60)
        assert np.allclose(np.asarray(a.obsm["p_score"], dtype=float), want, atol=1e-10)
    calls = a.obs["p"].astype(str).to_numpy()
    assert np.array_equal(calls, np.asarray(names)[want.argmax(axis=1)])
    piaso.tl.kamon(a, marker_gene_set=sets, score_layer=None, smooth_prediction=False, key_added="q",
                   random_seed=SEED, verbosity=0)
    assert np.allclose(np.asarray(a.obsm["q_score"], dtype=float), usual, atol=1e-10)   # and without it, as before
    # smoothing by scores runs on the scores the option gave
    piaso.tl.kamon(a, marker_gene_set=sets, score_layer=None, smooth_prediction=True, smooth_by="scores",
                   use_rep="X_svd", k_nearest_neighbors=5, key_added="s", random_seed=SEED, verbosity=0,
                   ctrl_groupby=groups, ctrl_group_cap=60)
    assert np.allclose(np.asarray(a.obsm["s_score"], dtype=float), want, atol=1e-10)
    # a cytome, the grouping as a cells column
    path = store_of(a, tmp_path / "t.cytome")
    piaso.tl.kamon(path, marker_gene_set=sets, score_layer=None, smooth_prediction=False, key_added="p",
                   random_seed=SEED, verbosity=0, ctrl_groupby="grp", ctrl_group_cap=60)
    ds = cytome.open(path, mode="r")
    try:
        got = np.asarray(ds.cells["p"]).astype(str)
    finally:
        ds.close()
    assert np.array_equal(got, calls)


# ------------------------------------------------------------------------------------------------ refusals, fallback
def test_what_makes_no_sense_is_refused(tmp_path):
    import cytome
    a, sets, groups = toy()
    with pytest.raises(ValueError, match="cannot be combined"):
        score(a, sets, ctrl_groupby=groups, precomputed_knn=knn_of(a, sets))
    with pytest.raises(ValueError, match="one value per cell"):
        score(a, sets, ctrl_groupby=groups[:-1])
    with pytest.raises(KeyError, match="no such column"):
        score(a, sets, ctrl_groupby="not_a_column")
    with pytest.raises(ValueError, match="at least 1"):
        score(a, sets, ctrl_groupby=groups, ctrl_group_cap=0)
    with pytest.raises(ValueError, match="score_method='piaso'"):
        piaso.tl.kamon(a, marker_gene_set=sets, score_method="scanpy", score_layer=None, smooth_prediction=False,
                       verbosity=0, ctrl_groupby=groups)
    ds = cytome.open(store_of(a, tmp_path / "t.cytome"), mode="r")
    try:
        with pytest.raises(ValueError, match="cannot be combined"):
            score(ds, sets, modality="RNA", ctrl_groupby="grp", precomputed_knn=knn_of(a, sets))
        with pytest.raises(Exception, match="not_a_column"):
            score(ds, sets, modality="RNA", ctrl_groupby="not_a_column")
        with pytest.raises(ValueError, match="one value per cell"):
            score(ds, sets, modality="RNA", ctrl_groupby=groups[:-1])
    finally:
        ds.close()


def test_groups_that_are_all_too_small_fall_back_to_the_usual_matching(tmp_path):
    import cytome
    a, sets, groups = toy()
    usual, _, _ = score(a, sets)
    tiny = np.arange(a.n_obs) // 5                                    # 300 groups of 5 cells
    with pytest.warns(RuntimeWarning, match="matched on all cells"):
        got, _, _ = score(a, sets, ctrl_groupby=tiny)
    assert np.array_equal(got, usual)
    ds = cytome.open(store_of(a, tmp_path / "t.cytome"), mode="r")
    try:
        usual_cy, _, _ = score(ds, sets, modality="RNA")
        with pytest.warns(RuntimeWarning, match="matched on all cells"):
            got_cy, _, _ = score(ds, sets, modality="RNA", ctrl_groupby=tiny)
    finally:
        ds.close()
    assert np.array_equal(got_cy, usual_cy)
    with warnings.catch_warnings():                                   # groups large enough: no warning
        warnings.simplefilter("error", RuntimeWarning)
        score(a, sets, ctrl_groupby=groups, ctrl_group_cap=60)


def test_the_option_on_a_cytomes_infog_layer_stored_or_normalised_on_the_fly(tmp_path):
    """The subsample's rows are read and normalised as the scoring passes read and normalise the layer."""
    import cytome
    a, sets, groups = toy(n_cells=900, n_genes=300)
    ds = cytome.open(store_of(a, tmp_path / "stored.cytome"))
    try:
        piaso.tl.infog(ds, save_layer=True, verbosity=0)
        b = a.copy()
        b.layers["infog"] = ds.RNA.layer("infog").to_memory().tocsr()
        got_stored, names, _ = score(ds, sets, layer="infog", modality="RNA", ctrl_groupby="grp", ctrl_group_cap=60)
    finally:
        ds.close()
    want, names2, _ = score(b, sets, layer="infog", ctrl_groupby=groups, ctrl_group_cap=60)
    usual, _, _ = score(b, sets, layer="infog")
    ds = cytome.open(store_of(a, tmp_path / "onthefly.cytome"))
    try:
        piaso.tl.infog(ds, verbosity=0)                               # the parameters only: no stored layer
        assert "RNA_infog" not in {r[0] for r in ds._conn.execute("SELECT matrix_name FROM matrix_meta")}
        got_fly, _, _ = score(ds, sets, layer="infog", modality="RNA", ctrl_groupby="grp", ctrl_group_cap=60)
    finally:
        ds.close()
    assert list(names) == list(names2)
    np.testing.assert_allclose(got_stored, want, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(got_fly, want, rtol=1e-5, atol=1e-6)
    assert not np.allclose(usual, want, rtol=1e-5, atol=1e-6)
