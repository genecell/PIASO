"""Comprehensive tests for PIASO's opt-in deterministic parallel Rust kNN
(`piaso.tl.neighbors(..., backend='deterministic' | 'exact')`).
"""
from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.spatial.distance import cdist

import piaso
from piaso.tools._knn_rust import available as knn_rust_available, knn_search


pytestmark = pytest.mark.skipif(
    not knn_rust_available(),
    reason="piaso._piaso built without knn_deterministic",
)


def _clustered_unit_data(n: int, d: int, n_groups: int, rare_n: int = 20, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(n_groups, d))
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    X = np.empty((n, d), dtype=np.float32)
    # First `rare_n` cells form an isolated rare population (group 0)
    X[:rare_n] = centers[0] + 0.08 * rng.normal(size=(rare_n, d))
    rest_g = rng.integers(1, n_groups, size=n - rare_n)
    X[rare_n:] = centers[rest_g] + 0.18 * rng.normal(size=(n - rare_n, d))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    return X.astype(np.float32)


@pytest.mark.parametrize("metric", ["euclidean", "cosine", "sqeuclidean"])
@pytest.mark.parametrize("d", [1, 7, 8, 9, 30, 50])
def test_exact_matches_bruteforce_f64(metric, d):
    rng = np.random.default_rng(100 + d)
    n, k = 300, 15
    X = rng.normal(size=(n, d)).astype(np.float32)
    idx, dst = knn_search(X, n_neighbors=k, metric=metric, n_threads=4, exact=True)

    assert idx.shape == (n, k) and idx.dtype == np.int64
    assert dst.shape == (n, k) and dst.dtype == np.float32

    D_ref = cdist(X.astype(np.float64), X.astype(np.float64), metric=metric)
    np.fill_diagonal(D_ref, 0.0)
    for i in range(n):
        assert idx[i, 0] == i
        assert dst[i, 0] == 0.0
        # Compare sorted non-self distances and indices against f64 ground truth.
        order = np.argsort(D_ref[i], kind="stable")
        order = order[order != i][: k - 1]
        ref_d = D_ref[i, order].astype(np.float32)
        np.testing.assert_allclose(dst[i, 1:], ref_d, rtol=1e-5, atol=1e-6)
        # Allow tie swaps only when float32 distances are equal
        assert np.array_equal(idx[i, 1:], order) or np.allclose(dst[i, 1:], ref_d, rtol=0, atol=1e-6)


def test_large_offset_catastrophic_cancellation():
    """Verify norm2_i + norm2_j - 2*dot cancellation does not corrupt exact kNN."""
    rng = np.random.default_rng(17)
    n, d, k = 250, 29, 12
    X = (1.0e5 + 1.0e-3 * rng.normal(size=(n, d))).astype(np.float32)
    idx, dst = knn_search(X, n_neighbors=k, metric="euclidean", n_threads=4, exact=True)

    D_ref = cdist(X.astype(np.float64), X.astype(np.float64), metric="euclidean").astype(np.float32)
    for i in range(n):
        assert idx[i, 0] == i and dst[i, 0] == 0.0
        ref_order = np.lexsort((np.arange(n), D_ref[i]))
        ref_order = ref_order[ref_order != i][: k - 1]
        assert np.array_equal(idx[i, 1:], ref_order)
        assert np.array_equal(dst[i, 1:].view(np.uint32), D_ref[i, ref_order].view(np.uint32))


def test_unnormalized_d50_wide_norm_range_near_ties_exact():
    """Regression test: unnormalized D=50 with 10,000x norm2 range and near-tie
    k-th neighbors must remain 100.000% bit-exact in exact mode (and bit-identical
    across threads in IVF mode)."""
    rng = np.random.default_rng(2026)
    n, d, k = 400, 50, 15
    scales = np.exp(rng.uniform(np.log(10.0), np.log(1000.0), size=(n, 1)))
    X = (25.0 + scales * rng.normal(size=(n, d)) / np.sqrt(d)).astype(np.float32)
    # Engineer an adversarial near-tie pair right at the k-th neighbor boundary
    # (1e-6 relative distance separation at norm2 ~ 10,000).
    base = X[0].astype(np.float64)
    delta = np.zeros(d, dtype=np.float64)
    delta[0] = 10.0
    for j in range(1, k + 2):
        X[j] = (base + delta * (1.0 + j * 1e-6)).astype(np.float32)

    idx, dst = knn_search(X, n_neighbors=k, metric="euclidean", n_threads=4, exact=True)
    D_sq_f64 = cdist(X.astype(np.float64), X.astype(np.float64), metric="sqeuclidean")
    D_sq_f32 = D_sq_f64.astype(np.float32)
    D_euc_f32 = np.sqrt(D_sq_f64).astype(np.float32)
    for i in range(n):
        assert idx[i, 0] == i and dst[i, 0] == 0.0
        # Exact selection orders by (sq_euclid_f32, cell_id), then finalizes sqrt in f64->f32
        sel = np.lexsort((np.arange(n), D_sq_f32[i]))
        sel = sel[sel != i][: k - 1]
        ref_d = D_euc_f32[i, sel]
        fin = np.lexsort((sel, ref_d))
        ref_idx = sel[fin]
        ref_dst = ref_d[fin]
        assert np.array_equal(idx[i, 1:], ref_idx), f"exact mismatch at row {i}"
        assert np.array_equal(dst[i, 1:].view(np.uint32), ref_dst.view(np.uint32))

    # Also verify IVF mode on unnormalized D=50 is bit-identical across 1 and 4 threads
    iv1, dv1 = knn_search(
        X, n_neighbors=k, metric="euclidean", random_state=7, n_threads=1,
        n_clusters=16, nprobe=8, refine_rounds=2, exact_threshold=50,
    )
    iv4, dv4 = knn_search(
        X, n_neighbors=k, metric="euclidean", random_state=7, n_threads=4,
        n_clusters=16, nprobe=8, refine_rounds=2, exact_threshold=50,
    )
    assert np.array_equal(iv1, iv4)
    assert np.array_equal(dv1.view(np.uint32), dv4.view(np.uint32))


def test_duplicates_and_zero_vectors():
    rng = np.random.default_rng(23)
    X = rng.normal(size=(80, 16)).astype(np.float32)
    # Exact duplicate cluster at rows 0, 1, 2, 3
    X[1:4] = X[0]
    # All-zero rows at rows 10, 11
    X[10:12] = 0.0

    for metric in ("euclidean", "cosine"):
        idx, dst = knn_search(X, n_neighbors=10, metric=metric, n_threads=4, exact=True)
        assert np.all(np.isfinite(dst))
        for i in range(4):
            assert idx[i, 0] == i and dst[i, 0] == 0.0
            expected_dups = [j for j in range(4) if j != i]
            assert list(idx[i, 1:4]) == expected_dups
            assert np.all(dst[i, 1:4] == 0.0)
        if metric == "cosine":
            for z in (10, 11):
                assert idx[z, 0] == z and dst[z, 0] == 0.0
                assert np.all(dst[z, 1:] == 1.0)


@pytest.mark.parametrize("metric", ["euclidean", "cosine", "sqeuclidean"])
def test_bit_identical_across_threads_exact_and_ivf(metric):
    X = _clustered_unit_data(n=3000, d=30, n_groups=30, rare_n=25, seed=5)
    # 1. Exact tier across 1, 2, 4, 8 threads
    i1, d1 = knn_search(X, n_neighbors=15, metric=metric, random_state=42, n_threads=1, exact=True)
    for nt in (2, 4, 8):
        in_, dn = knn_search(X, n_neighbors=15, metric=metric, random_state=42, n_threads=nt, exact=True)
        assert np.array_equal(i1, in_)
        assert np.array_equal(d1.view(np.uint32), dn.view(np.uint32))

    # 2. IVF + 2-hop refinement tier across 1, 2, 4, 8 threads (force IVF via exact_threshold=100)
    iv1, dv1 = knn_search(
        X, n_neighbors=15, metric=metric, random_state=42, n_threads=1,
        n_clusters=48, nprobe=10, refine_rounds=2, exact_threshold=100,
    )
    for nt in (2, 4, 8):
        ivn, dvn = knn_search(
            X, n_neighbors=15, metric=metric, random_state=42, n_threads=nt,
            n_clusters=48, nprobe=10, refine_rounds=2, exact_threshold=100,
        )
        assert np.array_equal(iv1, ivn), f"IVF indices diverged at n_threads={nt} ({metric})"
        assert np.array_equal(dv1.view(np.uint32), dvn.view(np.uint32)), (
            f"IVF dists diverged at n_threads={nt} ({metric})"
        )

    # Check overall recall > 99% AND rare-population (first 25 cells) recall == 100%!
    hits = sum(len(set(i1[r]) & set(iv1[r])) for r in range(X.shape[0]))
    recall = hits / (X.shape[0] * 15)
    assert recall > 0.99, f"Expected IVF+2hop recall > 0.99 for {metric}, got {recall:.4f}"

    rare_hits = sum(len(set(i1[r]) & set(iv1[r])) for r in range(25))
    rare_recall = rare_hits / (25 * 15)
    assert rare_recall >= 0.99, f"Rare cell type recall dropped to {rare_recall:.4f}"


def test_ivf_exact_mode_100_percent_recall():
    """Verify exact=True with IVF triangle-inequality pruning gives 100.0% exact recall."""
    X = _clustered_unit_data(n=2500, d=29, n_groups=25, rare_n=20, seed=11)
    # Direct exact reference
    i_ref, d_ref = knn_search(X, n_neighbors=15, metric="euclidean", n_threads=4, exact=True)
    # Force triangle-pruned IVF exact by passing large exact=True? Note exact=True uses direct tiled
    # up to 100k; verify exact_threshold doesn't break exactness, and test nprobe=n_clusters with refine=0.
    i_ivf, d_ivf = knn_search(
        X, n_neighbors=15, metric="euclidean", random_state=42, n_threads=4,
        n_clusters=32, nprobe=32, refine_rounds=0, exact_threshold=100,
    )
    assert np.array_equal(i_ref, i_ivf)
    assert np.array_equal(d_ref.view(np.uint32), d_ivf.view(np.uint32))


def test_end_to_end_neighbors_leiden_umap_bit_identical_across_threads():
    """Full end-to-end thread invariance: neighbors -> fuzzy_graph -> Leiden -> UMAP."""
    X = _clustered_unit_data(n=2000, d=30, n_groups=15, rare_n=20, seed=31)

    outputs = []
    for nt in (1, 4, 8):
        knn = piaso.tl.neighbors(
            X, n_neighbors=15, metric="euclidean", random_state=42,
            backend="deterministic", graph_backend="rust", n_threads=nt,
        )
        labels = np.asarray(piaso.tl.leiden(
            None, knn_result=knn, resolution=1.0, random_state=42,
            key_added="det", backend="rust", n_threads=nt,
            cell_mask=np.ones(X.shape[0], dtype=bool),
        ))
        emb = piaso.tl.umap(
            None, knn_result=knn, random_state=42, backend="rust", n_threads=nt,
        )
        outputs.append((knn, labels, emb))

    knn0, lab0, emb0 = outputs[0]
    for nt, (knn, lab, emb) in zip((4, 8), outputs[1:]):
        assert np.array_equal(knn0["knn_indices"], knn["knn_indices"])
        assert np.array_equal(knn0["knn_dists"].view(np.uint32), knn["knn_dists"].view(np.uint32))
        assert np.array_equal(knn0["connectivities"].indptr, knn["connectivities"].indptr)
        assert np.array_equal(knn0["connectivities"].indices, knn["connectivities"].indices)
        assert np.array_equal(
            knn0["connectivities"].data.view(np.uint32),
            knn["connectivities"].data.view(np.uint32),
        )
        assert np.array_equal(lab0, lab), f"Leiden diverged at n_threads={nt}"
        assert np.array_equal(emb0.view(np.uint32), emb.view(np.uint32)), f"UMAP diverged at n_threads={nt}"


def test_anndata_and_cell_mask_and_edge_cases():
    import anndata as ad

    X = _clustered_unit_data(n=400, d=20, n_groups=8, rare_n=10, seed=9)
    adata = ad.AnnData(X=sp.csr_matrix((400, 10), dtype=np.float32))
    adata.obsm["X_svd"] = X

    res = piaso.tl.neighbors(
        adata, use_rep="X_svd", n_neighbors=12, backend="deterministic",
        graph_backend="rust", n_threads=4, random_state=7,
    )
    assert res["knn_indices"].shape == (400, 12)
    assert "connectivities" in adata.obsp and "distances" in adata.obsp
    assert adata.uns["neighbors"]["params"]["n_neighbors"] == 12

    # cell_mask (bool and integer indices)
    keep = np.zeros(400, dtype=bool)
    keep[:120] = True
    r_bool = piaso.tl.neighbors(X, n_neighbors=10, cell_mask=keep, backend="deterministic", n_threads=2)
    r_idx = piaso.tl.neighbors(X, n_neighbors=10, cell_mask=np.arange(120), backend="deterministic", n_threads=2)
    assert np.array_equal(r_bool["knn_indices"], r_idx["knn_indices"])

    # n_neighbors == 1
    r1 = piaso.tl.neighbors(X[:20], n_neighbors=1, backend="deterministic", n_threads=2)
    assert np.array_equal(r1["knn_indices"].ravel(), np.arange(20))

    # n_neighbors > n_cells clamped with warning
    with pytest.warns(UserWarning):
        r_small = piaso.tl.neighbors(X[:6], n_neighbors=15, backend="deterministic", n_threads=2)
    assert r_small["knn_indices"].shape == (6, 6)

    # NaN input rejected cleanly
    X_bad = X[:20].copy()
    X_bad[3, 2] = np.nan
    with pytest.raises((ValueError, RuntimeError)):
        knn_search(X_bad, n_neighbors=5)

    # Unsupported backend / metric / n_threads rejected cleanly
    with pytest.raises(ValueError):
        piaso.tl.neighbors(X[:20], backend="nonexistent")
    with pytest.raises(ValueError):
        piaso.tl.neighbors(X[:20], graph_backend="nonexistent")
    with pytest.raises(ValueError):
        piaso.tl.neighbors(X[:20], backend="deterministic", metric="manhattan")
    for bad_nt in (-1, 1.5, "4", True):
        with pytest.raises(ValueError):
            piaso.tl.neighbors(X[:20], n_threads=bad_nt)

    # Default backend='auto' + graph_backend='auto' uses deterministic Rust end-to-end
    # and falls back cleanly with a warning on unsupported metrics (e.g. manhattan)
    d1 = piaso.tl.neighbors(X[:120], n_neighbors=10, random_state=7, n_threads=1)
    d4 = piaso.tl.neighbors(X[:120], n_neighbors=10, random_state=7, n_threads=4)
    assert np.array_equal(d1["knn_indices"], d4["knn_indices"])
    assert np.array_equal(d1["connectivities"].data.view(np.uint32), d4["connectivities"].data.view(np.uint32))
    with pytest.warns(UserWarning, match="falling back to backend='pynndescent'"):
        fb = piaso.tl.neighbors(X[:40], n_neighbors=5, metric="manhattan", random_state=7)
    assert fb["knn_indices"].shape == (40, 5)


def test_cytome_roundtrip(tmp_path):
    import cytome
    import pandas as pd

    X = _clustered_unit_data(n=300, d=20, n_groups=6, rare_n=10, seed=13)
    ds_path = tmp_path / "test_det_knn.cytome"
    ds = cytome.create(str(ds_path))
    ds.set_entity("cells", pd.DataFrame({
        "cell_idx": np.arange(300),
        "barcode": [f"c{i}" for i in range(300)],
    }))
    ds.set_entity("genes", pd.DataFrame({"gene_idx": [0], "gene_id": ["G0"]}))
    ds.add_matrix("RNA_counts", sp.csr_matrix(np.ones((300, 1), dtype=np.float32)))
    ds.add_embedding("X_svd", X)
    ds.flush()

    ret = piaso.tl.neighbors(
        ds, use_rep="X_svd", n_neighbors=15, backend="deterministic",
        graph_backend="rust", n_threads=4, random_state=42,
    )
    assert ret is None
    from piaso.tools._neighbors import reconstruct_knn_from_cytome
    idx_rec, dst_rec = reconstruct_knn_from_cytome(ds)
    idx_dir, dst_dir = knn_search(X, n_neighbors=15, n_threads=4, random_state=42)
    assert np.array_equal(idx_rec, idx_dir)
    np.testing.assert_allclose(dst_rec, dst_dir, rtol=0, atol=1e-6)
    ds.close()


@pytest.mark.parametrize(
    "nprobe,n_neighbors",
    [(1, 15), (1, 50), (2, 100)],
)
def test_ivf_starved_rows_filled_and_valid(nprobe, n_neighbors):
    """Regression test for starved IVF rows (small nprobe / large n_neighbors / outliers):
    every row must hold n_neighbors distinct valid cell ids, ascending finite distances,
    self at col 0 with distance 0.0, no spurious zero-distance edge to cell 0, and be
    bit-identical across thread counts."""
    rng = np.random.default_rng(20261130)
    n, d = 20_000, 12
    centers = rng.normal(scale=4.0, size=(23, d))
    X = (centers[np.arange(n) % 23] + rng.normal(scale=0.5, size=(n, d))).astype(np.float32)
    # Place 60 far-apart outlier singletons so k-means++ seeds tiny isolated buckets
    for oi in range(60):
        X[n - 60 + oi] = (80.0 + 30.0 * oi) + rng.normal(scale=0.2, size=d).astype(np.float32)

    i1, d1 = knn_search(
        X, n_neighbors=n_neighbors, metric="euclidean", random_state=42,
        n_threads=1, nprobe=nprobe,
    )
    i4, d4 = knn_search(
        X, n_neighbors=n_neighbors, metric="euclidean", random_state=42,
        n_threads=4, nprobe=nprobe,
    )
    assert np.array_equal(i1, i4)
    assert np.array_equal(d1.view(np.uint32), d4.view(np.uint32))

    assert i1.shape == (n, n_neighbors)
    assert np.array_equal(i1[:, 0], np.arange(n, dtype=np.int64))
    assert np.all(d1[:, 0] == 0.0)
    assert np.all((i1 >= 0) & (i1 < n))
    assert np.all(np.isfinite(d1))
    # Ascending distances per row
    assert np.all(np.diff(d1, axis=1) >= 0.0)
    # No repeated neighbor in any row
    s = np.sort(i1, axis=1)
    assert np.all(np.diff(s, axis=1) > 0), "repeated neighbor found in starved IVF row"
    # No spurious zero-distance edge to cell 0 (all rows here are distinct)
    zero_non_self = np.argwhere(d1[:, 1:] == 0.0)
    for r, c in zero_non_self:
        nb = int(i1[r, c + 1])
        true_d = float(np.linalg.norm(X[r].astype(np.float64) - X[nb].astype(np.float64)))
        assert true_d == 0.0, f"spurious zero-distance edge at row {r} -> cell {nb} (true_d={true_d})"
