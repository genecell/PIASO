"""Deterministic, parallel, memory-bounded kNN search in Rust.

Exposed via ``piaso.tl.neighbors(..., backend='deterministic')`` (or
``backend='exact'`` for guaranteed 100% exact kNN).

Guarantees bit-identical ``(knn_indices, knn_dists)`` across thread counts
(1, 2, 4, 8, 20, ...) for a fixed input matrix and ``random_state``, pairing
cleanly with PIASO's deterministic parallel fuzzy graph, Leiden, and UMAP.
"""
from __future__ import annotations

import numpy as np


def _ext():
    from piaso import _piaso
    if not hasattr(_piaso, "knn_deterministic"):
        raise ImportError(
            "piaso's Rust extension has no knn_deterministic; rebuild it, "
            "or use backend='pynndescent'"
        )
    return _piaso


def available() -> bool:
    try:
        _ext()
        return True
    except Exception:
        return False


def knn_search(
    X,
    n_neighbors: int = 15,
    metric: str = "euclidean",
    random_state: int | None = 42,
    n_threads: int = 0,
    exact: bool = False,
    n_clusters: int | None = None,
    nprobe: int | None = None,
    refine_rounds: int | None = None,
    exact_threshold: int | None = None,
):
    """Run deterministic parallel kNN search on a 2D dense embedding ``X``.

    Parameters
    ----------
    X : ndarray of shape (n_cells, n_dims)
        Cell embedding matrix (converted to C-contiguous float32 if needed).
    n_neighbors : int, default 15
        Number of neighbors per cell (column 0 is always the cell itself at
        distance 0.0).
    metric : {'euclidean', 'cosine', 'sqeuclidean'}, default 'euclidean'
        Distance metric.
    random_state : int or None, default 42
        Seed for deterministic k-means++ initialization on large datasets
        (unused when exact tiled search runs).
    n_threads : int, default 0
        Worker threads (0 uses ``RAYON_NUM_THREADS`` or available cores).
        Results are bit-identical across all thread counts.
    exact : bool, default False
        If True, return 100% exact kNN (direct tiled GEMM for N <= 100,000;
        triangle-inequality pruned exact IVF above that).
    n_clusters : int or None, optional
        Number of coarse Voronoi clusters for large-N IVF partitioning
        (None -> ``clamp(round(1.5 * sqrt(N)), 64, 2048)``).
    nprobe : int or None, optional
        Number of nearest Voronoi buckets probed per cell (None -> 24).
    refine_rounds : int or None, optional
        Number of barrier-synchronized 2-hop refinement rounds after IVF
        (None -> 2; set 0 to disable refinement).
    exact_threshold : int or None, optional
        Cell count at or below which direct tiled exact search runs
        automatically (None -> 16,384).

    Returns
    -------
    knn_indices : ndarray of shape (n_cells, n_neighbors), dtype int64
    knn_dists : ndarray of shape (n_cells, n_neighbors), dtype float32
    """
    ext = _ext()
    arr = np.asarray(X)
    if arr.ndim != 2:
        raise ValueError(f"knn_search expects a 2D array, got shape {arr.shape}")
    arr = np.ascontiguousarray(arr, dtype=np.float32)

    seed = 0 if random_state is None else int(random_state)
    if seed < 0:
        raise ValueError("random_state must be a non-negative integer or None")
    if n_threads < 0:
        raise ValueError("n_threads must be >= 0")

    nc = 0 if n_clusters is None else int(n_clusters)
    np_ = 0 if nprobe is None else int(nprobe)
    rr = 2 if refine_rounds is None else int(refine_rounds)
    et = 0 if exact_threshold is None else int(exact_threshold)
    if nc < 0 or np_ < 0 or rr < 0 or et < 0:
        raise ValueError("n_clusters, nprobe, refine_rounds, and exact_threshold must be >= 0")

    knn_indices, knn_dists = ext.knn_deterministic(
        arr,
        n_neighbors=int(n_neighbors),
        metric=str(metric),
        seed=seed,
        n_threads=int(n_threads),
        exact=bool(exact),
        n_clusters=nc,
        nprobe=np_,
        refine_rounds=rr,
        exact_threshold=et,
    )
    return knn_indices, knn_dists
