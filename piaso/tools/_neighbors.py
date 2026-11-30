"""Nearest neighbor graph construction using pynndescent.

Supports both AnnData and cytome.Dataset as input.
"""

import warnings

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix


from ..utils._cytome_compat import _is_cytome_dataset_obj as _is_cytome_dataset


def _decompress_blob(blob, compression):
    """Decompress a data blob."""
    if compression in (None, 'none', ''):
        return blob
    if compression == 'zstd':
        import zstandard
        return zstandard.ZstdDecompressor().decompress(blob)
    if compression == 'lz4':
        import lz4.block
        return lz4.block.decompress(blob)
    if compression == 'zlib':
        import zlib
        return zlib.decompress(blob)
    return blob


def _check_search_choice(backend, graph_backend, n_threads):
    """The search's three choices, checked as ``neighbors()`` checks them; returns ``n_threads`` as an int."""
    if graph_backend not in ('auto', 'umap-learn', 'rust'):
        raise ValueError(
            f"neighbors(graph_backend={graph_backend!r}): use 'auto', 'rust', or 'umap-learn'"
        )
    if backend not in ('auto', 'pynndescent', 'deterministic', 'rust', 'exact'):
        raise ValueError(
            f"neighbors(backend={backend!r}): use 'auto', 'deterministic', 'rust', 'exact', or 'pynndescent'"
        )
    if n_threads is None:
        n_threads = 0
    if isinstance(n_threads, bool) or not isinstance(n_threads, (int, np.integer)) or n_threads < 0:
        raise ValueError(
            f"neighbors(n_threads={n_threads!r}): give a whole number of threads, or 0 (the default) "
            "for each search's own default"
        )
    return int(n_threads)


# The parameters of neighbors() that leiden_local and runGDR set themselves at each search they run; the
# others may be passed through their ``neighbors_kwargs``.
_SET_BY_THE_CALLER = ('data', 'use_rep', 'n_neighbors', 'modality', 'random_state', 'key_added', 'cell_mask')


def _check_neighbors_kwargs(neighbors_kwargs, caller):
    """``neighbors_kwargs`` of ``caller`` (``'leiden_local'``, ``'runGDR'``), checked before any work.

    Returns a new dict (empty for ``None``) of ``neighbors()``' own parameters, other than those the caller
    sets itself, with ``backend``, ``graph_backend`` and ``n_threads`` checked as ``neighbors()`` checks them.
    The caller adds it to the keywords of every search it runs, after its own, so that a key given here wins
    (``'n_threads': 0`` gives the search no thread count, as the searches of 1.2.8 had none).
    """
    if neighbors_kwargs is None:
        return {}
    if not isinstance(neighbors_kwargs, dict):
        raise TypeError(
            f"{caller}(neighbors_kwargs={neighbors_kwargs!r}): give a dict of piaso.tl.neighbors' parameters, "
            "for example {'backend': 'pynndescent', 'graph_backend': 'umap-learn', 'n_threads': 0} for the "
            "search of 1.2.8 and earlier")
    known = set(_NEIGHBORS_PARAMETERS)
    unknown = sorted(k for k in neighbors_kwargs if k not in known)
    if unknown:
        raise TypeError(
            f"{caller}(neighbors_kwargs=...): {unknown} not parameters of piaso.tl.neighbors (its parameters: "
            f"{sorted(known - set(_SET_BY_THE_CALLER))})")
    own = sorted(k for k in neighbors_kwargs if k in _SET_BY_THE_CALLER)
    if own:
        raise ValueError(
            f"{caller}(neighbors_kwargs=...): {own} set by {caller} itself at each search it runs (the data, "
            f"the embedding, n_neighbors, the modality, the seed, the graph's name and its cells); use "
            f"{caller}'s own parameters where it has them")
    kw = dict(neighbors_kwargs)
    try:
        n_threads = _check_search_choice(kw.get('backend', 'auto'), kw.get('graph_backend', 'auto'),
                                         kw.get('n_threads', 0))
    except ValueError as e:
        raise ValueError(f"{caller}(neighbors_kwargs=...): {e}") from None
    if 'n_threads' in kw:
        kw['n_threads'] = n_threads
    return kw


def _load_embedding_from_cytome(data, key, modality="RNA"):
    """Load embedding from Cytome dense_chunks table.

    Tries exact name first, then common prefixed variants
    (e.g. X_svd -> ATAC_svd, RNA_svd).
    """
    from ._embedding_names import resolve_embedding_name
    name = resolve_embedding_name(data, key, modality)
    meta_row = data._conn.execute(
        "SELECT n_cols, dtype FROM embedding_meta WHERE array_name = ?",
        (name,),
    ).fetchone()

    n_cols = meta_row[0]
    dtype = np.dtype(meta_row[1])

    rows = data._conn.execute(
        "SELECT data_blob, compression FROM dense_chunks "
        "WHERE array_name = ? ORDER BY chunk_idx",
        (name,),
    ).fetchall()
    parts = []
    for blob, compression in rows:
        raw = _decompress_blob(blob, compression)
        parts.append(np.frombuffer(raw, dtype=dtype))
    return np.concatenate(parts).reshape(-1, n_cols).astype(np.float32)


def _neighbors_graph_keys(key_added, modality=None):
    """Resolve the (connectivities, distances, n_neighbors) storage keys for a
    given ``key_added``. Mirrors the naming in :func:`neighbors` so that
    ``umap`` / ``leiden`` can locate the graphs a prior ``neighbors`` call wrote.

    ``key_added`` is a **prefix**: ``None`` (default) writes the un-prefixed
    ``connectivities`` / ``distances``; ``'SVD'`` writes
    ``SVD_connectivities`` / ``SVD_distances``. The legacy sentinel
    ``'neighbors'`` is kept as a back-compat alias for "no prefix" (so existing
    cytomes' graph names are unchanged).
    """
    # NOTE: the un-prefixed default is a tested contract
    # (test_round12_neighbors_key_added). It is also a multimodality hazard:
    # an RNA graph and an ATAC graph in one cytome both land on
    # 'connectivities', so running neighbors on the second silently overwrites
    # the first, and `key_added` is the only way to avoid it with nothing
    # telling the user so. Changing the default is a migration, not a patch,
    # so it is left alone here; `modality` is accepted and used for READS so a
    # future prefixed write is already readable.
    if key_added is None or key_added == 'neighbors':
        if modality:
            return (f'{modality}_connectivities',
                    f'{modality}_distances',
                    f'{modality}_n_neighbors')
        return 'connectivities', 'distances', 'n_neighbors'
    return (f'{key_added}_connectivities',
            f'{key_added}_distances',
            f'{key_added}_n_neighbors')


def _neighbors_graph_keys_for_read(key_added, modality=None):
    """Every (conn, dist, n_neighbors) triple a prior run might have written.

    New writes are modality-prefixed; files written before that are not, so a
    reader has to accept both or every existing cytome stops working.
    """
    out = [_neighbors_graph_keys(key_added, modality)]
    plain = _neighbors_graph_keys(key_added, None)
    if plain not in out:
        out.append(plain)
    return out


def reconstruct_knn_from_cytome(ds, neighbors_key='neighbors', modality='RNA'):
    """Rebuild ``(knn_indices, knn_dists)`` from the ``distances`` graph a prior
    ``neighbors()`` call persisted to the cytome.

    The ``distances`` graph is an ``(n_cells, n_cells)`` sparse matrix holding
    exactly the kNN distances — column indices are neighbor cell ids, values are
    distances. We reconstruct the dense ``(n_cells, n_neighbors)`` arrays UMAP's
    ``precomputed_knn`` expects: per row, the self-neighbor is re-inserted at
    distance 0 (pynndescent always makes a cell its own first neighbor; the
    explicit 0 may not survive graph serialisation), then neighbors are sorted
    by increasing distance.

    This avoids persisting separate dense kNN arrays — the graph machinery
    already holds everything needed.
    """
    _conn_key = dist_key = nn_key = None
    for _c, _d, _n in _neighbors_graph_keys_for_read(neighbors_key, modality):
        if ds.metadata.get(_n) is not None:
            _conn_key, dist_key, nn_key = _c, _d, _n
            break
    if nn_key is None:
        _conn_key, dist_key, nn_key = _neighbors_graph_keys(neighbors_key)

    n_neighbors = ds.metadata.get(nn_key)
    if n_neighbors is None:
        raise KeyError(
            f"No kNN graph found on the cytome for neighbors_key="
            f"'{neighbors_key}' (missing metadata '{nn_key}'). Run "
            f"piaso.tl.neighbors(ds, ...) first."
        )
    n_neighbors = int(n_neighbors)

    D = ds.graphs[dist_key].to_sparse().tocsr()
    n = D.shape[0]
    counts = np.diff(D.indptr)

    # Fast path: every row has exactly n_neighbors stored entries (self-zero
    # survived). Reshape + per-row argsort by distance, vectorised.
    if n_neighbors > 0 and np.all(counts == n_neighbors):
        idx = D.indices.reshape(n, n_neighbors)
        dst = D.data.reshape(n, n_neighbors).astype(np.float64)
        order = np.argsort(dst, axis=1, kind='stable')
        knn_indices = np.take_along_axis(idx, order, axis=1).astype(np.int64)
        knn_dists = np.take_along_axis(dst, order, axis=1)
        return knn_indices, knn_dists

    # Ragged fallback: re-insert the self-neighbor per row, sort, pad/truncate.
    knn_indices = np.empty((n, n_neighbors), dtype=np.int64)
    knn_dists = np.empty((n, n_neighbors), dtype=np.float64)
    for i in range(n):
        sl = slice(D.indptr[i], D.indptr[i + 1])
        cols = D.indices[sl]
        vals = D.data[sl].astype(np.float64)
        # Drop any stored self entry (explicit 0 or otherwise); we add it back.
        keep = cols != i
        cols = cols[keep]
        vals = vals[keep]
        order = np.argsort(vals, kind='stable')[: n_neighbors - 1]
        row_idx = np.concatenate(([i], cols[order]))
        row_dst = np.concatenate(([0.0], vals[order]))
        if row_idx.shape[0] < n_neighbors:
            pad = n_neighbors - row_idx.shape[0]
            row_idx = np.concatenate((row_idx, np.full(pad, i, dtype=row_idx.dtype)))
            row_dst = np.concatenate((row_dst, np.zeros(pad, dtype=row_dst.dtype)))
        knn_indices[i] = row_idx
        knn_dists[i] = row_dst
    return knn_indices, knn_dists


def neighbors(
    data,
    use_rep='X_svd',
    n_neighbors=15,
    modality='RNA',
    metric='euclidean',
    random_state=42,
    key_added=None,
    cell_mask=None,
    graph_backend='auto',
    n_threads=0,
    backend='auto',
    knn_n_clusters=None,
    knn_nprobe=None,
    knn_refine_rounds=None,
    knn_exact=False,
):
    """Build kNN graph and compute fuzzy simplicial set connectivities.

    Uses PIASO's deterministic parallel Rust kNN and fuzzy simplicial set by
    default (``backend='auto'``, ``graph_backend='auto'``), giving bit-identical
    graphs across thread counts (1..N) and CPU architectures (x86_64 AVX2+FMA
    and ARM64) for ``'euclidean'``, ``'cosine'``, and ``'sqeuclidean'``. Pass
    ``backend='pynndescent'`` and ``graph_backend='umap-learn'`` to reproduce
    pre-1.2.9 graphs.

    Parameters
    ----------
    data : AnnData or cytome.Dataset
        If AnnData: reads from obsm, stores in obsp/uns.
        If cytome.Dataset: reads from embeddings, stores graphs in cytome.
    use_rep : str, default 'X_svd'
        Embedding name. For AnnData: key in ``obsm``. For cytome: embedding name.
    n_neighbors : int, default 15
        Number of nearest neighbors.
    modality : str, default 'RNA'
        Cytome only: the modality ``use_rep`` was stored under, so that
        ``'X_svd'`` resolves to ``ATAC_svd`` for an ATAC run.
    metric : str, default 'euclidean'
        Distance metric (``'euclidean'``, ``'l2'``, ``'cosine'``,
        ``'sqeuclidean'`` for the Rust backend; any pynndescent metric when
        using ``backend='pynndescent'`` or falling back under ``backend='auto'``).
    random_state : int, default 42
        Random seed for reproducibility.
    key_added : str or None, default None
        **Prefix** for the stored graph names. ``None`` writes the un-prefixed
        ``connectivities`` / ``distances`` (+ ``n_neighbors`` metadata);
        ``'SVD'`` writes ``SVD_connectivities`` / ``SVD_distances``.
        The legacy value ``'neighbors'`` is a back-compat alias for "no prefix".
        Pass the same string as ``neighbors_key`` to ``leiden`` / ``umap``.
    cell_mask : ndarray or None, default None
        Cytome only: boolean mask or sorted indices of the cells to build the
        graph on; the result covers those cells only.
    graph_backend : {'auto', 'rust', 'umap-learn'}, default 'auto'
        Who builds the connectivities (UMAP's fuzzy simplicial set) from the
        kNN. ``'auto'`` chooses PIASO's parallel Rust extension when available
        (equal to umap-learn to float32 rounding, with identical per-cell sigma
        and rho), falling back to ``'umap-learn'`` with a warning otherwise.
    n_threads : int, default 0
        Worker threads for both kNN search and Rust fuzzy-graph construction.
        0 uses ``RAYON_NUM_THREADS`` or all available cores for Rust (with
        bit-identical results across thread counts), or leaves thread count
        unset for ``backend='pynndescent'``. With ``backend='pynndescent'``, a
        positive integer is handed to ``NNDescent`` as ``n_jobs``, at most
        numba's ``NUMBA_NUM_THREADS`` (numba refuses more). The same name as
        in ``leiden``, ``runSVD`` and ``runGDR``. New in 1.2.9.
    backend : {'auto', 'deterministic', 'rust', 'exact', 'pynndescent'}, default 'auto'
        kNN search backend. ``'auto'`` chooses ``'deterministic'`` whenever
        PIASO's Rust extension is available and ``metric`` is supported
        (``'euclidean'``, ``'l2'``, ``'cosine'``, ``'sqeuclidean'``), falling
        back to ``'pynndescent'`` with a warning otherwise. ``'deterministic'``
        (alias ``'rust'``) uses PIASO's parallel Rust partitioned IVF-exact +
        barrier-synchronized 2-hop refinement search (automatic exact tiled
        search up to 16,384 cells), giving bit-identical neighbors across any
        thread count with low RAM. ``'exact'`` forces 100% exact kNN search.
        ``'pynndescent'`` selects the legacy approximate search.
    knn_n_clusters : int or None, default None
        Deterministic backend only: coarse Voronoi cluster count (``None`` uses
        ``clamp(round(1.5 * sqrt(N)), 64, 2048)``).
    knn_nprobe : int or None, default None
        Deterministic backend only: number of leaf Voronoi buckets probed per
        cell (``None`` uses 24).
    knn_refine_rounds : int or None, default None
        Deterministic backend only: barrier-synchronized 2-hop refinement
        rounds after IVF (``None`` uses 2; set 0 to disable refinement).
    knn_exact : bool, default False
        Deterministic backend only: force 100% exact kNN even for large N.

    Notes
    -----
    To reproduce graphs built with PIASO 1.2.8 or earlier, pass
    ``backend='pynndescent'`` and ``graph_backend='umap-learn'`` (and a fixed
    ``n_threads`` matching the earlier run's ``NUMBA_NUM_THREADS``).

    On a cytome the graph is stored under names that do not carry the
    modality (``connectivities`` / ``distances`` with ``key_added=None``),
    which ``umap`` and ``runGDR`` read. The modality the graph was built for
    is recorded beside it (metadata ``<connectivities name>_modality``, since
    1.2.9), and replacing a graph built for another modality warns: pass
    ``key_added`` (for example ``'ATAC'``) to keep both.

    Returns
    -------
    dict or None
        For AnnData and the in-memory ndarray / ``cell_mask`` paths, returns a
        dict with 'knn_indices', 'knn_dists', 'connectivities', 'distances'.
        For a **cytome.Dataset** (no ``cell_mask``) returns ``None`` — the graph
        is persisted on the cytome (``connectivities`` / ``distances`` graphs +
        an ``n_neighbors`` metadata entry), and ``piaso.tl.umap`` /
        ``piaso.tl.leiden`` read it back from there. The function is
        self-contained: no value passing required.
    """
    # A store that cannot be written fails here, not after the work.
    from ..utils._cytome_compat import require_writable as _require_writable
    _require_writable(data, "piaso.tl.neighbors")
    # A cytome path is as valid an input as it is for infog / runSVD / runGDR.
    # Without this a pipeline written entirely with a path worked for three
    # calls and then raised "'str' object has no attribute 'obsm'" on the
    # fourth, which reads like the caller passed the wrong type.
    if isinstance(data, str):
        from ._normalization import _open_cytome
        data = _open_cytome(data)

    n_threads = _check_search_choice(backend, graph_backend, n_threads)

    _RUST_METRICS = ('euclidean', 'l2', 'cosine', 'sqeuclidean')
    resolved_backend = backend
    if resolved_backend == 'auto':
        from ._knn_rust import available as _knn_rust_available
        if not _knn_rust_available():
            warnings.warn(
                "piaso.tl.neighbors: Rust kNN extension unavailable; falling back to "
                "backend='pynndescent'.",
                stacklevel=2,
            )
            resolved_backend = 'pynndescent'
        elif metric not in _RUST_METRICS:
            warnings.warn(
                f"piaso.tl.neighbors: metric={metric!r} is not supported by backend='deterministic' "
                f"(supported: {_RUST_METRICS}); falling back to backend='pynndescent'.",
                stacklevel=2,
            )
            resolved_backend = 'pynndescent'
        else:
            resolved_backend = 'deterministic'

    resolved_graph_backend = graph_backend
    if resolved_graph_backend == 'auto':
        from ._umap_rust import available as _umap_rust_available
        if _umap_rust_available():
            resolved_graph_backend = 'rust'
        else:
            warnings.warn(
                "piaso.tl.neighbors: Rust fuzzy-graph extension unavailable; falling back to "
                "graph_backend='umap-learn'.",
                stacklevel=2,
            )
            resolved_graph_backend = 'umap-learn'

    # Accept an in-memory ndarray as ``data`` for masked / per-batch
    # use (e.g. runGDR multi-batch path). When ndarray, no cytome / obsm
    # writeback is attempted — caller gets the knn_result dict only.
    _is_array_input = isinstance(data, np.ndarray)
    if _is_array_input:
        X = data
    elif _is_cytome_dataset(data):
        X = _load_embedding_from_cytome(data, use_rep, modality)
        # Truncate if embedding has more rows than cells (stale metadata)
        true_n = data.n_cells
        if X.shape[0] > true_n:
            X = X[:true_n]
    else:
        X = data.obsm[use_rep]

    # cell_mask: build KNN on masked subset only. Output knn_result has
    # n_masked rows (graph is a (n_masked, n_masked) adjacency). Used by
    # multi-batch GDR's per-batch auto-cluster.
    if cell_mask is not None:
        # a boolean mask or cell indices, as documented (indices used to be cast to bool)
        from ._leiden import _cell_mask_bool
        X = X[_cell_mask_bool(cell_mask, X.shape[0])]

    n_cells = X.shape[0]
    if n_cells < 2:
        raise ValueError(f"piaso.tl.neighbors: a kNN graph needs at least 2 cells, got {n_cells}.")
    # Each cell's list holds the cell itself, so a set of n cells has at most n
    # neighbors per cell. NNDescent asked for more fills the rest with -1, and
    # the graph below then fails with "negative axis 1 index" (a 10-cell batch
    # of runGDR(batch_key=...), for one).
    if n_neighbors > n_cells:
        warnings.warn(
            f"piaso.tl.neighbors: {n_cells} cells, fewer than n_neighbors={n_neighbors}; "
            f"using {n_cells} neighbors (every cell).", stacklevel=2)
        n_neighbors = n_cells

    # kNN search
    if resolved_backend in ('deterministic', 'rust', 'exact'):
        from ._knn_rust import knn_search
        knn_indices, knn_dists = knn_search(
            X,
            n_neighbors=n_neighbors,
            metric=metric,
            random_state=random_state,
            n_threads=n_threads,
            exact=bool(knn_exact or resolved_backend == 'exact'),
            n_clusters=knn_n_clusters,
            nprobe=knn_nprobe,
            refine_rounds=knn_refine_rounds,
        )
    else:
        from pynndescent import NNDescent
        _nn_kw = {}
        if n_threads:
            # At most the threads numba was started with (NUMBA_NUM_THREADS): numba refuses more, and a
            # caller's share of the cores can exceed it (leiden_local's n_threads; a runGDR batch's share of
            # os.cpu_count() where NUMBA_NUM_THREADS is set below the core count).
            import numba
            _nn_kw["n_jobs"] = min(n_threads, int(numba.config.NUMBA_NUM_THREADS))
        index = NNDescent(
            X, n_neighbors=n_neighbors, metric=metric, random_state=random_state, **_nn_kw
        )
        knn_indices, knn_dists = index.neighbor_graph
        # NNDescent can leave -1 where its search found fewer than n_neighbors
        # (a few hundred cells or fewer, or points far apart); an exact search
        # then gives the graph it approximates. Inputs without a -1 are unchanged.
        if (np.asarray(knn_indices) < 0).any():
            from sklearn.neighbors import NearestNeighbors
            nn = NearestNeighbors(n_neighbors=n_neighbors, metric=metric, algorithm="brute").fit(X)
            knn_dists, knn_indices = nn.kneighbors(X)
            knn_indices = knn_indices.astype(np.int64)
            knn_dists = knn_dists.astype(np.float32)

    # Build sparse distance matrix (n_cells x n_cells)
    rows = np.repeat(np.arange(n_cells), n_neighbors)
    cols = knn_indices.ravel()
    dists = knn_dists.ravel()
    distances = csr_matrix(
        coo_matrix((dists, (rows, cols)), shape=(n_cells, n_cells))
    )

    # Fuzzy simplicial set (UMAP connectivities)
    if n_neighbors < 2:
        connectivities = csr_matrix((n_cells, n_cells), dtype=np.float32)
    elif resolved_graph_backend == 'rust':
        from ._umap_rust import fuzzy_graph
        connectivities, _sigmas, _rhos = fuzzy_graph(knn_indices, knn_dists, n_threads=n_threads)
    else:
        from umap.umap_ import fuzzy_simplicial_set
        connectivities, _sigmas, _rhos = fuzzy_simplicial_set(
            X,
            n_neighbors=n_neighbors,
            random_state=random_state,
            metric=metric,
            knn_indices=knn_indices,
            knn_dists=knn_dists,
        )
    connectivities = connectivities.tocsr()

    result = {
        'knn_indices': knn_indices,
        'knn_dists': knn_dists,
        'connectivities': connectivities,
        'distances': distances,
    }

    # Resolve per-variant key names so sweep_cluster jobs writing to a
    # SHARED cytome don't race on hardcoded graph names. Round 12
    # follow-up (2026-05-27): the previous hardcoded 'connectivities'
    # and 'distances' caused concurrent sweep_cluster jobs to overwrite
    # each other's KNN graphs, contaminating downstream Leiden ARI.
    conn_key, dist_key, nn_key = _neighbors_graph_keys(key_added)

    # Store results.
    # When data is a raw ndarray, or cell_mask was set (in which case the
    # graph dimensions are n_masked != n_total and can't be written into
    # a cells-aligned storage), skip the writeback and return knn_result
    # for the caller to consume (the one self-containment exception — the
    # transient per-batch GDR path).
    if _is_array_input or cell_mask is not None:
        return result
    elif _is_cytome_dataset(data):
        # The graph's names do not carry the modality (the un-prefixed default is a
        # tested contract that umap and runGDR read), so a second modality without
        # key_added replaces the first one's graph. Say so when the graph there was
        # recorded as another modality's (recorded since 1.2.9); where the graph is
        # written does not change.
        _mod_key = f"{conn_key}_modality"
        _was = data.metadata.get(_mod_key)
        if _was is not None and str(_was) != str(modality):
            warnings.warn(
                f"piaso.tl.neighbors: the graph '{conn_key}' on this store was built for modality "
                f"{str(_was)!r} and is now replaced by one built for {str(modality)!r}. To keep both, "
                f"pass key_added (for example key_added={str(modality)!r}) and the same name as "
                f"neighbors_key to leiden / umap.", UserWarning, stacklevel=2)
        data.add_graph(conn_key, connectivities, axis='obs', entity_table='cells')
        data.add_graph(dist_key, distances, axis='obs', entity_table='cells')
        # Persist n_neighbors so umap() can reconstruct knn_indices/knn_dists
        # from the distances graph — no separate dense kNN arrays needed. Also
        # persist use_rep so umap() loads the SAME representation the graph was
        # built on (and can warn on mismatch) — symmetry with the AnnData path
        # which reads use_rep from uns['neighbors']['params'].
        data.metadata[nn_key] = int(n_neighbors)
        data.metadata[nn_key.replace('n_neighbors', 'use_rep')] = str(use_rep)
        data.metadata[_mod_key] = str(modality)
        data.flush()
        # Strict / self-contained: results live on the cytome, nothing returned.
        return None
    else:
        # AnnData path (scanpy-compatible format). uns keys can't be None;
        # the un-prefixed default maps to the conventional 'neighbors' uns slot
        # (umap looks for '_neighbors_knn_indices').
        uns_key = key_added if key_added is not None else 'neighbors'

        data.obsp[dist_key] = distances
        data.obsp[conn_key] = connectivities
        data.uns[uns_key] = {
            'connectivities_key': conn_key,
            'distances_key': dist_key,
            'params': {
                'n_neighbors': n_neighbors,
                'method': 'umap',
                'random_state': random_state,
                'metric': metric,
                'use_rep': use_rep,
            },
        }
        data.uns[f'_{uns_key}_knn_indices'] = knn_indices
        data.uns[f'_{uns_key}_knn_dists'] = knn_dists

    return result


# neighbors()' own parameters, read once from the function as defined here: the check of a caller's
# neighbors_kwargs then does not depend on what `neighbors` is bound to later (a wrapper, a test's recorder).
import inspect as _inspect

_NEIGHBORS_PARAMETERS = frozenset(_inspect.signature(neighbors).parameters)
