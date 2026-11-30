import warnings
from ..settings import _resolve_layer_dtype

import pandas as pd
import numpy as np

from typing import Iterable, Union, Optional

from ..utils._cytome_compat import _is_cytome_dataset_obj as _is_cytome_dataset
from ..utils._cytome_compat import open_cytome_sync as _open_cytome
from ._compat import resolve_data_arg as _resolve_data_arg, _UNSET


def _safe_n_cells(ds, modality, layer):
    """Return safe row count for pre-allocating arrays indexed by iter_chunks.

    Compares ``ds.n_cells`` (cells table count) with ``matrix_meta.n_rows``.
    If they differ — e.g. after a SQL DELETE without matrix rebuild — warns
    and returns the larger value so that ``array[indices] = ...`` cannot
    produce an IndexError.

    Returns ``(n_alloc, n_cells)`` where *n_alloc* is the safe allocation
    size and *n_cells* is the true cell count (for output truncation).
    """
    n_cells = ds.n_cells
    matrix_name = f"{modality}_{layer}"
    meta = ds._conn.execute(
        "SELECT n_rows FROM matrix_meta WHERE matrix_name = ?",
        (matrix_name,),
    ).fetchone()
    if meta is not None:
        n_rows = int(meta[0])
        if n_rows != n_cells:
            import warnings
            warnings.warn(
                f"Cytome consistency: cells table has {n_cells} rows but "
                f"matrix '{matrix_name}' has {n_rows} rows. "
                f"Run ds.repair() to fix. "
                f"Allocating {max(n_cells, n_rows)} rows defensively.",
                stacklevel=3,
            )
            return max(n_cells, n_rows), n_cells
    return n_cells, n_cells


def _resolve_gene_names(ds, modality="RNA"):
    """Resolve the display gene-name array for a cytome.

    Delegates to the single source of truth
    (``cytome.modality_feature_table_info``) so the names returned here match
    the names COSG emits (populated symbol-first, else ``gene_id``). A
    hard-coded ``gene_id``-first order would return Ensembl ids while COSG
    returns symbols — the two would never match, and runGDR/score would raise
    "No valid gene sets found" on cellranger cytomes (gene_id != symbol).
    """
    try:
        from cytome import modality_feature_table_info
        feat_tbl, idx_col, name_col = modality_feature_table_info(ds, modality)
        rows = ds._conn.execute(
            f'SELECT "{name_col}" FROM {feat_tbl} ORDER BY {idx_col}'
        ).fetchall()
        vals = np.array([r[0] for r in rows], dtype=object)
        if len(vals) and vals[0] is not None:
            return vals
    except Exception:
        pass
    # Legacy fallback (RNA genes table only).
    gene_cols = ds.genes.columns
    for col in ["gene_id", "gene_name", "symbol"]:
        if col in gene_cols:
            vals = np.array(ds.genes[col])
            if vals[0] is not None:
                return vals
    raise ValueError(f"Cannot find gene name column with non-null values. Available: {gene_cols}")


def _gene_name_alias_map_uncached(ds, modality, var_names):
    """Build ``name -> [row indices]`` including aliases from every candidate id/name
    column, so a gene set in EITHER vocabulary resolves (COSG markers are symbols;
    user-supplied lists may be Ensembl ids). A name that maps to **several** rows
    (duplicate gene symbols — common in cellranger output where ``symbol`` is not
    de-duplicated) resolves to **all** of them (union scoring); a one-time warning is
    emitted so the ambiguity is visible (raw symbols are kept as stored;
    duplicates union-resolve rather than being silently dropped).
    """
    name_to_idx: dict = {}
    for idx, name in enumerate(var_names):
        name_to_idx.setdefault(name, []).append(idx)
    dups = sorted({n for n, v in name_to_idx.items() if len(v) > 1 and n})
    if dups:
        import warnings as _w
        _w.warn(
            f"score/runGDR: {len(dups)} gene symbol(s) are duplicated in modality "
            f"'{modality}' (e.g. {dups[:5]}); each is scored over ALL its features. "
            f"Use the unique id column to disambiguate.", UserWarning, stacklevel=3)
    try:
        # Looked up from the public registry rather than cytome's private
        # _registry_entry: the top-level names are the surface cytome pins in
        # its conformance test, so the 4-tuple shape cannot shift under us.
        from cytome import MODALITY_REGISTRY
        _, feat_tbl, idx_col, candidate_cols = next(
            e for e in MODALITY_REGISTRY if e[0] == modality)
        feat_cols = [c[1] for c in ds._conn.execute(
            f"PRAGMA table_info({feat_tbl})").fetchall()]
        for c in (col for col in candidate_cols if col in feat_cols):
            for ridx, val in ds._conn.execute(
                f'SELECT {idx_col}, "{c}" FROM {feat_tbl} ORDER BY {idx_col}'
            ).fetchall():
                if val is not None and val != "" and val not in name_to_idx:
                    name_to_idx[val] = [ridx]
    except Exception:
        pass
    return name_to_idx




# ============================================================================
# Original infog — COMPLETELY UNCHANGED body from v1.1.0
# ============================================================================
_INFOG_COUNTS_SAMPLE = 10_000



def _gene_name_alias_map(ds, modality, var_names):
    """Cached front for :func:`_gene_name_alias_map_uncached`.

    The map is a property of the dataset, not of whatever subset is being
    scored, but GDR stage 3 scores one batch at a time and so rebuilt it once
    per batch — 0.16 s x 35 batches on a 200k-cell, 35-library dataset, plus a duplicate-symbol warning
    each time. Cached on the Dataset object, so it dies with it and cannot
    outlive a reopened file.
    """
    key = (modality, len(var_names))
    try:
        cache = ds._piaso_alias_cache
    except AttributeError:
        cache = {}
        try:
            ds._piaso_alias_cache = cache
        except Exception:
            # Some datasets forbid attribute assignment; fall back to no cache.
            return _gene_name_alias_map_uncached(ds, modality, var_names)
    if key not in cache:
        cache[key] = _gene_name_alias_map_uncached(ds, modality, var_names)
    return cache[key]


def _sample_stored_values(matrix, n: int = _INFOG_COUNTS_SAMPLE, seed: int = 0):
    """Up to ``n`` stored values from a sparse or dense matrix, without densifying.

    Sparse: samples ``.data`` (the nonzeros), which is what carries the evidence --
    zeros are integers under every normalization. Dense: samples a flat view.
    Uses a local RandomState so it cannot disturb a caller's global seed.
    """
    from scipy import sparse as _sp

    if _sp.issparse(matrix):
        data = matrix.data
    else:
        data = np.asarray(matrix).reshape(-1)
    if data.size == 0:
        return data
    if data.size <= n:
        return np.asarray(data)
    rs = np.random.RandomState(seed)
    return np.asarray(data)[rs.choice(data.size, size=n, replace=False)]


def _check_integer_counts(matrix, *, layer, allow_non_integer, source_desc="adata.X"):
    """Refuse to run INFOG on data that is clearly not raw UMI counts.

    INFOG's dispersion model is defined on counts; handed normalized, scaled or
    log-transformed values it still returns numbers, and the numbers are
    meaningless. That failure is silent, which is why this is an error and not a
    warning -- one of our own benchmarks lost 0.10 ARI to exactly this mistake.

    Only fires when ``layer`` is None: naming a layer is a deliberate act, and a
    user who wrote ``layer='counts'`` has already answered the question.
    """
    if allow_non_integer or layer is not None:
        return
    vals = _sample_stored_values(matrix)
    if vals.size == 0 or np.issubdtype(vals.dtype, np.integer):
        return
    finite = vals[np.isfinite(vals)]
    if finite.size == 0 or np.allclose(finite, np.round(finite)):
        return
    bad = finite[finite != np.round(finite)][:3]
    raise ValueError(
        f"infog: {source_desc} has non-integer values "
        f"(e.g. {', '.join(f'{v:.4g}' for v in bad)}), so it is not raw UMI counts. "
        f"INFOG models count dispersion; on normalized, log-transformed or scaled "
        f"values it returns numbers that look fine and mean nothing.\n"
        f"Point it at the counts instead:\n"
        f"  infog(adata, layer='counts')      # raw counts kept in a layer\n"
        f"  infog(adata.raw.to_adata())       # raw counts kept in .raw\n"
        f"  infog(adata, layer='raw')         # whatever your raw layer is named\n"
        f"(in runGDR: infog_layer='counts')\n"
        f"If the data genuinely has no integer counts -- Smart-seq2 TPM/FPKM, "
        f"imputed or already-corrected matrices -- pass allow_non_integer=True to "
        f"run anyway, and read the HVGs with that in mind."
    )



def _f32_lossless(arr):
    """The array as float32 if every value round-trips exactly, else None.

    The scoring kernel forms its products and accumulates in float64 either way,
    so an f32 call whose values are exactly representable is bit-identical to
    the f64 call — it just moves half the bytes, and the control side is the
    dominant traffic in the scatter loop. Cytome layers are stored float32, so
    this is the normal case there and the ``astype(float64)`` it replaces was
    upcasting data that never had the precision.

    Returns None rather than rounding: a float64 AnnData whose values do not fit
    f32 keeps the f64 path and its exact previous results.
    """
    a = np.asarray(arr)
    if a.dtype == np.float32:
        return a
    if a.dtype != np.float64:
        return None
    small = a.astype(np.float32)
    return small if np.array_equal(small.astype(np.float64), a) else None


def _fused_matmul_reduce_dispatch(fmr, fmr_f32, a_data, b_data):
    """Pick the f32 entry point when both value arrays fit it exactly.

    Returns ``(callable, a_values, b_values)``. Falls back to the f64 entry
    point when the extension predates the f32 twin, so a stale build keeps
    working (more slowly) instead of raising deep inside a scoring run.
    """
    if fmr_f32 is not None:
        a32, b32 = _f32_lossless(a_data), _f32_lossless(b_data)
        if a32 is not None and b32 is not None:
            return fmr_f32, a32, b32
    return (fmr,
            np.asarray(a_data).astype(np.float64, copy=False),
            np.asarray(b_data).astype(np.float64, copy=False))

_SCORE_TILE_MIN, _SCORE_TILE_MAX = 16, 128
_SCORE_CHUNK_MIN, _SCORE_CHUNK_MAX = 1024, 32768


def _kernel_tile_rows(n_rows: int, n_threads: int) -> int:
    """Rows per tile INSIDE the fused kernel — its unit of parallel work.

    The streaming path used to pass the whole chunk here, which produced
    exactly one tile: every thread but one idled, whatever ``max_workers``
    said. That is why stage 3 measured the same at 8 and at 40 threads.

    Measured on a 200k-cell, 35-library dataset (910 sets, 20 threads,
    1,024-row calls): 1,024 rows per
    tile 11.17 s, 256 4.23 s, 128 2.69 s, 64 2.53 s, 32 2.53 s. The results are
    bit-identical across tile sizes — the tile only decides how the rows are
    handed out.

    A wider grid (6 tile sizes x 4 thread counts x 3 call sizes x 2 set counts)
    then showed a floor of 32 is too high: at 256 rows it leaves 8 tiles for
    20-40 threads and costs +22% to +32% against tile 16, which is best or
    tied-best in 20 of the 24 cells measured. Hence 16, and rows // (4*threads)
    rather than // 2. The floor also bounds allocation churn: the kernel's
    accumulator is allocated per TASK, not per thread.
    """
    if n_rows <= 0:
        return 1
    tile = n_rows // max(1, int(n_threads) * 4)
    return int(max(_SCORE_TILE_MIN, min(_SCORE_TILE_MAX, max(1, tile))))


#: Pass 1 reads and accumulates at this fixed block size, regardless of the
#: pass-2 scoring chunk. Per-feature float64 sums are accumulated per block,
#: so the block size sets their summation order; fixing it makes
#: ``score_chunk_size`` / ``max_score_chunk_bytes`` genuinely output-neutral
#: -- any future re-cost of the scoring chunk is free. 4,096 sits on the flat
#: part of the pass-1 throughput curve. Changing THIS constant is an
#: output-affecting act and needs a release note.
_PASS1_BLOCK_ROWS = 4096


def _score_chunk_rows(nnz_per_cell: float, n_sets: int, budget_bytes: int) -> int:
    """Rows per scoring call, sized from a memory budget rather than fixed.

    Two things scale with the row count: the chunk the kernel receives
    (``nnz_per_cell`` values as float64 plus int32 indices, so 12 bytes per
    nonzero) and the output block (``n_sets`` float64 per row). A fixed row
    count gets the memory wrong in one direction or the other as soon as either
    changes, which is why this is derived.

    Secondary to :func:`_kernel_tile_rows`: with the tile fixed, going from
    1,024 to 16,384 rows per call is worth about 1.2x on a 200k-cell,
    35-library dataset, not the 5x it
    was worth beforehand.

    Output-neutral: pass 1 accumulates its per-feature sums at the fixed
    internal block (``_PASS1_BLOCK_ROWS``), so this value only decides how
    many rows each pass-2 kernel call receives -- per-row scores are
    independent, and the float64 summation order of the stats never moves
    with it. (Before the decoupling, this same value blocked pass 1's sums
    and changing it perturbed scores by up to 8.2e-2 in the worst case.)
    """
    # 8 bytes per nonzero: float32 values + int32 indices. It used to be 12,
    # because the kernel took f64 and Python upcast every chunk on the way in;
    # the f32 entry point removed that copy, so the same budget now buys ~1.5x
    # the rows. The output block is n_sets float64 per row.
    per_row = max(1.0, float(nnz_per_cell) * 12.0 + float(n_sets) * 8.0)
    rows = int(max(1, int(budget_bytes)) // per_row)
    return int(max(_SCORE_CHUNK_MIN, min(_SCORE_CHUNK_MAX, max(1, rows))))

def _infog_original(
    adata,
    copy: bool = False,
    inplace: bool = False,
    n_top_genes: int = 3000,
    key_added: str = 'infog',
    key_added_highly_variable_gene: str = 'highly_variable',
    trim: bool = True,
    verbosity: int = 1,
    layer: Optional[str] = None,
    allow_non_integer: bool = False,
):
    """
    Performs INFOG normalization of single-cell RNA sequencing data based on "biological information".

    This function outputs the selected highly variable genes and normalized gene expression values based on the raw UMI counts.

    Parameters
    ----------
    adata : AnnData
        An AnnData object.
    copy : bool, optional, default=False
        If True, returns a new AnnData object with the normalized data instead of modifying `adata` in place.
    inplace : bool, optional, default=False
        If True, the normalized data is stored in `adata.X` rather than in `adata.layers[key_added]`.
    n_top_genes : int, optional, default=3000
        The number of top highly variable genes to select.
    key_added : str, optional, default='infog'
        The key under which the normalized gene expression matrix is stored in `adata.layers`.
    key_added_highly_variable_gene : str, optional, default='highly_variable'
        The key under which the selection of highly variable genes is stored in `adata.var`.
    trim : bool, optional, default=True
        If True, trim the normalized gene expression values.
    verbosity : int, optional, default=1
        Controls the level of logging and output messages.
    layer : str, optional, default=None
        Specifies which layer of `adata` to use for INFOG normalization. If None, `adata.X` is used. Note: the raw UMIs counts should be used.

    Returns
    -------
    If `copy` is True, returns a modified AnnData object with the normalized expression matrix. 
    Otherwise, modifies `adata` in place.
    The normalized gene expression values will be saved in `adata.X` if `inplace` is True, or in `adata.layers`
    with the key `key_added` by default if `inplace` is False.

    Example
    -------
    >>> import piaso
    >>> adata = piaso.tl.infog(
    ...     adata, n_top_genes=3000, key_added="infog",
    ...     trim=True, layer="raw"
    ... )
    >>> 
    >>> # Access the normalized data
    >>> adata.layers['infog']
    >>> # Access the highly variable genes
    >>> adata.var['highly_variable']
    """
    
    if layer and layer not in adata.layers:
        raise ValueError(f"{layer} not found in adata.layers.")
    
    adata = adata.copy() if copy else adata
    
    ### To get the gene expression matrix
    counts = adata.layers[layer] if layer else adata.X
    
    ### Ensure counts is in csr sparse format
    if not sparse.issparse(counts):
        counts = sparse.csr_matrix(counts)

    ### Raise an error if any negative values are found in counts
    _check_finite_counts(counts.data, "infog")
    if counts.data.size > 0 and counts.data.min() < 0:
        raise ValueError("Input counts contain negative values, which is not allowed.")

    ### Refuse normalized/scaled input outright -- see _check_integer_counts
    _check_integer_counts(counts, layer=layer, allow_non_integer=allow_non_integer)

    ### Compute cell and gene depths
    cell_depth = np.array(counts.sum(axis=1)).ravel()
    gene_depth = np.array(counts.sum(axis=0)).ravel()
    
    
    
    counts_sum = counts.sum()
    scale = np.median(cell_depth)
    
    
    ### should use this one, especially for downsampling experiment, only this one works, the sequencing baises are corrected, partially because only this transformation is linear
    ### Instead of using sparse.diags, use element-wise multiplication with broadcasting.
    # Fused INFOG formula — eliminates intermediate sparse matrices for lower RAM.
    # Derivation: result[i,j] = sqrt(counts[i,j] * (scale/cd[i]) * counts[i,j] * (cs/cd[i]) * (1/gd[j]))
    #           = counts[i,j] * sqrt(scale * cs / gd[j]) / cd[i]
    # This fuses 3 sparse operations into 1 copy + in-place modify (peak ~2x vs ~4x).
    with np.errstate(divide='ignore', invalid='ignore'):
        inv_gene_depth = 1.0 / gene_depth
    inv_gene_depth[~np.isfinite(inv_gene_depth)] = 0.0

    # Precompute per-gene and per-cell factors (1D arrays, negligible memory)
    per_gene = np.sqrt(scale * counts_sum * inv_gene_depth)   # (n_genes,)
    per_cell = 1.0 / cell_depth                               # (n_cells,)
    per_cell[~np.isfinite(per_cell)] = 0.0

    # Single sparse copy, then in-place scaling via CSR structure
    normalized = counts.copy().tocsr()
    # Vectorized in-place: scale each nonzero by per_cell[row] * per_gene[col]
    row_factor = np.repeat(per_cell, np.diff(normalized.indptr))
    normalized.data = normalized.data.astype(np.float64)
    normalized.data *= row_factor * per_gene[normalized.indices]


    
    if trim:
        threshold = np.sqrt(counts.shape[0])
        normalized.data[normalized.data > threshold] = threshold
        
    

    ### Calculate the variance BEFORE storing (avoids in-place squaring corrupting the layer)
    mean = np.array(normalized.mean(axis=0)).ravel()
    # Compute mean-of-squares without modifying normalized in-place
    sq_data = normalized.data ** 2
    sq = sparse.csr_matrix((sq_data, normalized.indices, normalized.indptr),
                           shape=normalized.shape)
    mean_sq = np.array(sq.mean(axis=0)).ravel()
    del sq, sq_data

    residual_var_orig_b = mean_sq - mean**2

    # Save the normalized data (no extra copy — normalized is already standalone)
    if inplace:
        adata.X = normalized
    else:
        adata.layers[key_added] = normalized
    adata.var[key_added + '_var'] = residual_var_orig_b
    
    
    ### Feature selection    
    if n_top_genes > adata.n_vars:
        import warnings as _warnings
        _warnings.warn(
            f"infog: n_top_genes={n_top_genes} exceeds the {adata.n_vars} "
            f"features present; using all of them.",
            UserWarning, stacklevel=2)
    pos_gene=_select_top_n(adata.var[key_added+'_var'],n_top_genes)
    tmp=np.repeat(False,adata.n_vars)
    tmp[pos_gene]=True
    ### Change 'highly_variable_'+key_added to 'highly_variable', let's use it by default
    adata.var[key_added_highly_variable_gene]=tmp
    
    if verbosity > 0:
        if inplace:
            print(f'The normalized data is saved in `adata.X`.')
        else:
            print(f'The normalized data is saved as `{key_added}` in `adata.layers`.')
        print(f'The highly variable genes are saved as `{key_added_highly_variable_gene}` in `adata.var`.')
        print('Finished INFOG normalization.')
         
    ### Return the result
    return adata if copy else None


# ============================================================================
# Per-modality params cache — read with legacy fall-through
# ============================================================================
def _read_modality_params(ds, key_base: str, modality: str):
    """Read per-modality cached params from ``ds.metadata``.

    Tries ``f'{modality}_{key_base}'`` first (the new namespaced key),
    falls back to the unprefixed legacy key (e.g. ``infog_params``) with
    a one-time DeprecationWarning. Returns ``None`` if neither key
    exists.

    The two-key write at the producer side (``piaso.tl.infog`` etc.)
    keeps the legacy alias populated for backward compat; this helper
    is the canonical reader.
    """
    new_key = f"{modality}_{key_base}"
    new_val = ds.metadata.get(new_key)
    if new_val is not None:
        return new_val
    legacy = ds.metadata.get(key_base)
    if legacy is not None:
        import warnings as _warnings
        _warnings.warn(
            f"cytome metadata uses legacy key '{key_base}' for {modality} — "
            f"using as '{new_key}'. To refresh, recompute with "
            f"piaso.tl.infog(ds, modality='{modality}') or analogous tool.",
            DeprecationWarning, stacklevel=2,
        )
        return legacy
    return None


# ============================================================================
# INFOG chunk normalization helper (pure function)
# ============================================================================
def _normalize_chunk_infog(chunk, cell_depth_chunk, inv_gene_depth, scale,
                           counts_sum, threshold):
    """Apply INFOG normalization to a sparse chunk. Pure function, no side effects.

    Parameters
    ----------
    chunk : scipy.sparse.csr_matrix (batch_size x n_genes)
    cell_depth_chunk : np.ndarray (batch_size,) — per-cell total counts for these rows
    inv_gene_depth : np.ndarray (n_genes,) — 1/gene_depth (0 where gene_depth==0)
    scale : float — median(cell_depth)
    counts_sum : float — total counts
    threshold : float or None — sqrt(n_cells) for trimming

    Returns
    -------
    normalized : csr_matrix — same shape, same sparsity pattern
    """
    cd = cell_depth_chunk[:, None]
    normalized = chunk.multiply(scale / cd)
    info_factor = chunk.multiply(counts_sum / cd).multiply(inv_gene_depth)
    normalized = normalized.multiply(info_factor)
    normalized.data = np.sqrt(normalized.data)
    if threshold is not None:
        normalized.data[normalized.data > threshold] = threshold
    return normalized


# ============================================================================
# Streaming INFOG — works with cytome on-disk and AnnData in-memory chunks
# ============================================================================
def _get_infog_chunk_iterator(source, batch_size, layer=None, modality="RNA",
                              cell_mask=None):
    """Return (n_cells, n_genes, chunk_iterator_factory).

    chunk_iterator_factory() yields (csr_chunk, row_indices) pairs.

    ``n_genes`` is read from the matrix_meta row for ``{modality}_{layer}``
    so non-RNA modalities (GA / ATAC / tiles) get the correct feature
    count (cytome's ``ds.n_genes`` is hardcoded to the RNA gene table).
    """
    from ..utils._cytome_compat import (is_cytome_input as _is_cyt,
                                        require_row_major)
    if _is_cyt(source):
        require_row_major(
            source, modality, layer or "counts", "INFOG's chunk reader",
            "INFOG is a gene-expression normalisation; on peaks or tiles use "
            "TF-IDF, which runSVD(auto_tfidf=True) applies while reading "
            "either layout.")
    def _n_features_for_matrix(_ds, _modality, _layer):
        matrix_name = f"{_modality}_{_layer}"
        row = _ds._conn.execute(
            "SELECT n_cols FROM matrix_meta WHERE matrix_name = ?",
            (matrix_name,),
        ).fetchone()
        if row is None:
            _present = [r[0] for r in _ds._conn.execute(
                'SELECT matrix_name FROM matrix_meta').fetchall()]
            _hint = ""
            if _layer == "counts" and f"{_modality}_data" in _present:
                # cytome >= 0.3.0 refuses to name a non-integer matrix
                # `counts`, so its absence here is deliberate and informative
                _hint = (
                    f"\n{_modality}_data is present, which is how cytome >= 0.3.0 "
                    f"stores an adata.X that was not integer counts. INFOG "
                    f"models count dispersion, so it needs the raw counts: "
                    f"re-convert with counts_layer= pointing at the layer that "
                    f"holds them. If this matrix really is what you want to "
                    f"normalise, pass layer='data' and read the result with "
                    f"that in mind.")
            raise ValueError(
                f"piaso.tl.infog: matrix {matrix_name!r} not found in cytome. "
                f"Available matrices: {_present}{_hint}"
            )
        return int(row[0])

    if isinstance(source, str):
        ds = _open_cytome(source)
        _layer = layer or "counts"
        n_alloc, _n_true = _safe_n_cells(ds, modality, _layer)
        n_genes = _n_features_for_matrix(ds, modality, _layer)
        _keep = (None if cell_mask is None
                 else np.flatnonzero(np.asarray(cell_mask, dtype=bool)))

        def factory():
            return ds.iter_chunks(modality=modality, layer=_layer,
                                  cell_mask=_keep, batch_size=batch_size)
        return n_alloc, n_genes, factory, ds
    elif _is_cytome_dataset(source):
        _layer = layer or "counts"
        n_alloc, _n_true = _safe_n_cells(source, modality, _layer)
        n_genes = _n_features_for_matrix(source, modality, _layer)
        _keep = (None if cell_mask is None
                 else np.flatnonzero(np.asarray(cell_mask, dtype=bool)))

        def factory():
            return source.iter_chunks(modality=modality, layer=_layer,
                                      cell_mask=_keep, batch_size=batch_size)
        return n_alloc, n_genes, factory, source
    else:
        # AnnData
        from anndata import AnnData
        X = source.layers[layer] if layer else source.X
        if not sparse.issparse(X):
            X = sparse.csr_matrix(X)
        n_cells, n_genes = X.shape
        _keepa = (None if cell_mask is None
                  else np.asarray(cell_mask, dtype=bool))

        def factory():
            for i in range(0, n_cells, batch_size):
                end = min(i + batch_size, n_cells)
                chunk = X[i:end]
                if not sparse.issparse(chunk):
                    chunk = sparse.csr_matrix(chunk)
                idx = np.arange(i, end)
                if _keepa is not None:
                    sel = _keepa[idx]
                    if not sel.any():
                        continue
                    chunk, idx = chunk[sel], idx[sel]
                yield chunk, idx
        return n_cells, n_genes, factory, None


def _infog_streaming(
    source,
    n_top_genes: int = 3000,
    trim: bool = True,
    batch_size: int = 1024,
    key_added: str = 'infog',
    key_added_highly_variable_gene: str = 'highly_variable',
    layer: Optional[str] = None,
    verbosity: int = 0,
    copy: bool = False,
    inplace: bool = False,
    save_layer: bool = False,
    dtype: Optional[str] = None,
    modality: str = "RNA",
    cell_mask=None,
    write: bool = True,
    allow_non_integer: bool = False,
):
    """
    Streaming INFOG normalization. Works with cytome (on-disk) and AnnData (in-memory chunks).

    Two-pass algorithm:
      Pass 1: Compute cell_depth, gene_depth, counts_sum, scale
      Pass 2: Normalize, accumulate variance, write output

    Returns
    -------
    dict with keys: 'gene_var', 'hvg_mask', 'hvg_indices', 'scale', 'counts_sum',
                    'cell_depth', 'n_cells', 'n_genes'
    Side effects: writes normalized data to source (adata.layers or cytome layer).
    """
    from anndata import AnnData

    is_adata = isinstance(source, AnnData)
    is_cytome = isinstance(source, str) or _is_cytome_dataset(source)

    if is_adata:
        adata = source.copy() if copy else source

    n_cells, n_genes, chunk_factory, ds_obj = _get_infog_chunk_iterator(
        source, batch_size, layer=layer, modality=modality,
        cell_mask=cell_mask,
    )

    # cell_depth stays FULL length and indexed globally, because the chunk
    # normalizer looks up cell_depth[global_row_index]. Every statistic
    # below, though, must be over the SELECTED cells only -- dividing by the
    # dataset's n_cells when scoring one batch would scale the means and
    # variances by the batch fraction and pick the wrong HVGs.
    _n_eff = int(n_cells if cell_mask is None
                 else np.count_nonzero(np.asarray(cell_mask)))
    if _n_eff == 0:
        raise ValueError("infog: cell_mask selects no cells.")

    # ---- Pass 1: Collect global statistics ----
    cell_depth = np.zeros(n_cells, dtype=np.float64)
    gene_depth = np.zeros(n_genes, dtype=np.float64)
    counts_sum = 0.0

    _counts_checked = False
    for chunk, indices in chunk_factory():
        _check_finite_counts(chunk.data if sparse.issparse(chunk) else np.asarray(chunk), "infog")
        if not _counts_checked:
            _check_integer_counts(
                chunk, layer=layer, allow_non_integer=allow_non_integer,
                source_desc=("this cytome's count matrix" if is_cytome
                             else "adata.X"),
            )
            _counts_checked = True
        cell_depth[indices] = np.array(chunk.sum(axis=1)).ravel()
        gene_depth += np.array(chunk.sum(axis=0)).ravel()
        counts_sum += chunk.sum()

    scale = np.median(cell_depth if cell_mask is None
                      else cell_depth[np.asarray(cell_mask, dtype=bool)])
    with np.errstate(divide='ignore', invalid='ignore'):
        inv_gene_depth = 1.0 / gene_depth
    inv_gene_depth[~np.isfinite(inv_gene_depth)] = 0.0

    threshold = np.sqrt(_n_eff) if trim else None

    # ---- Pass 2: Normalize on-the-fly, accumulate variance ----
    gene_sum = np.zeros(n_genes, dtype=np.float64)
    gene_sum_sq = np.zeros(n_genes, dtype=np.float64)

    if is_adata:
        output_chunks = []

    if is_cytome:
        ds = ds_obj if ds_obj is not None else _open_cytome(source)

    for chunk, indices in chunk_factory():
        normalized = _normalize_chunk_infog(
            chunk, cell_depth[indices], inv_gene_depth,
            scale, counts_sum, threshold,
        )

        # Accumulate for per-gene variance
        gene_sum += np.array(normalized.sum(axis=0)).ravel()
        sq = normalized.copy()
        sq.data **= 2
        gene_sum_sq += np.array(sq.sum(axis=0)).ravel()

        # For AnnData: collect output chunks (in-memory, fast)
        if is_adata:
            output_chunks.append(normalized)
        # For cytome: NO write — INFOG layer is NOT materialized on disk

    # Compute variance and HVG
    gene_mean = gene_sum / _n_eff
    gene_var = gene_sum_sq / _n_eff - gene_mean ** 2

    # Select top n HVG by variance: the in-memory path's rule, ties in gene order
    hvg_indices = np.sort(_select_top_n(gene_var, n_top_genes))
    hvg_mask = np.zeros(n_genes, dtype=bool)
    hvg_mask[hvg_indices] = True

    # Write output
    if is_adata:
        full_normalized = sparse.vstack(output_chunks, format='csr')
        if inplace:
            adata.X = full_normalized
        else:
            adata.layers[key_added] = full_normalized
        adata.var[key_added + '_var'] = gene_var
        adata.var[key_added_highly_variable_gene] = hvg_mask

        if verbosity > 0:
            if inplace:
                print(f'The normalized data is saved in `adata.X`.')
            else:
                print(f'The normalized data is saved as `{key_added}` in `adata.layers`.')
            print(f'The highly variable genes are saved as `{key_added_highly_variable_gene}` in `adata.var`.')
            print('Finished INFOG normalization (streaming).')

    elif is_cytome:
        # write=False is what per-batch INFOG needs: 35 batches each writing
        # `highly_variable` and `{modality}_infog_params` into one shared
        # cytome would clobber each other, and race under stage1_workers>1.
        # The caller gets the same values back in the returned dict instead.
        if write:
            # Write HVG boolean + variance to the correct feature table for the
            # modality (RNA→genes, GA→GA_genes, ATAC→peaks, tiles→tiles). Use
            # ds.features(modality), NOT getattr(ds, name): for 'tiles'/'GA' the
            # modality name collides with / differs from the table name, so attribute
            # access returns a Modality (no __setitem__). ds.features() returns the
            # writable EntityTable uniformly.
            _entity = ds.features(modality)
            _entity[key_added_highly_variable_gene] = hvg_mask
            _entity[key_added + '_var'] = gene_var.astype(np.float32)

            # Save INFOG normalization parameters to metadata (for on-the-fly
            # reconstruction). Namespaced by modality so e.g. an RNA-infog run and a
            # GA-infog run can coexist on the same cytome. NOTE: the un-prefixed legacy
            # 'infog_params' alias is no longer written (it was RNA-only but is
            # modality-blind on read); readers use '{modality}_infog_params' and fall
            # back to a residual legacy key only under a feature-count guard.
            _infog_params_payload = {
                'cell_depth': cell_depth,
                'inv_gene_depth': inv_gene_depth,
                'scale': float(scale),
                'counts_sum': float(counts_sum),
                'threshold': float(threshold) if threshold is not None else None,
                'n_top_genes': int(n_top_genes),
            }
            ds.metadata[f'{modality}_infog_params'] = _infog_params_payload

            # Optionally write full INFOG layer to cytome (non-lazy mode)
            if save_layer:
                matrix_name = f"{modality}_{key_added}"
                writer = ds.create_layer_writer(
                    matrix_name, n_rows=n_cells, n_cols=n_genes,
                    dtype=_resolve_layer_dtype(dtype),
                )
                for chunk, indices in chunk_factory():
                    normed = _normalize_chunk_infog(
                        chunk, cell_depth[indices], inv_gene_depth,
                        scale, counts_sum, threshold,
                    )
                    writer.write_chunk(normed, row_offset=int(indices[0]))
                writer.finalize()

            ds.flush()

            if verbosity > 0:
                if save_layer:
                    print(f'Full INFOG layer written to cytome as `{key_added}`.')
                else:
                    print(f'INFOG params saved to cytome metadata (lazy, no full '
                          f'layer written). Nothing reads those params yet, so a '
                          f'later call asking for layer="{key_added}" will not '
                          f'find it: pass save_layer=True if you need the layer '
                          f'materialised (e.g. before runSVD).')
                print(f'The highly variable genes are saved as `{key_added_highly_variable_gene}` in gene metadata.')
                print('Finished INFOG normalization (streaming, cytome).')

        # Build infog_params dict for downstream use
    infog_params = {
        'cell_depth': cell_depth,
        'inv_gene_depth': inv_gene_depth,
        'scale': scale,
        'counts_sum': counts_sum,
        'threshold': threshold,
    }

    result = {
        'gene_var': gene_var,
        'hvg_mask': hvg_mask,
        'hvg_indices': hvg_indices,
        'scale': scale,
        'counts_sum': counts_sum,
        'cell_depth': cell_depth,
        'n_cells': n_cells,
        'n_genes': n_genes,
        'infog_params': infog_params,
    }

    if is_adata:
        return adata if copy else result
    return result


# ============================================================================
# Public dispatcher
# ============================================================================
def infog(
    data=_UNSET,
    copy: bool = False,
    inplace: bool = False,
    n_top_genes: int = 3000,
    key_added: str = 'infog',
    key_added_highly_variable_gene: str = 'highly_variable',
    trim: bool = True,
    verbosity: int = 1,
    layer: Optional[str] = None,
    # NEW parameters for streaming:
    streaming: bool = False,
    batch_size: int = 1024,
    save_layer: bool = False,
    dtype: Optional[str] = None,
    modality: str = "RNA",
    return_info: bool = False,
    allow_non_integer: bool = False,
    # ---- deprecated aliases (back-compat) ----
    source=_UNSET,
    adata=_UNSET,
):
    """
    INFOG normalization of single-cell RNA sequencing data.

    Supports three modes:
    - infog(adata) — standard in-memory (existing behavior, unchanged)
    - infog(adata, streaming=True) — streaming from in-memory AnnData chunks
    - infog("path.cytome") — streaming from on-disk cytome dataset
    - infog(cytome_dataset) — streaming from already-opened cytome object

    Parameters
    ----------
    source : AnnData, CytomeDataset, or str
        AnnData object, cytome Dataset object, or path to .cytome file.
    modality : str, default 'RNA'
        Cytome modality to read. Only meaningful when ``source`` is a cytome
        path or Dataset; ignored for AnnData inputs. Use 'GA' to compute
        INFOG on gene-activity matrices (e.g. after
        ``piaso.tl.inferGeneActivity``). The math is modality-agnostic;
        passing 'ATAC' / 'tiles' is technically supported but biologically
        unusual.
    streaming : bool, default=False
        If True and source is AnnData, use streaming mode. Ignored if source is str
        or CytomeDataset (these always use streaming).
    batch_size : int, default=1024
        Number of cells per chunk in streaming mode. Ignored in standard mode.
    save_layer : bool, default=False
        If True and source is cytome, write the full INFOG-normalized matrix to the
        cytome file (layer ``key_added``). Default (False) is lazy mode: only
        normalization parameters are saved, and normalization is applied on-the-fly
        during downstream operations like SVD.
    allow_non_integer : bool, default False
        By default INFOG refuses input whose values are not integers, because
        its dispersion model is defined on raw UMI counts and silently returns
        meaningless numbers on normalized, log-transformed or scaled data. Set
        True to run anyway -- appropriate for Smart-seq2 TPM/FPKM, imputed or
        already-corrected matrices. Ignored when ``layer``/``infog_layer`` is
        given, since naming a layer already answers the question.
    [all other parameters unchanged from original infog()]
    
    data : AnnData, CytomeDataset or str
        The data: an AnnData, an open cytome, or a path to one. The preferred
        name for ``source``.
    copy : bool, default False
        AnnData: return a normalised copy instead of editing in place.
    inplace : bool, default False
        AnnData: store the normalised matrix in ``adata.X`` rather than in
        ``adata.layers[key_added]``.
    n_top_genes : int, default 3000
        Number of highly variable genes to select.
    key_added : str, default 'infog'
        Name of the normalised layer.
    key_added_highly_variable_gene : str, default 'highly_variable'
        Name of the boolean gene-selection column.
    trim : bool, default True
        Trim extreme normalised values, as INFOG does by default.
    verbosity : int, default 1
        ``0`` is silent.
    layer : str, optional
        AnnData: the layer holding raw counts; ``None`` is ``adata.X``.
    dtype : str, optional
        Storage dtype of the normalised layer; ``None`` keeps the package
        default (``float32``).
    return_info : bool, default False
        Also return a dict with the normalisation parameters and the selected
        gene indices, so a caller can normalise more data the same way.
    

    Other Parameters
    ----------------
    source, adata
        Deprecated aliases for ``data``; passing either warns.
    """
    # A store that cannot be written fails here, not after the work.
    from ..utils._cytome_compat import require_writable as _require_writable
    _require_writable(data, "piaso.tl.infog")
    data = _resolve_data_arg(data, 'infog', source=source, adata=adata)
    is_cytome = isinstance(data, str) or _is_cytome_dataset(data)
    if is_cytome:
        _warn_already_infog(data, modality)

    if is_cytome or streaming:
        result = _infog_streaming(
            data, n_top_genes=n_top_genes, trim=trim,
            batch_size=batch_size, key_added=key_added,
            key_added_highly_variable_gene=key_added_highly_variable_gene,
            layer=layer, verbosity=verbosity, copy=copy, inplace=inplace,
            save_layer=save_layer, dtype=dtype, modality=modality,
            allow_non_integer=allow_non_integer,
        )
        # AnnData + copy=True returns the new normalized AnnData; otherwise the
        # results live in ds.metadata / ds.genes (cytome) or adata (in-place),
        # so return None by default (consistent with importFragments/selectPeaks/
        # runSVD). Pass return_info=True to get the params dict back.
        if copy and not is_cytome:
            return result
        return result if return_info else None
    else:
        out = _infog_original(
            data, copy=copy, inplace=inplace,
            n_top_genes=n_top_genes, key_added=key_added,
            key_added_highly_variable_gene=key_added_highly_variable_gene,
            trim=trim, verbosity=verbosity, layer=layer,
            allow_non_integer=allow_non_integer,
        )
        # _infog_original already returns adata-if-copy-else-None; honor return_info
        # only when it produced a result dict (it doesn't today, so this is a no-op).
        return out


def _warn_already_infog(data, modality):
    """A store's matrix that is INFOG-normalized already (the gene activity of
    ``inferGeneActivity(method='pool')`` records it): say so before it is normalized again."""
    try:
        if _is_cytome_dataset(data):
            done = data.metadata.get(f"{modality}_normalization")
        else:
            import cytome
            ds = cytome.open(str(data), mode="r")
            try:
                done = ds.metadata.get(f"{modality}_normalization")
            finally:
                ds.close()
    except Exception:
        return
    if done == "infog":
        warnings.warn(
            f"piaso.tl.infog: {modality}_counts of this store is already normalized by INFOG (the gene "
            f"activity of inferGeneActivity(method='pool')); normalizing it again changes its values. "
            f"Score it as it is, e.g. piaso.tl.kamon(..., modality={modality!r}, score_layer=None).",
            stacklevel=3)


def _select_top_n(scores, n_top):
    """Indices of the ``n_top`` largest scores, largest first; equal scores in feature order.

    The one rule of both INFOG paths. The in-memory path took scanpy's
    argpartition and the streaming path a reversed argsort, and the two
    ordered equal scores differently: once ``n_top_genes`` reaches into the
    genes of equal (often zero) variance, 22 of 300 selected genes differed on
    a toy. Without ties the selection is the same as either's. Asking for more
    than there are takes them all (a targeted panel has a few hundred genes).
    """
    s = np.asarray(scores, dtype=np.float64)
    n_top = int(min(n_top, s.shape[0]))
    order = np.lexsort((np.arange(s.shape[0]), -s))
    return order[:n_top]


def _check_finite_counts(values, what):
    """Refuse NaN or infinite counts: one makes every INFOG value NaN.

    A NaN count propagates through the cell and gene depths into the whole
    normalised layer, and the variance ranking then selects a single gene, all
    without a word. score() already rejects non-finite input; INFOG now does too.
    """
    v = np.asarray(values)
    if v.size and np.issubdtype(v.dtype, np.floating) and not np.all(np.isfinite(v)):
        n_bad = int((~np.isfinite(v)).sum())
        raise ValueError(
            f"{what}: the counts contain {n_bad} NaN or infinite value(s); they would make every "
            f"normalised value NaN. Clean the matrix (e.g. np.nan_to_num) first.")

### Refer to scDRS for _get_p_from_empi_null function
def _get_p_from_empi_null(
    v_t,
    v_t_null
):
    r"""
    Compute p-value from empirical null
    For score T and a set of null score T_1,...T_N, the p-value is

        p= [1 + \Sigma_{i=1}^N 1_{ (T_i \geq T) }] / (1+N)

    If T, T_1, ..., T_N are i.i.d. variables following a null distritbuion,
    then p is super-uniform.

    The naive algorithm is N^2. Here we provide an O(N log N) algorithm to
    compute the p-value for each of the N elements in v_t

    Args
    ----
    v_t : np.ndarray
        Observed score of shape (M,).
    v_t_null : np.ndarray
        Null scores of shape (N,).
        
    Returns
    -------
    v_p: : np.ndarray
        P-value for each element in v_t of shape (M,).
    """

    v_t = np.array(v_t)
    v_t_null = np.array(v_t_null)

    v_t_null = np.sort(v_t_null)
    v_pos = np.searchsorted(v_t_null, v_t, side="left")
    v_p = (v_t_null.shape[0] - v_pos + 1) / (v_t_null.shape[0] + 1)
    return v_p


import numpy as np
from sklearn.neighbors import KDTree
from scipy import sparse


def _gene_list_feature_indices(gene_list, name_to_idx):
    """Feature indices per gene set, from ``gene_list`` in any accepted shape.

    Used only to decide which ``knn_idx`` rows to compute, so it can run before
    the real parsing (which also resolves weights and drops empty sets). Names
    that do not resolve are skipped, exactly as the real parsing does.
    """
    if isinstance(gene_list, pd.DataFrame):
        groups = [gene_list[c].dropna().tolist() for c in gene_list.columns]
    elif isinstance(gene_list, dict):
        groups = list(gene_list.values())
    elif (isinstance(gene_list, list) and gene_list
          and isinstance(gene_list[0], (list, np.ndarray))):
        groups = list(gene_list)
    else:
        groups = [gene_list]
    out = []
    for genes in groups:
        idx = []
        for g in np.asarray(genes).ravel().tolist():
            hit = name_to_idx.get(g)
            if hit is None:
                continue
            idx.extend(hit if isinstance(hit, (list, tuple, np.ndarray)) else [hit])
        if idx:
            out.append(idx)
    return out


def _gene_set_query_rows(gene_sets_indices, n_features):
    """The only ``knn_idx`` rows anyone reads: the union of the gene sets' features.

    Control sampling does ``knn_idx[gene_idx]`` for each set, so rows belonging
    to no set are computed and never looked at. On a 200k-cell dataset with
    910 sets that is 3,476 rows of
    32,285 — querying only them is 21.7x less tree work (0.320 s -> 0.015 s) and
    bit-identical on the rows that are used, because the tree is still built
    over ALL features and neighbours still come from the whole feature space.
    """
    if not gene_sets_indices:
        return None
    used = np.unique(np.concatenate([
        np.asarray(idx, dtype=np.int64).ravel() for idx in gene_sets_indices
        if len(idx)
    ])) if any(len(idx) for idx in gene_sets_indices) else None
    if used is None or used.size == 0:
        return None
    # Querying nearly everything costs more in bookkeeping than it saves.
    if used.size > 0.75 * n_features:
        return None
    return used


def _knn_from_mean_var(mean_var, n_nearest_neighbors, leaf_size, query_rows=None):
    """KDTree over every feature, queried for ``query_rows`` (or all of them).

    Shared by the AnnData and cytome stats functions, which had this logic
    twice, verbatim. Returns a full-height ``(n_features, k)`` array so callers
    can keep indexing it by global feature id. Rows that were not queried are
    left as zeros; nothing reads them. int32: feature ids fit, and the table is
    half the size (the exclusion of a set's own genes doubles its width; on
    885,938 tiles the int64 table was 425 MB).
    """
    kdt = KDTree(mean_var, leaf_size=leaf_size, metric='euclidean')
    n_features = mean_var.shape[0]
    # A small panel can have fewer features than the neighbours asked for
    # (twice n_nearest_neighbors when a set's own genes are excluded): at
    # most every other feature.
    n_nearest_neighbors = max(1, min(int(n_nearest_neighbors), n_features - 1))
    rows = (np.arange(n_features) if query_rows is None
            else np.asarray(query_rows, dtype=np.int64))
    raw = kdt.query(mean_var[rows] if query_rows is not None else mean_var,
                    k=n_nearest_neighbors + 1, return_distance=False)

    # Drop each row's self-match. The self index is the row's GLOBAL feature id,
    # which is `rows`, not the position within the queried block.
    self_mask = (raw == rows[:, None])
    has_self = self_mask.any(axis=1)
    first_self_col = np.argmax(self_mask, axis=1)
    cols = np.arange(raw.shape[1])
    shift = (cols[None, :] >= first_self_col[:, None]) & has_self[:, None]
    gather = cols[None, :] + shift.astype(np.intp)
    np.clip(gather, 0, raw.shape[1] - 1, out=gather)
    trimmed = np.take_along_axis(raw, gather, axis=1)[:, :n_nearest_neighbors]

    if query_rows is None:
        return trimmed.astype(np.int32)
    knn_idx = np.zeros((n_features, n_nearest_neighbors), dtype=np.int32)
    knn_idx[rows] = trimmed
    return knn_idx

def _as_scoring_csr(X, what="the expression matrix"):
    """The scoring matrix as CSR, with the checks that belong at the door.

    Everything downstream — the (mean, variance) KD-tree, the control-gene
    sampling, the fused Rust kernel, the p-values — is written for CSR. A dense
    ndarray or an ``np.matrix`` used to reach two different failures deep in
    that chain (a ragged KD-tree input, and ``.tocsr()`` on an ndarray), so the
    conversion happens once, here, rather than as a second code path.

    Non-finite values are an error: they propagate silently through the KD-tree
    into every score. Negative values are a warning, not an error — a z-scored
    matrix scores fine, but control genes are matched on (mean, variance) and a
    scaled matrix has neither, so the matched null is uninformative and the
    user should know which layer to pass instead.
    """
    import warnings as _warnings

    if sparse.issparse(X):
        finite_vals = X.data
    else:
        X = np.asarray(X)
        finite_vals = X
    if finite_vals.size and not np.all(np.isfinite(finite_vals)):
        raise ValueError(
            f"piaso.tl.score: {what} contains NaN or infinite values. They "
            "propagate through the (mean, variance) control-gene matching into "
            "every score, so they are rejected rather than silently carried. "
            "Clean the matrix (e.g. np.nan_to_num) or pass a different layer.")
    if finite_vals.size and float(finite_vals.min()) < 0.0:
        _warnings.warn(
            f"piaso.tl.score: {what} contains negative values and looks scaled "
            "(e.g. sc.pp.scale). Scoring still works, but control genes are "
            "matched on mean and variance, which carry no information once "
            "every gene has mean 0 and variance 1 — the matched null is then "
            "uninformative. Prefer a non-negative normalised layer such as "
            "layer='infog'.",
            stacklevel=3)
    if not sparse.issparse(X):
        n_bytes = X.size * X.dtype.itemsize
        if n_bytes > 1_000_000_000:
            _warnings.warn(
                f"piaso.tl.score: converting a dense {what} of "
                f"{n_bytes / 1e9:.1f} GB to sparse. If the data really are "
                "dense this costs memory for nothing; pass a sparse layer.",
                stacklevel=3)
        X = sparse.csr_matrix(X)
    elif not sparse.isspmatrix_csr(X):
        X = X.tocsr()
    return X


def _add_column_moments(chunk, col_sum, col_sq_sum, col_start=0):
    """Add one chunk's per-feature sums of x and of x**2 into float64 accumulators.

    Every value is converted to float64 before it is added (``np.bincount``),
    so the chunk's own dtype never limits the sums: a float32 matrix used to be
    summed in float32 by scipy (``.sum(axis=0)`` keeps the data's type), which
    moved gene means by up to 7.5e-6 relative and changed the nearest
    neighbours, hence the control genes, of about 0.3 % of genes depending on
    the path. Holds one float64 copy of the chunk's values at a time. Row-major
    (CSR) and column-major (CSC, a run of features from ``col_start``) chunks
    and dense blocks are accepted.
    """
    n = chunk.shape[1]
    if not sparse.issparse(chunk):
        x = np.asarray(chunk, dtype=np.float64)
        col_sum[col_start:col_start + n] += x.sum(axis=0)
        col_sq_sum[col_start:col_start + n] += np.einsum("ij,ij->j", x, x)
        return
    if chunk.format == "csc":
        cols = np.repeat(np.arange(n), np.diff(chunk.indptr))
    else:
        chunk = chunk.tocsr() if chunk.format != "csr" else chunk
        cols = chunk.indices
    d = np.asarray(chunk.data, dtype=np.float64)
    col_sum[col_start:col_start + n] += np.bincount(cols, weights=d, minlength=n)
    d = d * d
    col_sq_sum[col_start:col_start + n] += np.bincount(cols, weights=d, minlength=n)


def _mean_var_from_moments(col_sum, col_sq_sum, n_rows):
    n = max(int(n_rows), 1)
    mean = col_sum / n
    return np.column_stack([mean, col_sq_sum / n - mean ** 2])


def _precompute_stats(cellxgene, n_nearest_neighbors=30, leaf_size=40,
                      query_rows=None):
    """Compute KDTree-based KNN indices for control gene sampling.

    Each feature's mean and variance are summed in float64 over blocks of
    ``_PASS1_BLOCK_ROWS`` rows, exactly as the cytome path's first pass sums
    them, so an AnnData and a cytome of the same matrix get the same
    statistics and the same neighbours. Peak extra memory is one block's values
    in float64 (0.7 GB on 281 million non-zeros, against 9 GB for the earlier
    whole-matrix ``.mean()`` and squared copy).

    Parameters
    ----------
    cellxgene : sparse matrix or ndarray
        Gene expression matrix (n_cells, n_genes).
    n_nearest_neighbors : int
        Number of nearest neighbors per gene in (mean, var) space.
    leaf_size : int
        KDTree leaf size.
    query_rows : array-like of int, optional
        Only compute neighbours for these features (see
        :func:`_gene_set_query_rows`). Other rows come back as zeros and
        must not be read. ``None`` computes every row.

    Returns
    -------
    knn_idx : ndarray (n_genes, n_nearest_neighbors)
        KNN indices for each gene (self-loops removed).
    """
    if sparse.issparse(cellxgene) and cellxgene.format != "csr":
        cellxgene = cellxgene.tocsr()
    n_rows, n_cols = cellxgene.shape
    col_sum = np.zeros(n_cols, dtype=np.float64)
    col_sq_sum = np.zeros(n_cols, dtype=np.float64)
    for a in range(0, n_rows, _PASS1_BLOCK_ROWS):
        _add_column_moments(cellxgene[a:min(a + _PASS1_BLOCK_ROWS, n_rows)], col_sum, col_sq_sum)
    return _knn_from_mean_var(_mean_var_from_moments(col_sum, col_sq_sum, n_rows), n_nearest_neighbors,
                              leaf_size, query_rows=query_rows)


def _precompute_stats_streaming(
    iter_chunks_fn,
    n_cells: int,
    n_features: int,
    n_nearest_neighbors: int = 30,
    leaf_size: int = 40,
    cell_mask=None,
    query_rows=None,
):
    """Streaming version of _precompute_stats: one pass through cytome chunks.

    Accumulates per-feature sum and sum-of-squares across row-chunks,
    then builds KDTree on (mean, residual_variance) space.
    Memory: O(n_features) — the full matrix is never loaded.

    Parameters
    ----------
    iter_chunks_fn : callable
        Factory returning iterator yielding ``(csr_chunk, row_indices)``.
    n_cells : int
        Total number of cells.
    n_features : int
        Number of features (genes/peaks).
    n_nearest_neighbors, leaf_size : int
        Same as ``_precompute_stats``.
    query_rows : array-like of int, optional
        Only compute neighbours for these features (see
        :func:`_gene_set_query_rows`). Other rows come back as zeros.
    cell_mask : np.ndarray or None
        Boolean mask of length ``n_cells``. When set, accumulates stats
        only on masked rows and the per-feature denominator becomes
        the number of True entries. Used by multi-batch GDR so each
        batch's control-set sampling reflects that batch's local
        per-feature distribution.

    Returns
    -------
    knn_idx : ndarray (n_features, n_nearest_neighbors)
        KNN indices for each feature (self-loops removed).
    """
    col_sum = np.zeros(n_features, dtype=np.float64)
    col_sq_sum = np.zeros(n_features, dtype=np.float64)

    if cell_mask is not None:
        cell_mask = np.asarray(cell_mask).astype(bool)
        n_effective = int(cell_mask.sum())
    else:
        n_effective = n_cells

    for item in iter_chunks_fn():
        # A row-major source yields (rows x all-features, row_indices); a
        # column-major one yields (all-rows x a run of features, row_indices,
        # (col_start, col_end)) and its sums land in that slice.
        if len(item) == 3:
            chunk_csr, row_indices, (cs, ce) = item
        else:
            chunk_csr, row_indices = item
            cs, ce = 0, n_features
        if cell_mask is not None:
            chunk_keep = cell_mask[row_indices]
            if not chunk_keep.any():
                continue
            if not chunk_keep.all():
                chunk_csr = chunk_csr[chunk_keep]
        # float64 per-feature sums, as the in-memory path takes them
        _add_column_moments(chunk_csr, col_sum, col_sq_sum, cs)

    return _knn_from_mean_var(_mean_var_from_moments(col_sum, col_sq_sum, n_effective), n_nearest_neighbors,
                              leaf_size, query_rows=query_rows)


def _balanced_control_rows(groups, cap=300, min_cells=20, seed=0):
    """Rows of a subsample that weighs the groups alike.

    ``groups`` holds one value per cell; a missing value (None, NaN) puts the
    cell in no group. The groups are taken in ``np.unique`` order, and each
    group of at least ``min_cells`` cells draws ``min(cap, its size)`` of its
    cells without replacement from one ``np.random.default_rng(seed)``; the
    rows come back sorted. Returns ``(rows, n_groups, n_groups_used)``.

    This is the draw of the test that motivated ``score(ctrl_groupby=...)``
    (the P28 cerebellum, 2026-11-22), kept identical so that the option
    reproduces it: for each group in ``np.unique`` order,
    ``rng.choice(np.flatnonzero(groups == g), min(cap, n), replace=False)``.
    """
    g = np.asarray(groups)
    if g.ndim != 1:
        raise ValueError(f"the grouping must have one value per cell, got an array of shape {g.shape}.")
    valid = ~np.asarray(pd.isna(g), dtype=bool)
    base = None
    if not valid.all():
        base = np.flatnonzero(valid)
        g = g[valid]
    if g.dtype == object:                       # categories, mixed labels: compare them as text
        g = g.astype(str)
    names, inverse, counts = np.unique(g, return_inverse=True, return_counts=True)
    order = np.argsort(inverse, kind="stable")  # each group's cells, in their own order
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]]) if len(counts) else np.empty(0, dtype=np.int64)
    rng = np.random.default_rng(seed)
    keep = []
    for k in range(len(names)):
        n = int(counts[k])
        if n >= min_cells:
            keep.append(rng.choice(order[starts[k]:starts[k] + n], min(int(cap), n), replace=False))
    if not keep:
        return np.empty(0, dtype=np.int64), len(names), 0
    rows = np.sort(np.concatenate(keep)).astype(np.int64)
    if base is not None:
        rows = base[rows]
    return rows, len(names), len(keep)


def _ctrl_groupby_rows(ctrl_groupby, n_cells, *, obs=None, ds=None, mask=None, cap=300, min_cells=20, seed=0,
                       verbosity=0):
    """The cells on which ``score(ctrl_groupby=...)`` takes the genes' mean and variance, or None.

    Returns positions among the cells being scored (all ``n_cells`` cells, or
    the ``mask``'s cells in their order), sorted. None means the usual
    matching, on all cells: ``ctrl_groupby`` is None, or no group reaches
    ``min_cells`` (said in a warning).

    ``ctrl_groupby`` is an array with one value per cell of the data, or the
    name of a column: of ``obs`` for an AnnData, of the cells table for a
    cytome (``ds``).
    """
    if ctrl_groupby is None:
        return None
    cap, min_cells = int(cap), int(min_cells)
    if cap < 1 or min_cells < 1:
        raise ValueError(f"ctrl_group_cap and ctrl_group_min must be at least 1, got {cap} and {min_cells}.")
    if isinstance(ctrl_groupby, str):
        if ds is not None:
            from ..utils._cytome_compat import read_cells_column
            groups = np.asarray(read_cells_column(ds, ctrl_groupby))
        else:
            if obs is None or ctrl_groupby not in obs.columns:
                raise KeyError(
                    f"score(ctrl_groupby={ctrl_groupby!r}): no such column in adata.obs "
                    f"(available: {list(obs.columns) if obs is not None else []}). Pass a column of the cells' "
                    f"groups (for example a clustering), or an array with one value per cell.")
            groups = np.asarray(obs[ctrl_groupby])
    else:
        groups = np.asarray(ctrl_groupby)
    if groups.ndim != 1 or groups.shape[0] != n_cells:
        raise ValueError(
            f"score(ctrl_groupby=...): the grouping must have one value per cell of the data "
            f"({n_cells}), got an array of shape {groups.shape}.")
    if mask is not None:
        groups = groups[np.asarray(mask, dtype=bool)]
    rows, n_groups, n_used = _balanced_control_rows(groups, cap, min_cells, seed)
    if n_used == 0:
        warnings.warn(
            f"score(ctrl_groupby=...): none of the {n_groups} group(s) has at least {min_cells} cells "
            f"(ctrl_group_min), so the control genes are matched on all cells, as without ctrl_groupby.",
            RuntimeWarning, stacklevel=4)
        return None
    if verbosity > 0:
        print(f"  Control genes matched on {len(rows):,} cells: at most {cap} from each of {n_used} group(s) "
              f"of at least {min_cells} cells ({n_groups} group(s) in all).")
    return rows


def _read_rows_for_stats(ds, modality, read_layer, rows, chunk_norm, cm_layer, n_cells):
    """The rows ``rows`` (sorted global indices) of a store's layer as one CSR.

    Read and normalised exactly as the scoring passes read and normalise the
    layer, so that the statistics of ``score(ctrl_groupby=...)`` on a cytome
    are those of the same rows of an AnnData's layer.
    """
    rows = np.asarray(rows, dtype=np.int64)
    if cm_layer is not None:
        # Column-major store: walk the columns once, as pass 1 does; the
        # per-cell normaliser, if any, sees every row of a column chunk.
        all_rows = np.arange(n_cells)
        pieces = []
        for cs, _ce, chunk in cm_layer.iter_columns():
            c = chunk
            if chunk_norm is not None:
                c = chunk_norm(chunk.tocsr(), all_rows)
            pieces.append((int(cs), sparse.csr_matrix(c)[rows]))
        pieces.sort(key=lambda p: p[0])
        return sparse.hstack([p for _, p in pieces], format="csr")
    pieces, got = [], []
    for c, i in ds.iter_chunks(modality=modality, layer=read_layer, cell_mask=rows,
                               batch_size=_PASS1_BLOCK_ROWS):
        if chunk_norm is not None:
            c = chunk_norm(c, i)
        pieces.append(sparse.csr_matrix(c))
        got.append(np.asarray(i, dtype=np.int64))
    if not pieces:
        raise RuntimeError("score(ctrl_groupby=...): the store returned none of the subsample's rows.")
    X = sparse.vstack(pieces, format="csr")
    got = np.concatenate(got)
    if not np.array_equal(got, rows):
        order = np.argsort(got, kind="stable")
        if not np.array_equal(got[order], rows):
            raise RuntimeError("score(ctrl_groupby=...): the store did not return the subsample's rows.")
        X = X[order]
    return X


def _warn_short_controls(report, stacklevel=3):
    """One warning per score() call for the genes with fewer control candidates than asked for."""
    if not report:
        return
    k = report["k"]
    if report.get("short"):
        warnings.warn(
            f"score(): {report['short']} gene(s) in {report['sets']} gene set(s) have fewer than {k} candidate "
            f"control genes (the fewest: {report['min_pool']}), because the matrix has few genes or the set's own "
            f"genes fill their nearest genes; their controls are drawn uniformly from the candidates they have.",
            RuntimeWarning, stacklevel=stacklevel)
    if report.get("none"):
        warnings.warn(
            f"score(): {report['none']} gene(s) have no candidate outside their own set among their nearest "
            f"genes; their controls keep the set's own genes.", RuntimeWarning, stacklevel=stacklevel)


def _draw_controls(knn_rows, n_ctrl_set, random_seed, members=None, k=None, report=None):
    """The control genes of one gene set, the same on every path.

    For each of the set's genes (one row of ``knn_rows``: its nearest genes in
    mean and variance), ``n_ctrl_set`` draws, uniform over its ``k`` candidates,
    from a fresh ``np.random.RandomState(random_seed)`` per set (gene by gene,
    PIASO 1.0's stream). Returns ``(n_ctrl_set, n_genes)`` feature ids; row ``c``
    is control set ``c``. Every path calls this (an AnnData with or without the
    compiled extension, a cytome), so the same seed gives the same control sets
    whatever the backend; restarting the stream per set keeps a set's controls
    independent of the other sets in the call.

    ``members`` (the set's feature ids) excludes the set's own genes. Each member
    among a gene's ``k`` nearest gives its place to the next nearest gene outside
    the set (from the longer ``knn_rows`` the caller queried, ``2 * k``
    neighbours), so the candidates are the gene's ``k`` nearest non-members, the
    draws stay uniform over them, and only the draws that land on a member
    change: every other draw is the same gene as without the exclusion. In the
    rare row with fewer than ``k`` non-members, the draws that land on a member
    are drawn again from the row's non-members, from a second fixed stream; a
    gene with none keeps its nearest genes.

    Genes left with fewer than ``k`` candidates (a matrix with few features caps
    the table; a large set can fill a gene's nearest genes) are counted in
    ``report`` (a dict the caller warns from once per call, ``_warn_short_controls``)
    or, without one, warned about here.
    """
    knn_rows = np.asarray(knn_rows)
    n_gs = knn_rows.shape[0]
    # the first k columns are the candidates; a wider table (2k, queried for
    # the exclusion) supplies the replacements; a narrower one caps k
    k_req = knn_rows.shape[1] if k is None else int(k)
    k = min(k_req, knn_rows.shape[1])
    rs = np.random.RandomState(random_seed)
    rand_idx = rs.randint(0, k, size=(n_gs, n_ctrl_set))
    cand = knn_rows[:, :k].copy()
    short = []
    if members is not None:
        members = np.asarray(members)
        is_member = np.isin(knn_rows, members)
        for g in np.flatnonzero(is_member[:, :k].any(axis=1)):
            hit = np.flatnonzero(is_member[g, :k])              # members' places among the k nearest
            spare = knn_rows[g, k:][~is_member[g, k:]]          # the next nearest non-members, in order
            n = min(len(hit), len(spare))
            cand[g, hit[:n]] = spare[:n]
            if n < len(hit):
                short.append(g)
    out = cand[np.arange(n_gs)[:, None], rand_idx]
    pools = np.full(n_gs, k, dtype=np.int64)               # each gene's candidates
    if short:
        rs2 = (np.random.RandomState([int(random_seed) & 0xFFFFFFFF, 1]) if random_seed is not None
               else np.random.RandomState())
        for g in short:
            ok = ~np.isin(cand[g], members)
            pools[g] = int(ok.sum())
            if not ok.any():
                continue
            pool = cand[g][ok]
            bad = ~ok[rand_idx[g]]
            out[g, bad] = pool[rs2.randint(0, len(pool), size=int(bad.sum()))]
    lacking = pools < k_req
    if lacking.any():
        local = report is None
        rep = {"k": k_req} if local else report
        rep["k"] = k_req
        some = lacking & (pools > 0)
        rep["short"] = rep.get("short", 0) + int(some.sum())
        rep["none"] = rep.get("none", 0) + int((pools == 0).sum())
        rep["sets"] = rep.get("sets", 0) + 1
        if some.any():
            rep["min_pool"] = min(rep.get("min_pool", k_req), int(pools[some].min()))
        if local:
            _warn_short_controls(rep)
    return out.T


def _gene_set_weight_matrix(gene_sets_indices, weights_list, n_features):
    """One sparse ``(n_features, n_sets)`` matrix of gene-set weights.

    Lets the per-cell query scores for EVERY gene set be computed as a single
    ``chunk @ W`` instead of looping over sets and column-subsetting the chunk
    once each. Column-subsetting a CSR is O(nnz), so the loop cost grew
    linearly in n_sets while the matmul is essentially flat: measured 1.95 /
    6.45 / 24.41 s at 20 / 80 / 320 sets against 0.55 / 0.62 / 0.78 s for the
    matmul. That loop is why stage 3 would not scale past 2.11x no matter how
    the threads were arranged -- it is Python and holds the GIL.

    Duplicate (gene, set) pairs sum, which is what ``multiply(w).sum(axis=1)``
    did, so a gene repeated within a set still contributes once per occurrence.
    """
    if not gene_sets_indices:
        return sparse.csr_matrix((n_features, 0), dtype=np.float64)
    rows = np.concatenate([np.asarray(g, dtype=np.int64) for g in gene_sets_indices])
    cols = np.repeat(
        np.arange(len(gene_sets_indices), dtype=np.int64),
        [len(g) for g in gene_sets_indices],
    )
    data = np.concatenate([np.asarray(w, dtype=np.float64) for w in weights_list])
    return sparse.csr_matrix(
        (data, (rows, cols)), shape=(n_features, len(gene_sets_indices))
    )


#: The fused kernel takes int32 row pointers. A call is split by rows so that no
#: call holds more non-zeros than this; tests lower it to exercise the split.
_KERNEL_MAX_NNZ = 2 ** 31 - 1


def _fused_matmul_reduce_rows(fmr, fmr32, A, bc_data, bc_indices, bc_indptr, bc_n_cols,
                              query_scores, *, n_ctrl_set, n_sets, max_workers, compute_pvalues):
    """The fused kernel over every row of CSR ``A``, in as few calls as int32 allows.

    The kernel reads ``A``'s row pointers as int32. Casting a matrix with 2^31
    or more non-zeros (about a million cells of RNA) wrapped them and the
    kernel read the wrong entries or panicked. Rows are independent in the
    kernel -- each row's control means and p-values depend on that row alone
    -- so a matrix that does not fit is handed over in row blocks that do, and
    the result is the same as one call. A matrix that fits is passed whole,
    exactly as before. Returns ``(ctrl_means, pvals_or_None)``, each
    ``(n_rows, n_sets)``.
    """
    n_rows, n_features = A.shape
    if bc_indptr.size and int(bc_indptr[-1]) > 2 ** 31 - 1:
        raise ValueError(
            f"score(): the control-set matrix has {int(bc_indptr[-1]):,} entries, more than the "
            f"kernel's int32 indices hold; score fewer gene sets per call or lower n_ctrl_set.")
    indptr = np.asarray(A.indptr)
    qs = np.asarray(query_scores, dtype=np.float64)

    def _call(a, q):
        _fmr, _a_vals, _b_vals = _fused_matmul_reduce_dispatch(fmr, fmr32, a.data, bc_data)
        m, p = _fmr(
            _a_vals,
            a.indices.astype(np.int32, copy=False),
            a.indptr.astype(np.int32, copy=False),
            a.shape[0], n_features,
            _b_vals, bc_indices, bc_indptr, bc_n_cols,
            q.ravel().astype(np.float64, copy=False),
            n_sets, n_ctrl_set,
            # The kernel's TILE, not the call: see _kernel_tile_rows.
            _kernel_tile_rows(a.shape[0], max(1, max_workers)),
            max(1, max_workers), compute_pvalues,
        )
        return m.reshape(a.shape[0], n_sets), (p.reshape(a.shape[0], n_sets) if p is not None else None)

    if int(indptr[-1]) <= _KERNEL_MAX_NNZ:
        return _call(A, qs)
    means = np.empty((n_rows, n_sets), dtype=np.float64)
    pvals = np.empty((n_rows, n_sets), dtype=np.float64) if compute_pvalues else None
    start = 0
    while start < n_rows:
        end = int(np.searchsorted(indptr, indptr[start] + _KERNEL_MAX_NNZ, side="right")) - 1
        end = min(max(end, start + 1), n_rows)    # one row always fits: its nnz <= n_features
        m, p = _call(A[start:end], qs[start:end])
        means[start:end] = m
        if pvals is not None and p is not None:
            pvals[start:end] = p
        start = end
    return means, pvals


def _name_to_indices(var_names):
    """``name -> [indices]`` for an AnnData's var_names, every position of a repeated name kept.

    A dict built as ``{name: idx}`` kept only the last column of a repeated
    name, while the cytome path scores all of them (``_gene_name_alias_map``):
    the same gene list then scored different columns on the two inputs. Both
    now take the union, and the repeat is reported the same way.
    """
    out: dict = {}
    for idx, name in enumerate(var_names):
        out.setdefault(name, []).append(idx)
    dups = sorted(str(n) for n, v in out.items() if len(v) > 1)
    if dups:
        warnings.warn(
            f"score: {len(dups)} gene name(s) are repeated in var_names (e.g. {dups[:5]}); each is "
            f"scored over ALL its columns, as on a cytome. Make them unique "
            f"(adata.var_names_make_unique()) to score one.", UserWarning, stacklevel=3)
    return out


def _resolve_gene_sets(parsed, gene_weights, name_to_idx):
    """Gene sets as feature indices and weights, the one rule both inputs use.

    Each name resolves to all its features (a repeated name, or an alias, to
    several), and its weight goes with each of them. A set none of whose
    genes resolves is left out and named in ``dropped``. Returns
    ``(names, indices, weights, dropped)``.
    """
    names, indices, weights, dropped = [], [], [], []
    for gs_idx, (name, genes) in enumerate(parsed.items()):
        w_vec = gene_weights[gs_idx] if gene_weights is not None else None
        if w_vec is not None and len(w_vec) != len(genes):
            raise ValueError(
                f"gene_weights for gene set {name!r} has {len(w_vec)} weights for {len(genes)} genes; "
                f"they must line up one to one, in order.")
        valid_idx, valid_w = [], []
        for gi, g in enumerate(genes):
            idxs = name_to_idx.get(g)
            if idxs is None:
                continue
            idxs = list(idxs) if isinstance(idxs, (list, tuple, np.ndarray)) else [idxs]
            if not idxs:
                continue
            valid_idx.extend(idxs)
            valid_w.extend([(w_vec[gi] if w_vec is not None else 1.0)] * len(idxs))
        if not valid_idx:
            dropped.append(name)
            continue
        names.append(name)
        indices.append(valid_idx)
        weights.append(np.array(valid_w, dtype=float) if gene_weights is None
                       else _check_gene_weights(valid_w, name))
    return names, indices, weights, dropped


def _cell_mask_array(cell_mask, n_cells):
    """``cell_mask`` as a boolean array of length ``n_cells``, or None.

    Documented as a boolean mask or the indices of the cells to score; the
    indices used to be cast to bool, which reads [3, 7, 9] as "the first
    three cells" (or fails on the length)."""
    if cell_mask is None:
        return None
    arr = np.asarray(cell_mask)
    if arr.dtype == bool:
        if arr.shape[0] != n_cells:
            raise ValueError(f"cell_mask length ({arr.shape[0]}) must match the {n_cells} cells.")
        return arr
    if np.issubdtype(arr.dtype, np.integer):
        if arr.size and (arr.min() < 0 or arr.max() >= n_cells):
            raise ValueError(f"cell_mask indices must lie in [0, {n_cells}); got {arr.min()} to {arr.max()}.")
        out = np.zeros(n_cells, dtype=bool)
        out[arr] = True
        return out
    raise TypeError(f"cell_mask must be a boolean mask or integer cell indices, not {arr.dtype}.")


def _take_rows(X, mask):
    """Rows ``mask`` of a sparse or dense matrix (an AnnData layer or ``.X``)."""
    if sparse.issparse(X):
        if X.format not in ("csr", "csc"):
            X = X.tocsr()
        return X[mask]
    return np.asarray(X)[mask]


def _warn_unmatched_sets(dropped, n_sets_given, where, stacklevel=3):
    """One warning per call naming the gene sets none of whose genes are in the data.

    They used to be dropped in silence, so their cell type could never be
    predicted and nothing said why."""
    if not dropped:
        return
    head = ", ".join(repr(d) for d in dropped[:5]) + (", ..." if len(dropped) > 5 else "")
    warnings.warn(
        f"score(): {len(dropped)} of {n_sets_given} gene set(s) match no feature of {where} and are "
        f"left out of the result: {head}. Check the gene names (symbols against Ensembl ids, "
        f"species, modality).", UserWarning, stacklevel=stacklevel)


def _score_streaming_multi(
    ds,
    gene_list,
    gene_weights=None,
    n_nearest_neighbors: int = 30,
    leaf_size: int = 40,
    modality: str = "ATAC",
    layer: str = "counts",
    random_seed: int = 1927,
    n_ctrl_set: int = 100,
    exclude_set_genes: bool = True,
    compute_pvalues: bool = False,
    max_workers: int = 1,
    use_rust: bool = True,
    compute_on_fly: bool = True,
    precomputed_knn=None,
    batch_size: int = 1024,
    verbosity: int = 0,
    cell_mask=None,
    score_chunk_size: Optional[int] = None,
    max_score_chunk_bytes: int = 256 * 1024 ** 2,
    max_score_batch_cache_bytes: int = 1024 * 1024 ** 2,
    ctrl_groupby=None,
    ctrl_group_cap: int = 300,
    ctrl_group_min: int = 20,
    ctrl_group_seed: int = 0,
):
    """Two-pass streaming score() for cytome datasets.

    Pass 1: ``_precompute_stats_streaming`` → knn_idx
    Between passes: build ``big_ctrl`` (no I/O)
    Pass 2: fused query_scores + ctrl matmul per chunk

    Memory: ~388 MB at 200K cells x 700K peaks.

    SINGLE-PROCESS: this cytome path does NOT fork/spawn any worker processes —
    it streams chunks in one Python process and offloads the matmul/reduce to the
    Rust ``fused_matmul_reduce`` (or a numpy fallback). ``max_workers`` here is the
    **Rust thread (rayon) count**, NOT a Python process pool. The spawn-context
    ``ProcessPoolExecutor`` in ``calculateScoreParallel`` is the AnnData/``scanpy``
    scoring path only (which raises for cytome). So callers like
    ``inferGeneActivity`` / ``inferTFActivity`` on a cytome never spawn processes
    and are nbconvert/fork-safe regardless of ``max_workers``.

    Parameters
    ----------
    ds : cytome Dataset
        Open cytome dataset.
    gene_list : dict, DataFrame, or list of lists
        Gene set(s) to score.
    modality, layer : str
        Cytome modality and layer to read.
    batch_size : int
        Cytome chunk size for streaming.
    Other parameters same as ``score()``.

    Returns
    -------
    score_matrix, gene_set_names, pval_matrix : same as ``score()`` multi-set.
    """
    # No np.random.seed() here: it would move the CALLER's global stream, and
    # the only draw in this function is the local RandomState below.

    # score() was the only one of runSVD / COSG / score that could not rebuild
    # INFOG from the parameters infog() stores, so a cytome without a
    # materialised RNA_infog raised "Matrix not found" and the pipeline had to
    # pass save_layer=True. The resolver PREFERS a materialised layer, so this
    # costs nothing when one exists and simply works when it does not.
    _read_layer, _chunk_norm = layer, None
    if compute_on_fly and layer in ("infog",):
        from ._runSVD import _infog_chunk_normalizer
        _read_layer, _chunk_norm = _infog_chunk_normalizer(
            ds, modality, layer, compute_on_fly, verbosity=verbosity)

    # Get dimensions (defensive: use safe allocation size for index safety)
    # from the layer actually READ -- asking for an unmaterialised 'infog'
    # here raised before the resolver above ever ran.
    matrix_name = f"{modality}_{_read_layer}"
    from cytome.core.measurement import MeasurementLayer
    ml = MeasurementLayer(ds._conn, matrix_name)
    n_alloc, n_true_cells = _safe_n_cells(ds, modality, _read_layer)
    n_cells = n_alloc
    n_features = ml.shape[1]

    # Feature names for gene set matching
    cursor = ds._conn.execute(
        "SELECT col_entity FROM matrix_meta WHERE matrix_name=?", (matrix_name,)
    )
    row = cursor.fetchone()
    entity_table = row[0] if row else "genes"
    if entity_table == "peaks":
        var_names = np.array(ds.peaks["peak_id"])
        var_names_to_idx = {name: [idx] for idx, name in enumerate(var_names)}
    elif entity_table == "tiles":
        # ds.tiles is a Modality (no __getitem__); the tiles var TABLE is
        # ds.features('tiles').
        var_names = np.array(ds.features("tiles")["tile_id"])
        var_names_to_idx = {name: [idx] for idx, name in enumerate(var_names)}
    else:
        # Display names via the single source of truth (symbol-first), PLUS a
        # vocabulary-robust lookup that also indexes gene_id etc. — so COSG marker
        # symbols AND any user-supplied Ensembl list both resolve (Round 25 fix).
        var_names = _resolve_gene_names(ds, modality)
        var_names_to_idx = _gene_name_alias_map(ds, modality, var_names)

    # Average nonzeros per cell, straight from the matrix header — no read.
    _row = ds._conn.execute(
        "SELECT n_nonzero, n_rows FROM matrix_meta WHERE matrix_name=?",
        (matrix_name,),
    ).fetchone()
    _nnz_per_cell = (float(_row[0]) / float(_row[1])
                     if _row and _row[1] else 0.0)

    if verbosity > 0:
        print(f"  Streaming score: {n_cells} cells × {n_features} features")

    # Validate and normalize cell_mask
    if cell_mask is not None:
        cell_mask_arr = np.asarray(cell_mask).astype(bool)
        if cell_mask_arr.shape[0] != n_true_cells:
            raise ValueError(
                f"cell_mask length ({cell_mask_arr.shape[0]}) must match "
                f"cytome n_cells ({n_true_cells})."
            )
        # Expand to n_alloc-length (defensive over-allocation may pad chunks)
        if n_alloc > n_true_cells:
            mask_full = np.zeros(n_alloc, dtype=bool)
            mask_full[:n_true_cells] = cell_mask_arr
            cell_mask_arr = mask_full
    else:
        cell_mask_arr = None

    # Resolved once: the sorted global row indices this call must read. Used to
    # skip chunks in both passes and to size the output arrays.
    _keep_rows = (None if cell_mask_arr is None
                  else np.flatnonzero(cell_mask_arr))

    # ctrl_groupby: the cells on which the genes' mean and variance are taken
    # for the matching of control genes (global row indices), or None for all
    # the cells scored. Resolved here so that a wrong column fails before any
    # pass over the store.
    _ctrl_rows = None
    if ctrl_groupby is not None:
        if precomputed_knn is not None:
            raise ValueError(
                "score(): ctrl_groupby and precomputed_knn cannot be combined: precomputed_knn already holds "
                "the genes' neighbours, so the grouping would be ignored. Pass one of the two.")
        _m = None if cell_mask_arr is None else cell_mask_arr[:n_true_cells]
        _pos = _ctrl_groupby_rows(ctrl_groupby, n_true_cells, ds=ds, mask=_m, cap=ctrl_group_cap,
                                  min_cells=ctrl_group_min, seed=ctrl_group_seed, verbosity=verbosity)
        if _pos is not None:
            _ctrl_rows = _pos if _m is None else np.flatnonzero(_m)[_pos]

    # --- Parse + validate gene sets FIRST (fail fast with a pointed error before
    # the expensive KNN pass, so a wrong `modality` doesn't surface as an obscure
    # KDTree error). ---
    if isinstance(gene_list, pd.DataFrame):
        parsed = {}
        for col in gene_list.columns:
            genes = gene_list[col].dropna().tolist()
            if genes:
                parsed[col] = genes
    elif isinstance(gene_list, dict):
        parsed = gene_list
    else:  # list of lists
        parsed = {f"GeneSet_{i}": gs for i, gs in enumerate(gene_list)}

    gene_set_names, gene_sets_indices, weights_list, _dropped = _resolve_gene_sets(
        parsed, gene_weights, var_names_to_idx)

    n_sets = len(gene_set_names)
    if n_sets:
        _warn_unmatched_sets(_dropped, len(parsed), f"modality '{modality}'")
    if n_sets == 0:
        _ex = list(var_names[:5])
        raise ValueError(
            f"No valid gene sets: none of the supplied gene names matched features "
            f"in modality '{modality}' (matrix '{modality}_{layer}', {n_features} "
            f"features named like {_ex}). The most common cause is the wrong "
            f"`modality` — for gene-set scoring on RNA pass `modality='RNA'` "
            f"(the default is 'RNA'; ATAC/tiles hold peaks, not gene symbols). Also "
            f"check the gene names match the cytome's feature names (symbols vs Ensembl)."
        )

    # Rows per scoring call. The read pattern does not change: cytome stores
    # 128-row chunks and iter_chunks vstacks them up to batch_size, so this
    # only decides how many stored chunks are glued together before the kernel
    # is called. Derived from a byte budget because both terms that scale with
    # the row count -- the chunk itself and the n_sets-wide output block --
    # differ by dataset.
    if score_chunk_size is not None:
        _score_rows = int(score_chunk_size)
    else:
        _score_rows = _score_chunk_rows(
            _nnz_per_cell, n_sets, max_score_chunk_bytes)
    if verbosity > 0:
        print(f"  Scoring chunk: {_score_rows} rows "
              f"({_nnz_per_cell:.0f} nnz/cell, {n_sets} sets, "
              f"budget {max_score_chunk_bytes / 1024**2:.0f} MB)")

    # Pass 2 re-reads and re-decompresses exactly the rows pass 1 just read:
    # measured 0.365 s of a 0.817 s pass 1 on an ADVIS batch, 45% of it. Hold
    # them instead when the batch fits its own budget. Its own budget, not the
    # scoring one -- two consumers behind a single number is how peak RSS
    # surprised us before. Declared out here because pass 2 reads it whether or
    # not pass 1 ran (precomputed_knn skips pass 1, leaving the cache empty).
    _n_scored_cells = int(n_cells if _keep_rows is None else _keep_rows.shape[0])
    _cache = {"rows": [], "bytes": 0, "usable": max_score_batch_cache_bytes > 0}
    _expect = (float(_nnz_per_cell) * 8.0 * float(_n_scored_cells)
               if _nnz_per_cell else float("inf"))
    if _expect > max_score_batch_cache_bytes:
        _cache["usable"] = False
    if verbosity > 0:
        print(f"  Pass 1->2 chunk cache: "
              f"{'on' if _cache['usable'] else 'off'} "
              f"(~{_expect / 1024 ** 2:.0f} MB expected, budget "
              f"{max_score_batch_cache_bytes / 1024 ** 2:.0f} MB)")

    # --- Pass 1: streaming stats -> KNN ---
    # Resolved before pass 1 because pass 2 needs it whether or not pass 1
    # ran (a precomputed KNN skips pass 1 entirely).
    from ..utils._cytome_compat import column_major_layer
    _cm_layer = column_major_layer(ds, modality, _read_layer)
    if _cm_layer is not None:
        # Column-major store: pass 2 walks the columns; nothing to cache.
        _cache["usable"] = False
    if precomputed_knn is not None:
        knn_idx = precomputed_knn
    elif _ctrl_rows is not None:
        # ctrl_groupby: the statistics come from the subsample's rows alone,
        # read once and handed to the in-memory function, so that a cytome and
        # an AnnData of the same layer sum the same rows in the same blocks.
        # Pass 2 then reads the store (nothing was cached here).
        if verbosity > 0:
            print(f"  Pass 1: Computing per-feature stats on {len(_ctrl_rows):,} cells (ctrl_groupby)...")
        knn_idx = _precompute_stats(
            _read_rows_for_stats(ds, modality, _read_layer, _ctrl_rows, _chunk_norm, _cm_layer, n_cells),
            n_nearest_neighbors * (2 if exclude_set_genes else 1), leaf_size,
            query_rows=_gene_set_query_rows(gene_sets_indices, n_features))
    else:
        # The mask goes INTO iter_chunks so chunks holding none of these cells
        # are never fetched. Filtering after the read cost 24.31 s against
        # 0.37 s on one ADVIS batch — 196 chunks read where 6 hold the rows —
        # and stage 3 does this twice per batch, 70 times on a 35-batch run.
        # The NORMALISED chunk is cached, so pass 2 must not normalise again.
        _cm_rows = np.arange(n_cells)

        def _column_chunk_factory():
            # Column-major store: walk the columns once; the per-cell
            # normaliser, if any, sees every row of a column chunk.
            for cs, ce, chunk in _cm_layer.iter_columns():
                c = chunk
                if _chunk_norm is not None:
                    c = _chunk_norm(chunk.tocsr(), _cm_rows).tocsc()
                yield c, _cm_rows, (cs, ce)

        def _row_chunk_factory():
            # Fixed block, NOT _score_rows: the block size sets the float64
            # summation order of the per-feature stats (see _PASS1_BLOCK_ROWS).
            it = ds.iter_chunks(modality=modality, layer=_read_layer,
                                cell_mask=_keep_rows,
                                batch_size=_PASS1_BLOCK_ROWS)

            def _gen():
                for c, i in it:
                    if _chunk_norm is not None:
                        c = _chunk_norm(c, i)
                    if _cache["usable"]:
                        nb = (getattr(c, "data", np.empty(0)).nbytes
                              + getattr(c, "indices", np.empty(0)).nbytes
                              + getattr(c, "indptr", np.empty(0)).nbytes)
                        _cache["bytes"] += nb
                        if _cache["bytes"] <= max_score_batch_cache_bytes:
                            _cache["rows"].append((c, i))
                        else:
                            # Overran the estimate: drop it all rather than
                            # keep a partial cache pass 2 cannot use.
                            _cache["usable"] = False
                            _cache["rows"] = []
                    yield c, i

            return _gen()
        chunk_factory = _column_chunk_factory if _cm_layer is not None else _row_chunk_factory
        if verbosity > 0:
            print(f"  Pass 1: Computing per-feature stats (streaming)...")
        knn_idx = _precompute_stats_streaming(
            chunk_factory, n_cells, n_features, n_nearest_neighbors * (2 if exclude_set_genes else 1), leaf_size,
            cell_mask=cell_mask_arr,
            query_rows=_gene_set_query_rows(gene_sets_indices, n_features),
        )

    # --- Build control structures (no I/O) ---
    all_ctrl_rows, all_ctrl_cols, all_ctrl_data = [], [], []
    scaling_factors = np.zeros(n_sets, dtype=np.float64)
    _ctrl_report = {}

    for gs_idx in range(n_sets):
        # A LOCAL RandomState, not np.random.seed(): the global seed is
        # process-wide, so two threads scoring different batches interleave
        # their draws and pick different control genes. Measured: four
        # concurrent stage-3 workers moved the embedding by 0.41 while two
        # happened to agree -- the same trap as igraph's global RNG. Legacy
        # RandomState reproduces the global stream exactly, so this is
        # thread-safe AND bit-identical to the previous behaviour.
        gene_idx = gene_sets_indices[gs_idx]
        weights = weights_list[gs_idx]
        n_gs = len(gene_idx)
        ctrl_sampled = _draw_controls(knn_idx[gene_idx], n_ctrl_set, random_seed,
                                      members=gene_idx if exclude_set_genes else None,
                                      k=n_nearest_neighbors, report=_ctrl_report)

        # One COO for ALL sets, with a column offset per set, instead of n_sets
        # small CSR conversions plus an hstack of n_sets blocks. Same triplets
        # in the same order, so duplicate entries sum the same way; the columns
        # of different sets are disjoint, so nothing can collide across blocks.
        all_ctrl_rows.append(ctrl_sampled.ravel())
        all_ctrl_cols.append(
            np.repeat(np.arange(n_ctrl_set, dtype=np.int64), n_gs)
            + gs_idx * n_ctrl_set
        )
        all_ctrl_data.append(np.tile(weights, n_ctrl_set))
        scaling_factors[gs_idx] = np.median(weights) * n_gs
    _warn_short_controls(_ctrl_report)

    big_ctrl_csr = sparse.coo_matrix(
        (
            np.concatenate(all_ctrl_data),
            (np.concatenate(all_ctrl_rows), np.concatenate(all_ctrl_cols)),
        ),
        shape=(n_features, n_sets * n_ctrl_set),
    ).tocsr()
    # The query side gets the same treatment the control side already had.
    _W_query = _gene_set_weight_matrix(gene_sets_indices, weights_list, n_features)

    # --- Try Rust fused_matmul_reduce ---
    _rust_fmr = None
    _rust_fmr32 = None
    if use_rust:
        try:
            from piaso._piaso import fused_matmul_reduce
            _rust_fmr = fused_matmul_reduce
            try:
                from piaso._piaso import fused_matmul_reduce_f32
                _rust_fmr32 = fused_matmul_reduce_f32
            except ImportError:
                _rust_fmr32 = None   # extension predates the f32 twin
        except ImportError:
            pass

    # --- Pass 2: streaming query scores + control matmul ---
    if verbosity > 0:
        print(f"  Pass 2: Streaming matmul ({n_sets} gene sets)...")
    # Allocate at the MASKED height, not the full one. These were
    # (n_cells, n_sets) float64 regardless of the mask and compacted at the
    # end, so scoring one 5,716-cell batch of ADVIS against 867 markers
    # allocated 2 x 200,061 x 867 x 8 B = 2.78 GB to keep 79 MB of it.
    # Rows arrive with GLOBAL indices, so map them to compact positions.
    if _keep_rows is not None:
        _n_out = int(_keep_rows.shape[0])
        _row_pos = np.full(n_cells, -1, dtype=np.int64)
        _row_pos[_keep_rows] = np.arange(_n_out, dtype=np.int64)
    else:
        _n_out = n_cells
        _row_pos = None
    query_scores = np.zeros((_n_out, n_sets), dtype=np.float64)
    ctrl_means = np.zeros((_n_out, n_sets), dtype=np.float64)
    pval_matrix = np.zeros((_n_out, n_sets), dtype=np.float64) if compute_pvalues else None

    # Pre-convert big_ctrl for Rust. The VALUE dtype is decided per chunk by
    # _fused_matmul_reduce_dispatch (f32 when both sides round-trip exactly),
    # so only the index arrays are fixed here.
    bc_indices = big_ctrl_csr.indices.astype(np.int32, copy=False)
    bc_indptr = big_ctrl_csr.indptr.astype(np.int32, copy=False)
    bc_n_cols = big_ctrl_csr.shape[1]

    def _glue_blocks(blocks, target_rows):
        """Stack cached fixed-size pass-1 blocks up to ~target_rows per yield.

        Per-row scores are independent, so gluing affects only kernel-call
        efficiency, never results; it keeps pass-2 call sizes tracking the
        scoring-chunk budget while the cache holds _PASS1_BLOCK_ROWS blocks.
        """
        buf, buf_idx, rows = [], [], 0
        for c, i in blocks:
            buf.append(c)
            buf_idx.append(np.asarray(i))
            rows += c.shape[0]
            if rows >= target_rows:
                yield (sparse.vstack(buf, format="csr") if len(buf) > 1 else buf[0],
                       np.concatenate(buf_idx) if len(buf_idx) > 1 else buf_idx[0])
                buf, buf_idx, rows = [], [], 0
        if buf:
            yield (sparse.vstack(buf, format="csr") if len(buf) > 1 else buf[0],
                   np.concatenate(buf_idx) if len(buf_idx) > 1 else buf_idx[0])

    _cached_rows = _cache["rows"] if (_cache["usable"] and _cache["rows"]) else None
    _pass2_source = (
        _glue_blocks(_cached_rows, _score_rows) if _cached_rows is not None
        else ds.iter_chunks(
            modality=modality, layer=_read_layer, cell_mask=_keep_rows,
            batch_size=_score_rows,
        )
    )
    if _cm_layer is not None:
        # Column-major pass 2: each column chunk contributes to every cell's
        # query score and control mean at once -- (cells x cols) @ (cols x sets).
        # The control mean per set is a weighted column sum, so the
        # (cells x sets x controls) block is only needed for p-values.
        _S = sparse.csr_matrix(
            (np.full(n_sets * n_ctrl_set, 1.0 / n_ctrl_set),
             (np.arange(n_sets * n_ctrl_set), np.repeat(np.arange(n_sets), n_ctrl_set))),
            shape=(n_sets * n_ctrl_set, n_sets))
        _W_ctrl = (big_ctrl_csr @ _S).tocsr()
        _ctrl_full = None
        if compute_pvalues:
            need = _n_out * n_sets * n_ctrl_set * 8
            if need > 2 * 1024 ** 3:
                raise ValueError(
                    f"score(compute_pvalues=True) on a column-major matrix needs a "
                    f"{need / 1e9:.1f} GB (cells x sets x controls) block; use "
                    f"compute_pvalues=False or a row-major layout for this matrix.")
            _ctrl_full = np.zeros((_n_out, n_sets * n_ctrl_set), dtype=np.float64)
        _keep_arr = None if _keep_rows is None else np.asarray(_keep_rows)
        for cs, ce, chunk in _cm_layer.iter_columns():
            if _chunk_norm is not None:
                chunk = _chunk_norm(chunk.tocsr(), _cm_rows).tocsc()
            if _keep_arr is not None:
                chunk = chunk[_keep_arr]
            q = chunk @ _W_query[cs:ce]
            query_scores += q.toarray() if sparse.issparse(q) else np.asarray(q)
            m = chunk @ _W_ctrl[cs:ce]
            ctrl_means += m.toarray() if sparse.issparse(m) else np.asarray(m)
            if _ctrl_full is not None:
                f = chunk @ big_ctrl_csr[cs:ce]
                _ctrl_full += f.toarray() if sparse.issparse(f) else np.asarray(f)
        if _ctrl_full is not None:
            chunk_3d = _ctrl_full.reshape(_n_out, n_sets, n_ctrl_set)
            n_greater = np.sum(chunk_3d >= query_scores[:, :, None], axis=2)
            pval_matrix[:] = (n_greater + 1) / (n_ctrl_set + 1)
        _pass2_source = ()
    for chunk_csr, row_indices in _pass2_source:
        if _chunk_norm is not None and _cached_rows is None:
            chunk_csr = _chunk_norm(chunk_csr, np.asarray(row_indices))
        if not sparse.isspmatrix_csr(chunk_csr):
            chunk_csr = chunk_csr.tocsr()
        ri = np.asarray(row_indices)

        if cell_mask_arr is not None:
            # iter_chunks already skipped chunks with no selected rows and
            # yielded only those rows; this stays as a cheap guard in case a
            # chunk straddles the mask boundary.
            chunk_keep = cell_mask_arr[ri]
            if not chunk_keep.any():
                continue
            if not chunk_keep.all():
                chunk_csr = chunk_csr[chunk_keep]
                ri = ri[chunk_keep]
            ri = _row_pos[ri]          # global -> compact output row

        n_chunk = chunk_csr.shape[0]

        # Query scores for every gene set in one matmul (see
        # _gene_set_weight_matrix): this replaced an n_sets-long Python loop
        # that column-subset the chunk once per set.
        _q = chunk_csr @ _W_query
        query_scores[ri] = _q.toarray() if sparse.issparse(_q) else np.asarray(_q)

        # Control matmul
        if _rust_fmr is not None:
            m_blk, p_blk = _fused_matmul_reduce_rows(
                _rust_fmr, _rust_fmr32, chunk_csr, big_ctrl_csr.data, bc_indices, bc_indptr,
                bc_n_cols, query_scores[ri], n_sets=n_sets, n_ctrl_set=n_ctrl_set,
                max_workers=max_workers, compute_pvalues=compute_pvalues)
            ctrl_means[ri] = m_blk
            if compute_pvalues and p_blk is not None:
                pval_matrix[ri] = p_blk
        else:
            # Python fallback: chunked dense
            chunk_result = chunk_csr @ big_ctrl_csr
            if sparse.issparse(chunk_result):
                chunk_dense = chunk_result.toarray()
            else:
                chunk_dense = np.asarray(chunk_result)
            chunk_3d = chunk_dense.reshape(n_chunk, n_sets, n_ctrl_set)
            ctrl_means[ri] = chunk_3d.mean(axis=2)
            if compute_pvalues:
                q_chunk = query_scores[ri]
                n_greater = np.sum(chunk_3d >= q_chunk[:, :, None], axis=2)
                pval_matrix[ri] = (n_greater + 1) / (n_ctrl_set + 1)

    # Background-subtracted scores
    score_matrix = (query_scores / scaling_factors[None, :]) - (ctrl_means / scaling_factors[None, :])

    if _row_pos is None:
        # Unmasked: truncate if the defensive over-allocation was used.
        if n_alloc > n_true_cells:
            score_matrix = score_matrix[:n_true_cells]
            if pval_matrix is not None:
                pval_matrix = pval_matrix[:n_true_cells]
    else:
        # Masked: the arrays were already allocated at the masked height and
        # filled through _row_pos, so the rows are the masked cells in order.
        # The old code allocated full height and sliced here; doing both would
        # compact twice and silently return the wrong rows.
        pass

    return score_matrix, gene_set_names, pval_matrix


def _write_cytome_score(ds, key_added, score_val, pval, compute_pvalues, pvalue_to, cell_mask, verbosity):
    """Write a single-gene-set cytome score (+ p-values) to ``ds.cells`` and/or ``ds.metadata``.

    Mirrors the AnnData path (``adata.obs[key_added]`` = score, ``adata.uns[key_added]`` = the table):
    here ``ds.cells[key_added]`` = score, plus (when ``compute_pvalues``) the plottable columns
    ``{key_added}_pval`` (Monte-Carlo per-cell), ``{key_added}_nlog10pval``, ``{key_added}_FDR`` —
    and, for ``pvalue_to in ('metadata','both')``, the full per-cell table in ``ds.metadata[key_added]``.
    """
    from statsmodels.stats.multitest import multipletests
    n_cells = getattr(ds, "n_cells", None) or ds.cells.shape[0]

    def _scatter(vals):
        if cell_mask is None or len(vals) == n_cells:
            return np.asarray(vals, dtype=np.float32)
        full = np.full(n_cells, np.nan, dtype=np.float32)
        full[np.asarray(cell_mask).astype(bool)] = np.asarray(vals, dtype=np.float32)
        return full

    cols = {key_added: _scatter(score_val)}
    if compute_pvalues and pval is not None:
        pv = np.asarray(pval, dtype=np.float64)
        fdr = multipletests(pv, method="fdr_bh")[1]
        cols[f"{key_added}_pval"] = _scatter(pv)               # Monte-Carlo per-cell empirical p
        cols[f"{key_added}_nlog10pval"] = _scatter(-np.log10(np.clip(pv, 1e-300, None)))
        cols[f"{key_added}_FDR"] = _scatter(fdr)
    if pvalue_to in ("cells", "both"):
        for name, arr in cols.items():
            ds.cells[name] = arr
    if pvalue_to in ("metadata", "both"):
        ds.metadata[key_added] = {k: np.asarray(v, dtype=np.float32).tolist() for k, v in cols.items()}
    if hasattr(ds, "flush"):
        ds.flush()                              # entity/metadata writes are enqueued — persist them
    if verbosity > 0:
        where = "ds.cells" + ("" if pvalue_to == "cells" else " + ds.metadata")
        print(f"Finished. The score is saved as ds.cells['{key_added}'] "
              f"({'and p-values ' if compute_pvalues else ''}in {where}).")


#### Gene Set Scoring Method
def _write_single_set_result(adata, key_added, score_matrix, pval_matrix,
                             verbosity=1, mask=None):
    """Write a one-set multi-path result where a single-set call would put it.

    ``gene_list={"NAME": [...]}`` takes the multi-set branch, which names each
    score by its own key and so had nothing to do with ``key_added``. But one
    set is one set: the caller asked for a column by that name, and plotting
    it is the obvious next line. With a ``mask`` the rows are the masked cells,
    written into the caller's full-length column with NaN elsewhere.
    """
    def _full(v):
        v = np.asarray(v)[:, 0]
        if mask is None:
            return v
        out = np.full(adata.n_obs, np.nan, dtype=np.float64)
        out[mask] = v
        return out
    adata.obs[key_added] = _full(score_matrix)
    if pval_matrix is not None:
        adata.obs[f"{key_added}_pval"] = _full(pval_matrix)
    if verbosity:
        print(f"Finished. The scores are saved in adata.obs['{key_added}'].")


def _check_gene_weights(weights, set_name=None):
    """Validate one gene set's weight vector, and return it as float64.

    The score is divided by ``median(weights) * len(gene_set)``. That scaling
    is what makes the result invariant to the *scale* of the weights -- the
    control sets are built from the same weights, so multiplying every weight
    by a constant cancels exactly -- but it also means a median of zero divides
    every cell's score by zero. The result was an all-NaN column that no longer
    looks like a score and never said why, and a marker table where more than
    half the weights are zero is an easy thing to produce.

    Raises rather than falling back to unweighted: silently ignoring the
    weights the caller asked for would be a different answer wearing the same
    name.
    """
    w = np.asarray(weights, dtype=float)
    where = f" for gene set {set_name!r}" if set_name is not None else ""
    if w.size == 0:
        raise ValueError(f"gene_weights{where} is empty.")
    if not np.all(np.isfinite(w)):
        n_bad = int((~np.isfinite(w)).sum())
        raise ValueError(
            f"gene_weights{where} contains {n_bad} non-finite value(s) "
            f"(NaN or inf); every weight must be a finite number.")
    med = float(np.median(w))
    if med <= 0:
        n_pos = int((w > 0).sum())
        raise ValueError(
            f"gene_weights{where} has median {med:g}, so the score would be "
            f"divided by zero or negated: only {n_pos} of {w.size} weights are "
            f"positive. Scores are scaled by median(weights) * n_genes, which "
            f"needs a positive median. Drop the zero-weighted genes from the "
            f"set rather than weighting them zero."
        )
    return w


def score(
    data=_UNSET,
    gene_list=_UNSET,
    gene_weights=None,
    n_nearest_neighbors: int = 30,
    leaf_size: int = 40,
    layer=_UNSET,                              # default → 'infog'; None → adata.X; canonical (beats cytome_layer)
    random_seed: int = 1927,
    n_ctrl_set: int = 100,
    exclude_set_genes: bool = True,
    key_added: str = None,
    compute_pvalues: bool = False,
    fallback_chunk_size: int = 10000,
    chunk_size: Optional[int] = None,   # deprecated alias for fallback_chunk_size
    max_workers: int = 1,
    use_rust: bool = True,
    compute_on_fly: bool = True,
    precomputed_knn: np.ndarray = None,
    verbosity: int = 0,
    verbose: int = None,                       # deprecated alias for `verbosity` (matches runGDR/infog)
    # Cytome streaming parameters
    modality: str = "RNA",
    batch_size: int = 1024,
    cell_mask=None,
    score_chunk_size: Optional[int] = None,
    max_score_chunk_bytes: int = 256 * 1024 ** 2,
    max_score_batch_cache_bytes: int = 1024 * 1024 ** 2,
    pvalue_to: str = "both",                   # cytome single-set: 'cells' | 'metadata' | 'both'
    # Control genes matched on a subsample that weighs the cells' groups alike (off by default)
    ctrl_groupby=None,
    ctrl_group_cap: int = 300,
    ctrl_group_min: int = 20,
    ctrl_group_seed: int = 0,
    # ---- deprecated aliases (back-compat) ----
    adata=_UNSET,
):
    """
    Compute gene-set enrichment scores for one or more gene sets, on **AnnData or a Cytome dataset**.

    Backend / modality
    ------------------
    Pass either an ``AnnData`` (in-memory) or a Cytome ``Dataset`` (streamed from disk). For Cytome,
    ``modality`` (e.g. ``'RNA'`` / ``'ATAC'`` / ``'GA'``) and ``cytome_layer`` select the matrix; for
    AnnData, ``layer`` selects ``adata.layers[layer]`` (default ``'infog'``).

    Output
    ------
    Single gene set with ``key_added`` set:
      - **AnnData:** score → ``adata.obs[key_added]``; the full per-cell p-value table (``score``,
        ``pval_mc`` [Monte-Carlo, per cell vs its own control sets], ``pval`` [pooled empirical], plus
        ``*_FDR`` / ``nlog10_*``) → ``adata.uns[key_added]``.
      - **Cytome:** score → ``ds.cells[key_added]``; the plottable columns ``{key_added}_pval``
        (Monte-Carlo), ``{key_added}_nlog10pval``, ``{key_added}_FDR`` → ``ds.cells`` and/or the full
        table → ``ds.metadata[key_added]``, controlled by ``pvalue_to`` (``'cells'`` / ``'metadata'`` /
        ``'both'``). Always also returns ``(score, names, pval)``.

    Supports two modes based on the type of ``gene_list``:

    **Single gene set** (list of str): Computes scores and full p-value suite
    (Monte Carlo, pooled empirical, FDR) for one gene set. Results are stored
    in ``adata.obs`` and ``adata.uns``. Returns None.

    **Multiple gene sets** (dict, DataFrame, or list of lists): Scores all gene
    sets in one batched pass using a single hstack'd sparse matmul. Optionally
    uses the Rust ``piaso_score`` backend for 16.8x faster matmul with 200x less
    RAM per thread. Returns (score_matrix, gene_set_names, pval_matrix).

    Parameters
    ----------
    adata : AnnData
        The AnnData object for the gene expression matrix.

    gene_list : list of str, dict, DataFrame, or list of lists
        A list of gene names (single gene set), or a dict / DataFrame / list of
        lists mapping gene set names to gene lists (multiple gene sets).

    gene_weights : array-like or list of arrays, optional
        For single gene set: a list of weights matching ``gene_list``.
        For multiple gene sets: a list of weight arrays, one per gene set.
        If None, all genes are weighted equally. Default is None.

    n_nearest_neighbors : int, optional
        Number of nearest neighbors for control gene sampling. Default is 30.

    leaf_size : int, optional
        KDTree leaf size. Default is 40.

    layer : str, optional
        Layer in ``adata.layers`` to use. Default is 'infog'.

    random_seed : int, optional
        Seed of the control sets. Each gene set's controls are drawn from a fresh
        ``np.random.RandomState(random_seed)``, so the same seed gives the same
        control sets on every path (an AnnData with or without the compiled
        extension, a cytome) and a set's controls do not depend on the other
        sets in the call. Default is 1927.

    n_ctrl_set : int, optional
        Number of control gene sets. Default is 100.

    exclude_set_genes : bool, optional
        Draw each gene's controls from its ``n_nearest_neighbors`` nearest genes
        outside its own set, so that no member of a set serves as a control for
        that set; members of other sets stay allowed. Each member among a gene's
        nearest genes gives its place to the next nearest non-member, so only
        the draws that would have been a member change. Default True. False
        lets a set's own genes serve as its controls, the draws of PIASO 1.2.6
        and earlier on the paths that drew in numpy. Either way, a gene with
        fewer than ``n_nearest_neighbors`` candidates (a matrix with few genes,
        or a set large enough to fill a gene's nearest genes) draws from those
        it has, and one warning per call says how many genes and the fewest.

    key_added : str, optional
        Key for storing results in adata (single-set mode only).
        Default is None ('INFOG_score').

    compute_pvalues : bool, optional
        Compute Monte Carlo p-values in multi-set mode. Single-set mode
        always computes full p-values. Default is False.

    fallback_chunk_size : int, default 10000
        Rows per dense block in the **pure-Python** matmul fallback, which runs
        only when the compiled extension is unavailable. It sizes an allocation
        of ``(fallback_chunk_size, n_sets * n_ctrl_set)`` float64 — with 900
        gene sets and ``n_ctrl_set=100`` the default is 7.3 GB, so lower it if
        you are on the fallback with many gene sets. It has no effect on the
        Rust path, whose unit of parallel work is derived from the row count and
        thread count.
    chunk_size : int, optional
        Deprecated alias for ``fallback_chunk_size``. It used to mean two
        things — this, and the Rust kernel's tile — and the tile is now derived.
    score_chunk_size : int, optional
        **Cytome only.** Rows handed to the scoring kernel per call. ``None``
        (default) derives it from ``max_score_chunk_bytes``, the dataset's
        nonzeros per cell and the number of gene sets. Note this also blocks the
        first pass's per-feature sums, so changing it perturbs results in the
        last bits (~1e-2 on a score of order 1) — it is not a free tuning knob.
    max_score_chunk_bytes : int, default 256 MB
        **Cytome only.** Memory budget behind ``score_chunk_size``. Bigger
        chunks amortise the kernel's per-call setup; past a few thousand rows
        the curve is flat, so there is little reason to raise this.
    max_score_batch_cache_bytes : int, default 1 GB
        **Cytome only.** Budget for holding a batch's chunks between the two
        streaming passes, so the second pass does not re-read and re-decompress
        rows the first pass just read (about 45% of pass 1). A batch needs
        roughly ``n_cells * nnz_per_cell * 8`` bytes; batches that do not fit
        simply stream twice, as before.

        Sizing it: on a 200k-cell dataset with 35 batches of 384-13,105 cells,
        the 512 MB default covers 30 of them and buys roughly 10 s per 100 MB
        until every batch fits, then nothing. Raise it if your batches are large
        and you have the memory; set it to 0 to disable caching entirely.

    max_workers : int, optional
        Thread count for Rust backend (1 = single-threaded). Default is 1.

    use_rust : bool, optional
        Try Rust fused matmul-reduce backend if available. Default is True.

    precomputed_knn : ndarray, optional
        Pre-computed KNN indices from ``_precompute_stats()``. If provided,
        skips the KDTree construction and KNN search. Useful when calling
        ``score()`` multiple times on the same expression matrix. Cannot be
        combined with ``ctrl_groupby``.

    ctrl_groupby : str or array-like, optional
        A grouping of the cells, for a dataset in which one cell type is most
        of the cells. Either an array with one value per cell, or the name of
        a column (``adata.obs`` for an AnnData, the cells table for a cytome),
        for example a clustering; cells with a missing value belong to no
        group. Default None: the control genes are matched as before.

        A set's control genes are genes with the same mean and variance as the
        set's genes. Over all cells, those statistics are mostly the dominant
        cell type's, so the controls of that cell type's markers are genes
        that are themselves high in it, and its markers hardly stand above
        them in its own cells. With ``ctrl_groupby``, each gene's mean and
        variance **for the matching of control genes only** are taken on a
        subsample with at most ``ctrl_group_cap`` cells from each group of at
        least ``ctrl_group_min`` cells, so that no cell type sets them by its
        numbers. Nothing else changes: the layer scored and its normalization
        over all cells, ``n_nearest_neighbors``, ``n_ctrl_set``,
        ``random_seed`` and ``exclude_set_genes`` act as without it, every
        cell is scored, and the result has the same shape. With ``cell_mask``
        the subsample is drawn among the cells scored.

        No labels are needed, only a grouping in which the dominant cell type
        does not hold most of the groups; a coarse clustering serves better
        than a fine one (a dominant cell type fills many fine clusters). The
        subsample's rows are read into memory, at most ``ctrl_group_cap``
        times the number of groups.

        What was measured (2026-11-22, with the coarse groups of the
        workflow's first-pass clustering). In the P28 mouse cerebellum, where
        granule cells are 80% of the nuclei (labels of our own), the granule
        cells' set had the highest score in 99% of the granule cells, against
        52% with the usual matching; ``kamon``'s accuracy after smoothing rose
        from 0.77 to 0.96, and the other cell types' fell by 0.02. In seven
        datasets where no cell type holds more than 39% of the cells (34
        comparisons of a dataset, a marker study and a gene matrix), accuracy
        changed by -0.02 to +0.03 (median +0.002) and macro F1 rose in most,
        but in three comparisons accuracy or macro F1 fell by more than 0.01,
        in two of them through the loss of one cell type. So this is an option
        for datasets with a dominant cell type, and it is off by default.

    ctrl_group_cap : int, default 300
        With ``ctrl_groupby``: the most cells taken from a group.

    ctrl_group_min : int, default 20
        With ``ctrl_groupby``: groups with fewer cells give none. If no group
        reaches it, the control genes are matched on all cells, with a
        warning.

    ctrl_group_seed : int, default 0
        With ``ctrl_groupby``: seed of the subsample
        (``np.random.default_rng``; the groups draw in ``np.unique`` order).
        It does not affect ``random_seed``, the seed of the control sets.

    verbosity : int, optional
        Level of verbosity. Default is 0.
    data : AnnData, CytomeDataset or str
        The data. The preferred name for ``adata``.
    compute_on_fly : bool, default True
        Cytome only: normalise the raw layer while streaming rather than
        requiring a materialised layer.
    modality : str, default 'RNA'
        Cytome only: the modality to score.
    batch_size : int, default 1024
        Cytome only: rows per streaming chunk.
    cell_mask : ndarray, optional
        Cytome only: boolean mask or sorted indices of the cells to score;
        the result covers those cells only.
    pvalue_to : {'cells', 'metadata', 'both'}, default 'both'
        Cytome only: where p-values go -- a ``cells`` column, the full
        per-cell table in ``ds.metadata[key_added]``, or both.

    Other Parameters
    ----------------
    verbose
        Deprecated alias for ``verbosity``.

    Returns
    -------
    Single-set mode: None. Modifies ``adata`` in-place.
    Multi-set mode: (score_matrix, gene_set_names, pval_matrix).

    Example
    -------
    >>> import piaso
    >>> # Single gene set
    >>> piaso.tl.score(adata, ['Gene1', 'Gene2', 'Gene3'], key_added='my_score')
    >>>
    >>> # Multiple gene sets (batched, with optional Rust acceleration)
    >>> scores, names, pvals = piaso.tl.score(
    ...     adata, {'SetA': ['Gene1', 'Gene2'], 'SetB': ['Gene3', 'Gene4']},
    ...     compute_pvalues=True, max_workers=8
    ... )
    

    Notes
    -----
    The matched-control-set design and the empirical-null p-value follow
    scDRS (Zhang et al., Nature Genetics 54, 1572-1580, 2022); the idea is
    shared in spirit with AUCell and Vision. One deliberate difference in the
    matching itself: scDRS draws controls from mean-expression x variance
    *bins*, whereas here each gene's controls are its k nearest neighbours in
    (mean, variance) space — a tighter, per-gene match. What differs here is the
    evaluation: all gene sets and all of their control sets are packed into
    one sparse weight matrix and computed as a single matrix multiplication
    per chunk, rather than looping and column-subsetting once per set. The
    loop is O(nnz) per set and grows linearly in the number of controls; the
    matmul is essentially flat (measured 1.95/6.45/24.41 s versus
    0.55/0.62/0.78 s at 20/80/320 sets). The multiplication runs in a Rust
    kernel over streamed chunks, so the same path serves an in-memory AnnData
    and a cytome larger than RAM.
"""
    # `chunk_size` used to mean two things: the Rust kernel's tile AND the
    # Python fallback's dense block. The tile is derived now
    # (see _kernel_tile_rows), so only the second meaning is left, and the name
    # says so. The old name still works.
    if chunk_size is not None:
        warnings.warn(
            "score(chunk_size=...) is deprecated: it now only sizes the "
            "pure-Python fallback's dense block, so it is named "
            "fallback_chunk_size. The Rust kernel's tile is derived "
            "automatically.",
            DeprecationWarning, stacklevel=2,
        )
        fallback_chunk_size = int(chunk_size)
    chunk_size = fallback_chunk_size

    adata = _resolve_data_arg(data, 'score', adata=adata)
    if gene_list is _UNSET:
        raise TypeError("score() missing required argument: 'gene_list'")
    if ctrl_groupby is not None and precomputed_knn is not None:
        raise ValueError(
            "score(): ctrl_groupby and precomputed_knn cannot be combined: precomputed_knn already holds the "
            "genes' neighbours, so the grouping would be ignored. Pass one of the two.")
    if verbose is not None:                    # deprecated alias → verbosity (matches runGDR/infog)
        import warnings as _w
        _w.warn("piaso.tl.score: `verbose` is deprecated; use `verbosity`.", FutureWarning, stacklevel=2)
        verbosity = verbose
    # `layer` is the CANONICAL layer param for BOTH backends (matches runGDR).
    # The `cytome_layer=` alias was removed in 1.2.0 — it never shipped, and
    # letting a deprecated alias override the canonical param was the source of
    # the `KeyError: 'counts'` bug (regulonActivity forwarded a stale
    # cytome_layer='counts' that clobbered layer='infog').
    if layer is _UNSET:
        layer = 'infog'        # documented default (both backends). Explicit None = the base/raw matrix:
                               # AnnData → adata.X; cytome → {modality}_counts (mapped just below).
    # A .cytome path is as valid an input as an open Dataset (the docstring
    # says so): open it, score, close it. It used to reach the AnnData branch.
    from ..utils._cytome_compat import _is_path_like, is_cytome_input, open_cytome
    if _is_path_like(adata):
        if not is_cytome_input(adata):
            raise TypeError(f"score(): a path must point at a .cytome file, got {str(adata)!r}.")
        with open_cytome(adata) as _ds:
            return score(
                _ds, gene_list, gene_weights=gene_weights, n_nearest_neighbors=n_nearest_neighbors,
                leaf_size=leaf_size, layer=layer, random_seed=random_seed, n_ctrl_set=n_ctrl_set,
                exclude_set_genes=exclude_set_genes, key_added=key_added, compute_pvalues=compute_pvalues,
                fallback_chunk_size=fallback_chunk_size, max_workers=max_workers, use_rust=use_rust,
                compute_on_fly=compute_on_fly, precomputed_knn=precomputed_knn, verbosity=verbosity,
                modality=modality, batch_size=batch_size, cell_mask=cell_mask,
                score_chunk_size=score_chunk_size, max_score_chunk_bytes=max_score_chunk_bytes,
                max_score_batch_cache_bytes=max_score_batch_cache_bytes, pvalue_to=pvalue_to,
                ctrl_groupby=ctrl_groupby, ctrl_group_cap=ctrl_group_cap, ctrl_group_min=ctrl_group_min,
                ctrl_group_seed=ctrl_group_seed)
    # --- Cytome streaming dispatch ---
    if _is_cytome_dataset(adata):
        if layer is None:      # a cytome has no `.X`; None means the raw matrix = {modality}_counts
            layer = "counts"   # (mirrors `_get_infog_chunk_iterator`'s `layer or 'counts'`)
        cell_mask = _cell_mask_array(cell_mask, adata.n_cells)
        _multi = isinstance(gene_list, (dict, pd.DataFrame)) or (
            isinstance(gene_list, list) and len(gene_list) > 0
            and isinstance(gene_list[0], (list, np.ndarray))
        )
        if _multi:
            return _score_streaming_multi(
                adata, gene_list, gene_weights=gene_weights,
                n_nearest_neighbors=n_nearest_neighbors, leaf_size=leaf_size,
                modality=modality, layer=layer,
                random_seed=random_seed, n_ctrl_set=n_ctrl_set,
                exclude_set_genes=exclude_set_genes,
                compute_pvalues=compute_pvalues,
                max_workers=max_workers, use_rust=use_rust,
                compute_on_fly=compute_on_fly,
                precomputed_knn=precomputed_knn,
                batch_size=batch_size, verbosity=verbosity,
                cell_mask=cell_mask,
                score_chunk_size=score_chunk_size,
                max_score_chunk_bytes=max_score_chunk_bytes,
                max_score_batch_cache_bytes=max_score_batch_cache_bytes,
                ctrl_groupby=ctrl_groupby, ctrl_group_cap=ctrl_group_cap,
                ctrl_group_min=ctrl_group_min, ctrl_group_seed=ctrl_group_seed,
            )
        else:
            # Single gene set via cytome: wrap in dict, call multi, unwrap
            wrapped = {"_single": gene_list}
            wrapped_weights = [gene_weights] if gene_weights is not None else None
            sm, _names, pm = _score_streaming_multi(
                adata, wrapped, gene_weights=wrapped_weights,
                n_nearest_neighbors=n_nearest_neighbors, leaf_size=leaf_size,
                modality=modality, layer=layer,
                random_seed=random_seed, n_ctrl_set=n_ctrl_set,
                exclude_set_genes=exclude_set_genes,
                compute_pvalues=compute_pvalues,
                max_workers=max_workers, use_rust=use_rust,
                compute_on_fly=compute_on_fly,
                precomputed_knn=precomputed_knn,
                batch_size=batch_size, verbosity=verbosity,
                cell_mask=cell_mask,
                score_chunk_size=score_chunk_size,
                max_score_chunk_bytes=max_score_chunk_bytes,
                max_score_batch_cache_bytes=max_score_batch_cache_bytes,
                ctrl_groupby=ctrl_groupby, ctrl_group_cap=ctrl_group_cap,
                ctrl_group_min=ctrl_group_min, ctrl_group_seed=ctrl_group_seed,
            )
            score_val = sm[:, 0]
            pval = pm[:, 0] if pm is not None else None
            if key_added is not None:
                _write_cytome_score(adata, key_added, score_val, pval, compute_pvalues,
                                    pvalue_to, cell_mask, verbosity)
            return score_val, _names, pval

    # No global seeding: the draws below use local RandomState instances, which
    # reproduce the same stream without disturbing the caller.

    # cell_mask on AnnData: score the selected cells only (the result has their
    # rows, as on a cytome) and write any named result to the CALLER's object,
    # NaN for the cells outside the mask, as the cytome path does. The rows are
    # cut from the one matrix scored; scoring adata[mask].copy() copied every
    # layer and then received the single-set results, which were lost with it.
    _mask = _cell_mask_array(cell_mask, adata.n_obs)

    # --- Determine mode: single gene set vs multiple ---
    _multi = isinstance(gene_list, (dict, pd.DataFrame)) or (
        isinstance(gene_list, list) and len(gene_list) > 0
        and isinstance(gene_list[0], (list, np.ndarray))
    )

    # --- Expression matrix and shared stats ---
    if layer is not None and layer not in adata.layers:
        raise KeyError(
            f"piaso.tl.score: layer '{layer}' not found in adata.layers "
            f"(available: {list(adata.layers)}). Create it (e.g. piaso.tl.score/normalize to make "
            f"'infog'), pass an existing layer, or pass layer=None to use adata.X.")
    _X = adata.layers[layer] if layer is not None else adata.X
    if _mask is not None:
        _X = _take_rows(_X, _mask)
    cellxgene = _as_scoring_csr(
        _X, what=f"adata.layers[{layer!r}]" if layer is not None else "adata.X",
    )
    del _X
    n_cells, n_genes = cellxgene.shape
    obs_index = adata.obs_names if _mask is None else adata.obs_names[_mask]
    var_names_to_idx = _name_to_indices(adata.var_names)
    if precomputed_knn is not None:
        knn_idx = precomputed_knn
    else:
        # ctrl_groupby: the genes' mean and variance, for the matching of the
        # control genes only, on a subsample that weighs the groups alike
        # (None: on all the cells scored, as before).
        _ctrl_rows = _ctrl_groupby_rows(ctrl_groupby, adata.n_obs, obs=adata.obs, mask=_mask,
                                        cap=ctrl_group_cap, min_cells=ctrl_group_min, seed=ctrl_group_seed,
                                        verbosity=verbosity)
        # Resolved before the tree is queried, so only the rows control sampling
        # will read get computed — same shortcut the cytome path takes.
        knn_idx = _precompute_stats(
            cellxgene if _ctrl_rows is None else cellxgene[_ctrl_rows],
            n_nearest_neighbors * (2 if exclude_set_genes else 1), leaf_size,
            query_rows=_gene_set_query_rows(
                _gene_list_feature_indices(gene_list, var_names_to_idx), n_genes),
        )

    # --- Rust backend (multi-set only): the multiply and reduce. The control
    # genes are always drawn in numpy (_draw_controls), so a missing extension
    # changes the speed, never the control sets or the scores. The fused
    # kernel `score_complete`, which drew its own controls with a different
    # generator (1.1.0 to 1.2.6), is no longer called.
    _rust_fmr = None
    _rust_fmr32 = None
    if use_rust and _multi:
        try:
            from piaso._piaso import fused_matmul_reduce
            _rust_fmr = fused_matmul_reduce
            try:
                from piaso._piaso import fused_matmul_reduce_f32
                _rust_fmr32 = fused_matmul_reduce_f32
            except ImportError:
                _rust_fmr32 = None
        except ImportError:
            # Python de-dupes identical warnings per call site, so loops won't
            # spam. Pass use_rust=False to silence intentionally.
            warnings.warn(
                "score(use_rust=True): the compiled Rust backend "
                "(piaso._piaso.fused_matmul_reduce) is unavailable; falling back to "
                "the pure-Python multiply (slower, with the same control sets and "
                "the same scores). Rebuild the extension (maturin develop / pip "
                "install with a Rust toolchain) for the fast path, or pass "
                "use_rust=False to silence.",
                RuntimeWarning,
                stacklevel=2,
            )
            if verbosity > 0:
                print("Rust backend not available. Using Python backend. "
                      "Reinstall with: pip install piaso-tools (requires Rust toolchain for source builds)")

    if _multi:
        # ================================================================
        # MULTI GENE SET PATH — batched matmul with optional Rust
        # ================================================================

        # Parse gene_list into {name: [gene_names]}
        if isinstance(gene_list, pd.DataFrame):
            parsed = {}
            for col in gene_list.columns:
                genes = gene_list[col].dropna().tolist()
                if genes:
                    parsed[col] = genes
        elif isinstance(gene_list, dict):
            parsed = gene_list
        else:  # list of lists
            parsed = {f"GeneSet_{i}": gs for i, gs in enumerate(gene_list)}

        # key_added names a *single* set's column. With many sets each one is
        # named by its own key, so key_added has nothing to name and was being
        # dropped in silence -- the caller then plotted the name they passed
        # and got "key not found", which points at the plot rather than here.
        # One set in a dict is still one set, and the documented contract
        # for a single set is obs[key_added]. Warning there and writing
        # nothing sent the caller to plot a column never created.
        if key_added is not None and len(parsed) > 1:
            import warnings as _warnings
            _warnings.warn(
                f"score(): key_added={key_added!r} is ignored when gene_list "
                f"holds several sets -- each score is named by its own key "
                f"({', '.join(list(parsed)[:3])}"
                f"{', ...' if len(parsed) > 3 else ''}). Pass a single list of "
                f"genes if you want key_added to name the result.",
                UserWarning, stacklevel=2)

        # Map gene names to indices (a repeated name to all its columns, as on a
        # cytome); a set with no gene in the data is left out, and said so.
        gene_set_names, gene_sets_indices, weights_list, _dropped = _resolve_gene_sets(
            parsed, gene_weights, var_names_to_idx)

        n_sets = len(gene_set_names)
        if n_sets == 0:
            raise ValueError(
                f"No valid gene sets found: none of the {len(parsed)} gene set(s) has a gene in "
                f"adata.var_names (named like {list(adata.var_names[:5])}).")
        _warn_unmatched_sets(_dropped, len(parsed), "adata.var_names")

        # --- Control blocks (numpy draws) + the multiply (Rust when available) ---
        all_ctrl_rows, all_ctrl_cols, all_ctrl_data = [], [], []
        query_scores = np.zeros((n_cells, n_sets), dtype=np.float64)
        scaling_factors = np.zeros(n_sets, dtype=np.float64)
        _ctrl_report = {}

        for gs_idx in range(n_sets):
            gene_idx = gene_sets_indices[gs_idx]
            weights = weights_list[gs_idx]
            n_gs = len(gene_idx)
            ctrl_sampled = _draw_controls(knn_idx[gene_idx], n_ctrl_set, random_seed,
                                          members=gene_idx if exclude_set_genes else None,
                                          k=n_nearest_neighbors, report=_ctrl_report)

            # One COO for all sets with a column offset per set — see the
            # cytome path for why this is equivalent to n_sets blocks + hstack.
            all_ctrl_rows.append(ctrl_sampled.ravel())
            all_ctrl_cols.append(
                np.repeat(np.arange(n_ctrl_set, dtype=np.int64), n_gs)
                + gs_idx * n_ctrl_set
            )
            all_ctrl_data.append(np.tile(weights, n_ctrl_set))

            scaling_factors[gs_idx] = np.median(weights) * n_gs
        _warn_short_controls(_ctrl_report)

        # Query scores for every gene set in one matmul rather than a
        # column-subset per set inside the loop above — same change as the
        # cytome path, same reason (see _gene_set_weight_matrix).
        _W_query = _gene_set_weight_matrix(gene_sets_indices, weights_list, n_genes)
        _q = cellxgene @ _W_query
        query_scores[:] = _q.toarray() if sparse.issparse(_q) else np.asarray(_q)

        _big_ctrl_coo = sparse.coo_matrix(
            (
                np.concatenate(all_ctrl_data),
                (np.concatenate(all_ctrl_rows), np.concatenate(all_ctrl_cols)),
            ),
            shape=(n_genes, n_sets * n_ctrl_set),
        )

        # Batched matrix multiply
        if _rust_fmr is not None:
            big_ctrl_csr = _big_ctrl_coo.tocsr()
            # in row blocks whose non-zeros fit the kernel's int32 row pointers
            ctrl_means, pval_matrix = _fused_matmul_reduce_rows(
                _rust_fmr, _rust_fmr32, cellxgene, big_ctrl_csr.data,
                big_ctrl_csr.indices.astype(np.int32, copy=False),
                big_ctrl_csr.indptr.astype(np.int32, copy=False),
                big_ctrl_csr.shape[1], query_scores, n_sets=n_sets, n_ctrl_set=n_ctrl_set,
                max_workers=max_workers, compute_pvalues=compute_pvalues)
        else:
            # Python fallback: chunked dense conversion
            big_ctrl = _big_ctrl_coo.tocsc()
            ctrl_means = np.zeros((n_cells, n_sets), dtype=np.float64)
            pval_matrix = np.zeros((n_cells, n_sets), dtype=np.float64) if compute_pvalues else None

            for c_start in range(0, n_cells, chunk_size):
                c_end = min(c_start + chunk_size, n_cells)

                chunk = cellxgene[c_start:c_end] @ big_ctrl
                if sparse.issparse(chunk):
                    chunk_dense = chunk.toarray()
                else:
                    chunk_dense = np.asarray(chunk)

                # Reshape to (chunk_size, n_sets, n_ctrl_set)
                chunk_3d = chunk_dense.reshape(c_end - c_start, n_sets, n_ctrl_set)
                ctrl_means[c_start:c_end] = chunk_3d.mean(axis=2)

                if compute_pvalues:
                    q_chunk = query_scores[c_start:c_end]
                    n_greater = np.sum(chunk_3d >= q_chunk[:, :, None], axis=2)
                    pval_matrix[c_start:c_end] = (n_greater + 1) / (n_ctrl_set + 1)

        # Background-subtracted scores
        score_matrix = (query_scores / scaling_factors[None, :]) - (ctrl_means / scaling_factors[None, :])
        if key_added is not None and len(gene_set_names) == 1:
            _write_single_set_result(adata, key_added, score_matrix,
                                     pval_matrix, verbosity, mask=_mask)
        return score_matrix, gene_set_names, pval_matrix

    else:
        # ================================================================
        # SINGLE GENE SET PATH — full p-value suite, stores in adata
        # ================================================================

        # Ensure gene_weights is correctly initialized
        _weights_were_supplied = gene_weights is not None
        if gene_weights is None:
            gene_weights = np.ones(len(gene_list), dtype=float)
        elif len(gene_weights) != len(gene_list):
            raise ValueError(f"Length mismatch: the input gene_weights ({len(gene_weights)}) and gene_list ({len(gene_list)}) must be the same.")

        # Only keep genes in adata.var_names
        filtered_genes = []
        filtered_weights = []
        filtered_out_genes = []
        for gene, weight in zip(gene_list, gene_weights):
            if gene in var_names_to_idx:
                filtered_genes.append(gene)
                filtered_weights.append(weight)
            else:
                filtered_out_genes.append(gene)

        if not filtered_genes:
            # An empty set used to come back as an all-NaN column that looked
            # like a score; the multi-set path raises for the same input.
            raise ValueError(
                f"score(): none of the {len(filtered_out_genes)} gene(s) of the gene set is in "
                f"adata.var_names (e.g. {filtered_out_genes[:5]}); there is nothing to score.")

        gene_list = filtered_genes
        gene_weights = np.array(filtered_weights, dtype=float)
        if _weights_were_supplied:
            gene_weights = _check_gene_weights(gene_weights)

        n_filtered_genes = len(filtered_out_genes)
        if verbosity > 0 and n_filtered_genes > 0:
            print(f"Note: {n_filtered_genes} genes were not found in adata.var_names and are excluded from scoring: {', '.join(filtered_out_genes[:10])} {'...' if n_filtered_genes > 10 else ''}")

        # Each gene's columns (a repeated name has several, scored together as
        # on a cytome), each with the gene's weight. The query side is read from
        # the scored CSR matrix, so a dense layer works here as it does in the
        # multi-set path (adata[:, genes].layers[...] was an ArrayView there).
        gene_idx, _w = [], []
        for g, w in zip(gene_list, gene_weights):
            for j in var_names_to_idx[g]:
                gene_idx.append(j)
                _w.append(w)
        gene_idx = np.asarray(gene_idx, dtype=np.int64)
        gene_weights = np.asarray(_w, dtype=float)
        cellxgene_subset = cellxgene[:, gene_idx]
        gene_list_knn_idx = knn_idx[gene_idx]

        # Control genes: the one sampler every path uses
        n_genes_gs = len(gene_idx)
        _ctrl_report = {}
        ctrl_sampled = _draw_controls(gene_list_knn_idx, n_ctrl_set, random_seed,
                                      members=gene_idx if exclude_set_genes else None,
                                      k=n_nearest_neighbors, report=_ctrl_report)
        _warn_short_controls(_ctrl_report)

        # Build sparse control weight matrix (vectorized)
        rows = ctrl_sampled.ravel()
        cols = np.repeat(np.arange(n_ctrl_set, dtype=np.int32), n_genes_gs)
        data = np.tile(gene_weights, n_ctrl_set)
        ctrl_gene_weight = sparse.csr_matrix(
            (data, (rows, cols)), shape=(n_genes, n_ctrl_set)
        )

        cellxgene_ctrl = cellxgene @ ctrl_gene_weight

        # Query scores
        cellxgene_query = np.ravel(cellxgene_subset.multiply(gene_weights).sum(axis=1))

        # --- P-values ---
        from statsmodels.stats.multitest import multipletests

        # Monte Carlo p-values
        n_greater = np.sum(cellxgene_ctrl >= cellxgene_query[:, None], axis=1)
        p_value_monte_carlo = np.ravel((n_greater + 1) / (n_ctrl_set + 1))
        nlog10_p_value_monte_carlo = -np.log10(p_value_monte_carlo)
        pooled_p_monte_carlo_FDR = multipletests(p_value_monte_carlo, method="fdr_bh")[1]
        nlog10_pooled_p_monte_carlo_FDR = -np.log10(pooled_p_monte_carlo_FDR)

        # Pooled empirical p-values
        pooled_p = _get_p_from_empi_null(cellxgene_query, cellxgene_ctrl.toarray().flatten())
        nlog10_pooled_p = -np.log10(pooled_p)
        pooled_p_FDR = multipletests(pooled_p, method="fdr_bh")[1]
        nlog10_pooled_p_FDR = -np.log10(pooled_p_FDR)

        # Background and final score
        BG = np.ravel(cellxgene_ctrl.mean(axis=1))
        scaling_factor = np.median(gene_weights) * n_genes_gs
        cellxgene_query = cellxgene_query / scaling_factor
        BG = BG / scaling_factor
        score_val = cellxgene_query - BG

        score_pval_res = {
            "score": score_val,
            "score_query": cellxgene_query,
            "score_ctrl_average": BG,
            "pval_mc": p_value_monte_carlo,
            "nlog10_pval_mc": nlog10_p_value_monte_carlo,
            "pval_mc_FDR": pooled_p_monte_carlo_FDR,
            "nlog10_pval_mc_FDR": nlog10_pooled_p_monte_carlo_FDR,
            "pval": pooled_p,
            "nlog10_pval": nlog10_pooled_p,
            "pval_FDR": pooled_p_FDR,
            "nlog10_pval_FDR": nlog10_pooled_p_FDR
        }

        df_score_pval_res = pd.DataFrame(index=obs_index, data=score_pval_res, dtype=np.float32)

        _out_key = key_added if key_added is not None else 'INFOG_score'
        if _mask is None:
            adata.obs[_out_key] = score_val
            adata.uns[_out_key] = df_score_pval_res
        else:
            # every cell of the caller's object, NaN where it was not scored
            _full = np.full(adata.n_obs, np.nan, dtype=np.float64)
            _full[_mask] = score_val
            adata.obs[_out_key] = _full
            _table = pd.DataFrame(np.nan, index=adata.obs_names, columns=df_score_pval_res.columns,
                                  dtype=np.float32)
            _table.iloc[np.flatnonzero(_mask)] = df_score_pval_res.to_numpy()
            adata.uns[_out_key] = _table
        if verbosity > 0:
            print(f"Finished. The scores are saved in adata.obs['{_out_key}'] and the scores, P values are saved in adata.uns['{_out_key}'].")