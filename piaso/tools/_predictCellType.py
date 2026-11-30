from ._runGDR import runGDR, calculateScoreParallel


from ..utils._cytome_compat import _is_cytome_dataset_obj as _is_cytome
from ..utils._cytome_compat import open_cytome_sync as _open_cytome


import numpy as np
import pandas as pd
from scipy import stats
from anndata import AnnData
from sklearn.decomposition import TruncatedSVD
from typing import Optional


def _holds_integer_counts(X, n_sample: int = 10_000) -> bool:
    """True when the stored values of ``X`` (a sample of them) are integers."""
    from ._normalization import _sample_stored_values
    vals = _sample_stored_values(X, n=n_sample)
    if vals.size == 0 or np.issubdtype(vals.dtype, np.integer):
        return True
    vals = np.asarray(vals, dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    return bool(vals.size == 0 or np.allclose(vals, np.round(vals)))


def _missing_log1p_layer(adata, layer, what):
    """True when ``layer`` is absent and is the ``'log1p'`` this module can build.

    ``predictCellTypeByGDR`` reads ``layers['log1p']`` by default. A cytome
    query arrives as raw counts, and many AnnData objects hold counts in
    ``.X`` with no log1p layer, so the default raised ``KeyError: 'log1p'``.
    The one layer built here is the one the default names: ``log1p`` of the
    counts normalised to 1e4 per cell (:func:`piaso.pp.normalize_log1p`),
    and only from a ``.X`` that holds integer counts -- applied to values that
    are already normalised it would log them twice. Any other missing layer is
    an error that names what is there.
    """
    if layer is None or layer in adata.layers:
        return False
    if layer == "log1p" and _holds_integer_counts(adata.X):
        return True
    hint = (" .X does not hold integer counts, so 'log1p' is not computed from it; "
            "add the layer, or pass the name of the one to use."
            if layer == "log1p" else "")
    raise KeyError(
        f"predictCellTypeByGDR: {what} has no layer {layer!r} "
        f"(layers: {list(adata.layers)}).{hint}")


def _log1p_of_counts(X):
    """``piaso.pp.normalize_log1p`` of a counts matrix, over all of its genes."""
    from ..preprocessing._normalize_log1p import normalize_log1p
    tmp = AnnData(X=X)
    normalize_log1p(tmp, key_added="log1p")
    return tmp.layers["log1p"]


### Predict cell types using GDR
### Firstly packaged as a function on April 10, 2024
def predictCellTypeByGDR(
    adata,
    adata_ref,
    layer:str='log1p',
    layer_reference:str='log1p',
    reference_groupby:str='CellTypes',
    query_groupby:str='Leiden',
    mu:float=10.0,
    n_genes:int=15,
    return_integration:bool=False,
    use_highly_variable:bool=True,
    n_highly_variable_genes:int=5000,
    n_svd_dims:int=50, ### SVD
    resolution:float=1.0,
    scoring_method:str=None,
    key_added:str=None,
    verbosity: int=0,
    modality: Optional[str] = "RNA",
    cytome_layer: str = "counts",
    neighbors_kwargs: Optional[dict] = None,
):
    """
    Predicts cell types in a query dataset (`adata`) using the GDR dimensionality reduction method based on a reference dataset (`adata_ref`).
    To use GDR for dimensionality reduction, please refer to `piaso.tl.runGDR` or `piaso.tl.runGDRParallel`.

    Parameters
    ----------
    adata : AnnData
        The query single-cell AnnData object for which cell types are to be predicted.

    adata_ref : AnnData
        The reference single-cell AnnData object with known cell type annotations.

    layer : str, optional (default: 'log1p')
        The layer in `adata` to use for gene expression data. If `None`, uses the `.X` matrix.
        When the layer is ``'log1p'`` and absent, it is computed from ``.X``
        (library size normalised to 1e4, then log1p) provided ``.X`` holds
        integer counts, as a cytome query does; any other absent layer raises.

    layer_reference : str, optional (default: 'log1p')
        The layer in `adata_ref` to use for reference gene expression data. If `None`, uses the `.X` matrix.
        An absent ``'log1p'`` is computed as for ``layer``.

    reference_groupby : str, optional (default: 'CellTypes')
        The column in `adata_ref.obs` used to define reference cell type groupings.

    query_groupby : str, optional (default: 'Leiden')
        The column in `adata.obs` used to for GDR dimensionality reduction, such as clusters identified using Leiden or Louvain algorithms.

    mu : float, optional (default: 10.0)
        A regularization parameter for controlling the gene expression specificity, used in COSG (marker gene identification) and GDR.

    n_genes : int, optional (default: 15)
        The number of top specific genes per group, used in COSG and GDR.

    return_integration : bool, optional (default: False)
        If `True`, the function will return the integrated low-dimensional cell embeddings of the query dataset and reference dataset.

    use_highly_variable : bool, optional (default: True)
        Whether to use highly variable genes, used in GDR.

    n_highly_variable_genes : int, optional (default: 5000)
        The number of highly variable genes to select, if `use_highly_variable` is `True`, used in GDR.

    n_svd_dims : int, optional (default: 50)
        The number of dimensions to retain during SVD, used in GDR.

    resolution : float, optional (default: 1.0)
        Resolution parameter for clustering, used in GDR.

    scoring_method : str, optional (default: None)
        The method used for gene set scoring, used in GDR.

    key_added : str, optional (default: None)
        A key to add the predicted cell types or integration results to `adata.obs`. If `None`, `CellTypes_gdr` will be used.

    verbosity : int, optional (default: 0)
        The level of logging output. Higher values produce more detailed logs for debugging and monitoring progress.
    modality : str, default 'RNA'
        Cytome only: the modality of the query to read (``None`` also means ``'RNA'``).
    cytome_layer : str, default 'counts'
        Cytome only: the layer read from the query into ``.X``; ``layer``
        is then taken from it (a ``'log1p'`` layer is computed from these counts).
    neighbors_kwargs : dict, optional
        Keywords for the neighbour search of the integration map returned with
        ``return_integration=True`` (:func:`piaso.tl.neighbors`), added after the ones this
        function sets, so that a key given here wins. Since 1.2.9 the search's default is the
        deterministic search; for the search of 1.2.8 and earlier, and so their map, pass
        ``{'backend': 'pynndescent', 'graph_backend': 'umap-learn', 'n_threads': 0}`` (keep
        ``NUMBA_NUM_THREADS`` as it was). The predictions use no search. The embedding,
        ``n_neighbors`` and the seed are this function's, and naming them here is an error, as
        is a key ``neighbors`` does not have. New in 1.2.9.

    Returns
    -------
    None or AnnData
        If `return_integration` is `True`, returns an AnnData object of merged reference and query datasets with integrated
        cell embeddings and predicted cell types. Otherwise, updates `adata` in place with the predicted cell types.

    Example
    -------
    >>> import anndata
    >>> # Load query dataset
    >>> adata = anndata.read_h5ad("query_data.h5ad")
    >>>
    >>> # Load reference dataset with known cell type annotations
    >>> adata_ref = anndata.read_h5ad("reference_data.h5ad")
    >>> 
    >>> # Predict cell types for the query dataset
    >>> piaso.tl.predictCellTypeByGDR(
    >>>     adata=adata,
    >>>     adata_ref=adata_ref,
    >>>     layer='log1p',
    >>>     layer_reference='log1p',
    >>>     reference_groupby='CellTypes',
    >>>     query_groupby='Leiden',
    >>>     mu=10.0,
    >>>     n_genes=20,
    >>>     return_integration=False,
    >>>     use_highly_variable=True,
    >>>     n_highly_variable_genes=3000,
    >>>     n_svd_dims=50,
    >>>     resolution=0.8,
    >>>     key_added='CellTypes_gdr',
    >>>     verbosity=0
    >>> )
    >>> 
    >>> # Access the predicted cell types in the query dataset
    >>> print(adata.obs['CellTypes_gdr'])
    """
    # checked before any work; added to the keywords of the integration map's search
    from ._neighbors import _check_neighbors_kwargs
    _nkw = _check_neighbors_kwargs(neighbors_kwargs, 'predictCellTypeByGDR')
    # --- Cytome dispatch ---
    # A path is opened here and closed on the way out; an open Dataset belongs
    # to the caller and stays open.
    from ..utils._cytome_compat import _is_path_like
    if _is_path_like(adata):
        from ..utils._cytome_compat import open_cytome
        with open_cytome(adata) as _ds:
            return predictCellTypeByGDR(
                _ds, adata_ref, layer=layer, layer_reference=layer_reference,
                reference_groupby=reference_groupby, query_groupby=query_groupby,
                mu=mu, n_genes=n_genes, return_integration=return_integration,
                use_highly_variable=use_highly_variable,
                n_highly_variable_genes=n_highly_variable_genes,
                n_svd_dims=n_svd_dims, resolution=resolution,
                scoring_method=scoring_method, key_added=key_added,
                verbosity=verbosity, modality=modality, cytome_layer=cytome_layer,
                neighbors_kwargs=neighbors_kwargs)
    _cytome_ds = None
    if _is_cytome(adata):
        _cytome_ds = adata
        _modality_for_dispatch = modality if modality is not None else "RNA"
        adata = _cytome_ds.to_anndata(
            modality=_modality_for_dispatch, layer=cytome_layer,
        )

    shared_genes=np.intersect1d(adata_ref.var_names, adata.var_names)
    # A missing 'log1p' is built from the counts over all of a cell's genes,
    # before the reference is cut to the genes it shares with the query, so
    # its library sizes are the ones a stored log1p layer would have used.
    _ref_log1p = None
    if _missing_log1p_layer(adata_ref, layer_reference, "adata_ref"):
        _ref_log1p = _log1p_of_counts(adata_ref.X)[:, adata_ref.var_names.get_indexer(shared_genes)]
    ### Make a copy of the reference anndata before any mutations
    adata_ref=adata_ref[:,shared_genes].copy()
    if layer_reference is not None:
        if _ref_log1p is not None:
            adata_ref.layers[layer_reference] = _ref_log1p
        adata_ref.X=adata_ref.layers[layer_reference]

    adata_ref.obs['gdr_by']=adata_ref.obs[reference_groupby]

    ### Copy query adata before mutating .X. Keep the caller's object: every
    ### result below must land on IT, not on this copy, or the function
    ### announces success and the caller receives nothing.
    _adata_out = adata
    adata = adata.copy()
    adata.obs['gdr_by']=adata.obs[query_groupby]

    if layer is not None:
        # A cytome query arrives as counts in .X, and so does many an AnnData:
        # the default 'log1p' is built from them on this copy, the same way for
        # both (never on the caller's object).
        if _missing_log1p_layer(adata, layer, "the cytome query" if _cytome_ds is not None else "adata"):
            adata.layers[layer] = _log1p_of_counts(adata.X)
        adata.X=adata.layers[layer]
        
    import anndata as ad
    # index_unique: a query and a reference from the same platform share barcodes
    # (10x's AAACCTGAG...-1 in both), and runGDR finds each cell by name, so
    # duplicated names put every shared barcode in twice (X_gdr of shape 2n).
    # The rows keep their order, which is all the code below relies on.
    adata_combine = ad.concat([adata_ref, adata[:, adata_ref.var_names]], label='batch', keys=['0', '1'],
                              index_unique='-')
    ### Needs to be categorical variable
    adata_combine.obs['gdr_by']=adata_combine.obs['gdr_by'].astype('category')
    
    ### Already pre-determined
    # if layer is not None:
        # adata_combine.X=adata_combine.layers[layer]
    
    print("Running GDR for the query dataset and the reference dataset:")

    runGDR(
        adata_combine,
        batch_key='batch',
        n_gene=n_genes,
        groupby='gdr_by',
        mu=mu,
        use_highly_variable=use_highly_variable,
        n_highly_variable_genes=n_highly_variable_genes,
        layer=None, ### Already included or converted in the adata.X
        score_layer=None, ### Already included or converted in the adata.X
        n_svd_dims=n_svd_dims,
        resolution=resolution,
        scoring_method=scoring_method,
        verbosity=verbosity
    )
    
    ### Add a SVD layer
    transformer = TruncatedSVD(n_components=adata_combine.obsm['X_gdr'].shape[1], random_state=10)
    adata_combine.obsm['X_gdr_svd'] = transformer.fit_transform(adata_combine.obsm['X_gdr'])

    
    ### Run Harmony
    from .external import runHarmony as _piaso_harmony
    _piaso_harmony(adata_combine, batch_key='batch', use_rep='X_gdr_svd', key_added='X_gdr_harmony')

    if return_integration:
        from ._neighbors import neighbors as _piaso_neighbors
        from ._umap import umap as _piaso_umap
        _piaso_neighbors(adata_combine, use_rep='X_gdr_harmony', n_neighbors=15, random_state=10, **_nkw)
        _piaso_umap(adata_combine)

    from sklearn import svm
    print("Predicting cell types:")
    clf = svm.SVC(kernel='rbf', 
                  class_weight='balanced',
                  # decision_function_shape='ovo'
                 )

    # The labels come from `gdr_by`, the column both objects carry, not
    # from `reference_groupby`: anndata.concat keeps only the obs columns
    # shared by every object, so a reference-only column such as
    # 'CellTypes' is gone from adata_combine when the query lacks it.
    _ref = adata_combine.obs['batch'] == '0'
    clf.fit(adata_combine[_ref].obsm['X_gdr_harmony'],
            adata_combine.obs.loc[_ref, 'gdr_by'].astype(str).values)
    
    _key = key_added if key_added is not None else 'CellTypes_gdr'
    _pred = clf.predict(adata_combine[adata_combine.obs['batch']=='1'].obsm['X_gdr_harmony'])
    adata.obs[_key] = _pred
    _adata_out.obs[_key] = _pred          # the object the caller passed in
    print("All finished. The predicted cell types are saved as `" + _key + "` in adata.obs.")
    
    
    # --- Write predictions back to cytome ---
    if _cytome_ds is not None:
        _key = key_added if key_added is not None else 'CellTypes_gdr'
        _cytome_ds.cells[_key] = adata.obs[_key].values
        _cytome_ds.flush()
        if verbosity > 0:
            print(f"Predictions written to cytome cells table column '{_key}'")

    if return_integration:
        return(adata_combine)



    
import numpy as np
import pandas as pd
from scipy import stats

def smoothCellTypePrediction(
    adata, 
    groupby: str, 
    use_rep: str = 'X_pca', 
    k_nearest_neighbors: int = 5, 
    return_confidence: bool = False,
    inplace: bool = True,
    use_existing_adjacency_graph: bool = True,
    use_faiss: bool = False,
    key_added: str = None,
    verbosity: int = 1,
    n_jobs: int = -1
):
    """
    Smooth cell type predictions using k-nearest neighbors in a low-dimensional embedding.
    
    Parameters
    ----------
    adata : AnnData
        AnnData object containing single-cell data
    groupby : str
        Key in adata.obs containing the cell type predictions to smooth
    use_rep : str, default='X_pca'
        Key in adata.obsm containing the low-dimensional embedding to use for finding neighbors
    k_nearest_neighbors : int, default=5
        Number of neighbors to consider (including the cell itself)
    return_confidence : bool, default=False
        Whether to return confidence scores (proportion of neighbors with the majority label)
    inplace : bool, default=True
        Whether to modify adata inplace or return a copy
    use_existing_adjacency_graph : bool, default=True
        Whether to use existing neighborhood graph (adata.obsp['connectivities']) if available
    use_faiss : bool, default=False
        Whether to use FAISS for faster neighbor search (requires faiss package)
    key_added : str or None, default=None
        If provided, use this key as the output key in adata.obs instead of '{groupby}_smoothed'
    verbosity : int, default=1
        Level of verbosity (0=no output, 1=basic info, 2=detailed info)
    n_jobs : int, default=-1
        Number of jobs for parallel processing. -1 means using all processors.
        
    Returns
    -------
    If inplace=True:
        None, but adds 'groupby_smoothed' (or key_added) to adata.obs
        If return_confidence=True, also adds 'groupby_confidence' (or key_added_confidence) to adata.obs
    If inplace=False:
        Copy of adata with added columns
        
    Examples
    --------
    >>> import piaso
    >>> 
    >>> # Basic usage
    >>> piaso.tl.smoothCellTypePrediction(
    ...     adata, 
    ...     groupby='CellTypes_pred',
    ...     use_rep='X_pca',
    ...     key_added='CellTypes_pred_smoothed'
    ... )
    >>> 
    >>> # With confidence scores
    >>> piaso.tl.smoothCellTypePrediction(
    ...     adata, 
    ...     groupby='CellTypes_pred',
    ...     k_nearest_neighbors=15,
    ...     return_confidence=True,
    ...     key_added='CellTypes_pred_smoothed'
    ... )
    """
    # ---------------- cytome (Dataset or path): label + embedding proxy ----
    # KNN smoothing touches ONE obs column and ONE embedding — never the
    # matrix — so the cytome path reads exactly those two arrays, runs the
    # same logic, and writes the smoothed column(s) back into ds.cells.
    from ..utils._cytome_compat import _is_cytome_dataset_obj as _is_cy
    if isinstance(adata, str) or _is_cy(adata):
        if not inplace:
            raise ValueError(
                "inplace=False is AnnData-only: a cytome is a file and the "
                "smoothed labels are written into it (ds.cells).")
        from ..utils._cytome_compat import open_cytome_sync as _open_cy
        from ..plotting._plotEmbedding import _resolve_cytome_basis
        import anndata as _ad
        import scipy.sparse as _sp

        def _run(ds):
            if groupby not in ds.cells:
                raise ValueError(f"Group key '{groupby}' not found in ds.cells")
            emb = np.asarray(ds.embeddings[_resolve_cytome_basis(ds, use_rep)])
            proxy = _ad.AnnData(X=_sp.csr_matrix((emb.shape[0], 1),
                                                 dtype=np.float32))
            proxy.obs[groupby] = pd.Categorical(np.asarray(ds.cells[groupby]))
            proxy.obsm[use_rep] = emb
            smoothCellTypePrediction(
                proxy, groupby=groupby, use_rep=use_rep,
                k_nearest_neighbors=k_nearest_neighbors,
                return_confidence=return_confidence, inplace=True,
                key_added=key_added, use_faiss=use_faiss,
                use_existing_adjacency_graph=False,
                verbosity=verbosity, n_jobs=n_jobs)
            _key = key_added if key_added is not None else f"{groupby}_smoothed"
            ds.cells[_key] = np.asarray(proxy.obs[_key])
            if return_confidence:
                # mirror the AnnData body's naming exactly
                _ck = (f"{key_added}_confidence" if key_added is not None
                       else f"{_key}_confidence")
                ds.cells[_ck] = np.asarray(proxy.obs[_ck], dtype=float)
            ds.flush()

        if isinstance(adata, str):
            with _open_cy(adata) as ds:
                _run(ds)
        else:
            _run(adata)
        return None

    # Input validation
    if groupby not in adata.obs:
        raise ValueError(f"Group key '{groupby}' not found in adata.obs")

    if verbosity > 0:
        print(f"Smoothing cell type predictions from '{groupby}' using {k_nearest_neighbors}-nearest neighbors")

    # Get original predictions
    original_predictions = adata.obs[groupby]

    # Create result
    adata = adata.copy() if not inplace else adata

    has_neighbors = ('neighbors' in adata.uns and 'connectivities' in adata.obsp
                     and use_existing_adjacency_graph)
    if verbosity > 1:
        if has_neighbors:
            print("Using existing neighborhood graph from adata.obsp['connectivities'] "
                  "(each cell and its strongest connections)")
        else:
            print(f"Computing new neighborhood graph using embedding from adata.obsm['{use_rep}']")

    # The neighbors -- each cell itself and its k - 1 nearest (or strongest)
    # others -- are chosen by the one helper smooth_by='scores' also uses, so the
    # two smoothing modes always pool the same cells.
    nbrs = _smoothing_neighbors(adata, use_rep, k_nearest_neighbors, use_existing_adjacency_graph,
                                use_faiss, n_jobs, verbosity)
    smoothed_predictions, confidence_scores, n_votes = _majority_vote(nbrs, original_predictions)
    cells_with_insufficient_neighbors = int((n_votes < min(int(k_nearest_neighbors), adata.n_obs)).sum())

    # Add smoothed predictions to the result
    smoothed_key = key_added if key_added is not None else f"{groupby}_smoothed"

    # Convert array to pandas categorical
    if hasattr(original_predictions, 'cat'):
        adata.obs[smoothed_key] = pd.Categorical(
            smoothed_predictions,
            categories=original_predictions.cat.categories
        )
    else:
        adata.obs[smoothed_key] = smoothed_predictions

    # Add confidence scores if requested
    if return_confidence:
        confidence_key = f"{smoothed_key}_confidence" if key_added is None else f"{key_added}_confidence"
        adata.obs[confidence_key] = confidence_scores

    # Report results
    if verbosity > 0:
        print(f"Smoothed predictions stored in adata.obs['{smoothed_key}']")
        if return_confidence:
            print(f"Confidence scores stored in adata.obs['{confidence_key}']")

        # Calculate how many labels changed
        changed = (adata.obs[smoothed_key] != original_predictions).sum()
        change_percent = (changed / len(adata)) * 100
        print(f"Modified {changed} cell labels ({change_percent:.2f}% of total)")

        # Report cells with insufficient neighbors
        if cells_with_insufficient_neighbors > 0:
            insufficient_percent = (cells_with_insufficient_neighbors / len(adata)) * 100
            print(f"Warning: {cells_with_insufficient_neighbors} cells ({insufficient_percent:.2f}%) had fewer than "
                  f"{k_nearest_neighbors} cells to pool (themselves included) in the connectivity matrix")

        if verbosity > 1:
            # Show distribution of confidence scores
            if return_confidence:
                confidence_mean = np.nanmean(confidence_scores)
                confidence_median = np.nanmedian(confidence_scores)
                print(f"Confidence scores: mean={confidence_mean:.3f}, median={confidence_median:.3f}")

            # Show before/after distribution of labels
            orig_counts = original_predictions.value_counts()
            new_counts = adata.obs[smoothed_key].value_counts()
            print("\nLabel distribution before and after smoothing:")
            for cat in sorted(set(list(orig_counts.index) + list(new_counts.index)), key=str):
                orig_count = orig_counts.get(cat, 0)
                new_count = new_counts.get(cat, 0)
                diff = new_count - orig_count
                diff_sign = "+" if diff > 0 else ""
                print(f"  {cat}: {orig_count} → {new_count} ({diff_sign}{diff})")

    if not inplace:
        return adata


def _majority_vote(nbrs, labels, block_cells: int = 1 << 24):
    """Each cell's most common label among its neighbors (rows of ``nbrs``).

    ``nbrs`` is the cells x cells indicator of :func:`_smoothing_neighbors`.
    Ties go to the smallest label in sort order, which is what the per-cell
    loop this replaces did (``np.unique`` sorts, and ``scipy.stats.mode``
    returns the smallest mode). A missing label (NaN / None) casts no vote; a
    cell whose neighbors are all unlabelled stays unlabelled. The confidence
    is the winning label's count over the number of neighbors pooled, as
    before. Done as one sparse product over blocks of cells instead of a
    Python loop with a ``mode`` per cell.

    Returns ``(labels, confidence, n_pooled)``.
    """
    import scipy.sparse as sp
    lab = pd.Series(np.asarray(labels, dtype=object))
    n = len(lab)
    valid = lab.notna().to_numpy()
    uniq = np.unique(lab[valid].to_numpy())
    codes = np.full(n, -1, dtype=np.int64)
    if uniq.size:
        codes[valid] = np.searchsorted(uniq, lab[valid].to_numpy())
    n_labels = max(int(uniq.size), 1)
    onehot = sp.csr_matrix((np.ones(int(valid.sum())), (np.flatnonzero(valid), codes[valid])),
                           shape=(n, n_labels))
    nbrs = sp.csr_matrix(nbrs)
    n_pooled = np.asarray(nbrs.sum(axis=1)).ravel()
    best = np.full(n, -1, dtype=np.int64)
    best_count = np.zeros(n, dtype=np.float64)
    step = max(1, int(block_cells) // n_labels)
    for a in range(0, n, step):
        b = min(a + step, n)
        counts = (nbrs[a:b] @ onehot).toarray()
        best[a:b] = counts.argmax(axis=1)
        best_count[a:b] = counts.max(axis=1)
    best[best_count == 0] = -1
    out = np.empty(n, dtype=object)
    out[:] = np.nan
    has = best >= 0
    out[has] = uniq[best[has]]
    with np.errstate(invalid="ignore", divide="ignore"):
        conf = np.where(has, best_count / np.maximum(n_pooled, 1.0), np.nan)
    return out, conf, n_pooled


import numpy as np
import pandas as pd
from typing import Literal, List, Dict, Union, Optional, Tuple
from scipy.sparse import issparse
from multiprocessing import shared_memory
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from tqdm import tqdm

def _parse_marker_sets(marker_gene_set):
    """``marker_gene_set`` as an ordered ``{name: [genes]}``.

    Mirrors how :func:`piaso.tl.score` parses the same argument, including
    dropping a DataFrame column that is entirely NaN, so that a positional
    weight list lines up with the sets score() actually builds.
    """
    if isinstance(marker_gene_set, pd.DataFrame):
        parsed = {}
        for col in marker_gene_set.columns:
            genes = marker_gene_set[col].dropna().tolist()
            if genes:
                parsed[col] = genes
        return parsed
    if isinstance(marker_gene_set, dict):
        return dict(marker_gene_set)
    return {f"GeneSet_{i}": gs for i, gs in enumerate(marker_gene_set)}


def _resolve_marker_weights(marker_gene_set, marker_gene_weights):
    """Order the per-cell-type weights to match the marker sets.

    Returns the list-of-arrays :func:`piaso.tl.score` expects, or None.

    Note that the weights are **not** normalised, per cell type or globally.
    They do not need to be: score() divides by
    ``median(weights) * len(gene_set)`` and builds its control sets from the
    same weights, so multiplying a cell type's weights by any constant cancels
    exactly -- verified to 1e-15 across a 1000x rescale. Normalising would only
    add a step that changes nothing, and would hide the one case that does
    matter, a median of zero, which score() rejects outright.
    """
    if marker_gene_weights is None:
        return None

    parsed = _parse_marker_sets(marker_gene_set)

    if isinstance(marker_gene_weights, pd.DataFrame):
        # Align by the *gene* column's non-NaN rows, not by dropping NaNs
        # from the weights: a marker frame padded with NaN in the middle of a
        # column would otherwise misalign with a weight frame that was not.
        weights = {}
        for col in marker_gene_weights.columns:
            w = marker_gene_weights[col]
            if (isinstance(marker_gene_set, pd.DataFrame)
                    and col in marker_gene_set.columns
                    and len(w) == len(marker_gene_set[col])):
                mask = marker_gene_set[col].notna().to_numpy()
                weights[col] = w.to_numpy()[mask].tolist()
            else:
                weights[col] = w.dropna().tolist()
    elif isinstance(marker_gene_weights, dict):
        weights = dict(marker_gene_weights)
    else:
        seq = list(marker_gene_weights)
        if len(seq) != len(parsed):
            raise ValueError(
                f"marker_gene_weights has {len(seq)} entries but there are "
                f"{len(parsed)} marker sets. Pass a dict keyed by cell type to "
                f"avoid depending on order.")
        weights = dict(zip(parsed.keys(), seq))

    missing = [name for name in parsed if name not in weights]
    if missing:
        raise ValueError(
            f"marker_gene_weights is missing {len(missing)} of the "
            f"{len(parsed)} marker sets: {missing[:5]}"
            f"{' ...' if len(missing) > 5 else ''}. Weight every set or none.")
    extra = [name for name in weights if name not in parsed]
    if extra:
        raise ValueError(
            f"marker_gene_weights names {len(extra)} set(s) that are not in "
            f"marker_gene_set: {extra[:5]}{' ...' if len(extra) > 5 else ''}.")

    ordered = []
    for name, genes in parsed.items():
        w = np.asarray(weights[name], dtype=float)
        if w.shape[0] != len(genes):
            raise ValueError(
                f"marker_gene_weights[{name!r}] has {w.shape[0]} weights for "
                f"{len(genes)} genes; they must line up one to one, in order.")
        ordered.append(w)
    return ordered


def _smoothing_neighbors(adata, use_rep, k_nearest_neighbors, use_existing_adjacency_graph, use_faiss, n_jobs,
                         verbosity):
    """Each cell's smoothing neighbors, the cell itself included, as one cells x cells CSR indicator.

    With ``use_existing_adjacency_graph`` and a graph in ``adata.obsp['connectivities']``: the cell and its
    ``k_nearest_neighbors - 1`` strongest connections (all of them when it has fewer; equal strengths keep the
    graph's order). Otherwise the ``k_nearest_neighbors`` nearest cells in ``adata.obsm[use_rep]``, which include
    the cell itself (FAISS when asked and installed, else scikit-learn).

    Both rules pool the same number of cells, the cell itself among them, as ``k_nearest_neighbors`` is
    documented. The graph rule used to take ``k_nearest_neighbors`` connections and leave the cell out, since a
    connectivity graph has no self-loops, so a cell's own label never counted there and its vote differed from
    the embedding rule's.
    """
    import scipy.sparse as sp
    n = adata.n_obs
    if use_existing_adjacency_graph and 'neighbors' in adata.uns and 'connectivities' in adata.obsp:
        conn = adata.obsp['connectivities']
        if not isinstance(conn, sp.csr_matrix):
            raise ValueError(
                f"Expected adata.obsp['connectivities'] to be a CSR matrix, but got {type(conn).__name__}. "
                f"Please convert it using `.tocsr()` method.")
        _graph_rep = (adata.uns.get('neighbors', {}).get('params', {}) or {}).get('use_rep')
        if _graph_rep is not None and use_rep is not None and str(_graph_rep) != str(use_rep):
            import warnings as _warnings
            _warnings.warn(
                f"Smoothing on the existing graph, adata.obsp['connectivities'], which was built from "
                f"{_graph_rep!r}, not from use_rep={use_rep!r}. Pass use_existing_adjacency_graph=False to "
                f"smooth on {use_rep!r}.", UserWarning, stacklevel=3)
        k_other = max(int(k_nearest_neighbors) - 1, 0)
        rows = np.repeat(np.arange(n, dtype=np.int64), np.diff(conn.indptr))
        cols = np.asarray(conn.indices, dtype=np.int64)
        vals = np.asarray(conn.data, dtype=np.float64)
        off = (cols != rows) & (vals > 0)          # the cell itself is added below, once
        rows, cols, vals = rows[off], cols[off], vals[off]
        # strongest first within each row; equal strengths keep the graph's order
        order = np.lexsort((np.arange(rows.size), -vals, rows))
        rows, cols = rows[order], cols[order]
        first = np.searchsorted(rows, np.arange(n))
        rank = np.arange(rows.size) - first[rows]
        keep = rank < k_other
        rows = np.concatenate([np.arange(n, dtype=np.int64), rows[keep]])
        cols = np.concatenate([np.arange(n, dtype=np.int64), cols[keep]])
        return sp.csr_matrix((np.ones(rows.size), (rows, cols)), shape=(n, n))
    if use_rep not in adata.obsm:
        available = list(adata.obsm.keys())
        raise ValueError(
            f"Embedding key '{use_rep}' not found in adata.obsm. "
            f"Available: {available if available else 'none'}. "
            f"Pass use_rep= one of these (e.g. use_rep='X_svd'), or "
            f"smooth_prediction=False to skip smoothing.")
    X_embed = adata.obsm[use_rep]
    k = min(int(k_nearest_neighbors), n)
    indices = None
    if use_faiss and k < n:
        try:
            import faiss
            Xf = X_embed if X_embed.dtype == np.float32 else X_embed.astype('float32')
            index = faiss.IndexFlatL2(Xf.shape[1])
            index.add(Xf)
            _, indices = index.search(Xf, k)
        except ImportError:
            if verbosity > 0:
                print("FAISS not available, falling back to scikit-learn NearestNeighbors")
    if indices is None:
        from sklearn.neighbors import NearestNeighbors
        _, indices = NearestNeighbors(n_neighbors=k, n_jobs=n_jobs).fit(X_embed).kneighbors(X_embed)
    indices = np.asarray(indices)
    return sp.csr_matrix((np.ones(indices.size), indices.ravel(), np.arange(0, indices.size + 1, indices.shape[1])),
                         shape=(n, n))


def _best_type_index(primary, secondary):
    """Each row's column of the largest ``primary``; among columns tied at it,
    the one with the largest ``secondary`` (then the first). NaN never wins."""
    P = np.asarray(primary, dtype=np.float64)
    S = np.asarray(secondary, dtype=np.float64)
    P = np.where(np.isnan(P), -np.inf, P)
    tied = P == P.max(axis=1, keepdims=True)
    S = np.where(tied & ~np.isnan(S), S, -np.inf)
    # a row whose tied columns all lack a score falls back to the first tied column
    no_score = ~np.isfinite(S).any(axis=1)
    out = np.argmax(S, axis=1)
    if no_score.any():
        out[no_score] = np.argmax(tied[no_score], axis=1)
    return out


def kamon(
    adata,
    marker_gene_set: Union[List, Dict, pd.DataFrame],
    marker_gene_weights: Optional[Union[List, Dict, pd.DataFrame]] = None,
    score_method: Literal["scanpy", "piaso"] = "piaso",
    score_layer: Optional[str] = "infog",
    use_score: bool = True,
    max_workers: Optional[int] = None,
    smooth_prediction: bool = True,
    use_rep: str = 'X_gdr',
    k_nearest_neighbors: int = 7,
    return_confidence: bool = True,
    use_existing_adjacency_graph: bool = False,
    use_faiss: bool = False,
    key_added: str = "CellTypes_predicted",
    extract_cell_type: bool = False,
    delimiter_cell_type: str = '-',
    inplace: bool = True,
    random_seed: int = 1927,
    exclude_set_genes: bool = True,
    verbosity: int = 1,
    n_jobs: int = -1,
    modality: Optional[str] = "RNA",
    cytome_layer: Optional[str] = None,
    smooth_by: Literal["labels", "scores"] = "labels",
    n_ctrl_set: int = 100,
    ctrl_groupby=None,
    ctrl_group_cap: int = 300,
    ctrl_group_min: int = 20,
    ctrl_group_seed: int = 0,
):
    """
    KAMON: name cells from marker genes, and optionally smooth the names over each cell's neighbors.

    ``piaso.tl.kamon`` is also available as ``piaso.tl.predictCellTypeByMarker``, its earlier,
    descriptive name: the two names are the same function.
    
    This function performs cell type prediction using marker genes in two steps:
    1. Calculate gene set scores for marker genes
    2. Optionally smooth the predictions using k-nearest neighbors
    
    Parameters
    ----------
    adata : AnnData
        AnnData object containing single-cell data
    marker_gene_set : list, dict, or pandas.DataFrame
        Collection of marker genes for different cell types (pre-filtered/prepared)
    marker_gene_weights : list, dict, or pandas.DataFrame, optional
        Per-gene weights, one vector per cell type, aligned with
        ``marker_gene_set`` gene for gene. A dict keyed by cell type is the
        safest form; a DataFrame is read column by column; a plain sequence is
        taken in the order the sets appear. Requires ``score_method='piaso'``.

        Use this to let a strong, specific marker count for more than a weak
        one -- COSG scores make a natural weight. The weights are used as given:
        there is no per-cell-type normalisation, because the score is divided by
        ``median(weights) * n_genes`` and its control sets carry the same
        weights, so rescaling one cell type's weights cannot change which cell
        type wins. What matters is the weights' shape within a set, not their
        size. A set whose median weight is zero is rejected rather than scored.
    score_method : {'scanpy', 'piaso'}, default='piaso'
        Method to use for scoring marker genes
    score_layer : str or None, default='infog'
        The matrix to score, on either input: ``adata.layers[score_layer]``
        on an AnnData, ``{modality}_{score_layer}`` on a cytome (``'infog'``
        is normalised on the fly from the parameters ``piaso.tl.infog(ds)``
        stores). ``None`` is ``adata.X`` / the cytome's ``{modality}_counts``.
    use_score : bool, default=True
        Whether to use scores (True) or p-values (False) for cell type
        prediction. P-values take ``n_ctrl_set + 1`` values, so a cell's best
        p-value is often shared by several cell types (it is at least
        ``1 / (n_ctrl_set + 1)``); among those, the type with the higher score
        is taken. Needs ``score_method='piaso'``.
    n_ctrl_set : int, default=100
        With ``score_method='piaso'``, the number of control gene sets per
        marker set, which also sets the p-values' resolution (see
        ``piaso.tl.score``).
    max_workers : int or None, default=None
        Number of parallel workers for score calculation
    smooth_prediction : bool, default=True
        Whether to smooth predictions using k-nearest neighbors
    use_rep : str, default='X_gdr'
        Key in adata.obsm containing the low-dimensional embedding to use for neighbor search
    k_nearest_neighbors : int, default=7
        Number of neighbors to consider for smoothing
    smooth_by : {'labels', 'scores'}, default 'labels'
        How the neighbors are pooled when ``smooth_prediction=True``. The
        neighbors are the same either way (``use_rep``,
        ``k_nearest_neighbors``, ``use_existing_adjacency_graph``,
        ``use_faiss``).

        - ``'labels'``: each cell first takes its best-scoring cell type, then
          the most common type among its neighbors (a vote).
        - ``'scores'``: each cell's scores (its -log10 p-values with
          ``use_score=False``) are averaged over its neighbors, and the cell
          takes the best type of the average. A cell's evidence counts in
          proportion to its strength, and a type that wins narrowly in many
          neighbors is not outvoted. Where each cell's own scores are noisy,
          as in sparse single-nucleus ATAC, this pools more evidence than the
          vote. The averaged matrix is kept in
          ``adata.obsm['{key_added}_score_smoothed']`` (or
          ``'{key_added}_nlog10pvals_smoothed'``), and the confidence is the
          share of the neighbors whose own best type is the one chosen.
    return_confidence : bool, default=True
        Whether to return confidence scores for smoothed predictions
    use_existing_adjacency_graph : bool, default=False
        Whether to use existing neighborhood graph if available
    use_faiss : bool, default=False
        Whether to use FAISS for faster neighbor search
    key_added : str, default='CellTypes_predicted'
        Key to use for storing cell type predictions in adata.obs
    extract_cell_type : bool, default=False
        Whether to extract cell type name by removing suffix after delimiter
    delimiter_cell_type : str, default='-'
        Delimiter to use when extracting cell type names (only used if extract_cell_type=True)
    inplace : bool, default=True
        Whether to modify adata in place or return a copy
    random_seed : int, default=1927
        Random seed for reproducibility
    exclude_set_genes : bool, default=True
        With ``score_method='piaso'``, draw each marker's controls from its
        nearest genes outside its own cell type's set (see ``piaso.tl.score``).
    ctrl_groupby : str or array-like, optional
        With ``score_method='piaso'``, for a dataset in which one cell type is
        most of the cells: a grouping of the cells (an array with one value per
        cell, or the name of a column of ``adata.obs`` or of a cytome's cells
        table, for example a coarse clustering). The control genes of every
        marker set are then matched on a subsample that takes the same number
        of cells from each group, so that the dominant cell type's markers are
        not compared with genes that are themselves high in it. Passed to
        ``piaso.tl.score``, which describes it; the scored layer, the
        smoothing and every other step are unchanged. Default None (off).
    ctrl_group_cap : int, default=300
        With ``ctrl_groupby``: the most cells taken from a group (see
        ``piaso.tl.score``).
    ctrl_group_min : int, default=20
        With ``ctrl_groupby``: the fewest cells a group needs to give any.
    ctrl_group_seed : int, default=0
        With ``ctrl_groupby``: the seed of the subsample.
    verbosity : int, default=1
        Level of verbosity (0=quiet, 1=basic info, 2=detailed)
    n_jobs : int, default=-1
        Number of jobs for parallel processing during smoothing
        
    modality : str, default 'RNA'
        Cytome only: the modality to score (``None`` also means ``'RNA'``).
    cytome_layer : str, optional
        Cytome only: score this layer instead of ``score_layer``. ``None``
        (default) scores ``score_layer`` on both inputs, so an AnnData and a
        cytome of the same counts get the same scores. (It used to default to
        ``'counts'``, so a cytome scored raw counts where an AnnData scored
        INFOG.)

    Returns
    -------
    If inplace=False:
        AnnData: Copy of adata with cell type predictions added
    If inplace=True:
        None, but adata is modified in place. On a cytome, the per-cell
        columns an AnnData gets in ``.obs`` are written to ``ds.cells``:
        ``key_added``, ``{key_added}_score`` (or ``{key_added}_nlog10pvals``),
        and with smoothing ``{key_added}_raw`` and
        ``{key_added}_confidence_smoothed``.
        
    Examples
    --------
    >>> import piaso
    >>> 
    >>> # Basic usage
    >>> piaso.tl.kamon(
    ...     adata,
    ...     marker_gene_set=cosgMarkerDB,
    ...     score_method='piaso',
    ...     use_score=False,
    ...     smooth_prediction=True,
    ...     inplace=True
    ... )
    """
    if smooth_by not in ("labels", "scores"):
        raise ValueError(f"smooth_by must be 'labels' or 'scores', not {smooth_by!r}.")
    if not use_score and score_method != "piaso":
        raise ValueError(
            f"use_score=False predicts from p-values, which only score_method='piaso' computes "
            f"(score_method={score_method!r}). Pass use_score=True, or score_method='piaso'.")
    if ctrl_groupby is not None and score_method != "piaso":
        raise ValueError(
            f"ctrl_groupby changes how score_method='piaso' matches its control genes; "
            f"score_method={score_method!r} has no such step. Pass score_method='piaso', or drop ctrl_groupby.")
    if modality is None:
        modality = "RNA"

    # A path is opened here and closed on the way out; an open Dataset belongs
    # to the caller and stays open.
    from ..utils._cytome_compat import _is_path_like
    if _is_path_like(adata):
        from ..utils._cytome_compat import open_cytome
        _kw = {k: v for k, v in locals().items() if k not in ("adata", "_is_path_like", "open_cytome")}
        with open_cytome(adata) as _ds:
            return kamon(_ds, **_kw)

    # --- Cytome dispatch: build a minimal AnnData shim ---
    _cytome_ds = None
    if _is_cytome(adata):
        _cytome_ds = adata
        # Build minimal AnnData with embedding for KNN smoothing
        import anndata
        _n_cells = _cytome_ds.n_cells
        _obs = pd.DataFrame(index=[str(i) for i in range(_n_cells)])
        adata = anndata.AnnData(obs=_obs)
        # Load embedding for smoothing. Resolve the name the way `neighbors`
        # does: runSVD writes a modality-namespaced key, so the 'X_svd' the
        # caller passes is stored as 'RNA_svd'. A bare `use_rep in
        # ds.embeddings` misses that, and the miss surfaced two frames later as
        # "not found in adata.obsm" — about an AnnData the caller never made.
        if smooth_prediction:
            from ._neighbors import _load_embedding_from_cytome
            try:
                adata.obsm[use_rep] = _load_embedding_from_cytome(_cytome_ds, use_rep)
            except KeyError as exc:
                raise ValueError(
                    f"smooth_prediction=True needs an embedding, but '{use_rep}' "
                    f"is not on this cytome. Available: "
                    f"{_cytome_ds.list_embeddings()}. Pass use_rep= one of these, "
                    f"or smooth_prediction=False."
                ) from exc
        # calculateScoreParallel will use _cytome_ds directly
        inplace = True  # always in-place for cytome shim

    # Make a copy if not modifying in place
    if not inplace:
        adata = adata.copy()

    if verbosity > 0:
        print(f"Calculating gene set scores using {score_method} method...")
        
    
    # Calculate gene set scores
    # Use cytome dataset directly for scoring if available (it has full matrix access)
    _score_input = _cytome_ds if _cytome_ds is not None else adata
    _marker_weights = _resolve_marker_weights(marker_gene_set, marker_gene_weights)
    if score_method == 'piaso':
        # score() directly, as calculateScoreParallel does for this method, so
        # that n_ctrl_set reaches it and the layer is the same on both inputs:
        # score_layer, unless cytome_layer overrides it on a cytome.
        from ._normalization import score as _score
        _layer = (cytome_layer if (_cytome_ds is not None and cytome_layer is not None)
                  else score_layer)
        marker_gene_score, gene_set_names, _pvals = _score(
            _score_input, gene_list=marker_gene_set, gene_weights=_marker_weights,
            compute_pvalues=True, layer=_layer, random_seed=random_seed,
            n_ctrl_set=n_ctrl_set, exclude_set_genes=exclude_set_genes,
            max_workers=max_workers if max_workers is not None else 1,
            verbosity=verbosity, modality=modality,
            ctrl_groupby=ctrl_groupby, ctrl_group_cap=ctrl_group_cap,
            ctrl_group_min=ctrl_group_min, ctrl_group_seed=ctrl_group_seed,
        )
        marker_gene_nlog10pvals = -np.log10(_pvals) if _pvals is not None else None
    else:
        # For scanpy method
        marker_results = calculateScoreParallel(
            _score_input,
            gene_set=marker_gene_set,
            gene_weights=_marker_weights,
            score_method=score_method,
            score_layer=score_layer,
            max_workers=max_workers,
            random_seed=random_seed,
            verbosity=verbosity,
        )

        # Extract results
        marker_gene_score = marker_results[0]
        gene_set_names = marker_results[1]
        
    # Predict cell types based on scores or p-values
    if use_score:
        if verbosity > 0:
            print("Predicting cell types based on marker gene scores...")
            
        # Store scores in AnnData
        score_key = f"{key_added}_score"
        adata.obsm[score_key] = marker_gene_score
        
        # Convert to DataFrame and assign column names
        score_df = pd.DataFrame(marker_gene_score)
        score_df.columns = gene_set_names
        
        # Predict cell types based on maximum score
        adata.obs[key_added] = score_df.idxmax(axis=1).values
        
        # Extract cell type name if requested
        if extract_cell_type:
            if verbosity > 1:
                print(f"Extracting cell type names using delimiter: '{delimiter_cell_type}'")
            adata.obs[key_added] = [np.str_.rsplit(i, delimiter_cell_type, 1)[0] for i in adata.obs[key_added].values]
        
        # Store maximum score value
        adata.obs[f"{key_added}_score"] = score_df.max(axis=1).values
        
    else:
        if verbosity > 0:
            print("Predicting cell types based on marker gene p-values...")
            
        # Store scores in AnnData (even when using p-values for prediction)
        score_key = f"{key_added}_score"
        adata.obsm[score_key] = marker_gene_score
        
        # Store p-values in AnnData
        pval_key = f"{key_added}_nlog10pvals"
        adata.obsm[pval_key] = marker_gene_nlog10pvals
        
        # Convert to DataFrame and assign column names
        pval_df = pd.DataFrame(marker_gene_nlog10pvals)
        pval_df.columns = gene_set_names
        
        # Predict cell types based on maximum -log10(p-value). P-values come
        # in steps of 1/(n_ctrl_set + 1), so the best one is often shared;
        # the tie goes to the higher score, not to whichever type the marker
        # table happens to list first.
        adata.obs[key_added] = np.asarray(gene_set_names, dtype=object)[
            _best_type_index(marker_gene_nlog10pvals, marker_gene_score)]
        
        # Extract cell type name if requested
        if extract_cell_type:
            if verbosity > 1:
                print(f"Extracting cell type names using delimiter: '{delimiter_cell_type}'")
            adata.obs[key_added] = [np.str_.rsplit(i, delimiter_cell_type, 1)[0] for i in adata.obs[key_added].values]
        
        # Store maximum -log10(p-value)
        adata.obs[f"{key_added}_nlog10pvals"] = pval_df.max(axis=1).values
    
    # Smooth predictions if requested
    if smooth_prediction:
        if verbosity > 0:
            print("Smoothing cell type predictions...")
        
        # Store original predictions for smoothing
        smoothing_input_key = f"{key_added}_raw"
        adata.obs[smoothing_input_key] = adata.obs[key_added].copy()
        
        # Set key for smoothed predictions
        smoothed_key = f"{key_added}_smoothed"

        if smooth_by == "scores":
            # Average each cell's scores (or -log10 p-values) over its neighbors, then take the best type
            import scipy.sparse as _sp
            _name = "score" if use_score else "nlog10pvals"
            _matrix = np.asarray(marker_gene_score if use_score else marker_gene_nlog10pvals, dtype=np.float64)
            _nbrs = _smoothing_neighbors(adata, use_rep, k_nearest_neighbors, use_existing_adjacency_graph,
                                         use_faiss, n_jobs, verbosity)
            _deg = np.asarray(_nbrs.sum(axis=1)).ravel()
            _avg = (_sp.diags(1.0 / np.maximum(_deg, 1.0)) @ _nbrs) @ _matrix
            adata.obsm[f"{key_added}_{_name}_smoothed"] = _avg
            if use_score:
                _avg_df = pd.DataFrame(_avg, columns=gene_set_names)
                _smoothed = _avg_df.idxmax(axis=1).values
            else:
                # averaged -log10 p-values can still tie; the averaged score decides
                _avg_s = (_sp.diags(1.0 / np.maximum(_deg, 1.0)) @ _nbrs) @ np.asarray(
                    marker_gene_score, dtype=np.float64)
                _smoothed = np.asarray(gene_set_names, dtype=object)[_best_type_index(_avg, _avg_s)]
            if extract_cell_type:
                _smoothed = np.array([np.str_.rsplit(i, delimiter_cell_type, 1)[0] for i in _smoothed])
            adata.obs[smoothed_key] = _smoothed
            if return_confidence:
                # the share of a cell's neighbors whose own best type is the one chosen
                _raw = adata.obs[smoothing_input_key].astype(str).to_numpy()
                _r, _c = _nbrs.nonzero()
                _agree = np.bincount(_r, weights=(_raw[_c] == np.asarray(_smoothed, dtype=str)[_r]).astype(float),
                                     minlength=adata.n_obs)
                adata.obs[f"{smoothed_key}_confidence"] = _agree / np.maximum(_deg, 1.0)
            if verbosity > 0:
                print(f"Scores averaged over each cell's {k_nearest_neighbors} neighbors before the best type is "
                      f"taken (smooth_by='scores')")
        else:
            # Smooth predictions
            smoothCellTypePrediction(
                adata,
                groupby=smoothing_input_key,
                key_added=smoothed_key,
                use_rep=use_rep,
                k_nearest_neighbors=k_nearest_neighbors,
                return_confidence=return_confidence,
                inplace=True,
                use_existing_adjacency_graph=use_existing_adjacency_graph,
                use_faiss=use_faiss,
                verbosity=verbosity,
                n_jobs=n_jobs
            )
        
        # Update main prediction key with smoothed predictions
        if verbosity > 1:
            print(f"Updating {key_added} with smoothed predictions...")
        
        # If confidence scores are calculated during smoothing
        if return_confidence:
            smoothed_confidence_key = f"{smoothed_key}_confidence"
            adata.obs[f"{key_added}_confidence_smoothed"] = adata.obs[smoothed_confidence_key].copy()
        
        # Replace original predictions with smoothed ones
        adata.obs[key_added] = adata.obs[smoothed_key].copy()
    
        
    if verbosity > 0 and _cytome_ds is None:
        print(f"Cell type prediction completed. Results saved to:")
        print(f"  - adata.obs['{key_added}']: predicted cell types")
        
        if use_score:
            print(f"  - adata.obsm['{key_added}_score']: full score matrix")
            print(f"  - adata.obs['{key_added}_score']: maximum scores")
        else:
            print(f"  - adata.obsm['{key_added}_score']: full score matrix")
            print(f"  - adata.obsm['{key_added}_nlog10pvals']: full -log10(p-value) matrix")
            print(f"  - adata.obs['{key_added}_nlog10pvals']: maximum -log10(p-values)")
            
        if smooth_prediction:
            print(f"  - adata.obs['{key_added}_raw']: original unsmoothed predictions")
            if smooth_by == "scores":
                _nm = "score" if use_score else "nlog10pvals"
                print(f"  - adata.obsm['{key_added}_{_nm}_smoothed']: the matrix averaged over each cell's neighbors")
            if return_confidence:
                print(f"  - adata.obs['{key_added}_confidence_smoothed']: smoothing confidence scores")

    
    # --- Write predictions back to cytome ---
    # The per-cell columns an AnnData gets in .obs; the score matrices stay
    # in memory (a cytome keeps per-cell matrices as embeddings, and these are
    # one call's intermediate results).
    if _cytome_ds is not None:
        _written = [key_added, f"{key_added}_score" if use_score else f"{key_added}_nlog10pvals"]
        if smooth_prediction:
            _written.append(f"{key_added}_raw")
            if return_confidence:
                _written.append(f"{key_added}_confidence_smoothed")
        for _col in _written:
            _vals = adata.obs[_col]
            _cytome_ds.cells[_col] = (np.asarray(_vals, dtype=np.float64)
                                      if pd.api.types.is_numeric_dtype(_vals)
                                      else np.asarray(_vals.astype(object)))
        _cytome_ds.flush()
        if verbosity > 0:
            print("Cell type prediction completed. Written to the cytome's cells table:")
            for _col in _written:
                print(f"  - ds.cells['{_col}']")
        return None

    if not inplace:
        return adata
    return None


# The descriptive name the function had before the method was named KAMON: the same object, kept for
# every existing script and tutorial.
predictCellTypeByMarker = kamon

