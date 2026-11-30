from ._runSVD import infog_svd, runSVD
from ._runGDR import runGDR
from ._neighbors import neighbors as _piaso_neighbors
from ._neighbors import _check_neighbors_kwargs
from ._leiden import leiden as _piaso_leiden
from .external import runHarmony as _piaso_harmony


###### Some basics
from anndata import AnnData
import numpy as np
import pandas as pd
from scipy import sparse
from typing import Iterable, Union, Optional

### Refer to: https://github.com/theislab/scanpy/blob/5533b644e796379fd146bf8e659fd49f92f718cd/scanpy/_compat.py
try:
    from typing import Literal
except ImportError:
    try:
        from typing_extensions import Literal
    except ImportError:

        class LiteralMeta(type):
            def __getitem__(cls, values):
                if not isinstance(values, tuple):
                    values = (values,)
                return type('Literal_', (Literal,), dict(__args__=values))

        class Literal(metaclass=LiteralMeta):
            pass
######



from ..utils._cytome_compat import _is_cytome_dataset_obj as _is_cytome
from ..utils._cytome_compat import open_cytome_sync as _open_cytome


### Run leiden at another scale, i.e., locally
from typing import Sequence


def _components_cap(n_components, n_cells, n_features, drop_first_component):
    """How many components one group's SVD keeps.

    The SVD of ``n_cells`` cells on ``n_features`` features has at most
    ``min(n_cells, n_features)`` components, and the group's embedding keeps
    one fewer than that. With the first component left out ``runSVD`` computes
    one more than it keeps, so the cap is one lower still: without that, a
    group of 20 to 31 cells was asked for as many components as it has cells.
    """
    extra = 1 if drop_first_component else 0
    return int(min(n_components, n_cells - 1 - extra, max(n_features - 1 - extra, 1)))


def _leiden_local_group(ds, gmask, g, sub, *, modality, measurement, selection,
                        max_nnz_percentile, n_components, svd_method, n_iter, tol,
                        stop_on="residuals",
                        n_neighbors, batch_size, random_state, resolution, n_threads=0,
                        backend='auto', unit_length=None, drop_first_component=False,
                        dataset_mask=None, neighbors_kwargs=None):
    """Cluster one coarse group in its own space.

    ``sub`` is the group's own store (from ``ds.split``), holding only its
    cells and the matrix being clustered; it is embedded and clustered here
    and closed at the end. Returns ``(labels, n_selected)``: the sub-labels
    ``<g>-<k>`` of the group's cells in the parent's order, or ``None`` for
    the labels when the group is too degenerate to embed and should stay one
    sub-cluster.

    ``selection`` is the resolved choice of features (see
    ``_resolve_group_selection``): ``'group'``, ``'dataset'`` or ``'none'``
    on a peak or tile store run the peak chain (the features, then TF-IDF
    computed on the group, then the SVD), and differ in the features only;
    ``'stored'`` and ``'full'``, and every choice on other modalities, leave
    the values to ``runSVD``'s own defaults.
    """
    import os
    from ._runTFIDF import compute_tfidf_stats

    peak_like = modality in ("ATAC", "tiles")
    matrix = f"{modality}_{measurement}"
    n_g = int(np.asarray(gmask).sum())
    try:
        svd_kw = dict(modality=modality, measurement=measurement, streaming=True,
                      key_added="X_svd", method=svd_method, n_iter=n_iter, tol=tol,
                      stop_on=stop_on,
                      random_state=random_state, batch_size=batch_size, verbosity=0,
                      n_threads=n_threads, unit_length=unit_length,
                      drop_first_component=bool(drop_first_component))
        n_feat = int(sub._conn.execute(
            "SELECT n_cols FROM matrix_meta WHERE matrix_name=?", (matrix,)).fetchone()[0])
        if peak_like and selection in ("group", "dataset", "none"):
            # 1) the features the group is embedded on
            if selection == "group":
                # the group's own selection, by the rule the whole dataset's uses
                import warnings
                from ..preprocessing._selectPeaks import selectPeaks, _TILES_WITHOUT_FLOOR
                with warnings.catch_warnings():
                    # said once for the whole call (the caller), not once per group
                    warnings.filterwarnings("ignore", message=_TILES_WITHOUT_FLOOR)
                    selectPeaks(sub,
                                max_cumulative_nnz_percentile=max_nnz_percentile,
                                measurement=measurement, modality=modality,
                                key_added="highly_variable", verbose=False)
                selected = np.asarray(_read_selected_mask(sub, modality), dtype=bool)
            elif selection == "dataset":
                selected = np.asarray(dataset_mask, dtype=bool)
                if selected.shape[0] != n_feat:
                    raise RuntimeError(
                        f"leiden_local: the whole dataset's selection has {selected.shape[0]} "
                        f"entries and the store of group {g!r} has {n_feat} features")
            else:
                selected = None                      # every feature
            n_sel = n_feat if selected is None else int(selected.sum())
            nc = _components_cap(n_components, n_g, n_sel, drop_first_component)
            if nc < 2 or n_sel < 2:
                return None, n_sel
            # 2) TF-IDF statistics of the group + 3) streaming SVD on its features
            tfidf_stats = compute_tfidf_stats(sub, measurement=measurement, modality=modality)
            if selected is not None:
                tfidf_stats["col_mask"] = selected
            runSVD(sub, tfidf_params=tfidf_stats, use_highly_variable=False,
                   n_components=nc, **svd_kw)
        else:
            use_hv = False
            if selection in ("stored", "dataset"):
                try:
                    hv = np.asarray(_read_selected_mask(sub, modality), dtype=bool)
                    use_hv = bool(hv.any())
                except Exception:
                    use_hv = False
                if selection == "dataset" and not use_hv:
                    raise RuntimeError(
                        f"leiden_local: the store of group {g!r} does not carry the whole "
                        f"dataset's selection ('highly_variable')")
            n_sel = int(hv.sum()) if use_hv else n_feat
            nc = _components_cap(n_components, n_g, n_sel, drop_first_component)
            if nc < 2:
                return None, n_sel
            runSVD(sub, use_highly_variable=use_hv, n_components=nc, **svd_kw)

        # 4) neighbours + 5) Leiden in the group's own space. modality is
        # passed on: the embedding was stored under it.
        # leiden_local's neighbors_kwargs after its own keywords: a key given there wins
        _piaso_neighbors(sub, use_rep="X_svd", modality=modality,
                         n_neighbors=min(n_neighbors, n_g - 1),
                         random_state=random_state, key_added="neighbors",
                         **{"n_threads": n_threads, **(neighbors_kwargs or {})})
        # Private, case-collision-proof key: the subset inherits the
        # parent's cell columns, and SQLite columns are case-insensitive,
        # so writing 'leiden_local' beside an existing 'Leiden_local'
        # would land in it.
        _sub_key = "_piaso_ll_subleiden"
        _piaso_leiden(sub, resolution=resolution, key_added=_sub_key,
                      random_state=random_state, n_iterations=10,
                      adjacency_key="connectivities", backend=backend, n_threads=n_threads)
        sub_labels = np.asarray(sub.cells[_sub_key]).astype("U")
        # By position: split and subset write a group's cells in the parent's
        # order. By barcode, as before, cells that share one (two libraries
        # with the same barcode; the schema does not make it unique) all took
        # the label of the last of them. The barcodes, read in order, confirm
        # the order instead.
        sub_bc = np.asarray(sub.cells["barcode"], dtype=object)
        parent_bc = np.asarray(ds.cells["barcode"], dtype=object)[np.asarray(gmask)]
        if sub_labels.shape[0] != n_g or not np.array_equal(sub_bc.astype(str), parent_bc.astype(str)):
            raise RuntimeError(f"leiden_local: the store of group {g!r} does not hold the group's "
                               f"{n_g} cells in the parent's order")
        return np.array([f"{g}-{lab}" for lab in sub_labels], dtype=object), n_sel
    finally:
        try:
            sub.close()
        except Exception:
            pass


def _leiden_local_cytome_streaming_svd(
    ds,
    groupby: str,
    groups,
    resolution: float,
    key_added: str,
    modality: str = "ATAC",
    measurement: str = "counts",
    selection: str = "dataset_if_any",
    max_nnz_percentile: float = 20.0,
    n_components: int = 30,
    svd_method: str = "auto",
    n_iter=None,
    tol=None,
    stop_on: str = "residuals",
    n_neighbors: int = 15,
    batch_size: int = 1024,
    random_state: int = 10,
    min_cells: int = 20,
    verbose: bool = True,
    n_threads: int = 0,
    backend: str = 'auto',
    tmp_dir=None,
    unit_length: Optional[bool] = None,
    drop_first_component: bool = False,
    neighbors_kwargs: Optional[dict] = None,
):
    """Streaming, RAM-bounded `leiden_local` on a cytome, one group at a time.

    Each coarse group is **subset to its own cytome** carrying only the
    matrix being clustered and its feature table (peak RAM about one chunk,
    never the whole matrix), and re-embedded in its own space. ``selection``
    is the resolved choice of features (``_resolve_group_selection``):

    - ATAC / tiles with ``'group'``, ``'dataset'`` or ``'none'``: the features
      (the group's own ``selectPeaks`` by cumulative non-zeros, the whole
      dataset's ``highly_variable`` column, or every feature) -> TF-IDF
      computed on the group -> randomized SVD -> neighbours -> Leiden.
      ``'dataset_if_any'`` (``feature_selection`` left unset) is ``'dataset'``
      on a store that has the column and ``'none'`` on one that has not.
    - ``'stored'``: the store's ``highly_variable`` column if it has one,
      every feature otherwise; values as stored (``cytome_layer``), with
      ``runSVD``'s own defaults (RNA and GA left to themselves, and a build
      without the peak selection).
    - ``'full'`` (``dr_method='X_svd_full'``), and ``'none'`` on RNA or GA:
      every feature, values as stored; ``runSVD``'s own defaults apply, so
      ATAC and tiles counts still get TF-IDF.

    Sub-labels are ``<group>-<k>`` in ``ds.cells[key_added]``. A group with
    fewer than ``min_cells`` cells, or one whose chain fails, is kept as
    one sub-cluster ``<group>-0`` (the failure with a ``RuntimeWarning``).

    All groups' stores are written in one scan of the matrix (``ds.split``)
    to a new folder under ``tmp_dir``; the groups are then clustered one at a
    time, each store removed when its group is done. When the folder's disk
    has room for only some of the stores, the groups are split in batches
    that fit, in their order, one scan each (``_split_batches``).
    """
    import tempfile
    import warnings

    # The whole dataset's selection is read once, here. Asked for by name, a
    # store without it stops before any group's store is written; left unset,
    # such a store's groups are embedded on every feature, and the run says so.
    # A column that is there and cannot be read stops both: a selection that
    # was made is not dropped in silence.
    dataset_mask = None
    unset = selection == "dataset_if_any"
    if unset:
        try:
            dataset_mask = np.asarray(_read_selected_mask(ds, modality), dtype=bool)
        except KeyError:
            dataset_mask = None                  # no 'highly_variable' column
        except Exception as exc:
            raise ValueError(
                f"leiden_local: the 'highly_variable' column of the {modality} feature table, "
                f"the whole dataset's selection, cannot be read ({type(exc).__name__}: {exc}). "
                f"Repair or remove the column, or pass feature_selection='none' to embed each "
                f"group on every feature.") from exc
        if dataset_mask is not None and dataset_mask.any():
            selection = "dataset"
        else:
            dataset_mask, selection = None, "none"
    elif selection == "dataset":
        try:
            dataset_mask = np.asarray(_read_selected_mask(ds, modality), dtype=bool)
        except Exception as exc:
            raise ValueError(
                f"leiden_local: feature_selection='dataset' uses the whole dataset's selection, "
                f"the 'highly_variable' column of the {modality} feature table, and this store "
                f"has none ({type(exc).__name__}: {exc}). Select on the whole dataset first "
                f"(piaso.pp.selectPeaks for ATAC or tiles), or choose 'none'.") from exc
        if not dataset_mask.any():
            raise ValueError(
                f"leiden_local: feature_selection='dataset', and the store's 'highly_variable' "
                f"column selects no {modality} feature.")
    if selection == "group":
        # Each group's selection would say this again; it is said once, here.
        from ..preprocessing._selectPeaks import (
            _is_tiles_without_floor, _tiles_without_floor_message)
        if _is_tiles_without_floor(modality, max_nnz_percentile, None, None, None):
            warnings.warn("leiden_local, each group's own selection: "
                          + _tiles_without_floor_message(max_nnz_percentile)
                          + " leiden_local passes no floor; feature_selection='dataset' or "
                            "'none' avoids the rule inside the groups.",
                          UserWarning, stacklevel=3)
    if verbose and unset:
        print("  [leiden_local] features inside each group: "
              + (f"the whole dataset's selection, {int(dataset_mask.sum()):,} of "
                 f"{dataset_mask.size:,} {modality} features (feature_selection left unset)"
                 if selection == "dataset" else
                 f"every feature (feature_selection left unset, and the store has no selection "
                 f"of the whole dataset: no 'highly_variable' column of the {modality} features, "
                 f"or an empty one)"))
    elif verbose and selection in _SELECTION_SAYS:
        print(f"  [leiden_local] features inside each group: {_SELECTION_SAYS[selection]}")
    elif verbose and selection == "stored" and modality in ("ATAC", "tiles"):
        print("  [leiden_local] per-group peak selection is not available in this build; "
              "each group uses its stored 'highly_variable' selection, or every feature")
    coarse = np.asarray(ds.cells[groupby]).astype("U")
    if groups is None:
        groups = np.unique(coarse)
    # object dtype -- a fixed-width "<U1" (from a single-char coarse label)
    # would silently TRUNCATE the prefixed sub-labels ("A-3" -> "A").
    result = coarse.astype(object)
    params = dict(modality=modality, measurement=measurement, selection=selection,
                  dataset_mask=dataset_mask,
                  max_nnz_percentile=max_nnz_percentile, n_components=n_components,
                  svd_method=svd_method, n_iter=n_iter, tol=tol, stop_on=stop_on,
                  n_neighbors=n_neighbors,
                  batch_size=batch_size, random_state=random_state, resolution=resolution,
                  n_threads=n_threads, backend=backend, unit_length=unit_length,
                  drop_first_component=drop_first_component, neighbors_kwargs=neighbors_kwargs)

    todo = []
    for g in groups:
        n_g = int((coarse == str(g)).sum())
        if n_g == 0:
            continue
        if n_g < max(min_cells, 3):
            result[coarse == str(g)] = [f"{g}-0"] * n_g
            if verbose:
                print(f"  [leiden_local] group {g}: {n_g} cells (<{min_cells}) -> single sub-cluster")
            continue
        todo.append((str(g), n_g))

    def on_done(g, labels, n_sel, error):
        gmask = coarse == g
        n_g = int(gmask.sum())
        if error is not None:
            warnings.warn(
                f"leiden_local: group {g} failed ({error}); "
                f"keeping it as a single sub-cluster.", RuntimeWarning, stacklevel=3)
            result[gmask] = [f"{g}-0"] * n_g
        elif labels is None:
            result[gmask] = [f"{g}-0"] * n_g
            if verbose:
                print(f"  [leiden_local] group {g}: n_sel={n_sel} -> single sub-cluster")
        else:
            result[gmask] = labels
            if verbose:
                print(f"  [leiden_local] group {g}: {n_g} cells, {n_sel} features -> "
                      f"{len(set(labels))} sub-clusters")

    import os
    import shutil
    if tmp_dir is not None:
        os.makedirs(tmp_dir, exist_ok=True)
    tmpdir = tempfile.mkdtemp(prefix="leiden_local_", dir=tmp_dir)
    try:
        # Every group's store in one scan of the matrix (``split``), in
        # batches when the disk is short of them all; older cytomes without
        # ``split`` make them one at a time.
        outputs = {g: os.path.join(tmpdir, f"g{gi}.cytome") for gi, (g, _n) in enumerate(todo)}
        matrix = f"{modality}_{measurement}"
        if hasattr(ds, "split") and todo:
            batches = _split_batches(ds, todo, matrix, tmpdir, verbose)
        else:
            batches = [[g for g, _n in todo]]
        for batch in batches:
            stores = (ds.split(coarse, {g: outputs[g] for g in batch}, [matrix],
                               include_fragments=False, include_embeddings=False)
                      if hasattr(ds, "split") and batch else None)
            for g in batch:
                try:
                    sub = stores.pop(g) if stores is not None else ds.subset(
                        coarse == g, output=outputs[g], matrices=[matrix],
                        include_fragments=False, include_embeddings=False)
                    labels, n_sel = _leiden_local_group(ds, coarse == g, g, sub, **params)
                    on_done(g, labels, n_sel, None)
                except Exception as exc:  # one bad group must not kill the run
                    on_done(g, None, 0, f"{type(exc).__name__}: {exc}")
                finally:
                    for suf in ("", "-wal", "-shm"):
                        try:
                            os.remove(outputs[g] + suf)
                        except OSError:
                            pass
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    ds.cells[key_added] = result
    ds.flush()
    return None

def _split_batches(ds, todo, matrix, directory, verbose):
    """The groups of ``todo`` in batches whose stores fit in ``directory``'s free space.

    One batch when they all fit, or when the store's cytome cannot estimate a
    split's size (before 0.3.7). Otherwise batches in the groups' order, each
    within the free space less the split's own margin; a group too large for
    the disk on its own is a batch of one, which ``split`` then refuses with
    both numbers. The free space is measured once: each batch's stores are
    removed before the next is written.
    """
    import shutil
    groups = [g for g, _n in todo]
    try:
        from cytome.io.subset import _split_bytes_to_write as estimate
    except ImportError:
        return [groups]
    n = max(int(ds.n_cells), 1)
    need = [estimate(ds, [n_g / n], [matrix], False) for _g, n_g in todo]
    free = shutil.disk_usage(directory).free - (320 << 20)   # split keeps 256 MB in hand
    if sum(need) <= free:
        return [groups]
    batches, cur, used = [], [], 0
    for g, b in zip(groups, need):
        if cur and used + b > free:
            batches.append(cur)
            cur, used = [], 0
        cur.append(g)
        used += b
    batches.append(cur)
    if verbose:
        print(f"  [leiden_local] the {len(groups)} group stores need about {sum(need) / 1e9:.1f} GB "
              f"and {directory} has {max(free, 0) / 1e9:.1f} GB free: writing them in "
              f"{len(batches)} batches, one scan of {matrix} each")
    return batches


def _read_selected_mask(ds, modality_or_table):
    """The boolean 'highly_variable' column of a modality's feature table.

    Takes a modality ('ATAC', 'RNA', 'GA', 'tiles') or the raw table name.
    Resolved through ``ds.features(modality)`` rather than
    ``getattr(ds, table)``: for tiles and gene activity the attribute returns
    a ``Modality``, which has no ``__getitem__`` over columns, so the old form
    raised or read the wrong thing for every modality but ATAC and RNA.
    """
    from ..utils._bool_mask import as_bool_mask

    name = str(modality_or_table)
    _TABLE_TO_MODALITY = {"peaks": "ATAC", "genes": "RNA",
                          "GA_genes": "GA", "tiles": "tiles"}
    modality = _TABLE_TO_MODALITY.get(name, name)
    def _coerce(values, label):
        # No `dtype=object`: `as_bool_mask` reads the array's dtype to decide
        # how the column was stored, so boxing a perfectly good INTEGER column
        # as object sends it down the text branch and warns that it is text.
        # Let numpy infer, and only fall back to object for genuinely mixed
        # values.
        try:
            arr = np.asarray(values)
        except Exception:
            arr = np.asarray(list(values), dtype=object)
        return as_bool_mask(arr, name=label)

    try:
        ent = ds.features(modality)
    except Exception:
        # A table name no registry knows; fall back to reading it directly.
        rows = ds._conn.execute(
            f"SELECT highly_variable FROM {name} ORDER BY ROWID").fetchall()
        return _coerce([r[0] for r in rows], f"{name}.highly_variable")
    return _coerce(ent["highly_variable"], f"{modality}.highly_variable")


_DR_METHODS = ('X_svd', 'X_svd_full', 'X_pca', 'X_gdr', 'X_pca_harmony', 'X_svd_full_harmony')
_DEFAULT_DR_METHOD = 'X_svd'
_FEATURE_SELECTIONS = ('none', 'group', 'dataset')
_DEFAULT_GROUP_PERCENTILE = 20.0
# What a run says about the features of each group, once.
_SELECTION_SAYS = {
    "none": "every feature (feature_selection='none')",
    "group": "each group's own selection (feature_selection='group')",
    "dataset": "the whole dataset's selection (feature_selection='dataset')",
}


def _check_feature_selection(feature_selection, dr_method, max_nnz_percentile):
    """Refuse a ``feature_selection`` that the rest of the call contradicts.

    Checked for every input. ``feature_selection`` chooses the features of
    ``dr_method='X_svd'``; the other methods have their own (every feature,
    or INFOG's), and ``max_nnz_percentile`` is the group's own rule's.
    """
    if feature_selection is None:
        return
    if feature_selection not in _FEATURE_SELECTIONS:
        raise ValueError(f"Invalid value for feature_selection: {feature_selection!r}. Allowed "
                         "values are: " + ", ".join(repr(v) for v in _FEATURE_SELECTIONS)
                         + ", or None.")
    if dr_method == 'X_svd_full':
        if feature_selection != 'none':
            raise ValueError(f"dr_method='X_svd_full' embeds each group on every feature, and "
                             f"feature_selection={feature_selection!r} asks for a selection. "
                             f"Use dr_method='X_svd' with it.")
    elif dr_method != 'X_svd':
        raise ValueError(f"feature_selection chooses the features of dr_method='X_svd'; "
                         f"dr_method={dr_method!r} selects by INFOG. Leave feature_selection unset.")
    if max_nnz_percentile is not None and feature_selection != 'group':
        raise ValueError(f"max_nnz_percentile is the percentile of the group's own selection "
                         f"(feature_selection='group'); with feature_selection="
                         f"{feature_selection!r} nothing would use it. Drop one of the two.")


def _resolve_group_selection(feature_selection, dr_method, modality, percentile_given=False):
    """The features each group of a store is embedded on, as one word.

    ``'group'``, ``'dataset'``, ``'none'``: as the user's ``feature_selection``.
    ``'dataset_if_any'`` and ``'stored'``: the store's ``highly_variable``
    column if it has one, every feature otherwise; the first on an ATAC or
    tiles store, where TF-IDF is computed on each group, the second on the
    other modalities, values as stored. ``'full'``: every feature
    (``dr_method='X_svd_full'``).

    Left unset, every input's groups are embedded on the whole dataset's
    selection where there is one. A call that gives ``max_nnz_percentile``
    without ``feature_selection`` was written for the group's own rule, the
    only one an ATAC or tiles store had: it gets that rule (``'group'``; the
    stored selection in a build without the peak selection) and is told so.
    """
    peak_like = modality in ("ATAC", "tiles")
    if dr_method == 'X_svd_full':
        return 'full'
    try:
        from ..preprocessing._selectPeaks import selectPeaks  # noqa: F401
        have_select_peaks = True
    except ImportError:
        # Per-group peak selection is part of the peak chain, which not every
        # build carries. Without it each group is embedded on the selection
        # the store already holds (`highly_variable`), or on every feature.
        have_select_peaks = False
    if feature_selection is None:
        if not peak_like:
            return 'stored'
        if percentile_given:
            import warnings
            warnings.warn(
                "leiden_local: max_nnz_percentile is given without feature_selection, so each "
                "group selects its own features by that percentile (feature_selection='group'), "
                "as every call did before the choice existed. Inside a group of one or a few "
                "related cell types that rule can lose a rare type; left unset, a group is now "
                "embedded on the whole dataset's selection (feature_selection='dataset'; every "
                "feature when the store has none). Pass feature_selection='group' to keep the "
                "rule, or drop max_nnz_percentile.",
                FutureWarning, stacklevel=3)
            return 'group' if have_select_peaks else 'stored'
        return 'dataset_if_any'
    if feature_selection == 'group':
        if not peak_like:
            raise ValueError(f"feature_selection='group' is the peak selection "
                             f"(piaso.pp.selectPeaks) made again on each group, for an ATAC or "
                             f"tiles store; modality={modality!r} has no such rule. Use "
                             f"'dataset' (the 'highly_variable' column) or 'none'.")
        if not have_select_peaks:
            raise ImportError("feature_selection='group' needs piaso.pp.selectPeaks, which this "
                              "build does not carry. Use 'dataset' or 'none'.")
    return feature_selection


def _start_clean(adata_i):
    """Drop from a group's AnnData the embeddings and graphs of the caller's object.

    The group's AnnData is a subset of the caller's object, so it arrives with
    every embedding (``obsm``), every graph (``obsp``) and the neighbors
    records of ``uns`` that the whole dataset had. None of them describes the
    group, and each could be read in place of the group's own: a step that
    reads a name no step inside the group has written would find the caller's
    array under it and go on (in versions up to 1.2.8 the INFOG-first methods
    clustered every group on the caller's ``obsm['X_pca']`` that way). Without
    them such a step stops with a ``KeyError``.

    Kept: ``X``, ``layers``, ``obs``, ``var`` (the whole dataset's selection,
    ``highly_variable``, is used on purpose) and the rest of ``uns``. A
    neighbors record is an entry of ``uns`` that names its graph
    (``connectivities_key``), with the kNN arrays ``piaso.tl.neighbors`` keeps
    beside it.
    """
    for key in list(adata_i.obsm.keys()):
        del adata_i.obsm[key]
    for key in list(adata_i.obsp.keys()):
        del adata_i.obsp[key]
    for key in list(adata_i.uns.keys()):
        value = adata_i.uns.get(key)
        if isinstance(value, dict) and 'connectivities_key' in value:
            del adata_i.uns[key]
            for beside in (f'_{key}_knn_indices', f'_{key}_knn_dists'):
                adata_i.uns.pop(beside, None)


def _labels_and_embedding(ds, groupby, use_rep, modality):
    """A store as far as ``use_rep`` needs it: an AnnData without a matrix that
    holds the coarse labels (``obs[groupby]``) and the one embedding
    (``obsm[use_rep]``), the cells in the store's order.

    The embedding is found and read as ``piaso.tl.neighbors`` finds and reads
    a store's (``use_rep='X_svd'`` with ``modality='ATAC'`` is 'ATAC_svd'; the
    values as float32); a name the store does not have is a ``KeyError`` that
    lists the embeddings it has.
    """
    from ._neighbors import _load_embedding_from_cytome
    try:
        emb = _load_embedding_from_cytome(ds, use_rep, modality)
    except KeyError as exc:
        raise KeyError(f"leiden_local: use_rep={use_rep!r} is not an embedding of this store: "
                       f"{exc.args[0] if exc.args else exc}") from None
    n = int(ds.n_cells)
    emb = emb[:n]                       # as neighbors: rows past the cells are stale
    out = AnnData(obs=pd.DataFrame({groupby: np.asarray(ds.cells[groupby])},
                                   index=pd.RangeIndex(n).astype(str)))
    out.obsm[use_rep] = emb
    return out


def _seeded(name, seed):
    """``{name: seed}`` when ``leiden_local(embedding_seed=...)`` was given, nothing otherwise: left unset, the
    group's runGDR and Harmony are called exactly as in 1.2.8, with their own seeds (1927 and 0)."""
    return {} if seed is None else {name: int(seed)}


def _embed_group(adata_i, dr_method, n_components, batch_key, gdr_resolution,
                 svd_method, n_iter, svd_tol, random_state, verbosity, said, n_threads=0,
                 unit_length=None, svd_stop_on="residuals", drop_first_component=False,
                 feature_selection=None, embedding_seed=None, neighbors_kwargs=None):
    """Embed one group's AnnData by ``dr_method``; return the ``obsm`` key.

    ``feature_selection`` (``dr_method='X_svd'``): ``'none'`` uses every
    feature, ``'dataset'`` the ``highly_variable`` column (checked by the
    caller), and ``None`` that column if there is one, every feature
    otherwise, saying so once."""
    if dr_method == 'X_svd':
        hv = (feature_selection != 'none' and 'highly_variable' in adata_i.var.columns
              and bool(np.asarray(adata_i.var['highly_variable']).any()))
        if feature_selection == 'dataset' and not hv:
            raise ValueError("leiden_local: feature_selection='dataset', and none of the features "
                             "selected in the whole dataset ('highly_variable') has a count in "
                             "this group.")
        if not hv and feature_selection is None and verbosity > 0 and not said.get('all_features'):
            print("  [leiden_local] no 'highly_variable' column in var: using every feature "
                  "(dr_method='X_svd'); run selectFeatures/infog first to select.")
            said['all_features'] = True
        runSVD(adata_i, use_highly_variable=hv, n_components=n_components, random_state=random_state,
               scale_data=False, method=svd_method, n_iter=n_iter, tol=svd_tol, stop_on=svd_stop_on,
               key_added='X_svd',
               n_threads=n_threads, unit_length=unit_length,
               drop_first_component=bool(drop_first_component))
        return 'X_svd'
    if dr_method in ('X_svd_full', 'X_svd_full_harmony'):
        runSVD(adata_i, use_highly_variable=False, n_components=n_components, random_state=random_state,
               scale_data=False, method=svd_method, n_iter=n_iter, tol=svd_tol, stop_on=svd_stop_on,
               key_added='X_svd_full',
               n_threads=n_threads, unit_length=unit_length,
               drop_first_component=bool(drop_first_component))
        if dr_method == 'X_svd_full':
            return 'X_svd_full'
        _piaso_harmony(adata_i, batch_key=batch_key, use_rep='X_svd_full', key_added='X_svd_full_harmony',
                       **_seeded("random_state", embedding_seed))
        return 'X_svd_full_harmony'
    # the INFOG-first family: the group's own INFOG, selection and SVD. One
    # variable holds the name it is stored under and the name the steps below
    # read. In versions up to 1.2.8 the two were written apart: infog_svd
    # stored under its default name ('X_svd') and the steps below read 'X_pca',
    # which the group's AnnData then carried from the caller's object (an
    # embedding of the whole dataset), or did not have.
    infog_key = 'X_pca'
    # with leiden_local's seed: left unset, infog_svd ran with its own (1927)
    # whatever random_state was
    infog_svd(adata_i, n_components=n_components, key_added=infog_key, random_state=random_state)
    if dr_method == 'X_pca':
        return infog_key
    if dr_method == 'X_gdr':
        knn = _piaso_neighbors(adata_i, use_rep=infog_key, n_neighbors=15, random_state=random_state,
                               **{"n_threads": n_threads, **(neighbors_kwargs or {})})
        _piaso_leiden(adata_i, resolution=gdr_resolution, key_added='leiden_tmp', knn_result=knn,
                      random_state=random_state)
        # Without the batch key, whatever the caller gave (leiden_local says so
        # once). runGDR's batch mode inside a group would need a choice it
        # does not make (markers of these pooled clusters inside each batch,
        # or each batch clustered on its own), has no floor on a batch's size
        # when the clusters are given, and starts worker processes per group.
        runGDR(adata_i, batch_key=None, groupby='leiden_tmp', neighbors_kwargs=neighbors_kwargs or None,
               **_seeded("random_seed", embedding_seed))
        return 'X_gdr'
    _piaso_harmony(adata_i, batch_key=batch_key, use_rep=infog_key, key_added='X_pca_harmony',
                   **_seeded("random_state", embedding_seed))
    return 'X_pca_harmony'


def leiden_local(
    adata,
    clustering_type: str = 'each',
    groupby: str = 'Leiden',
    groups: Optional[Sequence[str]] = None,
    resolution: float = 0.25,
    batch_key: Optional[Sequence[str]] = None,
    key_added: str = 'Leiden_local',
    dr_method: str = _DEFAULT_DR_METHOD,
    gdr_resolution: float = 1.0,
    copy: bool = False,
    modality: Optional[str] = None,
    cytome_layer: str = "counts",
    max_nnz_percentile: Optional[float] = None,
    n_components: int = 30,
    svd_method: str = "auto",
    n_iter: Optional[int] = None,
    svd_tol: Optional[float] = None,
    svd_stop_on: str = "residuals",
    svd_unit_length: Optional[bool] = None,
    svd_drop_first_component: bool = False,
    n_neighbors: int = 15,
    batch_size: int = 1024,
    random_state: int = 10,
    min_cells: int = 20,
    verbosity: int = 1,
    n_threads: int = 0,
    backend: str = 'auto',
    tmp_dir: Optional[str] = None,
    feature_selection: Optional[str] = None,
    use_rep: Optional[str] = None,
    embedding_seed: Optional[int] = None,
    neighbors_kwargs: Optional[dict] = None,
):
    """Leiden clustering within each group of a coarse clustering.

    Every group is re-embedded in its own low-dimensional space and
    clustered there, so structure the whole-dataset embedding merged is
    recovered. Works on an AnnData in memory and on a cytome (open
    ``Dataset`` or path) streaming, per group, in bounded memory. (With
    ``use_rep`` no group is embedded: each is clustered on an embedding the
    object already has.)

    Parameters
    ----------
    adata : AnnData, cytome.Dataset or str
        The data; a cytome may be given as a path.
    clustering_type : {'each', 'all'}, default 'each'
        ``'each'`` clusters every selected group on its own; ``'all'``
        pools the selected groups and clusters them together (sub-labels
        prefixed ``M-``). A cytome supports ``'each'`` only.
    groupby : str, default 'Leiden'
        The coarse labels: an ``obs`` column, or a ``cells`` column on a
        cytome.
    groups : sequence of str, optional
        Which groups to cluster; all of them when ``None``.
    resolution : float, default 0.25
        Leiden resolution inside each group; higher gives more clusters.
    batch_key : str, optional
        Batch column for the Harmony variants of ``dr_method``
        (``'X_pca_harmony'``, ``'X_svd_full_harmony'``); no other method
        uses it. ``'X_gdr'`` builds each group's GDR on all the group's
        cells together, without batches, and a call that gives it a
        ``batch_key`` is told so once (a ``UserWarning``).
    key_added : str, default 'Leiden_local'
        Where the labels go: ``obs[key_added]`` or ``cells[key_added]``,
        as ``<group>-<k>``.
    dr_method : str, default 'X_svd'
        How each group is embedded:

        - ``'X_svd'``: ``runSVD`` on the group's features, which
          ``feature_selection`` chooses. Left unset: the whole dataset's
          selection (the ``highly_variable`` column), or every feature if
          there is none (said once). On an ATAC or tiles cytome TF-IDF is
          computed on each group; an ATAC AnnData should be
          TF-IDF-normalised first (``run_TFIDF``).
        - ``'X_svd_full'``: ``runSVD`` on **every** feature with at least
          one count, values as stored.
        - ``'X_pca'``: the group's own INFOG normalisation and gene
          selection, then the SVD (``infog_svd`` on the group's cells). It
          needs raw counts: ``X`` of an AnnData, the layer ``cytome_layer``
          of a store.
        - ``'X_gdr'``: GDR on a temporary clustering of the group's
          ``'X_pca'`` embedding (``gdr_resolution``).
        - ``'X_pca_harmony'``, ``'X_svd_full_harmony'``: Harmony on the
          group's ``'X_pca'`` or ``'X_svd_full'`` embedding; needs
          ``batch_key``.

        Every method computes the group's embedding from the group's own
        cells, and the group starts without the object's embeddings and
        graphs: an embedding the object or the store already holds is not
        read, whatever its name. In versions up to 1.2.8 this was not so for
        ``'X_pca'``, ``'X_gdr'`` and ``'X_pca_harmony'`` (see Notes). To
        cluster on an embedding of the object on purpose, use ``use_rep``.

        On a cytome, ``'X_svd'`` and ``'X_svd_full'`` stream per group;
        the other methods convert the store to an AnnData first.
    gdr_resolution : float, default 1.0
        Leiden resolution of the temporary clustering GDR is built on
        (``dr_method='X_gdr'``).
    copy : bool, default False
        AnnData only: return a modified copy instead of editing in place.
    modality : str, optional
        Cytome only: which modality to cluster (``'ATAC'``, ``'tiles'``,
        ``'RNA'``, ``'GA'``). Defaults to ``'ATAC'`` on the streaming path
        and ``'RNA'`` for the AnnData conversion.
    cytome_layer : str, default 'counts'
        Cytome only: the layer to read. For RNA that is usually a
        materialised ``'infog'``.
    max_nnz_percentile : float, optional
        The percentile of a group's own selection (``feature_selection``
        'group', on an ATAC or tiles cytome): the group's peaks are kept from
        the least widely open upward until they hold this percent of the
        group's non-zero entries. Left unset it is 20. Given together with
        another ``feature_selection`` it is an error, since nothing would
        use it. Given without ``feature_selection``, it asks for the
        group's own rule, as calls written before that choice existed did,
        and a ``FutureWarning`` says so.
    n_components : int, default 30
        SVD dimensions per group, capped at one less than the group's cell
        count and than its feature count, and at two less with
        ``svd_drop_first_component``, which computes one component more
        than it keeps (and, for the AnnData path, at the square root of the
        cell count, as before).
    svd_method : {'auto', 'power', 'krylov'}, default 'auto'
        The per-group solver; see ``runSVD``.
    n_iter : int, optional
        Rounds for ``'power'``/``'krylov'``, a ceiling for ``'auto'``; see
        ``runSVD``.
    svd_tol : float, optional
        Convergence tolerance passed to ``runSVD``.
    svd_stop_on : {'residuals', 'singular_values'}, default 'residuals'
        What ``svd_tol`` bounds in each group's SVD; see ``runSVD``'s
        ``stop_on``. ``'singular_values'`` gives the groups of 1.2.6 and
        earlier.
    svd_unit_length : bool, optional
        Passed to each group's ``runSVD`` as ``unit_length``: with True every
        cell's vector in the group's own embedding is scaled to length 1
        before the group's neighbors and Leiden (``dr_method`` 'X_svd' and
        'X_svd_full'). Left unset, each group's ``runSVD`` decides by what it
        factorises, as ``runSVD`` does: on for an ATAC or tiles store's groups,
        off for RNA. On an AnnData the groups' SVDs see no modality, so pass
        True there for ATAC.
    svd_drop_first_component : bool, default False
        Passed to each group's ``runSVD`` as ``drop_first_component``
        (``dr_method`` 'X_svd' and 'X_svd_full'): leave out the group's first
        singular component, which on TF-IDF of ATAC peaks or tiles follows
        each nucleus's depth more than its type. The workflow leaves it out of
        the whole dataset's ATAC embedding; the groups kept it (``False``, as
        before, keeps them unchanged).
    n_neighbors : int, default 15
        Neighbours for the per-group graph (capped below the group size).
    batch_size : int, default 1024
        Rows per chunk for the Python reader, where it is used.
    random_state : int, default 10
        Seed for the SVD, the graph and Leiden. The SVD of ``'X_pca'``,
        ``'X_gdr'`` and ``'X_pca_harmony'`` is seeded by it too; in versions
        up to 1.2.8 that one ran with a fixed seed of its own (see Notes).
    embedding_seed : int, optional
        Seed for the GDR of ``dr_method='X_gdr'`` and the Harmony of
        ``'X_pca_harmony'`` / ``'X_svd_full_harmony'`` inside each group.
        ``None`` (default) leaves them their own seeds (runGDR's 1927,
        Harmony's 0), as before, so existing labels are unchanged. New in 1.2.9.
    min_cells : int, default 20
        Cytome streaming only: a group smaller than this is kept as one
        sub-cluster ``<group>-0`` rather than re-embedded.
    verbosity : int, default 1
        ``1`` reports each group's outcome.
    n_threads : int, default 0
        Threads for each group's SVD, neighbour search and Leiden; 0 uses all
        the cores this process may use. The labels do not depend on it, except
        when ``neighbors_kwargs`` chooses pynndescent's search without its own
        ``'n_threads'``: pynndescent's neighbours depend on its thread count.
    neighbors_kwargs : dict, optional
        Keywords for every neighbour search of the groups
        (:func:`piaso.tl.neighbors`), added after the ones leiden_local sets, so
        that a key given here wins. Since 1.2.9 the search's default is the
        deterministic search; to cluster with the search of 1.2.8 and earlier,
        and so make their labels again, pass ``{'backend': 'pynndescent',
        'graph_backend': 'umap-learn', 'n_threads': 0}``. ``'n_threads': 0``
        leaves the search's thread count unset, as it was (the groups' SVD and
        Leiden keep ``n_threads``); pynndescent's neighbours then depend on
        ``NUMBA_NUM_THREADS``, so keep that as it was too. Only the search's own
        choices are taken: the embedding, ``n_neighbors``, the modality, the seed
        and the graph's name are leiden_local's, and naming them here is an
        error, as is a key ``neighbors`` does not have. New in 1.2.9.
    backend : {'auto', 'rust', 'igraph'}, default 'auto'
        The Leiden of every group, as in :func:`piaso.tl.leiden`.
    tmp_dir : str, optional
        Cytome streaming only: where the groups' temporary stores are
        written, in a new folder removed at the end. Together they hold
        about one copy of the matrix clustered; each is removed when its
        group is done. ``None`` uses Python's temporary folder
        (``$TMPDIR``, else ``/tmp``), which on a cluster node or a small
        system disk may be far smaller than the store, so for a large
        store name a folder on a disk with room (the store's own, say).
        When the disk has room for only some of the stores, the groups are
        written in batches that fit, one scan of the matrix each.
    feature_selection : {'none', 'group', 'dataset'}, optional
        Which features each group is embedded on (``dr_method='X_svd'``).
        Nothing else changes with it: on an ATAC or tiles cytome TF-IDF is
        computed on the group for all three.

        - ``'dataset'``: the whole dataset's selection, the
          ``highly_variable`` column of the feature table (``var`` on an
          AnnData), which must exist. For ATAC or tiles these are the peaks
          that ``piaso.pp.selectPeaks`` kept for the dataset's own embedding:
          the peaks open in a part of the dataset, measured on all its cells.
        - ``'none'``: every feature. This brings back the peaks open across
          the whole dataset, which inside a group vary with each cell's
          depth, signal-to-noise and batch more than with its type (see
          Notes).
        - ``'group'``: the group's own selection, the peak selection's rule
          by cumulative non-zeros (``max_nnz_percentile``) applied to the
          group's cells. An ATAC or tiles cytome only. Inside a group of one
          or a few related cell types the rule leaves out the group's most
          widely open peaks, which are its best-measured ones and the ones
          its subtypes differ in, and keeps the peaks open in very few of its
          cells; a rare type inside the group can then be lost (see Notes).

        Left unset: the ``highly_variable`` column if there is one, every
        feature otherwise, on every input. On an ATAC or tiles cytome the
        run says which of the two it used; there, ``max_nnz_percentile``
        given alone asks for ``'group'``, which before November 2026 was
        what an unset call did.
    use_rep : str, optional
        Cluster each group on an embedding the object already has, in place
        of embedding the group again: ``obsm[use_rep]`` of an AnnData, or the
        embedding of that name of a store (found as ``piaso.tl.neighbors``
        finds it, with ``modality``), cut to the group's cells; then neighbors
        and Leiden as for every method. The matrix is not read and nothing is
        computed from it. ``dr_method`` is then not used, and a call that
        names another one than 'X_svd' is told so once; ``feature_selection``
        and ``max_nnz_percentile`` are refused; ``min_cells`` and the
        arguments of the groups' embeddings have no effect. A name the object
        does not have is a ``KeyError`` that lists the embeddings it has.

        What it is for. A clustering inside each group in the whole object's
        space, which is fast; it does not recover structure that embedding
        merged, which is what embedding a group again is for. And making
        again labels of versions up to 1.2.8: there ``dr_method='X_pca'``,
        the default up to 1.2.4, clustered each group on the object's
        ``obsm['X_pca']`` (see Notes), which ``use_rep='X_pca'`` does on
        purpose. The labels of ``'X_gdr'`` and ``'X_pca_harmony'`` from those
        versions cannot be made again this way, because their GDR and Harmony
        steps were built on that embedding too.

    Returns
    -------
    AnnData or None
        The copy when ``copy=True``; otherwise ``None`` after writing the
        labels in place.

    Notes
    -----
    On the cytome streaming path a group whose chain fails is kept as one
    sub-cluster ``<group>-0`` with a ``RuntimeWarning`` naming the error,
    so one bad group does not lose the run; a result full of ``-0`` labels
    is the sign to read the warnings.

    The features inside a group, measured on single-nucleus ATAC data (11
    November 2026). On mouse motor cortex, with the group's own 20% rule the
    39 Sst Chodl interneurons were spread over the clusters of their group
    (best cluster F1 0.16); with the whole dataset's selection they were
    one cluster (0.88), and with every feature too (0.85). With every
    feature the clusters inside a group followed the donor or batch: in
    three datasets of several donors or batches they held 37% to 57% of
    that label's information inside the groups, against 13% to 21% with the
    whole dataset's selection and 13% to 19% with the group's own rule.
    They also followed each cell's depth and TSS enrichment more.

    ``dr_method`` 'X_pca', 'X_gdr' and 'X_pca_harmony' in versions up to
    1.2.8. Each group's INFOG embedding was stored under a name that no later
    step read (``obsm['X_svd']``), and the later steps read ``obsm['X_pca']``.
    On an object without an ``obsm['X_pca']`` the call stopped with
    ``KeyError: 'X_pca'``. On an object or store that held one, every group
    was clustered on that embedding (the whole dataset's, cut to the group's
    cells) and nothing said so: labels made that way are not a clustering of
    each group in its own space. 'X_pca' was this function's default
    ``dr_method`` up to 1.2.4 (since 1.2.5 it is 'X_svd', which was never
    affected), so a call of that time that named no ``dr_method`` is among
    them.

    What changed after 1.2.8, and it changes the labels of the three methods.
    The group's embedding is stored under the name the later steps read; a
    group's working copy starts without the object's embeddings, graphs and
    neighbors records, so a step that reads a name nothing inside the group
    wrote stops with a ``KeyError``; and the group's INFOG embedding is
    seeded by ``random_state`` (it ran with a seed of its own, 1927, whatever
    ``random_state`` was). The object's ``obsm`` is never written, and read
    only when ``use_rep`` names an embedding of it.

    To make labels of versions up to 1.2.8 again. 1.2.9 changed the default
    neighbour search of every method (the deterministic search in place of
    pynndescent's), so first pass ``neighbors_kwargs={'backend':
    'pynndescent', 'graph_backend': 'umap-learn', 'n_threads': 0}``; with
    it, and nothing else changed, ``'X_svd'`` and ``'X_svd_full'`` give the
    labels of 1.2.8. ``use_rep='X_pca'``, with the same ``neighbors_kwargs``,
    does what ``dr_method='X_pca'`` did on an object with ``obsm['X_pca']``:
    neighbors and Leiden on the group's rows of that embedding. Against the
    uncorrected code it gives identical labels (same ``n_neighbors`` and
    ``random_state``). Older releases clustered with other implementations
    (scanpy's neighbors and Leiden up to 1.1.0; igraph's Leiden up to 1.2.5,
    ``backend='igraph'``), so their labels are made again exactly only by
    installing that release (``pip install piaso-tools==<version>``). That
    is also the only way for 'X_gdr' and 'X_pca_harmony', whose GDR and
    Harmony steps were built on the object's embedding too.
    """
    # A store that cannot be written fails here, not after the work.
    from ..utils._cytome_compat import require_writable as _require_writable
    _require_writable(adata, "piaso.tl.leiden_local")
    # checked before any work; added to the keywords of every search of the groups, after leiden_local's own
    nkw = _check_neighbors_kwargs(neighbors_kwargs, "leiden_local")
    if clustering_type not in {'each', 'all'}:
        raise ValueError(f"Invalid value for clustering_type: '{clustering_type}'. "
                         "Allowed values are 'each' or 'all'.")
    if dr_method not in _DR_METHODS:
        raise ValueError(f"Invalid value for dr_method: '{dr_method}'. Allowed values are: "
                         + ", ".join(repr(m) for m in _DR_METHODS) + ".")
    if use_rep is not None and (feature_selection is not None or max_nnz_percentile is not None):
        raise ValueError(
            f"leiden_local: use_rep={use_rep!r} clusters each group on an embedding the object "
            "already has, so no group is embedded and feature_selection or max_nnz_percentile "
            "would choose the features of nothing. Drop them, or drop use_rep.")
    _check_feature_selection(feature_selection, dr_method, max_nnz_percentile)
    if use_rep is not None and dr_method != _DEFAULT_DR_METHOD:
        # Said once for the call. The default cannot be told from a default
        # that was typed, so only another dr_method is answered.
        import warnings
        warnings.warn(
            f"leiden_local: dr_method={dr_method!r} is not used, because use_rep={use_rep!r} was "
            "given: each group is clustered on that embedding of the object, cut to the group's "
            "cells, and no embedding is computed inside the group. Drop one of the two.",
            UserWarning, stacklevel=2)
    if use_rep is None and dr_method == 'X_gdr' and batch_key is not None:
        # Said once for the call, not once per group. Why runGDR gets no batch
        # key is written at its call, in _embed_group.
        import warnings
        warnings.warn(
            f"leiden_local: dr_method='X_gdr' does not use batch_key ({batch_key!r}). Each "
            "group's GDR is built on all the group's cells together, without batches; the "
            "labels are the same as without batch_key. Only the Harmony methods "
            "('X_pca_harmony', 'X_svd_full_harmony') use it.",
            UserWarning, stacklevel=2)
    verbose = verbosity > 0

    # --- Cytome, streaming per group ---
    if use_rep is None and dr_method in ('X_svd', 'X_svd_full') and (
            isinstance(adata, str) or _is_cytome(adata)):
        if clustering_type != 'each':
            raise ValueError("On a cytome, leiden_local supports clustering_type='each' only.")
        _ds = _open_cytome(adata) if isinstance(adata, str) else adata
        _modality = modality if modality is not None else "ATAC"
        return _leiden_local_cytome_streaming_svd(
            _ds, groupby=groupby, groups=groups, resolution=resolution, key_added=key_added,
            modality=_modality, measurement=cytome_layer,
            selection=_resolve_group_selection(feature_selection, dr_method, _modality,
                                               percentile_given=max_nnz_percentile is not None),
            max_nnz_percentile=(_DEFAULT_GROUP_PERCENTILE if max_nnz_percentile is None
                                else max_nnz_percentile),
            n_components=n_components, svd_method=svd_method, n_iter=n_iter, tol=svd_tol,
            stop_on=svd_stop_on,
            n_neighbors=n_neighbors, batch_size=batch_size, random_state=random_state,
            min_cells=min_cells, verbose=verbose, n_threads=n_threads, backend=backend,
            tmp_dir=tmp_dir, unit_length=svd_unit_length,
            drop_first_component=svd_drop_first_component,
            neighbors_kwargs=nkw,
        )

    # --- Cytome, other methods: convert, run, write back ---
    _cytome_ds = None
    if isinstance(adata, str) or _is_cytome(adata):
        _cytome_ds = _open_cytome(adata) if isinstance(adata, str) else adata
        if use_rep is not None:
            # the coarse labels and the one embedding; the matrix is not read
            adata = _labels_and_embedding(_cytome_ds, groupby, use_rep,
                                          modality if modality is not None else "RNA")
        else:
            adata = _cytome_ds.to_anndata(modality=modality if modality is not None else "RNA",
                                          layer=cytome_layer)
    elif use_rep is not None and use_rep not in adata.obsm:
        have = sorted(adata.obsm.keys())
        raise KeyError(
            f"leiden_local: use_rep={use_rep!r} is not an embedding of this object. "
            + (f"Its obsm has: {have}." if have else "Its obsm has no embedding.")
            + " (Without use_rep, each group is embedded by dr_method and no embedding of the "
              "object is needed.)")

    if feature_selection == 'group':
        raise ValueError("feature_selection='group' is the peak selection made again on each "
                         "group of an ATAC or tiles cytome; an AnnData's groups have no such "
                         "chain. Use 'dataset' (the 'highly_variable' column of var) or 'none'.")
    if feature_selection == 'dataset' and not (
            'highly_variable' in adata.var.columns
            and bool(np.asarray(adata.var['highly_variable']).any())):
        raise ValueError("leiden_local: feature_selection='dataset' uses the whole dataset's "
                         "selection, the 'highly_variable' column of var, and this AnnData has "
                         "none (or it selects nothing). Select first, or choose 'none'.")
    adata = adata.copy() if copy else adata
    existing_groups = adata.obs[groupby].astype('U').copy()
    if groups is None:
        groups = np.unique(adata.obs[groupby])
    said: dict = {}
    # use_rep: the object's own embedding, read here, once, from the caller's
    # object (never from a group's AnnData, which starts without it). It is the
    # one embedding of the object that leiden_local reads, and only when asked.
    rep = None
    # each search's keywords beyond the data, the embedding, n_neighbors and the seed: the groups' thread
    # setting, then neighbors_kwargs, which wins
    search_kw = {"n_threads": n_threads, **nkw}
    if use_rep is not None:
        rep = adata.obsm[use_rep]
        rep = rep.toarray() if sparse.issparse(rep) else np.asarray(rep)

    def _cluster(group_idx, prefix):
        if rep is not None:
            # neighbors and Leiden on the group's rows of the object's embedding
            knn = _piaso_neighbors(rep[np.asarray(group_idx, dtype=bool)], n_neighbors=n_neighbors,
                                   random_state=random_state, **search_kw)
            labels = pd.Series(_piaso_leiden(None, resolution=resolution, knn_result=knn,
                                             random_state=random_state, backend=backend,
                                             n_threads=n_threads)).astype(str)
        else:
            adata_i = adata[group_idx].copy()
            # the group computes its own embedding and graph: nothing of the caller's stays to be read
            _start_clean(adata_i)
            # features with at least one count in the group (a dense X has no getnnz)
            _nnz = (adata_i.X.getnnz(axis=0) if sparse.issparse(adata_i.X)
                    else np.count_nonzero(np.asarray(adata_i.X), axis=0))
            adata_i = adata_i[:, np.asarray(_nnz).ravel() >= 1].copy()
            sqrt_ncells = int(np.sqrt(adata_i.shape[0]))
            nc = n_components if sqrt_ncells > n_components else sqrt_ncells
            rep_key = _embed_group(adata_i, dr_method, nc, batch_key, gdr_resolution,
                                   svd_method, n_iter, svd_tol, random_state, verbosity, said,
                                   n_threads=n_threads, unit_length=svd_unit_length,
                                   svd_stop_on=svd_stop_on,
                                   drop_first_component=svd_drop_first_component,
                                   feature_selection=feature_selection, embedding_seed=embedding_seed,
                                   neighbors_kwargs=nkw)
            knn = _piaso_neighbors(adata_i, use_rep=rep_key, n_neighbors=n_neighbors,
                                   random_state=random_state, **search_kw)
            _piaso_leiden(adata_i, resolution=resolution, key_added='leiden_local', knn_result=knn,
                          random_state=random_state, backend=backend, n_threads=n_threads)
            labels = adata_i.obs['leiden_local'].astype(str)
        width = max(len(x) for x in labels)          # equal-width numbers
        existing_groups[group_idx] = [f"{prefix}-{x.zfill(width)}" for x in labels]
        if verbose:
            print(f"  [leiden_local] {prefix}: {len(labels)} cells -> {labels.nunique()} sub-clusters")

    if clustering_type == 'each':
        for group in groups:
            _cluster(adata.obs[groupby].isin([group]), str(group))
    else:
        _cluster(adata.obs[groupby].isin(groups), 'M' if len(groups) > 1 else str(groups[0]))

    adata.obs[key_added] = existing_groups
    adata.obs[key_added] = adata.obs[key_added].astype('category')

    if _cytome_ds is not None:
        _cytome_ds.cells[key_added] = adata.obs[key_added].values.astype(str)
        _cytome_ds.flush()
        return None
    return adata if copy else None

    

