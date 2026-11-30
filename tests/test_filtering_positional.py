"""Tests for positional SQL/streaming cell mask resolution and inline TSS peak annotation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

import cytome
from piaso.preprocessing._filtering import _resolve_mask_cytome


def test_resolve_mask_cytome_unsettled_and_noncontiguous_pk(tmp_path):
    p = tmp_path / "filter_test.cytome"
    ds = cytome.create(p)
    cells_df = pd.DataFrame({
        "barcode": ["bc_0", "bc_1", "bc_2", "bc_3"],
        "sample_id": ["s1", "s1", "s1", "s1"],
        "n_counts": [100, 200, 500, 800],
    })
    ds.set_entity("cells", cells_df)
    ds.set_entity("genes", pd.DataFrame({"gene_id": ["G0", "G1"], "symbol": ["A", "B"]}))
    ds.flush()
    ds.add_matrix("RNA_counts", sp.csr_matrix(np.ones((4, 2), dtype=np.float32)))
    ds.flush()

    # 1. Unsettled lazy write on ds.cells must be settled automatically by _resolve_mask_cytome
    ds.cells["pass_qc"] = np.array(["no", "no", "yes", "yes"], dtype=object)
    m_dict, _ = _resolve_mask_cytome({"pass_qc": "yes"}, ds, 4)
    assert list(m_dict) == [False, False, True, True]

    # 2. Simulate legacy store with non-contiguous cell_idx = [10, 25, 50, 100]
    ds._conn.execute("PRAGMA defer_foreign_keys = ON")
    for new_ci, old_ci in [(100, 3), (50, 2), (25, 1), (10, 0)]:
        ds._conn.execute("UPDATE cells SET cell_idx = ? WHERE cell_idx = ?", (new_ci, old_ci))
    ds._conn.commit()

    # SQL pushdown mask
    m_sql, _ = _resolve_mask_cytome("n_counts >= 400", ds, 4)
    assert list(m_sql) == [False, False, True, True]

    # Streaming pandas eval fallback (using ~ or complex expression with small chunk_size=2)
    m_eval, _ = _resolve_mask_cytome("n_counts + 100 >= 600", ds, 4, callable_chunk_size=2)
    assert list(m_eval) == [False, False, True, True]

    # Streaming callable mask with chunk_size=2
    m_call, _ = _resolve_mask_cytome(lambda df: df["n_counts"] >= 400, ds, 4, callable_chunk_size=2)
    assert list(m_call) == [False, False, True, True]
    ds.close()
