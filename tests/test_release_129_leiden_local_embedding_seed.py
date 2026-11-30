"""1.2.9: ``leiden_local(embedding_seed=...)`` seeds the GDR and the Harmony a group's embedding runs.

Inside a group, ``dr_method='X_gdr'`` runs ``runGDR`` and ``'X_pca_harmony'`` / ``'X_svd_full_harmony'`` run
Harmony, each with a seed of its own (runGDR's 1927, Harmony's 0) whatever ``random_state`` was (the audit of
2026-11-29). ``embedding_seed`` (new, default ``None``) hands one seed to both; left unset, both are called
exactly as before, so the labels of every existing call are unchanged.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

pytest.importorskip("piaso._piaso")

from test_leiden_local_infog_first import _counts  # noqa: E402


@pytest.fixture
def seen(monkeypatch):
    """The keyword arguments of the group's runGDR and Harmony calls; each writes a plain embedding."""
    import piaso.tools._clustering as cl
    got = {"gdr": [], "harmony": []}

    def fake_gdr(adata, *args, **kw):
        got["gdr"].append(dict(kw))
        adata.obsm["X_gdr"] = np.asarray(adata.obsm["X_pca"])[:, :5].copy()

    def fake_harmony(adata, *args, **kw):
        got["harmony"].append(dict(kw))
        adata.obsm[kw["key_added"]] = np.asarray(adata.obsm[kw["use_rep"]]).copy()

    monkeypatch.setattr(cl, "runGDR", fake_gdr)
    monkeypatch.setattr(cl, "_piaso_harmony", fake_harmony)
    return got


def _run(dr_method, **kw):
    import piaso
    a = _counts()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        piaso.tl.leiden_local(a, groupby="coarse", dr_method=dr_method, key_added="ll", verbosity=0,
                              n_threads=1, **kw)
    return a


@pytest.mark.parametrize("dr_method, kw", [("X_gdr", {}), ("X_pca_harmony", {"batch_key": "batch"})])
def test_embedding_seed_reaches_the_groups_gdr_and_harmony(seen, dr_method, kw):
    _run(dr_method, embedding_seed=7, **kw)
    calls = seen["gdr"] if dr_method == "X_gdr" else seen["harmony"]
    key = "random_seed" if dr_method == "X_gdr" else "random_state"
    assert calls and all(c.get(key) == 7 for c in calls)


@pytest.mark.parametrize("dr_method, kw", [("X_gdr", {}), ("X_pca_harmony", {"batch_key": "batch"})])
def test_without_embedding_seed_they_are_called_as_before(seen, dr_method, kw):
    _run(dr_method, **kw)
    calls = seen["gdr"] if dr_method == "X_gdr" else seen["harmony"]
    key = "random_seed" if dr_method == "X_gdr" else "random_state"
    assert calls and all(key not in c for c in calls)
