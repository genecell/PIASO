"""1.2.9: neighbors() chooses its search with ``backend='auto'`` and ``graph_backend='auto'`` (the defaults), and the
deterministic search gives the same neighbours on every platform.

- With PIASO's extension present, ``'auto'`` takes the deterministic Rust search and the Rust graph builder: the
  default call equals ``backend='deterministic', graph_backend='rust'`` bit for bit, and pynndescent is not called.
- Without the extension, ``'auto'`` warns and falls back to pynndescent and umap-learn, the searches of 1.2.8: the
  default call then equals ``backend='pynndescent', graph_backend='umap-learn'`` bit for bit.
- A fixed input (made from integer hashing and exact arithmetic, so the same bits everywhere) has fixed neighbours:
  the sha256 sums of the indices and distances below were computed on x86-64 with the AVX2+FMA kernels and again with
  the portable kernels forced (what Apple Silicon, Linux and Windows on ARM, and x86 without AVX2/FMA run), on 1 and 3
  threads, all equal. Every CI wheel job runs this test, so a platform whose arithmetic differs fails here. The cases
  cover the large-data search (above 16,384 cells: partition, oversized-bucket sub-splitting, leaf search, refinement)
  for unnormalized rows, rows of unit length and cosine, and the exact tiled search.
"""
from __future__ import annotations

import hashlib
import warnings

import numpy as np
import pytest

pytest.importorskip("piaso._piaso")


def _splitmix64(z):
    z = (z + np.uint64(0x9E3779B97F4A7C15))
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


def _fixed_input(n, d, groups, unit):
    """n x d float32 with the same bits on every platform: integer hashing, then exact dyadic arithmetic."""
    with np.errstate(over="ignore"):
        i = np.arange(n * d, dtype=np.uint64)
        u = (_splitmix64(i + np.uint64(1)) >> np.uint64(40)).astype(np.float64) / 2.0 ** 24
        c = np.arange(groups * d, dtype=np.uint64)
        cent = (_splitmix64(c + np.uint64(10 ** 9)) >> np.uint64(40)).astype(np.float64) / 2.0 ** 20
    cent = cent.reshape(groups, d) * 8.0
    X = ((u.reshape(n, d) - 0.5) + cent[np.arange(n) % groups]).astype(np.float32)
    if unit:
        # Each row's sum of squares, written out in one fixed order: numpy's pairwise order for 8 to 15 values, in
        # which the sums the sha256 sums below were made with were added (checked on all 20,000 rows of the unit
        # case). These sums are not exact (a sum in another order differs in about one row in seven before the cast
        # to float32), and numpy's own reduction may add in another order on another processor (found by
        # Antigravity's review of 2026-11-30); elementwise adds are the same on every platform.
        assert 8 <= d < 16, d
        X64 = X.astype(np.float64)
        sq = X64 * X64
        ss = ((sq[:, 0] + sq[:, 1]) + (sq[:, 2] + sq[:, 3])) + ((sq[:, 4] + sq[:, 5]) + (sq[:, 6] + sq[:, 7]))
        for j in range(8, d):
            ss = ss + sq[:, j]
        X = (X64 / np.sqrt(ss[:, None])).astype(np.float32)
    return X


def _sha(a, dtype):
    return hashlib.sha256(np.ascontiguousarray(np.asarray(a).astype(dtype)).tobytes()).hexdigest()


CASES = {
    "ivf_euclid_raw": ((20000, 12, 23, False, "euclidean"),
                       "e0c2e24518fa61df6dce250074dfc174fd5ed40c5abe0fa3107d52e8b6f0a9f5",
                       "6ed3d74448ca18c54deec24f60d667a8ade4443dacd7877c17e1d20de7ac26db",
                       "4cd449ee043336f7e96a1e63de7b25001054daf4c37ec85e9a5955c15eae2cb4"),
    "ivf_cosine": ((20000, 12, 23, False, "cosine"),
                   "e0c2e24518fa61df6dce250074dfc174fd5ed40c5abe0fa3107d52e8b6f0a9f5",
                   "8121849b1482bbba899996eba882327ba8d6e914b606de4b2f35a7aab9f31169",
                   "1c3808cb52ceffd93a4d1789c642625059de35d3695d0686b7837bd60db8b40c"),
    "ivf_euclid_unit": ((20000, 12, 23, True, "euclidean"),
                        "2d19aa90c05082844ffd88b84f18d55bd7e9bbac72b3908dcc1b8e8b09c77b0b",
                        "a8ad8740ff315cb43b263373051d8ea661d1418ad045db65fa3b755bac894660",
                        "beb232a04d0c94138a724835c85d995ec996829f345c0f98f49516858f24c1bb"),
    # Oversized coarse buckets (18,000 / 8 = 2,250 > MAX_LEAF_SIZE=1,024 -> 40 balanced leaves, 24 probed):
    # exercises split_oversized_bucket, 2-level coarse->leaf routing, triangle pruning, and 2-hop refinement.
    "ivf_subsplit": ((18000, 12, 4, False, "euclidean", {"n_clusters": 8}),
                     "c600dbbaa772bfb1c23f13936b19cc80899037b3f8d4fa688f68b29e7a4b7cfe",
                     "dba4b8ae7fa5c9e2a3b138f1c88d7858832240bd6d4a6898896baf900633992e",
                     "1790069fd52b4304c7d7464967cc412c300ee990da19817a57829c8e5a1d863b"),
    "exact_euclid_raw": ((2000, 12, 23, False, "euclidean"),
                         "13ccc705e16361f9e1f55d5f30fd09b851af81528d3fa0df026cc8e6a2eaafab",
                         "f36ce4fe1af9c53515a035968e1e7e5e34164420ef6f80d662a53aacb43787cd",
                         "75a30337b290bf98b6b5a5b42affeabe74101ff28882e85ea14cb7a2f00647eb"),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_a_fixed_input_has_the_same_neighbours_on_every_platform(case):
    # a wheel built from this source must carry the search: no skip when the extension lacks it
    from piaso.tools._knn_rust import knn_search
    spec, want_input, want_idx, want_dst = CASES[case]
    n, d, groups, unit, metric = spec[:5]
    extra = spec[5] if len(spec) > 5 else {}
    X = _fixed_input(n, d, groups, unit)
    assert _sha(X, "<f4") == want_input, "the fixed input itself differs on this platform (numpy arithmetic)"
    for n_threads in (1, 3):
        idx, dst = knn_search(X, n_neighbors=15, metric=metric, random_state=42, n_threads=n_threads, **extra)
        assert _sha(idx, "<i8") == want_idx, f"{case}: other neighbours than on x86-64 (n_threads={n_threads})"
        assert _sha(dst, "<f4") == want_dst, f"{case}: other distances than on x86-64 (n_threads={n_threads})"


def test_auto_takes_the_deterministic_search_when_the_extension_is_there(monkeypatch):
    import piaso
    import pynndescent
    from piaso.tools._knn_rust import available
    assert available()
    called = []

    class Recorded(pynndescent.NNDescent):
        def __init__(self, *args, **kw):
            called.append(kw)
            super().__init__(*args, **kw)

    monkeypatch.setattr(pynndescent, "NNDescent", Recorded)
    X = _fixed_input(3000, 10, 7, False)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        default = piaso.tl.neighbors(X, n_neighbors=15, random_state=42)
    assert not [w for w in rec if "falling back" in str(w.message)]
    explicit = piaso.tl.neighbors(X, n_neighbors=15, random_state=42, backend="deterministic", graph_backend="rust")
    assert called == []
    assert np.array_equal(default["knn_indices"], explicit["knn_indices"])
    assert np.array_equal(default["knn_dists"], explicit["knn_dists"])
    a, b = default["connectivities"].tocsr(), explicit["connectivities"].tocsr()
    assert np.array_equal(a.indptr, b.indptr) and np.array_equal(a.indices, b.indices)
    assert np.array_equal(a.data.view(np.uint32), b.data.view(np.uint32))


def test_auto_warns_and_falls_back_when_the_extension_is_missing(monkeypatch):
    import piaso
    import piaso.tools._knn_rust as kr
    import piaso.tools._umap_rust as ur
    monkeypatch.setattr(kr, "available", lambda: False)
    monkeypatch.setattr(ur, "available", lambda: False)
    X = _fixed_input(600, 8, 5, False)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        fb = piaso.tl.neighbors(X, n_neighbors=10, random_state=3, n_threads=1)
    said = [str(w.message) for w in rec]
    assert any("Rust kNN extension unavailable" in m and "backend='pynndescent'" in m for m in said), said
    assert any("fuzzy-graph extension unavailable" in m and "graph_backend='umap-learn'" in m for m in said), said
    old = piaso.tl.neighbors(X, n_neighbors=10, random_state=3, n_threads=1,
                             backend="pynndescent", graph_backend="umap-learn")
    assert np.array_equal(fb["knn_indices"], old["knn_indices"])
    assert np.array_equal(fb["knn_dists"], old["knn_dists"])
    a, b = fb["connectivities"].tocsr(), old["connectivities"].tocsr()
    assert (a != b).nnz == 0
