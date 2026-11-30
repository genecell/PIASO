//! Deterministic, parallel, memory-bounded k-nearest neighbor search.
//!
//! **One input matrix and one seed give one kNN graph.** The number of threads,
//! the number of cores of the machine, and thread scheduling do not change a
//! single neighbor index or distance bit. Four rules enforce this, matching
//! `leiden.rs`:
//!
//! 1. *Fixed-point sums.* Dataset mean and k-means centroid updates accumulate
//!    into signed 64-bit integers (`i64`) at a deterministic power-of-two scale
//!    chosen from the associative global `max(|x|)`. Exact integer addition is
//!    commutative and associative, so parallel reductions are bit-identical
//!    across 1..N threads.
//! 2. *Hash-keyed randomness.* Subsampling and k-means++ draws come from
//!    `splitmix64(seed, step)` and exact `u128` block-sum quantization of
//!    squared distances, never from thread-local RNG streams.
//! 3. *Total-order tie-breaking.* Every candidate comparison orders strictly by
//!    `(distance_bits, original_cell_id)`, and every cell is always placed at
//!    column 0 with distance `0.0`.
//! 4. *Barrier-synchronized refinement.* Optional 2-hop neighbor refinement
//!    reads an immutable snapshot of the previous round's neighbor graph
//!    (forward + capped reverse CSR in reordered-position space) and writes
//!    disjoint per-cell output rows.
//!
//! **Algorithm (Two-Tier):**
//! - *Small / Exact tier* (`N <= exact_threshold` or `exact = true` at modest
//!   `N`): register-blocked SIMD tiled all-pairs search (100% exact).
//! - *Large tier* (`N > exact_threshold`):
//!   1. Deterministic k-means++ + `i64` fixed-point Lloyd coarse partitioning
//!      on a deterministic subsample (`<= 65,536` cells), producing `M_coarse`
//!      coarse Voronoi cells (`<= 2,048`).
//!   2. Deterministic local sub-splitting of any oversized coarse bucket
//!      (`|cb| > 1,024`) into balanced `~512`-cell leaf buckets, preventing
//!      dense mega-clusters (e.g., cerebellar granule cells in whole-brain
//!      atlases) from causing quadratic search blowups.
//!   3. Contiguous bucket reordering of padded vectors (`D_pad = ceil(D/8)*8`),
//!      sorted within each leaf bucket by increasing distance to leaf centroid
//!      for L2 cache locality and exact triangle-inequality band pruning.
//!   4. Query-tile batched IVF search (`Q_TILE = 64` queries sharing a home
//!      leaf) using a 3x4 register-blocked AVX2+FMA dot-product micro-kernel,
//!      fast unit-norm screening path, exact triangle-inequality lower-bound
//!      pruning (`d(q, c_b) - R_b > r_q`), and a relative cancellation guard
//!      for unnormalized Euclidean inputs.
//!   5. Barrier-synchronized 2-hop local graph refinement directly in
//!      reordered-position space (zero `inv_perm` indirection and sequential
//!      prefetch order) to close Voronoi boundary misses in low RAM.
//!   6. Exact `f64` distance recomputation on the final `N x k` pairs.
//!
//! Literature note: combines IVF-Flat partitioning (Sivic & Zisserman 2003;
//! Jégou et al. 2011; Johnson et al. 2019 / FAISS), k-means triangle-inequality
//! cluster pruning (Elkan 2003; Wang 2012 / KMKNN; Lun 2018 / BiocNeighbors),
//! and 2-hop NN-Descent local refinement (Dong et al. 2011) with deterministic
//! parallel systems primitives (`i64` reductions, hash RNG, barrier snapshots;
//! cf. deterministic parallel graph-based ANN in ParlayANN, Manohar et al.,
//! PPoPP 2024).

use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray2, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

/// Automatic exact threshold: below or equal to this cell count, tiled exact
/// search runs in ~0.5–1.5s even on high-dimensional (D=50–137) unnormalized
/// embeddings, while avoiding the O(N^2 D) single/4-thread cliff at N=32k.
const DEFAULT_EXACT_THRESHOLD: usize = 16_384;
/// Query tile size for cache-resident batched GEMM (must stay <= 64 for u64 bitmask).
const Q_TILE: usize = 64;
/// Target tile size for cache-resident batched GEMM.
const T_TILE: usize = 512;
/// Fixed-point coordinate scale cap (leaves 33 bits of headroom in i64,
/// safely summing up to ~8e9 cells without overflow).
const FP_MAX_COORD: f64 = (1u64 << 30) as f64;
/// Lloyd iterations for coarse Voronoi partition.
const KMEANS_ITERS: usize = 8;
/// Oversized coarse buckets above this threshold are deterministically split
/// into balanced sub-buckets of ~TARGET_LEAF_SIZE cells.
const MAX_LEAF_SIZE: usize = 1024;
const TARGET_LEAF_SIZE: usize = 512;
const SUBSPLIT_ITERS: usize = 6;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Metric {
    Euclidean,
    Cosine,
    SqEuclidean,
}

impl Metric {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "euclidean" | "l2" => Ok(Metric::Euclidean),
            "cosine" => Ok(Metric::Cosine),
            "sqeuclidean" => Ok(Metric::SqEuclidean),
            other => Err(format!(
                "deterministic kNN supports metric in ('euclidean', 'cosine', 'sqeuclidean'), got {other:?}"
            )),
        }
    }
}

#[inline]
fn splitmix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn hash_u64(seed: u64, tag: u64, idx: u64) -> u64 {
    let a = splitmix64(seed ^ tag.wrapping_mul(0xD1B5_4A32_D192_ED03));
    splitmix64(a ^ idx.wrapping_mul(0x9E37_79B9_7F4A_7C15))
}

#[inline]
fn pad_dim(d: usize) -> usize {
    (d + 7) & !7
}

/// Deterministic total order for (distance, key) on finite non-negative f32.
#[inline]
fn pair_lt(d_a: f32, key_a: u32, d_b: f32, key_b: u32) -> bool {
    let ba = (d_a + 0.0).to_bits();
    let bb = (d_b + 0.0).to_bits();
    ba < bb || (ba == bb && key_a < key_b)
}

/// Fixed-size max-heap (worst at index 0) keeping the `cap` smallest
/// `(dist, id)` pairs ordered by `(dist_bits, tie_key)`.
/// When operating in reordered-position space (`id = pos`), tie-breaking uses
/// `orig_ids[pos]` so results match original-cell-id ordering identically.
struct TopKHeap<'a> {
    dists: &'a mut [f32],
    ids: &'a mut [u32],
    len: usize,
    cap: usize,
}

impl<'a> TopKHeap<'a> {
    #[inline]
    fn from_existing_with_keys(
        dists: &'a mut [f32],
        ids: &'a mut [u32],
        cap: usize,
        orig_ids: &[u32],
    ) -> Self {
        let mut h = Self {
            dists,
            ids,
            len: cap,
            cap,
        };
        if cap > 1 {
            for i in (0..cap / 2).rev() {
                h.sift_down_keys(i, orig_ids);
            }
        }
        h
    }

    #[inline]
    fn worst_dist(&self) -> f32 {
        if self.len < self.cap {
            f32::INFINITY
        } else {
            self.dists[0]
        }
    }

    #[inline]
    fn contains_id(&self, id: u32) -> bool {
        self.ids[..self.len].contains(&id)
    }

    #[inline]
    fn push(&mut self, d: f32, id: u32) -> bool {
        if self.cap == 0 {
            return false;
        }
        if self.len < self.cap {
            let idx = self.len;
            self.dists[idx] = d;
            self.ids[idx] = id;
            self.len += 1;
            self.sift_up(idx);
            true
        } else if pair_lt(d, id, self.dists[0], self.ids[0]) {
            self.dists[0] = d;
            self.ids[0] = id;
            self.sift_down(0);
            true
        } else {
            false
        }
    }

    #[inline]
    fn push_pos(&mut self, d: f32, pos: u32, orig_ids: &[u32]) -> bool {
        if self.cap == 0 {
            return false;
        }
        if self.len < self.cap {
            let idx = self.len;
            self.dists[idx] = d;
            self.ids[idx] = pos;
            self.len += 1;
            self.sift_up_keys(idx, orig_ids);
            true
        } else {
            let k_new = orig_ids[pos as usize];
            let k_top = if self.ids[0] == u32::MAX {
                u32::MAX
            } else {
                orig_ids[self.ids[0] as usize]
            };
            if pair_lt(d, k_new, self.dists[0], k_top) {
                self.dists[0] = d;
                self.ids[0] = pos;
                self.sift_down_keys(0, orig_ids);
                true
            } else {
                false
            }
        }
    }

    #[inline]
    fn sift_up(&mut self, mut i: usize) {
        while i > 0 {
            let p = (i - 1) >> 1;
            if pair_lt(self.dists[p], self.ids[p], self.dists[i], self.ids[i]) {
                self.dists.swap(p, i);
                self.ids.swap(p, i);
                i = p;
            } else {
                break;
            }
        }
    }

    #[inline]
    fn sift_down(&mut self, mut i: usize) {
        let n = self.len;
        loop {
            let l = (i << 1) + 1;
            if l >= n {
                break;
            }
            let r = l + 1;
            let mut best = l;
            if r < n && pair_lt(self.dists[l], self.ids[l], self.dists[r], self.ids[r]) {
                best = r;
            }
            if pair_lt(self.dists[i], self.ids[i], self.dists[best], self.ids[best]) {
                self.dists.swap(i, best);
                self.ids.swap(i, best);
                i = best;
            } else {
                break;
            }
        }
    }

    #[inline]
    fn key_of(id: u32, orig_ids: &[u32]) -> u32 {
        if id == u32::MAX {
            u32::MAX
        } else {
            orig_ids[id as usize]
        }
    }

    #[inline]
    fn sift_up_keys(&mut self, mut i: usize, orig_ids: &[u32]) {
        while i > 0 {
            let p = (i - 1) >> 1;
            let kp = Self::key_of(self.ids[p], orig_ids);
            let ki = Self::key_of(self.ids[i], orig_ids);
            if pair_lt(self.dists[p], kp, self.dists[i], ki) {
                self.dists.swap(p, i);
                self.ids.swap(p, i);
                i = p;
            } else {
                break;
            }
        }
    }

    #[inline]
    fn sift_down_keys(&mut self, mut i: usize, orig_ids: &[u32]) {
        let n = self.len;
        loop {
            let l = (i << 1) + 1;
            if l >= n {
                break;
            }
            let r = l + 1;
            let mut best = l;
            if r < n {
                let kl = Self::key_of(self.ids[l], orig_ids);
                let kr = Self::key_of(self.ids[r], orig_ids);
                if pair_lt(self.dists[l], kl, self.dists[r], kr) {
                    best = r;
                }
            }
            let ki = Self::key_of(self.ids[i], orig_ids);
            let kb = Self::key_of(self.ids[best], orig_ids);
            if pair_lt(self.dists[i], ki, self.dists[best], kb) {
                self.dists.swap(i, best);
                self.ids.swap(i, best);
                i = best;
            } else {
                break;
            }
        }
    }

    fn sort_ascending(&mut self) {
        let n = self.len;
        for i in 1..n {
            let d = self.dists[i];
            let id = self.ids[i];
            let mut j = i;
            while j > 0 && pair_lt(d, id, self.dists[j - 1], self.ids[j - 1]) {
                self.dists[j] = self.dists[j - 1];
                self.ids[j] = self.ids[j - 1];
                j -= 1;
            }
            self.dists[j] = d;
            self.ids[j] = id;
        }
    }
}

// ============================================================================
// SIMD & Portable Fixed-Order Dot Product and Distance Kernels
// ============================================================================

#[inline]
fn dot_padded_scalar(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len() & 7, 0);
    let mut acc = [0.0f32; 8];
    let mut k = 0;
    let d = a.len();
    while k < d {
        // Use IEEE-754 fused multiply-add (`mul_add`) with the exact same
        // 8-lane tree reduction as `dot_padded_avx2` / `hsum256_ps` so x86_64
        // AVX2+FMA and portable/ARM64 builds produce bit-identical dot products.
        acc[0] = a[k].mul_add(b[k], acc[0]);
        acc[1] = a[k + 1].mul_add(b[k + 1], acc[1]);
        acc[2] = a[k + 2].mul_add(b[k + 2], acc[2]);
        acc[3] = a[k + 3].mul_add(b[k + 3], acc[3]);
        acc[4] = a[k + 4].mul_add(b[k + 4], acc[4]);
        acc[5] = a[k + 5].mul_add(b[k + 5], acc[5]);
        acc[6] = a[k + 6].mul_add(b[k + 6], acc[6]);
        acc[7] = a[k + 7].mul_add(b[k + 7], acc[7]);
        k += 8;
    }
    ((acc[0] + acc[4]) + (acc[2] + acc[6])) + ((acc[1] + acc[5]) + (acc[3] + acc[7]))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let s4 = _mm_add_ps(lo, hi);
    let hi2 = _mm_movehl_ps(s4, s4);
    let s2 = _mm_add_ps(s4, hi2);
    let hi1 = _mm_shuffle_ps(s2, s2, 1);
    let s1 = _mm_add_ss(s2, hi1);
    _mm_cvtss_f32(s1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_padded_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let d = a.len();
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut acc = _mm256_setzero_ps();
    let mut k = 0;
    while k < d {
        let va = _mm256_loadu_ps(ap.add(k));
        let vb = _mm256_loadu_ps(bp.add(k));
        acc = _mm256_fmadd_ps(va, vb, acc);
        k += 8;
    }
    hsum256_ps(acc)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_dot_avx2(
    q: &[f32],
    nq: usize,
    t: &[f32],
    nt: usize,
    d_pad: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let qp = q.as_ptr();
    let tp = t.as_ptr();
    let op = out.as_mut_ptr();

    let mut qi = 0;
    while qi + 3 <= nq {
        let q0 = qp.add(qi * d_pad);
        let q1 = qp.add((qi + 1) * d_pad);
        let q2 = qp.add((qi + 2) * d_pad);
        let mut tj = 0;
        while tj + 4 <= nt {
            let t0 = tp.add(tj * d_pad);
            let t1 = tp.add((tj + 1) * d_pad);
            let t2 = tp.add((tj + 2) * d_pad);
            let t3 = tp.add((tj + 3) * d_pad);

            let mut c00 = _mm256_setzero_ps();
            let mut c01 = _mm256_setzero_ps();
            let mut c02 = _mm256_setzero_ps();
            let mut c03 = _mm256_setzero_ps();
            let mut c10 = _mm256_setzero_ps();
            let mut c11 = _mm256_setzero_ps();
            let mut c12 = _mm256_setzero_ps();
            let mut c13 = _mm256_setzero_ps();
            let mut c20 = _mm256_setzero_ps();
            let mut c21 = _mm256_setzero_ps();
            let mut c22 = _mm256_setzero_ps();
            let mut c23 = _mm256_setzero_ps();

            let mut k = 0;
            while k < d_pad {
                let vt0 = _mm256_loadu_ps(t0.add(k));
                let vt1 = _mm256_loadu_ps(t1.add(k));
                let vt2 = _mm256_loadu_ps(t2.add(k));
                let vt3 = _mm256_loadu_ps(t3.add(k));

                let vq0 = _mm256_loadu_ps(q0.add(k));
                c00 = _mm256_fmadd_ps(vq0, vt0, c00);
                c01 = _mm256_fmadd_ps(vq0, vt1, c01);
                c02 = _mm256_fmadd_ps(vq0, vt2, c02);
                c03 = _mm256_fmadd_ps(vq0, vt3, c03);

                let vq1 = _mm256_loadu_ps(q1.add(k));
                c10 = _mm256_fmadd_ps(vq1, vt0, c10);
                c11 = _mm256_fmadd_ps(vq1, vt1, c11);
                c12 = _mm256_fmadd_ps(vq1, vt2, c12);
                c13 = _mm256_fmadd_ps(vq1, vt3, c13);

                let vq2 = _mm256_loadu_ps(q2.add(k));
                c20 = _mm256_fmadd_ps(vq2, vt0, c20);
                c21 = _mm256_fmadd_ps(vq2, vt1, c21);
                c22 = _mm256_fmadd_ps(vq2, vt2, c22);
                c23 = _mm256_fmadd_ps(vq2, vt3, c23);

                k += 8;
            }

            let r0 = op.add(qi * nt + tj);
            *r0 = hsum256_ps(c00);
            *r0.add(1) = hsum256_ps(c01);
            *r0.add(2) = hsum256_ps(c02);
            *r0.add(3) = hsum256_ps(c03);

            let r1 = op.add((qi + 1) * nt + tj);
            *r1 = hsum256_ps(c10);
            *r1.add(1) = hsum256_ps(c11);
            *r1.add(2) = hsum256_ps(c12);
            *r1.add(3) = hsum256_ps(c13);

            let r2 = op.add((qi + 2) * nt + tj);
            *r2 = hsum256_ps(c20);
            *r2.add(1) = hsum256_ps(c21);
            *r2.add(2) = hsum256_ps(c22);
            *r2.add(3) = hsum256_ps(c23);

            tj += 4;
        }
        while tj < nt {
            let t0 = tp.add(tj * d_pad);
            let mut c0 = _mm256_setzero_ps();
            let mut c1 = _mm256_setzero_ps();
            let mut c2 = _mm256_setzero_ps();
            let mut k = 0;
            while k < d_pad {
                let vt = _mm256_loadu_ps(t0.add(k));
                c0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0.add(k)), vt, c0);
                c1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1.add(k)), vt, c1);
                c2 = _mm256_fmadd_ps(_mm256_loadu_ps(q2.add(k)), vt, c2);
                k += 8;
            }
            *op.add(qi * nt + tj) = hsum256_ps(c0);
            *op.add((qi + 1) * nt + tj) = hsum256_ps(c1);
            *op.add((qi + 2) * nt + tj) = hsum256_ps(c2);
            tj += 1;
        }
        qi += 3;
    }
    while qi < nq {
        let q0 = qp.add(qi * d_pad);
        let mut tj = 0;
        while tj + 4 <= nt {
            let t0 = tp.add(tj * d_pad);
            let t1 = tp.add((tj + 1) * d_pad);
            let t2 = tp.add((tj + 2) * d_pad);
            let t3 = tp.add((tj + 3) * d_pad);
            let mut c0 = _mm256_setzero_ps();
            let mut c1 = _mm256_setzero_ps();
            let mut c2 = _mm256_setzero_ps();
            let mut c3 = _mm256_setzero_ps();
            let mut k = 0;
            while k < d_pad {
                let vq = _mm256_loadu_ps(q0.add(k));
                c0 = _mm256_fmadd_ps(vq, _mm256_loadu_ps(t0.add(k)), c0);
                c1 = _mm256_fmadd_ps(vq, _mm256_loadu_ps(t1.add(k)), c1);
                c2 = _mm256_fmadd_ps(vq, _mm256_loadu_ps(t2.add(k)), c2);
                c3 = _mm256_fmadd_ps(vq, _mm256_loadu_ps(t3.add(k)), c3);
                k += 8;
            }
            let r0 = op.add(qi * nt + tj);
            *r0 = hsum256_ps(c0);
            *r0.add(1) = hsum256_ps(c1);
            *r0.add(2) = hsum256_ps(c2);
            *r0.add(3) = hsum256_ps(c3);
            tj += 4;
        }
        while tj < nt {
            let t0 = tp.add(tj * d_pad);
            let mut c0 = _mm256_setzero_ps();
            let mut k = 0;
            while k < d_pad {
                c0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0.add(k)), _mm256_loadu_ps(t0.add(k)), c0);
                k += 8;
            }
            *op.add(qi * nt + tj) = hsum256_ps(c0);
            tj += 1;
        }
        qi += 1;
    }
}

#[derive(Clone, Copy)]
struct SimdCaps {
    avx2_fma: bool,
}

impl SimdCaps {
    fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            Self {
                avx2_fma: std::arch::is_x86_feature_detected!("avx2")
                    && std::arch::is_x86_feature_detected!("fma"),
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            Self { avx2_fma: false }
        }
    }

    #[inline]
    fn dot_padded(&self, a: &[f32], b: &[f32]) -> f32 {
        #[cfg(target_arch = "x86_64")]
        if self.avx2_fma {
            return unsafe { dot_padded_avx2(a, b) };
        }
        dot_padded_scalar(a, b)
    }

    #[inline]
    fn gemm_dot(&self, q: &[f32], nq: usize, t: &[f32], nt: usize, d_pad: usize, out: &mut [f32]) {
        #[cfg(target_arch = "x86_64")]
        if self.avx2_fma {
            unsafe {
                gemm_dot_avx2(q, nq, t, nt, d_pad, out);
            }
            return;
        }
        for qi in 0..nq {
            let qa = &q[qi * d_pad..(qi + 1) * d_pad];
            for tj in 0..nt {
                let tb = &t[tj * d_pad..(tj + 1) * d_pad];
                out[qi * nt + tj] = dot_padded_scalar(qa, tb);
            }
        }
    }
}

#[inline]
fn exact_sq_euclid(a: &[f32], b: &[f32], d: usize) -> f32 {
    let mut sum = 0.0f64;
    for k in 0..d {
        let diff = (a[k] as f64) - (b[k] as f64);
        sum += diff * diff;
    }
    sum as f32
}

#[inline]
fn exact_cosine_from_normed(a: &[f32], norm2_a: f32, b: &[f32], norm2_b: f32, d: usize) -> f32 {
    if norm2_a == 0.0 || norm2_b == 0.0 {
        return 1.0;
    }
    let mut dot = 0.0f64;
    let mut identical = true;
    for k in 0..d {
        let va = a[k] as f64;
        let vb = b[k] as f64;
        if va != vb {
            identical = false;
        }
        dot += va * vb;
    }
    if identical {
        0.0
    } else {
        (1.0 - dot).clamp(0.0, 2.0) as f32
    }
}

/// Exact f64 search-space distance on raw input rows (squared Euclidean for
/// Euclidean/SqEuclidean; exact cosine distance for Cosine). Used for exact
/// mode so mean-subtraction f32 rounding never causes even 1-ULP discrepancies.
#[inline]
fn exact_search_dist_raw(metric: Metric, raw_a: &[f32], raw_b: &[f32], d: usize) -> f32 {
    match metric {
        Metric::Euclidean | Metric::SqEuclidean => exact_sq_euclid(raw_a, raw_b, d),
        Metric::Cosine => finalize_dist(Metric::Cosine, raw_a, raw_b, d),
    }
}

/// Fast cancellation-safe screening from GEMM dot product to exact f64 search
/// distance. Rejects >99.5% of pairs via a tight scale-relative bound; for any
/// pair within `cutoff + tol`, computes the exact f64 distance so every entry
/// stored in the top-k heap (and therefore `cutoff`) is free of f32 GEMM error.
#[inline]
fn pair_dist_from_dot(
    metric: Metric,
    dot: f32,
    qa: &[f32],
    na2: f32,
    tb: &[f32],
    nb2: f32,
    d: usize,
    cutoff: f32,
) -> Option<f32> {
    match metric {
        Metric::Cosine => {
            let est = if na2 == 0.0 || nb2 == 0.0 {
                1.0
            } else {
                1.0 - dot
            };
            let tol = (d as f32) * 3.0e-6 + 1.0e-5;
            if est > cutoff + tol {
                return None;
            }
            let exact = exact_cosine_from_normed(qa, na2, tb, nb2, d);
            if exact <= cutoff {
                Some(exact)
            } else {
                None
            }
        }
        Metric::Euclidean | Metric::SqEuclidean => {
            let sum_n = na2 + nb2;
            let est = sum_n - 2.0 * dot;
            let tol = ((d as f32) * 3.0e-6 + 1.0e-5) * sum_n;
            if est > cutoff + tol {
                return None;
            }
            let exact = exact_sq_euclid(qa, tb, d);
            if exact <= cutoff {
                Some(exact)
            } else {
                None
            }
        }
    }
}

#[inline]
fn triangle_dist(metric: Metric, d_score: f32) -> f32 {
    match metric {
        Metric::Euclidean | Metric::SqEuclidean => d_score.max(0.0).sqrt(),
        Metric::Cosine => (2.0 * d_score.clamp(0.0, 2.0)).sqrt(),
    }
}

#[inline]
fn finalize_dist(metric: Metric, raw_a: &[f32], raw_b: &[f32], d: usize) -> f32 {
    match metric {
        Metric::Euclidean => {
            let mut s = 0.0f64;
            for k in 0..d {
                let diff = (raw_a[k] as f64) - (raw_b[k] as f64);
                s += diff * diff;
            }
            s.sqrt() as f32
        }
        Metric::SqEuclidean => {
            let mut s = 0.0f64;
            for k in 0..d {
                let diff = (raw_a[k] as f64) - (raw_b[k] as f64);
                s += diff * diff;
            }
            s as f32
        }
        Metric::Cosine => {
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            let mut dot = 0.0f64;
            let mut identical = true;
            for k in 0..d {
                let a = raw_a[k] as f64;
                let b = raw_b[k] as f64;
                if a != b {
                    identical = false;
                }
                na += a * a;
                nb += b * b;
                dot += a * b;
            }
            if na == 0.0 || nb == 0.0 {
                1.0
            } else if identical {
                0.0
            } else {
                (1.0 - dot / (na.sqrt() * nb.sqrt())).clamp(0.0, 2.0) as f32
            }
        }
    }
}

// ============================================================================
// Deterministic Preprocessing (Validation, Fixed-Point Mean, On-the-fly Prep)
// ============================================================================

fn validate_and_max_abs(x: &[f32]) -> Result<f32, String> {
    let chunk = 65_536usize;
    let n_chunks = (x.len() + chunk - 1) / chunk;
    (0..n_chunks)
        .into_par_iter()
        .try_fold(
            || 0.0f32,
            |mut acc, ci| {
                let s = ci * chunk;
                let e = (s + chunk).min(x.len());
                for &v in &x[s..e] {
                    if !v.is_finite() {
                        return Err("input embedding contains NaN or Inf".to_string());
                    }
                    let a = v.abs();
                    if a > acc {
                        acc = a;
                    }
                }
                Ok(acc)
            },
        )
        .try_reduce(|| 0.0f32, |a, b| Ok(if a > b { a } else { b }))
}

/// Check if all rows of `raw_x` already lie on the unit sphere (`|norm2 - 1| < 1e-4`),
/// which holds for PIASO's L2-normalized SVD embeddings and enables a zero-offset
/// single-compare screening fast path.
fn detect_unit_norm(raw_x: &[f32], n: usize, d: usize) -> bool {
    let block = 4096usize;
    let n_blocks = (n + block - 1) / block;
    (0..n_blocks).into_par_iter().all(|bi| {
        let s = bi * block;
        let e = (s + block).min(n);
        for row in s..e {
            let off = row * d;
            let mut n2 = 0.0f64;
            for k in 0..d {
                let v = raw_x[off + k] as f64;
                n2 += v * v;
            }
            if (n2 - 1.0).abs() > 1.0e-4 {
                return false;
            }
        }
        true
    })
}

/// Exact IEEE-754 power-of-two fixed-point scale without libm `log2`/`powi`,
/// guaranteeing platform-identical scaling across Linux, macOS, and Windows.
fn fixed_point_scale(max_abs: f32) -> f64 {
    if max_abs <= 0.0 || !max_abs.is_finite() {
        return 1.0;
    }
    let ratio = FP_MAX_COORD / (max_abs as f64);
    let bits = ratio.to_bits();
    let raw_exp = (((bits >> 52) & 0x7FF) as i32) - 1023;
    let exp = raw_exp.clamp(-60, 30);
    f64::from_bits(((exp + 1023) as u64) << 52)
}

fn deterministic_mean(x: &[f32], n: usize, d: usize, max_abs: f32) -> Vec<f32> {
    let scale = fixed_point_scale(max_abs);
    let block = 4096usize;
    let n_blocks = (n + block - 1) / block;
    let sums: Vec<i64> = (0..n_blocks)
        .into_par_iter()
        .fold(
            || vec![0i64; d],
            |mut acc, bi| {
                let s = bi * block;
                let e = (s + block).min(n);
                for row in s..e {
                    let off = row * d;
                    for k in 0..d {
                        acc[k] += ((x[off + k] as f64) * scale).round() as i64;
                    }
                }
                acc
            },
        )
        .reduce(
            || vec![0i64; d],
            |mut a, b| {
                for k in 0..d {
                    a[k] += b[k];
                }
                a
            },
        );
    let denom = (n as f64) * scale;
    sums.into_iter().map(|s| ((s as f64) / denom) as f32).collect()
}

#[inline]
fn prep_row(
    raw: &[f32],
    mean: &[f32],
    metric: Metric,
    unit_euclid: bool,
    d: usize,
    dst: &mut [f32],
) -> f32 {
    match metric {
        Metric::Cosine => {
            let mut n2 = 0.0f64;
            for k in 0..d {
                let v = raw[k] as f64;
                n2 += v * v;
            }
            if n2 == 0.0 {
                for v in dst.iter_mut() {
                    *v = 0.0;
                }
                0.0
            } else {
                let inv = 1.0 / n2.sqrt();
                for k in 0..d {
                    dst[k] = ((raw[k] as f64) * inv) as f32;
                }
                for v in &mut dst[d..] {
                    *v = 0.0;
                }
                1.0
            }
        }
        Metric::Euclidean | Metric::SqEuclidean => {
            if unit_euclid {
                dst[..d].copy_from_slice(&raw[..d]);
                for v in &mut dst[d..] {
                    *v = 0.0;
                }
                let mut n2 = 0.0f64;
                for k in 0..d {
                    let vf = raw[k] as f64;
                    n2 += vf * vf;
                }
                n2 as f32
            } else {
                let mut n2 = 0.0f64;
                for k in 0..d {
                    let v = ((raw[k] as f64) - (mean[k] as f64)) as f32;
                    dst[k] = v;
                    let vf = v as f64;
                    n2 += vf * vf;
                }
                for v in &mut dst[d..] {
                    *v = 0.0;
                }
                n2 as f32
            }
        }
    }
}

/// Fast inner scan of `row_dots[0..nt]` updating `heap` in reordered-position space.
/// - When `unit_fast` is true (all vectors have `norm2 == 1.0`, as in unit-norm SVD or
///   non-zero cosine), screening reduces to a single `dot >= min_dot` comparison.
/// - When `unit_fast` is false (unnormalized RNA/PCA/GDR), an inline scale-relative
///   pre-screen (`sum_n - 2*dot > cutoff + tol_c * sum_n`) rejects >99.5% of pairs
///   without slice construction or function calls.
/// - Every pair that passes screening is evaluated in exact f64 (on `raw_x` when
///   `exact_raw` is true, or on L1-resident `x_reord` otherwise), ensuring `cutoff`
///   is always exact.
#[inline]
#[allow(clippy::too_many_arguments)]
fn scan_tile_row_pos(
    row_dots: &[f32],
    ts: usize,
    q_pos: u32,
    qa: &[f32],
    na2: f32,
    t_slice: &[f32],
    n2_reord: &[f32],
    orig_ids: &[u32],
    raw_x: &[f32],
    exact_raw: bool,
    d: usize,
    d_pad: usize,
    metric: Metric,
    unit_fast: bool,
    heap: &mut TopKHeap<'_>,
) {
    let nt = row_dots.len();
    let q_orig = orig_ids[q_pos as usize] as usize;
    let raw_q = &raw_x[q_orig * d..(q_orig + 1) * d];

    if unit_fast {
        let tol_dot = match metric {
            Metric::Cosine => (d as f32) * 3.0e-6 + 1.0e-5,
            Metric::Euclidean | Metric::SqEuclidean => (d as f32) * 3.0e-6 + 2.1e-4,
        };
        let mut cutoff = heap.worst_dist();
        let mut min_dot = if cutoff.is_finite() {
            match metric {
                Metric::Cosine => 1.0 - cutoff - tol_dot,
                Metric::Euclidean | Metric::SqEuclidean => 1.0 - 0.5 * cutoff - tol_dot,
            }
        } else {
            f32::NEG_INFINITY
        };
        for tj in 0..nt {
            let dot = row_dots[tj];
            if dot >= min_dot {
                let t_pos = (ts + tj) as u32;
                if t_pos == q_pos {
                    continue;
                }
                let dv = if exact_raw {
                    let t_orig = orig_ids[t_pos as usize] as usize;
                    exact_search_dist_raw(metric, raw_q, &raw_x[t_orig * d..(t_orig + 1) * d], d)
                } else {
                    let tb = &t_slice[tj * d_pad..(tj + 1) * d_pad];
                    match metric {
                        Metric::Cosine => {
                            exact_cosine_from_normed(qa, na2, tb, n2_reord[ts + tj], d)
                        }
                        Metric::Euclidean | Metric::SqEuclidean => exact_sq_euclid(qa, tb, d),
                    }
                };
                if dv <= cutoff && heap.push_pos(dv, t_pos, orig_ids) {
                    cutoff = heap.worst_dist();
                    if cutoff.is_finite() {
                        min_dot = match metric {
                            Metric::Cosine => 1.0 - cutoff - tol_dot,
                            Metric::Euclidean | Metric::SqEuclidean => {
                                1.0 - 0.5 * cutoff - tol_dot
                            }
                        };
                    }
                }
            }
        }
    } else {
        let tol_c = (d as f32) * 3.0e-6 + 1.0e-5;
        let mut cutoff = heap.worst_dist();
        let n2_slice = &n2_reord[ts..ts + nt];
        match metric {
            Metric::Euclidean | Metric::SqEuclidean => {
                for tj in 0..nt {
                    let sum_n = na2 + n2_slice[tj];
                    let est = sum_n - 2.0 * row_dots[tj];
                    if est > cutoff + tol_c * sum_n {
                        continue;
                    }
                    let t_pos = (ts + tj) as u32;
                    if t_pos == q_pos {
                        continue;
                    }
                    let dv = if exact_raw {
                        let t_orig = orig_ids[t_pos as usize] as usize;
                        exact_sq_euclid(raw_q, &raw_x[t_orig * d..(t_orig + 1) * d], d)
                    } else {
                        let tb = &t_slice[tj * d_pad..(tj + 1) * d_pad];
                        exact_sq_euclid(qa, tb, d)
                    };
                    if dv <= cutoff && heap.push_pos(dv, t_pos, orig_ids) {
                        cutoff = heap.worst_dist();
                    }
                }
            }
            Metric::Cosine => {
                for tj in 0..nt {
                    let nb2 = n2_slice[tj];
                    let est = if na2 == 0.0 || nb2 == 0.0 {
                        1.0
                    } else {
                        1.0 - row_dots[tj]
                    };
                    if est > cutoff + tol_c {
                        continue;
                    }
                    let t_pos = (ts + tj) as u32;
                    if t_pos == q_pos {
                        continue;
                    }
                    let dv = if exact_raw {
                        let t_orig = orig_ids[t_pos as usize] as usize;
                        finalize_dist(Metric::Cosine, raw_q, &raw_x[t_orig * d..(t_orig + 1) * d], d)
                    } else {
                        let tb = &t_slice[tj * d_pad..(tj + 1) * d_pad];
                        exact_cosine_from_normed(qa, na2, tb, nb2, d)
                    };
                    if dv <= cutoff && heap.push_pos(dv, t_pos, orig_ids) {
                        cutoff = heap.worst_dist();
                    }
                }
            }
        }
    }
}

// ============================================================================
// Tier 1: Exact Blocked Tiled kNN (100% Exact, Small/Medium N)
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn exact_knn_tiled(
    raw_x: &[f32],
    n: usize,
    d: usize,
    k: usize,
    metric: Metric,
    unit_euclid: bool,
    mean: &[f32],
    caps: SimdCaps,
    cancel: &AtomicBool,
) -> Result<(Vec<i64>, Vec<f32>), String> {
    let d_pad = pad_dim(d);
    let mut x_pad = vec![0.0f32; n * d_pad];
    let mut norm2 = vec![0.0f32; n];
    x_pad
        .par_chunks_mut(d_pad)
        .zip(norm2.par_iter_mut())
        .enumerate()
        .for_each(|(i, (dst, n2))| {
            *n2 = prep_row(&raw_x[i * d..(i + 1) * d], mean, metric, unit_euclid, d, dst);
        });

    let tol_c = (d as f32) * 3.0e-6 + 1.0e-5;
    let k_other = k - 1;
    let mut out_idx = vec![0i64; n * k];
    let mut out_dst = vec![0.0f32; n * k];

    out_idx
        .par_chunks_mut(Q_TILE * k)
        .zip(out_dst.par_chunks_mut(Q_TILE * k))
        .enumerate()
        .try_for_each(|(qti, (idx_chunk, dst_chunk))| -> Result<(), String> {
            if cancel.load(Relaxed) {
                return Err("interrupted".to_string());
            }
            let q_start = qti * Q_TILE;
            let q_end = (q_start + Q_TILE).min(n);
            let nq = q_end - q_start;
            let q_slice = &x_pad[q_start * d_pad..q_end * d_pad];

            let mut heap_d = vec![f32::INFINITY; nq * k_other];
            let mut heap_i = vec![u32::MAX; nq * k_other];
            let mut heap_len = vec![0usize; nq];
            let mut dot_buf = vec![0.0f32; nq * T_TILE];

            let mut t_start = 0;
            while t_start < n {
                if cancel.load(Relaxed) {
                    return Err("interrupted".to_string());
                }
                let t_end = (t_start + T_TILE).min(n);
                let nt = t_end - t_start;
                let t_slice = &x_pad[t_start * d_pad..t_end * d_pad];
                let n2_slice = &norm2[t_start..t_end];
                caps.gemm_dot(q_slice, nq, t_slice, nt, d_pad, &mut dot_buf[..nq * nt]);

                for qi in 0..nq {
                    let q_id = (q_start + qi) as u32;
                    let raw_q = &raw_x[(q_id as usize) * d..((q_id as usize) + 1) * d];
                    let na2 = norm2[q_start + qi];
                    let h_off = qi * k_other;
                    let mut heap = TopKHeap {
                        dists: &mut heap_d[h_off..h_off + k_other],
                        ids: &mut heap_i[h_off..h_off + k_other],
                        len: heap_len[qi],
                        cap: k_other,
                    };
                    let mut cutoff = heap.worst_dist();
                    let row_dots = &dot_buf[qi * nt..(qi + 1) * nt];
                    match metric {
                        Metric::Euclidean | Metric::SqEuclidean => {
                            for tj in 0..nt {
                                let sum_n = na2 + n2_slice[tj];
                                let est = sum_n - 2.0 * row_dots[tj];
                                if est > cutoff + tol_c * sum_n {
                                    continue;
                                }
                                let t_id = (t_start + tj) as u32;
                                if t_id == q_id {
                                    continue;
                                }
                                let raw_t =
                                    &raw_x[(t_id as usize) * d..((t_id as usize) + 1) * d];
                                let dv = exact_sq_euclid(raw_q, raw_t, d);
                                if dv <= cutoff && heap.push(dv, t_id) {
                                    cutoff = heap.worst_dist();
                                }
                            }
                        }
                        Metric::Cosine => {
                            for tj in 0..nt {
                                let nb2 = n2_slice[tj];
                                let est = if na2 == 0.0 || nb2 == 0.0 {
                                    1.0
                                } else {
                                    1.0 - row_dots[tj]
                                };
                                if est > cutoff + tol_c {
                                    continue;
                                }
                                let t_id = (t_start + tj) as u32;
                                if t_id == q_id {
                                    continue;
                                }
                                let raw_t =
                                    &raw_x[(t_id as usize) * d..((t_id as usize) + 1) * d];
                                let dv = finalize_dist(Metric::Cosine, raw_q, raw_t, d);
                                if dv <= cutoff && heap.push(dv, t_id) {
                                    cutoff = heap.worst_dist();
                                }
                            }
                        }
                    }
                    heap_len[qi] = heap.len;
                }
                t_start = t_end;
            }

            for qi in 0..nq {
                let q_id = q_start + qi;
                let raw_q = &raw_x[q_id * d..(q_id + 1) * d];
                let h_off = qi * k_other;
                let h_len = heap_len[qi];
                for j in 0..h_len {
                    let tid = heap_i[h_off + j] as usize;
                    heap_d[h_off + j] =
                        finalize_dist(metric, raw_q, &raw_x[tid * d..(tid + 1) * d], d);
                }
                let mut heap = TopKHeap {
                    dists: &mut heap_d[h_off..h_off + k_other],
                    ids: &mut heap_i[h_off..h_off + k_other],
                    len: h_len,
                    cap: k_other,
                };
                heap.sort_ascending();

                let o_off = qi * k;
                idx_chunk[o_off] = q_id as i64;
                dst_chunk[o_off] = 0.0;
                for j in 0..h_len {
                    idx_chunk[o_off + 1 + j] = heap_i[h_off + j] as i64;
                    dst_chunk[o_off + 1 + j] = heap_d[h_off + j];
                }
            }
            Ok(())
        })?;

    Ok((out_idx, out_dst))
}

// ============================================================================
// Tier 2: Deterministic Hierarchical-Balanced IVF-Exact + 2-Hop Refinement
// ============================================================================

fn deterministic_subsample(n: usize, m: usize, seed: u64) -> Vec<u32> {
    if m >= n {
        return (0..n as u32).collect();
    }
    let mut swaps: HashMap<usize, usize> = HashMap::with_capacity(m * 2);
    let mut chosen = Vec::with_capacity(m);
    for i in 0..m {
        let span = (n - i) as u64;
        let r = (hash_u64(seed, 0x5355_4253, i as u64) % span) as usize;
        let j = i + r;
        let val_j = *swaps.get(&j).unwrap_or(&j);
        let val_i = *swaps.get(&i).unwrap_or(&i);
        swaps.insert(j, val_i);
        chosen.push(val_j as u32);
    }
    chosen.sort_unstable();
    chosen
}

#[inline]
fn dist_to_centroid(
    metric: Metric,
    dot: f32,
    na2: f32,
    nc2: f32,
    a: &[f32],
    c: &[f32],
    d: usize,
) -> f32 {
    match metric {
        Metric::Cosine => {
            if na2 == 0.0 || nc2 == 0.0 {
                1.0
            } else {
                (1.0 - dot).clamp(0.0, 2.0)
            }
        }
        Metric::Euclidean | Metric::SqEuclidean => {
            let sum_n = na2 + nc2;
            let est = (sum_n - 2.0 * dot).max(0.0);
            if est < 1.0e-4 * sum_n {
                exact_sq_euclid(a, c, d)
            } else {
                est
            }
        }
    }
}

/// Deterministic k-means++ (with parallelized block-sum quantization) +
/// `i64` fixed-point Lloyd iterations on a deterministic subsample.
#[allow(clippy::too_many_arguments)]
fn fit_deterministic_centroids(
    raw_x: &[f32],
    n: usize,
    d: usize,
    d_pad: usize,
    m: usize,
    metric: Metric,
    unit_euclid: bool,
    mean: &[f32],
    seed: u64,
    caps: SimdCaps,
    cancel: &AtomicBool,
) -> Result<(Vec<f32>, Vec<f32>), String> {
    let n_train = n.min((m * 32).max(32_768).min(65_536).max(m));
    let train_ids = deterministic_subsample(n, n_train, seed);

    let mut x_train = vec![0.0f32; n_train * d_pad];
    let mut n2_train = vec![0.0f32; n_train];
    x_train
        .par_chunks_mut(d_pad)
        .zip(n2_train.par_iter_mut())
        .enumerate()
        .for_each(|(ti, (dst, n2))| {
            let cid = train_ids[ti] as usize;
            *n2 = prep_row(&raw_x[cid * d..(cid + 1) * d], mean, metric, unit_euclid, d, dst);
        });

    let train_max_abs = validate_and_max_abs(&x_train)?;
    let fp_scale = fixed_point_scale(train_max_abs);

    // --- Deterministic k-means++ with parallel block-sum selection ---
    let mut centroids = vec![0.0f32; m * d_pad];
    let mut cent_n2 = vec![0.0f32; m];
    let mut min_d2 = vec![f32::INFINITY; n_train];

    let first = (hash_u64(seed, 0x4B4D_5050, 0) % (n_train as u64)) as usize;
    centroids[..d_pad].copy_from_slice(&x_train[first * d_pad..(first + 1) * d_pad]);
    cent_n2[0] = n2_train[first];

    let block = 4096usize;
    let n_blocks = (n_train + block - 1) / block;
    let mut block_max = vec![0.0f32; n_blocks];
    let mut block_sums = vec![0u128; n_blocks];

    for c_idx in 0..m {
        if cancel.load(Relaxed) {
            return Err("interrupted".to_string());
        }
        let c_vec = &centroids[c_idx * d_pad..(c_idx + 1) * d_pad];
        let c_n2 = cent_n2[c_idx];

        // Update min_d2 and compute per-block max in ONE parallel pass!
        min_d2
            .par_chunks_mut(block)
            .zip(block_max.par_iter_mut())
            .enumerate()
            .for_each(|(bi, (md_ch, bm))| {
                let base = bi * block;
                let mut local_max = 0.0f32;
                for (li, md) in md_ch.iter_mut().enumerate() {
                    let ti = base + li;
                    let tv = &x_train[ti * d_pad..(ti + 1) * d_pad];
                    let dot = caps.dot_padded(tv, c_vec);
                    let dist = dist_to_centroid(metric, dot, n2_train[ti], c_n2, tv, c_vec, d);
                    if dist < *md {
                        *md = dist;
                    }
                    if *md > local_max {
                        local_max = *md;
                    }
                }
                *bm = local_max;
            });

        if c_idx + 1 == m {
            break;
        }

        let mut max_d = 0.0f32;
        for &bm in &block_max {
            if bm > max_d {
                max_d = bm;
            }
        }

        let chosen = if max_d <= 0.0 {
            (hash_u64(seed, 0x4B4D_5050, (c_idx + 1) as u64) % (n_train as u64)) as usize
        } else {
            let q_scale = ((1u64 << 32) as f64) / (max_d as f64);
            // Parallel per-block u128 weight sum (100% exact and bit-identical!).
            block_sums
                .par_iter_mut()
                .enumerate()
                .for_each(|(bi, bs_out)| {
                    let s = bi * block;
                    let e = (s + block).min(n_train);
                    let mut sum = 0u128;
                    for &v in &min_d2[s..e] {
                        sum += ((v as f64) * q_scale).round().max(0.0) as u128;
                    }
                    *bs_out = sum;
                });
            let total_w: u128 = block_sums.iter().copied().sum();
            if total_w == 0 {
                (hash_u64(seed, 0x4B4D_5050, (c_idx + 1) as u64) % (n_train as u64)) as usize
            } else {
                let h = hash_u64(seed, 0x4B4D_5050, (c_idx + 1) as u64);
                let target = ((u128::from(h) * total_w) >> 64) + 1;
                let mut acc = 0u128;
                let mut win_b = n_blocks - 1;
                for (bi, &bs) in block_sums.iter().enumerate() {
                    if acc + bs >= target {
                        win_b = bi;
                        break;
                    }
                    acc += bs;
                }
                let s = win_b * block;
                let e = (s + block).min(n_train);
                let mut pick = e - 1;
                for ti in s..e {
                    acc += ((min_d2[ti] as f64) * q_scale).round().max(0.0) as u128;
                    if acc >= target {
                        pick = ti;
                        break;
                    }
                }
                pick
            }
        };
        let dst = &mut centroids[(c_idx + 1) * d_pad..(c_idx + 2) * d_pad];
        dst.copy_from_slice(&x_train[chosen * d_pad..(chosen + 1) * d_pad]);
        cent_n2[c_idx + 1] = n2_train[chosen];
    }

    // --- Deterministic Lloyd iterations with i64 fixed-point centroid sums ---
    let mut assign = vec![0u32; n_train];
    let mut assign_d = vec![0.0f32; n_train];

    for _iter in 0..KMEANS_ITERS {
        if cancel.load(Relaxed) {
            return Err("interrupted".to_string());
        }

        assign
            .par_chunks_mut(Q_TILE)
            .zip(assign_d.par_chunks_mut(Q_TILE))
            .enumerate()
            .for_each(|(qti, (a_chunk, d_chunk))| {
                let qs = qti * Q_TILE;
                let qe = (qs + Q_TILE).min(n_train);
                let nq = qe - qs;
                let q_slice = &x_train[qs * d_pad..qe * d_pad];
                let mut dot_buf = vec![0.0f32; nq * T_TILE];
                let mut best_d = vec![f32::INFINITY; nq];
                let mut best_c = vec![0u32; nq];

                let mut cs = 0;
                while cs < m {
                    let ce = (cs + T_TILE).min(m);
                    let nc = ce - cs;
                    let c_slice = &centroids[cs * d_pad..ce * d_pad];
                    caps.gemm_dot(q_slice, nq, c_slice, nc, d_pad, &mut dot_buf[..nq * nc]);
                    for qi in 0..nq {
                        let qa = &q_slice[qi * d_pad..(qi + 1) * d_pad];
                        let na2 = n2_train[qs + qi];
                        let row = &dot_buf[qi * nc..(qi + 1) * nc];
                        let mut bd = best_d[qi];
                        let mut bc = best_c[qi];
                        for cj in 0..nc {
                            let cid = (cs + cj) as u32;
                            let dist = dist_to_centroid(
                                metric,
                                row[cj],
                                na2,
                                cent_n2[cs + cj],
                                qa,
                                &c_slice[cj * d_pad..(cj + 1) * d_pad],
                                d,
                            );
                            if pair_lt(dist, cid, bd, bc) {
                                bd = dist;
                                bc = cid;
                            }
                        }
                        best_d[qi] = bd;
                        best_c[qi] = bc;
                    }
                    cs = ce;
                }
                a_chunk.copy_from_slice(&best_c);
                d_chunk.copy_from_slice(&best_d);
            });

        // Fast exact i64 fixed-point reduction: group by coarse cluster id sequentially
        // (n_train <= 65k so CSR scatter takes < 1ms!), then reduce each cluster in parallel
        // with ZERO large per-thread `[m * d]` buffers!
        let mut counts = vec![0u64; m];
        for &c in &assign {
            counts[c as usize] += 1;
        }
        let mut c_off = vec![0usize; m + 1];
        for c in 0..m {
            c_off[c + 1] = c_off[c] + (counts[c] as usize);
        }
        let mut members = vec![0u32; n_train];
        let mut cur = c_off[..m].to_vec();
        for (ti, &c) in assign.iter().enumerate() {
            let p = cur[c as usize];
            members[p] = ti as u32;
            cur[c as usize] = p + 1;
        }

        let mut empty_flags = vec![false; m];
        centroids
            .par_chunks_mut(d_pad)
            .zip(cent_n2.par_iter_mut())
            .zip(empty_flags.par_iter_mut())
            .enumerate()
            .for_each(|(cid, ((dst, n2_out), is_empty))| {
                let ms = c_off[cid];
                let me = c_off[cid + 1];
                let cnt = (me - ms) as u64;
                if cnt == 0 {
                    *is_empty = true;
                    return;
                }
                let mut sums = vec![0i64; d];
                for &ti_u32 in &members[ms..me] {
                    let src = &x_train[(ti_u32 as usize) * d_pad..(ti_u32 as usize) * d_pad + d];
                    for k in 0..d {
                        sums[k] += ((src[k] as f64) * fp_scale).round() as i64;
                    }
                }
                let denom = (cnt as f64) * fp_scale;
                match metric {
                    Metric::Cosine => {
                        let mut n2 = 0.0f64;
                        let mut tmp = vec![0.0f64; d];
                        for k in 0..d {
                            let v = (sums[k] as f64) / denom;
                            tmp[k] = v;
                            n2 += v * v;
                        }
                        if n2 == 0.0 {
                            for v in dst.iter_mut() {
                                *v = 0.0;
                            }
                            *n2_out = 0.0;
                        } else {
                            let inv = 1.0 / n2.sqrt();
                            for k in 0..d {
                                dst[k] = (tmp[k] * inv) as f32;
                            }
                            for v in &mut dst[d..] {
                                *v = 0.0;
                            }
                            *n2_out = 1.0;
                        }
                    }
                    Metric::Euclidean | Metric::SqEuclidean => {
                        let mut n2 = 0.0f64;
                        for k in 0..d {
                            let v = ((sums[k] as f64) / denom) as f32;
                            dst[k] = v;
                            let vf = v as f64;
                            n2 += vf * vf;
                        }
                        for v in &mut dst[d..] {
                            *v = 0.0;
                        }
                        *n2_out = n2 as f32;
                    }
                }
            });

        let empty_list: Vec<usize> = empty_flags
            .iter()
            .enumerate()
            .filter_map(|(i, &e)| if e { Some(i) } else { None })
            .collect();
        if !empty_list.is_empty() {
            let mut order: Vec<usize> = (0..n_train).collect();
            order.sort_unstable_by(|&a, &b| {
                assign_d[b]
                    .to_bits()
                    .cmp(&assign_d[a].to_bits())
                    .then_with(|| a.cmp(&b))
            });
            for (ei, &cid) in empty_list.iter().enumerate() {
                let pick = order[ei % n_train];
                centroids[cid * d_pad..(cid + 1) * d_pad]
                    .copy_from_slice(&x_train[pick * d_pad..(pick + 1) * d_pad]);
                cent_n2[cid] = n2_train[pick];
            }
        }
    }

    Ok((centroids, cent_n2))
}

/// Deterministically split one oversized coarse bucket (`cells.len() > MAX_LEAF_SIZE`)
/// into `n_sub` balanced leaf sub-buckets using sequential deterministic k-means++
/// and exact `i64` fixed-point Lloyd strictly on `cells`. Returns:
/// `(sub_centroids_flat, sub_cent_n2, sub_cells_sorted, sub_tdists_sorted, sub_counts)`.
#[allow(clippy::too_many_arguments)]
fn split_oversized_bucket(
    raw_x: &[f32],
    cells: &[u32],
    d: usize,
    d_pad: usize,
    metric: Metric,
    unit_euclid: bool,
    mean: &[f32],
    cb_seed: u64,
    caps: SimdCaps,
) -> (Vec<f32>, Vec<f32>, Vec<u32>, Vec<f32>, Vec<usize>) {
    let nb = cells.len();
    let n_sub = ((nb + TARGET_LEAF_SIZE - 1) / TARGET_LEAF_SIZE).max(2);

    // Prepare local padded vectors for this coarse bucket (fits in a few MB).
    let mut xb = vec![0.0f32; nb * d_pad];
    let mut n2b = vec![0.0f32; nb];
    let mut max_abs = 0.0f32;
    for (i, &cid_u32) in cells.iter().enumerate() {
        let cid = cid_u32 as usize;
        let dst = &mut xb[i * d_pad..(i + 1) * d_pad];
        n2b[i] = prep_row(&raw_x[cid * d..(cid + 1) * d], mean, metric, unit_euclid, d, dst);
        for &v in &dst[..d] {
            let a = v.abs();
            if a > max_abs {
                max_abs = a;
            }
        }
    }
    let fp_scale = fixed_point_scale(max_abs);

    // Deterministic k-means++ on `nb` points (sequential, 100% thread-independent!).
    let mut sub_c = vec![0.0f32; n_sub * d_pad];
    let mut sub_n2 = vec![0.0f32; n_sub];
    let mut min_d2 = vec![f32::INFINITY; nb];

    let first = (hash_u64(cb_seed, 0x5350_4C31, 0) % (nb as u64)) as usize;
    sub_c[..d_pad].copy_from_slice(&xb[first * d_pad..(first + 1) * d_pad]);
    sub_n2[0] = n2b[first];

    for s in 0..n_sub {
        let cv = &sub_c[s * d_pad..(s + 1) * d_pad];
        let cn2 = sub_n2[s];
        let mut max_d = 0.0f32;
        for i in 0..nb {
            let tv = &xb[i * d_pad..(i + 1) * d_pad];
            let dot = caps.dot_padded(tv, cv);
            let dist = dist_to_centroid(metric, dot, n2b[i], cn2, tv, cv, d);
            if dist < min_d2[i] {
                min_d2[i] = dist;
            }
            if min_d2[i] > max_d {
                max_d = min_d2[i];
            }
        }
        if s + 1 == n_sub {
            break;
        }
        let pick = if max_d <= 0.0 {
            (hash_u64(cb_seed, 0x5350_4C31, (s + 1) as u64) % (nb as u64)) as usize
        } else {
            let q_scale = ((1u64 << 32) as f64) / (max_d as f64);
            let mut total_w = 0u128;
            for &v in &min_d2 {
                total_w += ((v as f64) * q_scale).round().max(0.0) as u128;
            }
            if total_w == 0 {
                (hash_u64(cb_seed, 0x5350_4C31, (s + 1) as u64) % (nb as u64)) as usize
            } else {
                let h = hash_u64(cb_seed, 0x5350_4C31, (s + 1) as u64);
                let target = ((u128::from(h) * total_w) >> 64) + 1;
                let mut acc = 0u128;
                let mut chosen = nb - 1;
                for (i, &v) in min_d2.iter().enumerate() {
                    acc += ((v as f64) * q_scale).round().max(0.0) as u128;
                    if acc >= target {
                        chosen = i;
                        break;
                    }
                }
                chosen
            }
        };
        sub_c[(s + 1) * d_pad..(s + 2) * d_pad]
            .copy_from_slice(&xb[pick * d_pad..(pick + 1) * d_pad]);
        sub_n2[s + 1] = n2b[pick];
    }

    // Deterministic Lloyd iterations using exact i64 sums.
    let mut assign = vec![0usize; nb];
    let mut assign_d = vec![0.0f32; nb];
    let mut dot_buf = vec![0.0f32; Q_TILE * n_sub];

    for _it in 0..SUBSPLIT_ITERS {
        let mut qs = 0;
        while qs < nb {
            let qe = (qs + Q_TILE).min(nb);
            let nq = qe - qs;
            caps.gemm_dot(
                &xb[qs * d_pad..qe * d_pad],
                nq,
                &sub_c,
                n_sub,
                d_pad,
                &mut dot_buf[..nq * n_sub],
            );
            for qi in 0..nq {
                let idx = qs + qi;
                let qa = &xb[idx * d_pad..(idx + 1) * d_pad];
                let na2 = n2b[idx];
                let row = &dot_buf[qi * n_sub..(qi + 1) * n_sub];
                let mut bd = f32::INFINITY;
                let mut bc = 0u32;
                for s in 0..n_sub {
                    let dist = dist_to_centroid(
                        metric,
                        row[s],
                        na2,
                        sub_n2[s],
                        qa,
                        &sub_c[s * d_pad..(s + 1) * d_pad],
                        d,
                    );
                    if pair_lt(dist, s as u32, bd, bc) {
                        bd = dist;
                        bc = s as u32;
                    }
                }
                assign[idx] = bc as usize;
                assign_d[idx] = bd;
            }
            qs = qe;
        }

        let mut sums = vec![0i64; n_sub * d];
        let mut counts = vec![0u64; n_sub];
        for i in 0..nb {
            let s = assign[i];
            counts[s] += 1;
            let src = &xb[i * d_pad..i * d_pad + d];
            let dst = &mut sums[s * d..(s + 1) * d];
            for k in 0..d {
                dst[k] += ((src[k] as f64) * fp_scale).round() as i64;
            }
        }
        let mut empty_subs = Vec::new();
        for s in 0..n_sub {
            if counts[s] == 0 {
                empty_subs.push(s);
                continue;
            }
            let denom = (counts[s] as f64) * fp_scale;
            let dst = &mut sub_c[s * d_pad..(s + 1) * d_pad];
            match metric {
                Metric::Cosine => {
                    let mut n2 = 0.0f64;
                    let mut tmp = vec![0.0f64; d];
                    for k in 0..d {
                        let v = (sums[s * d + k] as f64) / denom;
                        tmp[k] = v;
                        n2 += v * v;
                    }
                    if n2 == 0.0 {
                        for v in dst.iter_mut() {
                            *v = 0.0;
                        }
                        sub_n2[s] = 0.0;
                    } else {
                        let inv = 1.0 / n2.sqrt();
                        for k in 0..d {
                            dst[k] = (tmp[k] * inv) as f32;
                        }
                        for v in &mut dst[d..] {
                            *v = 0.0;
                        }
                        sub_n2[s] = 1.0;
                    }
                }
                Metric::Euclidean | Metric::SqEuclidean => {
                    let mut n2 = 0.0f64;
                    for k in 0..d {
                        let v = ((sums[s * d + k] as f64) / denom) as f32;
                        dst[k] = v;
                        let vf = v as f64;
                        n2 += vf * vf;
                    }
                    for v in &mut dst[d..] {
                        *v = 0.0;
                    }
                    sub_n2[s] = n2 as f32;
                }
            }
        }
        if !empty_subs.is_empty() {
            let mut order: Vec<usize> = (0..nb).collect();
            order.sort_unstable_by(|&a, &b| {
                assign_d[b]
                    .to_bits()
                    .cmp(&assign_d[a].to_bits())
                    .then_with(|| cells[a].cmp(&cells[b]))
            });
            for (ei, &s) in empty_subs.iter().enumerate() {
                let pick = order[ei % nb];
                sub_c[s * d_pad..(s + 1) * d_pad]
                    .copy_from_slice(&xb[pick * d_pad..(pick + 1) * d_pad]);
                sub_n2[s] = n2b[pick];
            }
        }
    }

    // Final exact assignment to final sub-centroids + within-sub-bucket sort by (tdist, cell_id).
    let mut groups: Vec<Vec<(u32, f32)>> = (0..n_sub).map(|_| Vec::new()).collect();
    let mut qs = 0;
    while qs < nb {
        let qe = (qs + Q_TILE).min(nb);
        let nq = qe - qs;
        caps.gemm_dot(
            &xb[qs * d_pad..qe * d_pad],
            nq,
            &sub_c,
            n_sub,
            d_pad,
            &mut dot_buf[..nq * n_sub],
        );
        for qi in 0..nq {
            let idx = qs + qi;
            let qa = &xb[idx * d_pad..(idx + 1) * d_pad];
            let na2 = n2b[idx];
            let row = &dot_buf[qi * n_sub..(qi + 1) * n_sub];
            let mut bd = f32::INFINITY;
            let mut bc = 0u32;
            for s in 0..n_sub {
                let dist = dist_to_centroid(
                    metric,
                    row[s],
                    na2,
                    sub_n2[s],
                    qa,
                    &sub_c[s * d_pad..(s + 1) * d_pad],
                    d,
                );
                if pair_lt(dist, s as u32, bd, bc) {
                    bd = dist;
                    bc = s as u32;
                }
            }
            groups[bc as usize].push((cells[idx], triangle_dist(metric, bd)));
        }
        qs = qe;
    }

    // Compact non-empty sub-buckets.
    let mut out_c = Vec::new();
    let mut out_n2 = Vec::new();
    let mut out_cells = Vec::with_capacity(nb);
    let mut out_tdists = Vec::with_capacity(nb);
    let mut out_counts = Vec::new();

    for (s, mut g) in groups.into_iter().enumerate() {
        if g.is_empty() {
            continue;
        }
        g.sort_unstable_by(|a, b| a.1.to_bits().cmp(&b.1.to_bits()).then_with(|| a.0.cmp(&b.0)));
        out_c.extend_from_slice(&sub_c[s * d_pad..(s + 1) * d_pad]);
        out_n2.push(sub_n2[s]);
        out_counts.push(g.len());
        for (cid, td) in g {
            out_cells.push(cid);
            out_tdists.push(td);
        }
    }
    (out_c, out_n2, out_cells, out_tdists, out_counts)
}

/// Deterministic fallback for starved query rows (`heap_len[qi] < k_other`) after
/// normal leaf probing: scans unprobed non-empty leaves in fixed `leaf_id` order
/// strictly for queries that still lack neighbors, stopping as soon as every query
/// in the tile has `k_other` distinct neighbors. Never called on normal tiles.
#[allow(clippy::too_many_arguments)]
fn rescue_starved_tile_rows(
    home_leaf: usize,
    ps: usize,
    nq: usize,
    k_other: usize,
    q_slice: &[f32],
    q_n2: &[f32],
    cand_leaves: &[usize],
    query_wants_leaf: &[u64],
    leaf_offsets: &[usize],
    x_reord: &[f32],
    n2_reord: &[f32],
    bucket_cells: &[u32],
    raw_x: &[f32],
    exact: bool,
    d: usize,
    d_pad: usize,
    metric: Metric,
    unit_fast: bool,
    caps: SimdCaps,
    cancel: &AtomicBool,
    heap_len: &mut [usize],
    out_d: &mut [f32],
    out_p: &mut [u32],
    dot_buf: &mut [f32],
) -> Result<(), String> {
    let m_leaf = leaf_offsets.len() - 1;
    let mut probed_mask = vec![0u64; m_leaf];
    probed_mask[home_leaf] = u64::MAX;
    for (ci, &lb) in cand_leaves.iter().enumerate() {
        probed_mask[lb] |= query_wants_leaf[ci];
    }

    let mut starved_qi: Vec<usize> = Vec::with_capacity(nq);
    let mut starved_q_vecs: Vec<f32> = Vec::with_capacity(nq * d_pad);

    for b in 0..m_leaf {
        if cancel.load(Relaxed) {
            return Err("interrupted".to_string());
        }
        let bs = leaf_offsets[b];
        let be = leaf_offsets[b + 1];
        if bs == be {
            continue;
        }
        starved_qi.clear();
        let mut any_starved = false;
        let pm = probed_mask[b];
        for qi in 0..nq {
            if heap_len[qi] < k_other {
                any_starved = true;
                if (pm & (1u64 << qi)) == 0 {
                    starved_qi.push(qi);
                }
            }
        }
        if !any_starved {
            break;
        }
        let na = starved_qi.len();
        if na == 0 {
            continue;
        }

        let q_mat: &[f32] = if na < nq {
            starved_q_vecs.resize(na * d_pad, 0.0);
            for (ai, &qi) in starved_qi.iter().enumerate() {
                starved_q_vecs[ai * d_pad..(ai + 1) * d_pad]
                    .copy_from_slice(&q_slice[qi * d_pad..(qi + 1) * d_pad]);
            }
            &starved_q_vecs[..na * d_pad]
        } else {
            q_slice
        };

        let mut ts = bs;
        while ts < be {
            let te = (ts + T_TILE).min(be);
            let nt = te - ts;
            let t_slice = &x_reord[ts * d_pad..te * d_pad];
            caps.gemm_dot(q_mat, na, t_slice, nt, d_pad, &mut dot_buf[..na * nt]);

            for (ai, &qi) in starved_qi.iter().enumerate() {
                let q_pos = (ps + qi) as u32;
                let qa = &q_slice[qi * d_pad..(qi + 1) * d_pad];
                let na2 = q_n2[qi];
                let h_off = qi * k_other;
                let mut heap = TopKHeap {
                    dists: &mut out_d[h_off..h_off + k_other],
                    ids: &mut out_p[h_off..h_off + k_other],
                    len: heap_len[qi],
                    cap: k_other,
                };
                scan_tile_row_pos(
                    &dot_buf[ai * nt..(ai + 1) * nt],
                    ts,
                    q_pos,
                    qa,
                    na2,
                    t_slice,
                    n2_reord,
                    bucket_cells,
                    raw_x,
                    exact,
                    d,
                    d_pad,
                    metric,
                    unit_fast,
                    &mut heap,
                );
                heap_len[qi] = heap.len;
            }
            ts = te;
        }
    }
    debug_assert!(heap_len.iter().all(|&hl| hl == k_other));
    Ok(())
}

/// Deterministic Hierarchical-Balanced IVF-Exact + Zero-Indirection 2-Hop Refinement.
#[allow(clippy::too_many_arguments)]
fn ivf_exact_knn(
    raw_x: &[f32],
    n: usize,
    d: usize,
    k: usize,
    metric: Metric,
    unit_euclid: bool,
    mean: &[f32],
    n_clusters: usize,
    nprobe: usize,
    refine_rounds: usize,
    exact: bool,
    seed: u64,
    caps: SimdCaps,
    cancel: &AtomicBool,
) -> Result<(Vec<i64>, Vec<f32>), String> {
    let profile = std::env::var_os("PIASO_KNN_PROFILE").is_some();
    let t_all = std::time::Instant::now();

    let d_pad = pad_dim(d);
    let m_coarse = n_clusters.min(n / 4).max(8).min(n);
    let eff_refine = if exact { 0 } else { refine_rounds };

    // 1. Fit deterministic coarse Voronoi centroids on subsample.
    let t0 = std::time::Instant::now();
    let (coarse_c, coarse_n2) = fit_deterministic_centroids(
        raw_x, n, d, d_pad, m_coarse, metric, unit_euclid, mean, seed, caps, cancel,
    )?;
    if profile {
        eprintln!(
            "[knn profile] 1_centroids (M_coarse={m_coarse}): {:.3}s",
            t0.elapsed().as_secs_f64()
        );
    }
    let t1 = std::time::Instant::now();

    // 2. Assign every cell 0..n to its nearest coarse centroid (streaming raw_x in tiles).
    let mut home_coarse = vec![0u32; n];
    let mut home_tdist = vec![0.0f32; n];

    home_coarse
        .par_chunks_mut(Q_TILE)
        .zip(home_tdist.par_chunks_mut(Q_TILE))
        .enumerate()
        .try_for_each(|(qti, (hb_chunk, hd_chunk))| -> Result<(), String> {
            if cancel.load(Relaxed) {
                return Err("interrupted".to_string());
            }
            let qs = qti * Q_TILE;
            let qe = (qs + Q_TILE).min(n);
            let nq = qe - qs;
            let mut q_tile = vec![0.0f32; nq * d_pad];
            let mut q_n2 = vec![0.0f32; nq];
            for qi in 0..nq {
                let cid = qs + qi;
                q_n2[qi] = prep_row(
                    &raw_x[cid * d..(cid + 1) * d],
                    mean,
                    metric,
                    unit_euclid,
                    d,
                    &mut q_tile[qi * d_pad..(qi + 1) * d_pad],
                );
            }
            let mut dot_buf = vec![0.0f32; nq * T_TILE];
            let mut best_d = vec![f32::INFINITY; nq];
            let mut best_c = vec![0u32; nq];

            let mut cs = 0;
            while cs < m_coarse {
                let ce = (cs + T_TILE).min(m_coarse);
                let nc = ce - cs;
                let c_slice = &coarse_c[cs * d_pad..ce * d_pad];
                caps.gemm_dot(&q_tile, nq, c_slice, nc, d_pad, &mut dot_buf[..nq * nc]);
                for qi in 0..nq {
                    let qa = &q_tile[qi * d_pad..(qi + 1) * d_pad];
                    let na2 = q_n2[qi];
                    let row = &dot_buf[qi * nc..(qi + 1) * nc];
                    let mut bd = best_d[qi];
                    let mut bc = best_c[qi];
                    for cj in 0..nc {
                        let cid = (cs + cj) as u32;
                        let dist = dist_to_centroid(
                            metric,
                            row[cj],
                            na2,
                            coarse_n2[cs + cj],
                            qa,
                            &c_slice[cj * d_pad..(cj + 1) * d_pad],
                            d,
                        );
                        if pair_lt(dist, cid, bd, bc) {
                            bd = dist;
                            bc = cid;
                        }
                    }
                    best_d[qi] = bd;
                    best_c[qi] = bc;
                }
                cs = ce;
            }
            hb_chunk.copy_from_slice(&best_c);
            for qi in 0..nq {
                hd_chunk[qi] = triangle_dist(metric, best_d[qi]);
            }
            Ok(())
        })?;

    // 3. Group cells by coarse bucket, deterministically sub-splitting any oversized
    //    bucket (> MAX_LEAF_SIZE) in parallel into balanced ~512-cell leaves!
    let mut coarse_counts = vec![0usize; m_coarse];
    for &cb in &home_coarse {
        coarse_counts[cb as usize] += 1;
    }
    let mut coarse_offsets = vec![0usize; m_coarse + 1];
    for cb in 0..m_coarse {
        coarse_offsets[cb + 1] = coarse_offsets[cb] + coarse_counts[cb];
    }
    let mut coarse_cells = vec![0u32; n];
    let mut cur = coarse_offsets[..m_coarse].to_vec();
    for (cell_id, &cb) in home_coarse.iter().enumerate() {
        let p = cur[cb as usize];
        coarse_cells[p] = cell_id as u32;
        cur[cb as usize] = p + 1;
    }
    drop(home_coarse);
    drop(cur);
    drop(coarse_counts);

    // Parallel per-coarse-bucket sort or sub-split (100% deterministic per bucket!).
    let bucket_pieces: Vec<(Vec<f32>, Vec<f32>, Vec<u32>, Vec<f32>, Vec<usize>)> = (0..m_coarse)
        .into_par_iter()
        .map(|cb| {
            let bs = coarse_offsets[cb];
            let be = coarse_offsets[cb + 1];
            let sl = &coarse_cells[bs..be];
            if sl.is_empty() {
                return (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
            }
            if sl.len() > MAX_LEAF_SIZE {
                let mut sorted_sl = sl.to_vec();
                sorted_sl.sort_unstable();
                let cb_seed = hash_u64(seed, 0x5350_4C54, cb as u64);
                split_oversized_bucket(
                    raw_x,
                    &sorted_sl,
                    d,
                    d_pad,
                    metric,
                    unit_euclid,
                    mean,
                    cb_seed,
                    caps,
                )
            } else {
                let mut pairs: Vec<(u32, f32)> =
                    sl.iter().map(|&cid| (cid, home_tdist[cid as usize])).collect();
                pairs.sort_unstable_by(|a, b| {
                    a.1.to_bits().cmp(&b.1.to_bits()).then_with(|| a.0.cmp(&b.0))
                });
                let cells_s: Vec<u32> = pairs.iter().map(|p| p.0).collect();
                let td_s: Vec<f32> = pairs.iter().map(|p| p.1).collect();
                let c_vec = coarse_c[cb * d_pad..(cb + 1) * d_pad].to_vec();
                let cn2 = vec![coarse_n2[cb]];
                let cnts = vec![sl.len()];
                (c_vec, cn2, cells_s, td_s, cnts)
            }
        })
        .collect();
    drop(coarse_offsets);
    drop(coarse_cells);
    drop(home_tdist);

    // Flatten into leaf bucket structures + coarse_to_leaf mapping.
    let mut coarse_to_leaf = vec![0usize; m_coarse + 1];
    let mut leaf_c = Vec::new();
    let mut leaf_n2 = Vec::new();
    let mut leaf_offsets = vec![0usize];
    let mut leaf_radius = Vec::new();
    let mut bucket_cells = Vec::with_capacity(n);
    let mut bucket_tdists = Vec::with_capacity(n);

    for (cb, (c_flat, cn2, cells_s, td_s, cnts)) in bucket_pieces.into_iter().enumerate() {
        coarse_to_leaf[cb + 1] = coarse_to_leaf[cb] + cnts.len();
        leaf_c.extend_from_slice(&c_flat);
        leaf_n2.extend_from_slice(&cn2);
        let mut local_off = 0usize;
        for cnt in cnts {
            let next_off = *leaf_offsets.last().unwrap() + cnt;
            leaf_offsets.push(next_off);
            let rad = td_s[local_off + cnt - 1];
            leaf_radius.push(rad);
            local_off += cnt;
        }
        bucket_cells.extend_from_slice(&cells_s);
        bucket_tdists.extend_from_slice(&td_s);
    }
    let m_leaf = leaf_n2.len();
    let eff_nprobe_leaf = if exact { m_leaf } else { nprobe.min(m_leaf).max(1) };

    // Build contiguous reordered padded vectors (ONLY ONE full padded vector copy!).
    let mut x_reord = vec![0.0f32; n * d_pad];
    let mut n2_reord = vec![0.0f32; n];
    x_reord
        .par_chunks_mut(d_pad)
        .zip(n2_reord.par_iter_mut())
        .enumerate()
        .for_each(|(pos, (dst, n2))| {
            let cid = bucket_cells[pos] as usize;
            *n2 = prep_row(&raw_x[cid * d..(cid + 1) * d], mean, metric, unit_euclid, d, dst);
        });

    let unit_fast = match metric {
        Metric::Cosine => n2_reord.par_iter().all(|&v| v == 1.0),
        Metric::Euclidean | Metric::SqEuclidean => unit_euclid,
    };

    if profile {
        let mut sizes: Vec<usize> = (0..m_leaf)
            .map(|b| leaf_offsets[b + 1] - leaf_offsets[b])
            .collect();
        sizes.sort_unstable();
        eprintln!(
            "[knn profile] 2_assign+split+reorder (M_leaf={m_leaf}, unit_fast={unit_fast}): {:.3}s | leaf sizes min={} med={} p95={} p99={} max={}",
            t1.elapsed().as_secs_f64(),
            sizes[0],
            sizes[m_leaf / 2],
            sizes[(m_leaf * 95) / 100],
            sizes[(m_leaf * 99) / 100],
            sizes[m_leaf - 1]
        );
    }
    let t2 = std::time::Instant::now();

    // 4. Build balanced work tiles of Q_TILE cells within each leaf bucket.
    let mut work_tiles: Vec<(usize, usize, usize)> = Vec::new();
    for b in 0..m_leaf {
        let bs = leaf_offsets[b];
        let be = leaf_offsets[b + 1];
        let mut ps = bs;
        while ps < be {
            let pe = (ps + Q_TILE).min(be);
            work_tiles.push((b, ps, pe));
            ps = pe;
        }
    }

    // Store Stage-1 neighbors directly in REORDERED POSITION SPACE (`pos: u32`)!
    // Zero Stage-1->2 scatter copy and zero `inv_perm` needed!
    let k_other = k - 1;
    let mut knn_pos = vec![u32::MAX; n * k_other];
    let mut knn_d2 = vec![f32::INFINITY; n * k_other];

    let mut tile_pos_slices: Vec<&mut [u32]> = Vec::with_capacity(work_tiles.len());
    let mut tile_d2_slices: Vec<&mut [f32]> = Vec::with_capacity(work_tiles.len());
    {
        let mut rem_p = knn_pos.as_mut_slice();
        let mut rem_d = knn_d2.as_mut_slice();
        for &(_, ps, pe) in &work_tiles {
            let len = (pe - ps) * k_other;
            let (sp, rp) = rem_p.split_at_mut(len);
            let (sd, rd) = rem_d.split_at_mut(len);
            tile_pos_slices.push(sp);
            tile_d2_slices.push(sd);
            rem_p = rp;
            rem_d = rd;
        }
    }

    work_tiles
        .par_iter()
        .zip(tile_pos_slices.into_par_iter())
        .zip(tile_d2_slices.into_par_iter())
        .try_for_each(|((&(home_leaf, ps, pe), out_p), out_d)| -> Result<(), String> {
            if cancel.load(Relaxed) {
                return Err("interrupted".to_string());
            }
            let nq = pe - ps;
            let q_slice = &x_reord[ps * d_pad..pe * d_pad];
            let q_n2 = &n2_reord[ps..pe];

            let mut heap_len = vec![0usize; nq];
            let mut dot_buf = vec![0.0f32; nq * T_TILE];

            // --- Step 4a: Scan home leaf bucket first (immediate tight radius) ---
            {
                let bs = leaf_offsets[home_leaf];
                let be = leaf_offsets[home_leaf + 1];
                let mut ts = bs;
                while ts < be {
                    let te = (ts + T_TILE).min(be);
                    let nt = te - ts;
                    let t_slice = &x_reord[ts * d_pad..te * d_pad];
                    caps.gemm_dot(q_slice, nq, t_slice, nt, d_pad, &mut dot_buf[..nq * nt]);
                    for qi in 0..nq {
                        let q_pos = (ps + qi) as u32;
                        let qa = &q_slice[qi * d_pad..(qi + 1) * d_pad];
                        let na2 = q_n2[qi];
                        let h_off = qi * k_other;
                        let mut heap = TopKHeap {
                            dists: &mut out_d[h_off..h_off + k_other],
                            ids: &mut out_p[h_off..h_off + k_other],
                            len: heap_len[qi],
                            cap: k_other,
                        };
                        scan_tile_row_pos(
                            &dot_buf[qi * nt..(qi + 1) * nt],
                            ts,
                            q_pos,
                            qa,
                            na2,
                            t_slice,
                            &n2_reord,
                            &bucket_cells,
                            raw_x,
                            exact,
                            d,
                            d_pad,
                            metric,
                            unit_fast,
                            &mut heap,
                        );
                        heap_len[qi] = heap.len;
                    }
                    ts = te;
                }
            }

            if eff_nprobe_leaf <= 1 {
                if heap_len.iter().any(|&hl| hl < k_other) {
                    rescue_starved_tile_rows(
                        home_leaf,
                        ps,
                        nq,
                        k_other,
                        q_slice,
                        q_n2,
                        &[],
                        &[],
                        &leaf_offsets,
                        &x_reord,
                        &n2_reord,
                        &bucket_cells,
                        raw_x,
                        exact,
                        d,
                        d_pad,
                        metric,
                        unit_fast,
                        caps,
                        cancel,
                        &mut heap_len,
                        out_d,
                        out_p,
                        &mut dot_buf,
                    )?;
                }
                return Ok(());
            }

            // --- Step 4b: Select candidate leaf buckets (2-level coarse->leaf routing) ---
            let mut cand_leaves: Vec<usize> = Vec::new();
            let mut query_wants_leaf: Vec<u64> = Vec::new();
            let mut leaf_min_d: Vec<f32> = Vec::new();
            let mut q_leaf_td_map: HashMap<usize, Vec<f32>> = HashMap::new();

            if exact {
                // Exact mode: score against ALL m_leaf centroids and prune strictly by triangle inequality.
                let mut q_leaf_td = vec![0.0f32; nq * m_leaf];
                let mut cs = 0;
                while cs < m_leaf {
                    let ce = (cs + T_TILE).min(m_leaf);
                    let nc = ce - cs;
                    let c_slice = &leaf_c[cs * d_pad..ce * d_pad];
                    caps.gemm_dot(q_slice, nq, c_slice, nc, d_pad, &mut dot_buf[..nq * nc]);
                    for qi in 0..nq {
                        let qa = &q_slice[qi * d_pad..(qi + 1) * d_pad];
                        let na2 = q_n2[qi];
                        let row = &dot_buf[qi * nc..(qi + 1) * nc];
                        for cj in 0..nc {
                            let sc = dist_to_centroid(
                                metric,
                                row[cj],
                                na2,
                                leaf_n2[cs + cj],
                                qa,
                                &c_slice[cj * d_pad..(cj + 1) * d_pad],
                                d,
                            );
                            q_leaf_td[qi * m_leaf + cs + cj] = triangle_dist(metric, sc);
                        }
                    }
                    cs = ce;
                }
                for b in 0..m_leaf {
                    if b == home_leaf || leaf_offsets[b] == leaf_offsets[b + 1] {
                        continue;
                    }
                    let mut mask = 0u64;
                    let mut min_lb = f32::INFINITY;
                    let rad_b = leaf_radius[b];
                    for qi in 0..nq {
                        let rq = if heap_len[qi] < k_other {
                            f32::INFINITY
                        } else {
                            triangle_dist(metric, out_d[qi * k_other])
                        };
                        let dqc = q_leaf_td[qi * m_leaf + b];
                        let slack = 1.0e-5 + 1.0e-4 * (dqc + rad_b);
                        let lb = (dqc - rad_b).max(0.0);
                        if lb <= rq + slack {
                            mask |= 1u64 << qi;
                            if lb < min_lb {
                                min_lb = lb;
                            }
                        }
                    }
                    if mask != 0 {
                        cand_leaves.push(b);
                        query_wants_leaf.push(mask);
                        leaf_min_d.push(min_lb);
                        let mut col = Vec::with_capacity(nq);
                        for qi in 0..nq {
                            col.push(q_leaf_td[qi * m_leaf + b]);
                        }
                        q_leaf_td_map.insert(b, col);
                    }
                }
            } else {
                // Fast hierarchical routing:
                // 1) Score `nq` queries against `m_coarse` coarse centroids (<= 2048).
                let mut q_coarse_d = vec![0.0f32; nq * m_coarse];
                let mut cs = 0;
                while cs < m_coarse {
                    let ce = (cs + T_TILE).min(m_coarse);
                    let nc = ce - cs;
                    let c_slice = &coarse_c[cs * d_pad..ce * d_pad];
                    caps.gemm_dot(q_slice, nq, c_slice, nc, d_pad, &mut dot_buf[..nq * nc]);
                    for qi in 0..nq {
                        let qa = &q_slice[qi * d_pad..(qi + 1) * d_pad];
                        let na2 = q_n2[qi];
                        let row = &dot_buf[qi * nc..(qi + 1) * nc];
                        for cj in 0..nc {
                            q_coarse_d[qi * m_coarse + cs + cj] = dist_to_centroid(
                                metric,
                                row[cj],
                                na2,
                                coarse_n2[cs + cj],
                                qa,
                                &c_slice[cj * d_pad..(cj + 1) * d_pad],
                                d,
                            );
                        }
                    }
                    cs = ce;
                }

                // 2) For each query, collect its top coarse buckets, expand to child leaves,
                //    score those leaf centroids, and retain the top (eff_nprobe_leaf - 1) leaves!
                let want_coarse = eff_nprobe_leaf.min(m_coarse);
                let mut c_idx_tmp: Vec<usize> = Vec::with_capacity(m_coarse);
                let mut pool_leaves: Vec<usize> = Vec::new();
                let mut seen_coarse = vec![false; m_coarse];

                // Gather union of top `want_coarse` coarse buckets across all `nq` queries in tile.
                for qi in 0..nq {
                    let row = &q_coarse_d[qi * m_coarse..(qi + 1) * m_coarse];
                    c_idx_tmp.clear();
                    for cb in 0..m_coarse {
                        if coarse_to_leaf[cb] < coarse_to_leaf[cb + 1] {
                            c_idx_tmp.push(cb);
                        }
                    }
                    let take = want_coarse.min(c_idx_tmp.len());
                    if take < c_idx_tmp.len() {
                        c_idx_tmp.select_nth_unstable_by(take, |&a, &b| {
                            row[a]
                                .to_bits()
                                .cmp(&row[b].to_bits())
                                .then_with(|| a.cmp(&b))
                        });
                    }
                    for &cb in &c_idx_tmp[..take] {
                        if !seen_coarse[cb] {
                            seen_coarse[cb] = true;
                            for lb in coarse_to_leaf[cb]..coarse_to_leaf[cb + 1] {
                                if lb != home_leaf {
                                    pool_leaves.push(lb);
                                }
                            }
                        }
                    }
                }
                pool_leaves.sort_unstable();
                let n_pool = pool_leaves.len();
                if n_pool > 0 {
                    // Pack pool leaf centroids contiguously and compute exact `nq x n_pool` distances via GEMM!
                    let mut pool_c = vec![0.0f32; n_pool * d_pad];
                    for (pi, &lb) in pool_leaves.iter().enumerate() {
                        pool_c[pi * d_pad..(pi + 1) * d_pad]
                            .copy_from_slice(&leaf_c[lb * d_pad..(lb + 1) * d_pad]);
                    }
                    let mut pool_td = vec![0.0f32; nq * n_pool];
                    let mut ps_c = 0;
                    while ps_c < n_pool {
                        let pe_c = (ps_c + T_TILE).min(n_pool);
                        let nc = pe_c - ps_c;
                        let c_sl = &pool_c[ps_c * d_pad..pe_c * d_pad];
                        caps.gemm_dot(q_slice, nq, c_sl, nc, d_pad, &mut dot_buf[..nq * nc]);
                        for qi in 0..nq {
                            let qa = &q_slice[qi * d_pad..(qi + 1) * d_pad];
                            let na2 = q_n2[qi];
                            let row = &dot_buf[qi * nc..(qi + 1) * nc];
                            for cj in 0..nc {
                                let lb = pool_leaves[ps_c + cj];
                                let sc = dist_to_centroid(
                                    metric,
                                    row[cj],
                                    na2,
                                    leaf_n2[lb],
                                    qa,
                                    &c_sl[cj * d_pad..(cj + 1) * d_pad],
                                    d,
                                );
                                pool_td[qi * n_pool + ps_c + cj] = triangle_dist(metric, sc);
                            }
                        }
                        ps_c = pe_c;
                    }

                    // Each query selects its closest `want_leaf = eff_nprobe_leaf - 1` leaves from pool!
                    let want_leaf = (eff_nprobe_leaf - 1).min(n_pool);
                    let mut pool_masks = vec![0u64; n_pool];
                    let mut pool_min_d = vec![f32::INFINITY; n_pool];
                    let mut p_ord: Vec<usize> = Vec::with_capacity(n_pool);
                    for qi in 0..nq {
                        let row = &pool_td[qi * n_pool..(qi + 1) * n_pool];
                        p_ord.clear();
                        p_ord.extend(0..n_pool);
                        if want_leaf < n_pool {
                            p_ord.select_nth_unstable_by(want_leaf, |&a, &b| {
                                row[a]
                                    .to_bits()
                                    .cmp(&row[b].to_bits())
                                    .then_with(|| pool_leaves[a].cmp(&pool_leaves[b]))
                            });
                        }
                        for &pi in &p_ord[..want_leaf] {
                            pool_masks[pi] |= 1u64 << qi;
                            if row[pi] < pool_min_d[pi] {
                                pool_min_d[pi] = row[pi];
                            }
                        }
                    }

                    for pi in 0..n_pool {
                        if pool_masks[pi] != 0 {
                            let lb = pool_leaves[pi];
                            cand_leaves.push(lb);
                            query_wants_leaf.push(pool_masks[pi]);
                            leaf_min_d.push(pool_min_d[pi]);
                            let mut col = Vec::with_capacity(nq);
                            for qi in 0..nq {
                                col.push(pool_td[qi * n_pool + pi]);
                            }
                            q_leaf_td_map.insert(lb, col);
                        }
                    }
                }
            }

            // Sort candidate leaves deterministically by (leaf_min_d, leaf_id).
            let mut order: Vec<usize> = (0..cand_leaves.len()).collect();
            order.sort_unstable_by(|&a, &b| {
                leaf_min_d[a]
                    .to_bits()
                    .cmp(&leaf_min_d[b].to_bits())
                    .then_with(|| cand_leaves[a].cmp(&cand_leaves[b]))
            });

            let mut active_qi: Vec<usize> = Vec::with_capacity(nq);
            let mut active_q_vecs: Vec<f32> = Vec::with_capacity(nq * d_pad);

            // --- Step 4c: Inverted-Batch GEMM over candidate leaves with exact triangle pruning ---
            for ord_i in order {
                let b = cand_leaves[ord_i];
                let want_mask = query_wants_leaf[ord_i];
                let rad_b = leaf_radius[b];
                let col_td = &q_leaf_td_map[&b];

                active_qi.clear();
                let mut band_lo = f32::INFINITY;
                let mut band_hi = 0.0f32;

                let mut m_bits = want_mask;
                while m_bits != 0 {
                    let qi = m_bits.trailing_zeros() as usize;
                    m_bits &= m_bits - 1;
                    let rq = if heap_len[qi] < k_other {
                        f32::INFINITY
                    } else {
                        triangle_dist(metric, out_d[qi * k_other])
                    };
                    let dqc = col_td[qi];
                    let slack = 1.0e-5 + 1.0e-4 * (dqc + rad_b);
                    if dqc - rad_b <= rq + slack {
                        active_qi.push(qi);
                        let lo = (dqc - rq - slack).max(0.0);
                        let hi = dqc + rq + slack;
                        if lo < band_lo {
                            band_lo = lo;
                        }
                        if hi > band_hi {
                            band_hi = hi;
                        }
                    }
                }
                let na = active_qi.len();
                if na == 0 {
                    continue;
                }

                let bs = leaf_offsets[b];
                let be = leaf_offsets[b + 1];
                let b_td = &bucket_tdists[bs..be];
                let rel_lo = b_td.partition_point(|&v| v < band_lo);
                let rel_hi = if band_hi.is_finite() {
                    b_td.partition_point(|&v| v <= band_hi)
                } else {
                    b_td.len()
                };
                if rel_lo >= rel_hi {
                    continue;
                }
                let s_lo = bs + rel_lo;
                let s_hi = bs + rel_hi;

                let use_packed = na < nq;
                let q_mat: &[f32] = if use_packed {
                    active_q_vecs.resize(na * d_pad, 0.0);
                    for (ai, &qi) in active_qi.iter().enumerate() {
                        active_q_vecs[ai * d_pad..(ai + 1) * d_pad]
                            .copy_from_slice(&q_slice[qi * d_pad..(qi + 1) * d_pad]);
                    }
                    &active_q_vecs[..na * d_pad]
                } else {
                    q_slice
                };

                let mut ts = s_lo;
                while ts < s_hi {
                    let te = (ts + T_TILE).min(s_hi);
                    let nt = te - ts;
                    let t_slice = &x_reord[ts * d_pad..te * d_pad];
                    caps.gemm_dot(q_mat, na, t_slice, nt, d_pad, &mut dot_buf[..na * nt]);

                    for (ai, &qi) in active_qi.iter().enumerate() {
                        let q_pos = (ps + qi) as u32;
                        let qa = &q_slice[qi * d_pad..(qi + 1) * d_pad];
                        let na2 = q_n2[qi];
                        let h_off = qi * k_other;
                        let mut heap = TopKHeap {
                            dists: &mut out_d[h_off..h_off + k_other],
                            ids: &mut out_p[h_off..h_off + k_other],
                            len: heap_len[qi],
                            cap: k_other,
                        };
                        scan_tile_row_pos(
                            &dot_buf[ai * nt..(ai + 1) * nt],
                            ts,
                            q_pos,
                            qa,
                            na2,
                            t_slice,
                            &n2_reord,
                            &bucket_cells,
                            raw_x,
                            exact,
                            d,
                            d_pad,
                            metric,
                            unit_fast,
                            &mut heap,
                        );
                        heap_len[qi] = heap.len;
                    }
                    ts = te;
                }
            }

            if heap_len.iter().any(|&hl| hl < k_other) {
                rescue_starved_tile_rows(
                    home_leaf,
                    ps,
                    nq,
                    k_other,
                    q_slice,
                    q_n2,
                    &cand_leaves,
                    &query_wants_leaf,
                    &leaf_offsets,
                    &x_reord,
                    &n2_reord,
                    &bucket_cells,
                    raw_x,
                    exact,
                    d,
                    d_pad,
                    metric,
                    unit_fast,
                    caps,
                    cancel,
                    &mut heap_len,
                    out_d,
                    out_p,
                    &mut dot_buf,
                )?;
            }

            Ok(())
        })?;

    if profile {
        eprintln!(
            "[knn profile] 3_ivf_search (nprobe_leaf={eff_nprobe_leaf}): {:.3}s",
            t2.elapsed().as_secs_f64()
        );
    }
    let t3 = std::time::Instant::now();

    // Free Stage-1 coarse/leaf metadata immediately before Stage 2!
    drop(coarse_c);
    drop(coarse_n2);
    drop(coarse_to_leaf);
    drop(leaf_c);
    drop(leaf_n2);
    drop(leaf_offsets);
    drop(leaf_radius);
    drop(bucket_tdists);
    drop(work_tiles);

    // 5. Stage 2: Zero-Indirection Barrier-Synchronized 2-Hop Refinement
    //    (operates directly on reordered positions `0..n` — ZERO `inv_perm`!).
    if eff_refine > 0 && k_other > 0 {
        let max_rev = k_other.max(12).min(24);
        let mut changed_prev = vec![true; n];

        let tol_dot = match metric {
            Metric::Cosine => (d as f32) * 3.0e-6 + 1.0e-5,
            Metric::Euclidean | Metric::SqEuclidean => (d as f32) * 3.0e-6 + 2.1e-4,
        };

        for _round in 0..eff_refine {
            if cancel.load(Relaxed) {
                return Err("interrupted".to_string());
            }

            // Build deterministic reverse adjacency in position space.
            let mut rev_counts = vec![0u32; n];
            for p in 0..n {
                let off = p * k_other;
                for j in 0..k_other {
                    let nb = knn_pos[off + j];
                    if nb != u32::MAX {
                        rev_counts[nb as usize] += 1;
                    }
                }
            }
            let mut rev_offsets = vec![0usize; n + 1];
            for p in 0..n {
                rev_offsets[p + 1] = rev_offsets[p] + (rev_counts[p] as usize);
            }
            let total_rev = rev_offsets[n];
            let mut rev_src = vec![0u32; total_rev];
            let mut rev_dist = vec![0.0f32; total_rev];
            let mut rev_cur = rev_offsets[..n].to_vec();
            for p in 0..n {
                let off = p * k_other;
                for j in 0..k_other {
                    let nb = knn_pos[off + j];
                    if nb != u32::MAX {
                        let slot = rev_cur[nb as usize];
                        rev_src[slot] = p as u32;
                        rev_dist[slot] = knn_d2[off + j];
                        rev_cur[nb as usize] = slot + 1;
                    }
                }
            }
            drop(rev_counts);
            drop(rev_cur);

            // Two-pass zero-bloat CSR build for undirected `adj`:
            // Pass 1 computes exact deduplicated degree per node (4 B/node);
            // Pass 2 fills `adj_nodes` directly in parallel via disjoint slices,
            // avoiding holding a second copy of `adj_nodes` in `chunk_data`.
            let csr_chunk = 4096usize;
            let n_csr_chunks = (n + csr_chunk - 1) / csr_chunk;
            let mut adj_degs = vec![0u32; n];
            adj_degs
                .par_chunks_mut(csr_chunk)
                .enumerate()
                .for_each(|(ci, deg_ch)| {
                    let s = ci * csr_chunk;
                    let mut tmp = Vec::with_capacity(k_other + max_rev);
                    let mut r_ord: Vec<usize> = Vec::new();
                    for (li, deg_out) in deg_ch.iter_mut().enumerate() {
                        let p = s + li;
                        tmp.clear();
                        let f_off = p * k_other;
                        for j in 0..k_other {
                            let nb = knn_pos[f_off + j];
                            if nb != u32::MAX {
                                tmp.push(nb);
                            }
                        }
                        let rs = rev_offsets[p];
                        let re = rev_offsets[p + 1];
                        let rlen = re - rs;
                        if rlen <= max_rev {
                            tmp.extend_from_slice(&rev_src[rs..re]);
                        } else {
                            r_ord.clear();
                            r_ord.extend(rs..re);
                            r_ord.select_nth_unstable_by(max_rev, |&a, &b| {
                                rev_dist[a]
                                    .to_bits()
                                    .cmp(&rev_dist[b].to_bits())
                                    .then_with(|| {
                                        bucket_cells[rev_src[a] as usize]
                                            .cmp(&bucket_cells[rev_src[b] as usize])
                                    })
                            });
                            for &slot in &r_ord[..max_rev] {
                                tmp.push(rev_src[slot]);
                            }
                        }
                        tmp.sort_unstable();
                        tmp.dedup();
                        *deg_out = tmp.len() as u32;
                    }
                });

            let mut adj_offsets = Vec::with_capacity(n + 1);
            adj_offsets.push(0usize);
            let mut total_adj = 0usize;
            for &dg in &adj_degs {
                total_adj += dg as usize;
                adj_offsets.push(total_adj);
            }
            drop(adj_degs);

            let mut adj_nodes = vec![0u32; total_adj];
            let mut adj_chunk_slices: Vec<(usize, usize, &mut [u32])> =
                Vec::with_capacity(n_csr_chunks);
            {
                let mut rem = adj_nodes.as_mut_slice();
                for ci in 0..n_csr_chunks {
                    let s = ci * csr_chunk;
                    let e = (s + csr_chunk).min(n);
                    let span = adj_offsets[e] - adj_offsets[s];
                    let (sl, rest) = rem.split_at_mut(span);
                    adj_chunk_slices.push((s, e, sl));
                    rem = rest;
                }
            }
            adj_chunk_slices.into_par_iter().for_each(|(s, e, out_sl)| {
                let mut tmp = Vec::with_capacity(k_other + max_rev);
                let mut r_ord: Vec<usize> = Vec::new();
                let mut w = 0usize;
                for p in s..e {
                    tmp.clear();
                    let f_off = p * k_other;
                    for j in 0..k_other {
                        let nb = knn_pos[f_off + j];
                        if nb != u32::MAX {
                            tmp.push(nb);
                        }
                    }
                    let rs = rev_offsets[p];
                    let re = rev_offsets[p + 1];
                    let rlen = re - rs;
                    if rlen <= max_rev {
                        tmp.extend_from_slice(&rev_src[rs..re]);
                    } else {
                        r_ord.clear();
                        r_ord.extend(rs..re);
                        r_ord.select_nth_unstable_by(max_rev, |&a, &b| {
                            rev_dist[a]
                                .to_bits()
                                .cmp(&rev_dist[b].to_bits())
                                .then_with(|| {
                                    bucket_cells[rev_src[a] as usize]
                                        .cmp(&bucket_cells[rev_src[b] as usize])
                                })
                        });
                        for &slot in &r_ord[..max_rev] {
                            tmp.push(rev_src[slot]);
                        }
                    }
                    tmp.sort_unstable();
                    tmp.dedup();
                    out_sl[w..w + tmp.len()].copy_from_slice(&tmp);
                    w += tmp.len();
                }
            });
            drop(rev_offsets);
            drop(rev_src);
            drop(rev_dist);

            // Allocate next-round output buffers ONLY after rev_src/rev_dist are freed!
            let mut next_pos = vec![u32::MAX; n * k_other];
            let mut next_d2 = vec![f32::INFINITY; n * k_other];

            // Parallel barrier-synchronized 2-hop evaluation in position space!
            let mut changed_now = vec![false; n];
            let chunk_cells = 256usize;
            next_pos
                .par_chunks_mut(chunk_cells * k_other)
                .zip(next_d2.par_chunks_mut(chunk_cells * k_other))
                .zip(changed_now.par_chunks_mut(chunk_cells))
                .enumerate()
                .try_for_each(|(ci, ((np_ch, nd_ch), ch_ch))| -> Result<(), String> {
                    if cancel.load(Relaxed) {
                        return Err("interrupted".to_string());
                    }
                    let c_start = ci * chunk_cells;
                    let c_end = (c_start + chunk_cells).min(n);
                    let mut cands: Vec<u32> = Vec::with_capacity(512);

                    for local in 0..(c_end - c_start) {
                        let p = c_start + local;
                        let off = p * k_other;
                        let l_off = local * k_other;
                        np_ch[l_off..l_off + k_other]
                            .copy_from_slice(&knn_pos[off..off + k_other]);
                        nd_ch[l_off..l_off + k_other]
                            .copy_from_slice(&knn_d2[off..off + k_other]);

                        let p_changed = changed_prev[p];
                        let a_s = adj_offsets[p];
                        let a_e = adj_offsets[p + 1];
                        cands.clear();
                        for &u in &adj_nodes[a_s..a_e] {
                            let uu = u as usize;
                            if !p_changed && !changed_prev[uu] {
                                continue;
                            }
                            let u_s = adj_offsets[uu];
                            let u_e = adj_offsets[uu + 1];
                            cands.extend_from_slice(&adj_nodes[u_s..u_e]);
                        }
                        if cands.is_empty() {
                            ch_ch[local] = false;
                            continue;
                        }
                        // Plain u32 sort in physical memory order — ZERO `inv_perm` lookups!
                        cands.sort_unstable();
                        cands.dedup();

                        let qa = &x_reord[p * d_pad..(p + 1) * d_pad];
                        let na2 = n2_reord[p];
                        let mut heap = TopKHeap::from_existing_with_keys(
                            &mut nd_ch[l_off..l_off + k_other],
                            &mut np_ch[l_off..l_off + k_other],
                            k_other,
                            &bucket_cells,
                        );
                        let mut cutoff = heap.worst_dist();
                        let mut min_dot = if unit_fast && cutoff.is_finite() {
                            match metric {
                                Metric::Cosine => 1.0 - cutoff - tol_dot,
                                Metric::Euclidean | Metric::SqEuclidean => {
                                    1.0 - 0.5 * cutoff - tol_dot
                                }
                            }
                        } else {
                            f32::NEG_INFINITY
                        };

                        let mut improved = false;
                        let p_u32 = p as u32;
                        for &w_pos in &cands {
                            if w_pos == p_u32 || heap.contains_id(w_pos) {
                                continue;
                            }
                            let wp = w_pos as usize;
                            let tb = &x_reord[wp * d_pad..(wp + 1) * d_pad];
                            let dot = caps.dot_padded(qa, tb);
                            if unit_fast && dot < min_dot {
                                continue;
                            }
                            let nb2 = n2_reord[wp];
                            if let Some(dv) =
                                pair_dist_from_dot(metric, dot, qa, na2, tb, nb2, d, cutoff)
                            {
                                if heap.push_pos(dv, w_pos, &bucket_cells) {
                                    improved = true;
                                    cutoff = heap.worst_dist();
                                    if unit_fast && cutoff.is_finite() {
                                        min_dot = match metric {
                                            Metric::Cosine => 1.0 - cutoff - tol_dot,
                                            Metric::Euclidean | Metric::SqEuclidean => {
                                                1.0 - 0.5 * cutoff - tol_dot
                                            }
                                        };
                                    }
                                }
                            }
                        }
                        ch_ch[local] = improved;
                    }
                    Ok(())
                })?;

            drop(adj_offsets);
            drop(adj_nodes);
            knn_pos = next_pos;
            knn_d2 = next_d2;
            let any_changed = changed_now.par_iter().any(|&c| c);
            changed_prev = changed_now;
            if !any_changed {
                break;
            }
        }
        drop(changed_prev);
    }

    if profile {
        eprintln!(
            "[knn profile] 4_refine (rounds={eff_refine}): {:.3}s",
            t3.elapsed().as_secs_f64()
        );
    }
    let t4 = std::time::Instant::now();

    // Free vector working buffers BEFORE allocating final i64 output!
    drop(x_reord);
    drop(n2_reord);
    drop(knn_d2);

    // 6. Finalize exact f64 distances & scatter directly into original cell order.
    let mut inv_perm = vec![0u32; n];
    for (pos, &cid) in bucket_cells.iter().enumerate() {
        inv_perm[cid as usize] = pos as u32;
    }

    let mut out_idx = vec![0i64; n * k];
    let mut out_dst = vec![0.0f32; n * k];
    out_idx
        .par_chunks_mut(k)
        .zip(out_dst.par_chunks_mut(k))
        .enumerate()
        .for_each(|(orig_i, (oi, od))| {
            let pos = inv_perm[orig_i] as usize;
            let raw_q = &raw_x[orig_i * d..(orig_i + 1) * d];
            let off = pos * k_other;
            if k_other <= 64 {
                let mut local_d = [0.0f32; 64];
                let mut local_i = [0u32; 64];
                let mut valid = 0usize;
                for j in 0..k_other {
                    let nb_pos = knn_pos[off + j];
                    if nb_pos != u32::MAX {
                        let nb_id = bucket_cells[nb_pos as usize];
                        local_i[valid] = nb_id;
                        local_d[valid] = finalize_dist(
                            metric,
                            raw_q,
                            &raw_x[(nb_id as usize) * d..((nb_id as usize) + 1) * d],
                            d,
                        );
                        valid += 1;
                    }
                }
                let mut heap = TopKHeap {
                    dists: &mut local_d[..k_other],
                    ids: &mut local_i[..k_other],
                    len: valid,
                    cap: k_other,
                };
                heap.sort_ascending();
                oi[0] = orig_i as i64;
                od[0] = 0.0;
                for j in 0..valid {
                    oi[1 + j] = local_i[j] as i64;
                    od[1 + j] = local_d[j];
                }
            } else {
                let mut vec_d = Vec::with_capacity(k_other);
                let mut vec_i = Vec::with_capacity(k_other);
                for j in 0..k_other {
                    let nb_pos = knn_pos[off + j];
                    if nb_pos != u32::MAX {
                        let nb_id = bucket_cells[nb_pos as usize];
                        vec_i.push(nb_id);
                        vec_d.push(finalize_dist(
                            metric,
                            raw_q,
                            &raw_x[(nb_id as usize) * d..((nb_id as usize) + 1) * d],
                            d,
                        ));
                    }
                }
                let valid = vec_i.len();
                let mut heap = TopKHeap {
                    dists: &mut vec_d,
                    ids: &mut vec_i,
                    len: valid,
                    cap: k_other,
                };
                heap.sort_ascending();
                oi[0] = orig_i as i64;
                od[0] = 0.0;
                for j in 0..valid {
                    oi[1 + j] = vec_i[j] as i64;
                    od[1 + j] = vec_d[j];
                }
            }
        });

    if profile {
        eprintln!(
            "[knn profile] 5_finalize: {:.3}s | total: {:.3}s",
            t4.elapsed().as_secs_f64(),
            t_all.elapsed().as_secs_f64()
        );
    }
    Ok((out_idx, out_dst))
}

/// Core pure-Rust entry point (callable from both PyO3 and `cargo test`).
#[allow(clippy::too_many_arguments)]
pub fn knn_search_core(
    raw_x: &[f32],
    n: usize,
    d: usize,
    n_neighbors: usize,
    metric: Metric,
    seed: u64,
    exact: bool,
    n_clusters: usize,
    nprobe: usize,
    refine_rounds: usize,
    exact_threshold: usize,
    cancel: &AtomicBool,
) -> Result<(Vec<i64>, Vec<f32>), String> {
    if n < 2 {
        return Err(format!("knn_search requires at least 2 cells, got {n}"));
    }
    if d == 0 {
        return Err("knn_search requires at least 1 feature dimension, got 0".to_string());
    }
    if n_neighbors < 1 || n_neighbors > n {
        return Err(format!(
            "n_neighbors must be in [1, {n}], got {n_neighbors}"
        ));
    }
    if raw_x.len() != n * d {
        return Err(format!(
            "input length {} does not match n*d = {}",
            raw_x.len(),
            n * d
        ));
    }

    let max_abs = validate_and_max_abs(raw_x)?;

    if n_neighbors == 1 {
        let idx = (0..n as i64).collect();
        let dst = vec![0.0f32; n];
        return Ok((idx, dst));
    }

    let caps = SimdCaps::detect();
    let unit_euclid = match metric {
        Metric::Cosine => false,
        Metric::Euclidean | Metric::SqEuclidean => detect_unit_norm(raw_x, n, d),
    };
    let mean = match metric {
        Metric::Cosine => Vec::new(),
        Metric::Euclidean | Metric::SqEuclidean => {
            if unit_euclid {
                Vec::new()
            } else {
                deterministic_mean(raw_x, n, d, max_abs)
            }
        }
    };

    let auto_exact_thr = if exact_threshold == 0 {
        DEFAULT_EXACT_THRESHOLD
    } else {
        exact_threshold
    };

    let use_direct_exact = n <= auto_exact_thr || (exact && n <= 100_000);
    if use_direct_exact {
        return exact_knn_tiled(
            raw_x, n, d, n_neighbors, metric, unit_euclid, &mean, caps, cancel,
        );
    }

    let auto_m = (((n as f64).sqrt() * 1.5).round() as usize).clamp(64, 2048);
    let m = if n_clusters == 0 { auto_m } else { n_clusters };
    let eff_nprobe = if nprobe == 0 { 24 } else { nprobe };

    ivf_exact_knn(
        raw_x,
        n,
        d,
        n_neighbors,
        metric,
        unit_euclid,
        &mean,
        m,
        eff_nprobe,
        refine_rounds,
        exact,
        seed,
        caps,
        cancel,
    )
}

/// Deterministic, parallel kNN search exposed to Python (`piaso._piaso.knn_deterministic`).
#[pyfunction]
#[pyo3(signature = (
    x,
    n_neighbors=15,
    metric="euclidean",
    seed=42,
    n_threads=0,
    exact=false,
    n_clusters=0,
    nprobe=0,
    refine_rounds=2,
    exact_threshold=0
))]
#[allow(clippy::too_many_arguments)]
pub fn knn_deterministic<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f32>,
    n_neighbors: usize,
    metric: &str,
    seed: u64,
    n_threads: usize,
    exact: bool,
    n_clusters: usize,
    nprobe: usize,
    refine_rounds: usize,
    exact_threshold: usize,
) -> PyResult<(Bound<'py, PyArray2<i64>>, Bound<'py, PyArray2<f32>>)> {
    let metric_enum = Metric::parse(metric).map_err(PyValueError::new_err)?;
    let shape = x.shape();
    let n = shape[0];
    let d = shape[1];
    let slice = x.as_slice().map_err(|_| {
        PyValueError::new_err("knn_deterministic requires a C-contiguous float32 2D array")
    })?;

    let raw_ptr = slice.as_ptr() as usize;
    let raw_len = slice.len();

    let res = crate::threads::run_released(py, "knn_deterministic", n_threads, move |cancel| {
        let raw_x = unsafe { std::slice::from_raw_parts(raw_ptr as *const f32, raw_len) };
        knn_search_core(
            raw_x,
            n,
            d,
            n_neighbors,
            metric_enum,
            seed,
            exact,
            n_clusters,
            nprobe,
            refine_rounds,
            exact_threshold,
            cancel,
        )
    })?;

    let (idx_vec, dst_vec) = res.map_err(PyRuntimeError::new_err)?;
    let idx_arr = Array2::from_shape_vec((n, n_neighbors), idx_vec)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    let dst_arr = Array2::from_shape_vec((n, n_neighbors), dst_vec)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    Ok((idx_arr.into_pyarray(py), dst_arr.into_pyarray(py)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::threads;

    fn make_clustered_data(n: usize, d: usize, n_groups: usize, seed: u64) -> Vec<f32> {
        let mut x = vec![0.0f32; n * d];
        let mut centers = vec![0.0f32; n_groups * d];
        for g in 0..n_groups {
            for k in 0..d {
                let h = hash_u64(seed, 1, (g * d + k) as u64);
                let u = ((h >> 11) as f64) * (1.0 / 9007199254740992.0);
                centers[g * d + k] = (2.0 * u - 1.0) as f32;
            }
        }
        for i in 0..n {
            let g = if i < (n / 200).max(5) {
                0
            } else {
                1 + (i % (n_groups - 1))
            };
            let mut n2 = 0.0f64;
            for k in 0..d {
                let h = hash_u64(seed, 2, (i * d + k) as u64);
                let u = ((h >> 11) as f64) * (1.0 / 9007199254740992.0) - 0.5;
                let v = centers[g * d + k] + 0.15 * (u as f32);
                x[i * d + k] = v;
                n2 += (v as f64) * (v as f64);
            }
            let inv = (1.0 / n2.sqrt()) as f32;
            for k in 0..d {
                x[i * d + k] *= inv;
            }
        }
        x
    }

    fn run_on_threads(
        x: &[f32],
        n: usize,
        d: usize,
        k: usize,
        metric: Metric,
        exact: bool,
        exact_threshold: usize,
        n_threads: usize,
    ) -> (Vec<i64>, Vec<f32>) {
        let pool = threads::pool(n_threads).unwrap();
        let cancel = AtomicBool::new(false);
        pool.install(|| {
            knn_search_core(x, n, d, k, metric, 42, exact, 32, 8, 2, exact_threshold, &cancel)
                .unwrap()
        })
    }

    #[test]
    fn exact_and_ivf_bit_identical_across_thread_counts() {
        let (n, d, k) = (2500, 30, 15);
        let x = make_clustered_data(n, d, 25, 7);

        for metric in [Metric::Euclidean, Metric::Cosine] {
            let (i1, d1) = run_on_threads(&x, n, d, k, metric, true, 5000, 1);
            let (i4, d4) = run_on_threads(&x, n, d, k, metric, true, 5000, 4);
            let (i8, d8) = run_on_threads(&x, n, d, k, metric, true, 5000, 8);
            assert_eq!(i1, i4);
            assert_eq!(i1, i8);
            assert_eq!(
                d1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                d4.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
            assert_eq!(
                d1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                d8.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );

            let (iv1, dv1) = run_on_threads(&x, n, d, k, metric, false, 100, 1);
            let (iv4, dv4) = run_on_threads(&x, n, d, k, metric, false, 100, 4);
            let (iv8, dv8) = run_on_threads(&x, n, d, k, metric, false, 100, 8);
            assert_eq!(iv1, iv4);
            assert_eq!(iv1, iv8);
            assert_eq!(
                dv1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                dv4.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
            assert_eq!(
                dv1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                dv8.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );

            let mut hits = 0usize;
            for row in 0..n {
                let exact_set = &i1[row * k..(row + 1) * k];
                let ivf_set = &iv1[row * k..(row + 1) * k];
                assert_eq!(ivf_set[0], row as i64);
                assert_eq!(dv1[row * k], 0.0);
                for &id in ivf_set {
                    if exact_set.contains(&id) {
                        hits += 1;
                    }
                }
            }
            let recall = (hits as f64) / ((n * k) as f64);
            assert!(
                recall > 0.99,
                "expected recall > 0.99 for {metric:?}, got {recall:.4}"
            );
        }
    }

    #[test]
    fn exact_handles_large_offset_cancellation_and_duplicates() {
        let (n, d, k) = (256, 17, 10);
        let mut x = vec![0.0f32; n * d];
        for i in 0..n {
            for j in 0..d {
                let h = hash_u64(99, 3, (i * d + j) as u64);
                let u = (((h >> 11) as f64) * (1.0 / 9007199254740992.0) - 0.5) * 1e-3;
                x[i * d + j] = (1.0e5 + u) as f32;
            }
        }
        for j in 0..d {
            x[d + j] = x[j];
            x[2 * d + j] = x[j];
        }
        let (idx, dst) = run_on_threads(&x, n, d, k, Metric::Euclidean, true, 500, 4);
        for i in 0..n {
            assert_eq!(idx[i * k], i as i64);
            assert_eq!(dst[i * k], 0.0);
            let mut ref_pairs: Vec<(f32, usize)> = (0..n)
                .filter(|&j| j != i)
                .map(|j| {
                    (
                        finalize_dist(
                            Metric::Euclidean,
                            &x[i * d..(i + 1) * d],
                            &x[j * d..(j + 1) * d],
                            d,
                        ),
                        j,
                    )
                })
                .collect();
            ref_pairs.sort_by(|a, b| a.0.to_bits().cmp(&b.0.to_bits()).then(a.1.cmp(&b.1)));
            for r in 0..(k - 1) {
                assert_eq!(idx[i * k + 1 + r], ref_pairs[r].1 as i64);
                assert_eq!(dst[i * k + 1 + r].to_bits(), ref_pairs[r].0.to_bits());
            }
        }
    }

    #[test]
    fn oversized_bucket_subsplit_is_bit_identical_across_threads() {
        // 3000 cells forced into 8 coarse buckets so every coarse bucket > MAX_LEAF_SIZE
        // and triggers deterministic sub-splitting!
        let (n, d, k) = (3000, 24, 15);
        let x = make_clustered_data(n, d, 6, 123);
        let run = |nt: usize| {
            let pool = threads::pool(nt).unwrap();
            let cancel = AtomicBool::new(false);
            pool.install(|| {
                knn_search_core(&x, n, d, k, Metric::Euclidean, 7, false, 8, 8, 1, 100, &cancel)
                    .unwrap()
            })
        };
        let (i1, d1) = run(1);
        let (i4, d4) = run(4);
        let (i8, d8) = run(8);
        assert_eq!(i1, i4);
        assert_eq!(i1, i8);
        assert_eq!(
            d1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            d4.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(
            d1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            d8.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }

    #[test]
    fn avx2_and_scalar_kernels_are_bit_identical() {
        let caps_avx = SimdCaps::detect();
        let caps_scalar = SimdCaps { avx2_fma: false };

        // 1. Raw dot_padded & gemm_dot bit-identity (non-multiple-of-3/4 tile edges too)
        let (nq, nt, d_pad) = (17, 19, 56);
        let mut q = vec![0.0f32; nq * d_pad];
        let mut t = vec![0.0f32; nt * d_pad];
        for (i, v) in q.iter_mut().enumerate() {
            let u = ((hash_u64(11, 1, i as u64) >> 11) as f64) * (1.0 / 9007199254740992.0) - 0.5;
            *v = (u * 37.0) as f32;
        }
        for (i, v) in t.iter_mut().enumerate() {
            let u = ((hash_u64(11, 2, i as u64) >> 11) as f64) * (1.0 / 9007199254740992.0) - 0.5;
            *v = (u * 53.0) as f32;
        }
        for qi in 0..nq {
            for tj in 0..nt {
                let da = caps_avx.dot_padded(
                    &q[qi * d_pad..(qi + 1) * d_pad],
                    &t[tj * d_pad..(tj + 1) * d_pad],
                );
                let ds = caps_scalar.dot_padded(
                    &q[qi * d_pad..(qi + 1) * d_pad],
                    &t[tj * d_pad..(tj + 1) * d_pad],
                );
                assert_eq!(da.to_bits(), ds.to_bits(), "dot mismatch at ({qi},{tj})");
            }
        }
        let mut out_a = vec![0.0f32; nq * nt];
        let mut out_s = vec![0.0f32; nq * nt];
        caps_avx.gemm_dot(&q, nq, &t, nt, d_pad, &mut out_a);
        caps_scalar.gemm_dot(&q, nq, &t, nt, d_pad, &mut out_s);
        for i in 0..out_a.len() {
            assert_eq!(out_a[i].to_bits(), out_s[i].to_bits(), "gemm mismatch at {i}");
        }

        // 2. Full IVF + sub-splitting + 2-hop refinement bit-identity across SIMD vs scalar
        let (n, d, k) = (2500, 50, 15);
        let mut x = make_clustered_data(n, d, 20, 314);
        // Scale rows by wildly varying magnitudes so unnormalized path is exercised too.
        for i in 0..n {
            let scale = 1.0 + ((i % 97) as f32) * 3.5;
            for j in 0..d {
                x[i * d + j] = 15.0 + x[i * d + j] * scale;
            }
        }
        let max_abs = validate_and_max_abs(&x).unwrap();
        let mean = deterministic_mean(&x, n, d, max_abs);
        let cancel = AtomicBool::new(false);
        let pool = threads::pool(4).unwrap();
        for metric in [Metric::Euclidean, Metric::Cosine] {
            let m_vec: &[f32] = if metric == Metric::Cosine { &[] } else { &mean };
            let (ia, da) = pool.install(|| {
                ivf_exact_knn(
                    &x, n, d, k, metric, false, m_vec, 16, 8, 2, false, 42, caps_avx, &cancel,
                )
                .unwrap()
            });
            let (is, ds) = pool.install(|| {
                ivf_exact_knn(
                    &x, n, d, k, metric, false, m_vec, 16, 8, 2, false, 42, caps_scalar, &cancel,
                )
                .unwrap()
            });
            assert_eq!(ia, is, "IVF indices diverged between AVX2 and scalar ({metric:?})");
            assert_eq!(
                da.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                ds.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "IVF dists diverged between AVX2 and scalar ({metric:?})"
            );
        }
    }

    #[test]
    fn ivf_starved_rows_are_filled_valid_and_deterministic() {
        // Construct clustered data + 30 far-apart outlier singletons so k-means++
        // places centroids on tiny buckets, causing probed leaves to hold fewer
        // than `k - 1` neighbors when `nprobe` is small or `k` is large.
        let (n, d) = (2000usize, 12usize);
        let mut x = make_clustered_data(n, d, 20, 777);
        for oi in 0..30usize {
            let row = n - 30 + oi;
            for j in 0..d {
                let h = hash_u64(888, oi as u64 + 1, j as u64);
                let u = ((h >> 11) as f64) * (1.0 / 9007199254740992.0) - 0.5;
                x[row * d + j] = (50.0 + (oi as f32) * 25.0) + (u as f32);
            }
        }
        let max_abs = validate_and_max_abs(&x).unwrap();
        let mean = deterministic_mean(&x, n, d, max_abs);
        let cancel = AtomicBool::new(false);
        let caps_avx = SimdCaps::detect();
        let caps_scalar = SimdCaps { avx2_fma: false };

        for &(metric, nprobe, k) in &[
            (Metric::Euclidean, 1usize, 15usize),
            (Metric::Euclidean, 1usize, 50usize),
            (Metric::Euclidean, 2usize, 100usize),
            (Metric::Cosine, 1usize, 50usize),
        ] {
            let run = |nt: usize, caps: SimdCaps| {
                let pool = threads::pool(nt).unwrap();
                let m_vec: &[f32] = if metric == Metric::Cosine { &[] } else { &mean };
                pool.install(|| {
                    ivf_exact_knn(
                        &x, n, d, k, metric, false, m_vec, 64, nprobe, 2, false, 42, caps, &cancel,
                    )
                    .unwrap()
                })
            };
            let (i1, d1) = run(1, caps_avx);
            let (i4, d4) = run(4, caps_avx);
            let (is, ds) = run(4, caps_scalar);

            assert_eq!(i1, i4, "thread mismatch for {metric:?} nprobe={nprobe} k={k}");
            assert_eq!(
                d1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                d4.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "thread dist mismatch for {metric:?} nprobe={nprobe} k={k}"
            );
            assert_eq!(i1, is, "AVX2 vs scalar mismatch for {metric:?} nprobe={nprobe} k={k}");
            assert_eq!(
                d1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                ds.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "AVX2 vs scalar dist mismatch for {metric:?} nprobe={nprobe} k={k}"
            );

            let mut seen = Vec::with_capacity(k);
            for row in 0..n {
                let idx_row = &i1[row * k..(row + 1) * k];
                let dst_row = &d1[row * k..(row + 1) * k];
                assert_eq!(idx_row[0], row as i64, "row {row} col 0 must be self");
                assert_eq!(dst_row[0], 0.0, "row {row} col 0 dist must be 0.0");

                seen.clear();
                seen.extend_from_slice(idx_row);
                seen.sort_unstable();
                seen.dedup();
                assert_eq!(
                    seen.len(),
                    k,
                    "row {row} has repeated or missing neighbor ({metric:?} nprobe={nprobe} k={k})"
                );

                for j in 0..k {
                    assert!(
                        idx_row[j] >= 0 && (idx_row[j] as usize) < n,
                        "row {row} col {j} out-of-range id {}",
                        idx_row[j]
                    );
                    assert!(dst_row[j].is_finite(), "row {row} col {j} non-finite dist");
                    if j + 1 < k {
                        assert!(
                            dst_row[j] <= dst_row[j + 1],
                            "row {row} distances not ascending at col {j}: {} > {}",
                            dst_row[j],
                            dst_row[j + 1]
                        );
                    }
                    if j > 0 && dst_row[j] == 0.0 {
                        let nb = idx_row[j] as usize;
                        let true_d = finalize_dist(
                            metric,
                            &x[row * d..(row + 1) * d],
                            &x[nb * d..(nb + 1) * d],
                            d,
                        );
                        assert_eq!(
                            true_d, 0.0,
                            "row {row} col {j} has spurious zero-distance edge to cell {nb} (true_d={true_d})"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn fixed_input_subsplit_avx2_and_scalar_bit_identical() {
        // Exact Rust mirror of `_fixed_input(18000, 12, 4, False)` from
        // `tests/test_release_129_auto_backend.py` (`ivf_subsplit`), verifying
        // AVX2+FMA and portable scalar kernels match bit for bit on 1 and 3 threads.
        let (n, d, groups, k) = (18_000usize, 12usize, 4usize, 15usize);
        let mut cent = vec![0.0f64; groups * d];
        for ci in 0..(groups * d) {
            let h = splitmix64((ci as u64).wrapping_add(1_000_000_000));
            cent[ci] = (((h >> 40) as f64) / ((1u64 << 20) as f64)) * 8.0;
        }
        let mut x = vec![0.0f32; n * d];
        for row in 0..n {
            let g = row % groups;
            for col in 0..d {
                let idx = row * d + col;
                let h = splitmix64((idx as u64).wrapping_add(1));
                let u = ((h >> 40) as f64) / ((1u64 << 24) as f64);
                x[idx] = ((u - 0.5) + cent[g * d + col]) as f32;
            }
        }
        let max_abs = validate_and_max_abs(&x).unwrap();
        let mean = deterministic_mean(&x, n, d, max_abs);
        let cancel = AtomicBool::new(false);
        let caps_avx = SimdCaps::detect();
        let caps_scalar = SimdCaps { avx2_fma: false };

        let run = |nt: usize, caps: SimdCaps| {
            let pool = threads::pool(nt).unwrap();
            pool.install(|| {
                ivf_exact_knn(
                    &x,
                    n,
                    d,
                    k,
                    Metric::Euclidean,
                    false,
                    &mean,
                    8,
                    24,
                    2,
                    false,
                    42,
                    caps,
                    &cancel,
                )
                .unwrap()
            })
        };
        let (ia1, da1) = run(1, caps_avx);
        let (ia3, da3) = run(3, caps_avx);
        let (is1, ds1) = run(1, caps_scalar);
        let (is3, ds3) = run(3, caps_scalar);

        assert_eq!(ia1, ia3);
        assert_eq!(ia1, is1);
        assert_eq!(ia1, is3);
        let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&da1), bits(&da3));
        assert_eq!(bits(&da1), bits(&ds1));
        assert_eq!(bits(&da1), bits(&ds3));
    }
}
