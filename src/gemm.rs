//! Contiguous host-side F32 kernels for workers operating on sparse feature rows.
use rayon::prelude::*;

/// Write A[m,k] × B[k,n] into dst[m,n]. When `transpose` is set, B is stored as [n,k].
pub fn matmul(a: &[f32], b: &[f32], dst: &mut [f32], k: usize, n: usize, transpose: bool) {
    assert!(k > 0 && n > 0);
    let m = a.len() / k;
    assert_eq!(m * k, a.len());
    assert_eq!(k.checked_mul(n), Some(b.len()));
    assert_eq!(m.checked_mul(n), Some(dst.len()));
    if m == 0 {
        return;
    }
    let (cs, rs) = if transpose { (k, 1) } else { (1, n) };
    let par = if a.len().saturating_mul(n) > 4_000_000 {
        gemm::Parallelism::Rayon(0)
    } else {
        gemm::Parallelism::None
    };
    // SAFETY: sizes checked above cover the contiguous rows, including both
    // possible B layouts. The mutable destination cannot alias either input.
    unsafe {
        gemm::gemm(
            m, n, k, dst.as_mut_ptr(), 1, n as isize, false,
            a.as_ptr(), 1, k as isize, b.as_ptr(), cs as isize, rs as isize,
            0., 1., false, false, false, par,
        );
    }
}

/// Unmasked self-attention over one window. Input [tokens,3,heads,channels],
/// output [tokens,heads,channels]. Parallelize heads and tile the query rows.
pub fn packed_attention(qkv: &[f32], out: &mut [f32], heads: usize, channels: usize) {
    let width = heads.checked_mul(channels).unwrap();
    assert!(width > 0 && out.len().is_multiple_of(width));
    assert_eq!(out.len().checked_mul(3), Some(qkv.len()));
    if out.is_empty() {
        return;
    }
    let n = out.len() / width;
    let scale = (channels as f32).sqrt().recip();
    let results: Vec<_> = (0..heads).into_par_iter().map(|h| {
        let [q, k, v] = [0, 1, 2].map(|projection| {
            let start = projection * width + h * channels;
            qkv.chunks_exact(3 * width)
                .flat_map(|row| row[start..][..channels].iter().copied())
                .collect::<Vec<_>>()
        });
        let tile = n.min(256);
        let mut scores = vec![0.; tile * n];
        let mut y = vec![0.; n * channels];
        for (queries, dst) in q.chunks(tile * channels).zip(y.chunks_mut(tile * channels)) {
            let scores = &mut scores[..queries.len() / channels * n];
            matmul(queries, &k, scores, channels, n, true);
            for row in scores.chunks_exact_mut(n) {
                let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.;
                for s in row.iter_mut() {
                    *s = ((*s - max) * scale).exp();
                    sum += *s;
                }
                for s in row {
                    *s /= sum;
                }
            }
            matmul(scores, &v, dst, n, channels, false);
        }
        y
    }).collect();
    for (h, values) in results.into_iter().enumerate() {
        for (row, v) in out.chunks_exact_mut(width).zip(values.chunks_exact(channels)) {
            row[h * channels..][..channels].copy_from_slice(v);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_rhs_layouts_overwrite_destination() {
        for (b, transpose) in [
            ([1., 2., 3., 4., 5., 6.], false),
            ([1., 4., 2., 5., 3., 6.], true),
        ] {
            let mut dst = [f32::NAN; 6];
            matmul(&[1., 0., 1., 1.], &b, &mut dst, 2, 3, transpose);
            assert_eq!(dst, [1., 2., 3., 5., 7., 9.]);
        }
    }

    #[test]
    fn last_query_tile_sees_all_values() {
        let mut qkv = [0.; 257 * 3];
        qkv[2] = 257.;
        let mut dst = [0.; 257];
        packed_attention(&qkv, &mut dst, 1, 1);
        assert_eq!(dst, [1.; 257]);
    }
}
