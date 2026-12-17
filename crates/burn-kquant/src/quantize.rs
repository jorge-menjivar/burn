//! Q4_K and Q6_K quantization on the host, as llama.cpp's reference quantizer computes it.
//!
//! A model shipped in f16, bf16 or f32 can be kept as blocks all the same: quantized once, as it
//! is loaded, into the bytes a GGUF file would hold, then [repacked](crate::repack) like any
//! GGUF's. The arithmetic is `ggml-quants.c`'s `quantize_row_q4_K_ref` and
//! `quantize_row_q6_K_ref`, the quantizer `llama-quantize` runs without an importance matrix:
//! Q4_K fits each sub-block's scale and minimum by a weighted least-squares search, Q6_K each
//! sub-block's signed scale by a search over nearby scales.

use crate::{BlockKind, QK_K};
use half::f16;

/// Below this magnitude a group counts as all zeros, as `GROUP_MAX_EPS` in ggml.
const GROUP_MAX_EPS: f32 = 1e-15;

/// `values`, a whole number of [`QK_K`]-value blocks, quantized to `kind`: the bytes a GGUF
/// file holds for them, block after block.
///
/// # Panics
/// If `values` is no whole number of blocks.
#[must_use]
pub fn quantize(kind: BlockKind, values: &[f32]) -> Vec<u8> {
    assert!(
        values.len().is_multiple_of(QK_K),
        "{} values are no whole number of {QK_K}-value blocks",
        values.len()
    );
    let mut out = Vec::with_capacity(values.len() / QK_K * kind.file_bytes());
    for block in values.as_chunks::<QK_K>().0 {
        match kind {
            BlockKind::Q4K => out.extend_from_slice(&q4k_block(block)),
            BlockKind::Q6K => out.extend_from_slice(&q6k_block(block)),
        }
    }
    out
}

/// ggml's `nearest_int`: round to the nearest integer, ties to even, for `|value|` up to 2²² as
/// every call here has it. ggml's own way, the sum with 1.5 · 2²³ rounding in the FPU's default
/// mode: `round_ties_even` is a call to `rint` on a target without SSE 4.1, the default
/// x86-64 one, which more than doubles the time a load quantizes for.
#[allow(clippy::cast_possible_wrap)]
fn nearest_int(value: f32) -> i32 {
    debug_assert!(value.abs() <= 4_194_303.0);
    let bits = (value + 12_582_912.0).to_bits() as i32;
    (bits & 0x007f_ffff) - 0x0040_0000
}

/// `value` as the f16 a block stores, and back: what the dequantizer will read.
fn as_stored(value: f32) -> (f16, f32) {
    let half = f16::from_f32(value);
    (half, half.to_f32())
}

/// One Q4_K block: eight sub-blocks of 32 values, each fitted by [`make_qkx2_quants`] with
/// ggml's weights, then their scales and minimums quantized to six bits under the block's two
/// f16 scales, and the values quantized again against what the dequantizer will read.
#[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
fn q4k_block(x: &[f32; QK_K]) -> [u8; 144] {
    let mut levels = [0u8; QK_K];
    let mut scales = [0f32; QK_K / 32];
    let mut mins = [0f32; QK_K / 32];
    let (mut max_scale, mut max_min) = (0f32, 0f32);
    for (j, sub) in x.as_chunks::<32>().0.iter().enumerate() {
        let sum_x2: f32 = sub.iter().map(|v| v * v).sum();
        let av_x = (sum_x2 / 32.0).sqrt();
        let weights: [f32; 32] = std::array::from_fn(|l| av_x + sub[l].abs());
        let (scale, min) = make_qkx2_quants::<32>(
            15,
            sub,
            &weights,
            (&mut levels[32 * j..32 * j + 32]).try_into().expect("32"),
            -1.0,
            0.1,
            20,
        );
        scales[j] = scale;
        mins[j] = min;
        max_scale = max_scale.max(scale);
        max_min = max_min.max(min);
    }

    let inv_scale = if max_scale > 0.0 {
        63.0 / max_scale
    } else {
        0.0
    };
    let inv_min = if max_min > 0.0 { 63.0 / max_min } else { 0.0 };
    let mut packed = [0u8; 12];
    for j in 0..QK_K / 32 {
        let ls = nearest_int(inv_scale * scales[j]).clamp(0, 63) as u8;
        let lm = nearest_int(inv_min * mins[j]).clamp(0, 63) as u8;
        if j < 4 {
            packed[j] = ls;
            packed[j + 4] = lm;
        } else {
            packed[j + 4] = (ls & 0xF) | ((lm & 0xF) << 4);
            packed[j - 4] |= (ls >> 4) << 6;
            packed[j] |= (lm >> 4) << 6;
        }
    }
    let (d, d_read) = as_stored(max_scale / 63.0);
    let (dmin, dmin_read) = as_stored(max_min / 63.0);

    for j in 0..QK_K / 32 {
        let (sc, m) = crate::scale_min_k4(j, &packed);
        let d = d_read * f32::from(sc);
        if d == 0.0 {
            continue;
        }
        let dm = dmin_read * f32::from(m);
        for l in 32 * j..32 * j + 32 {
            levels[l] = nearest_int((x[l] + dm) / d).clamp(0, 15) as u8;
        }
    }

    let mut block = [0u8; 144];
    block[0..2].copy_from_slice(&d.to_le_bytes());
    block[2..4].copy_from_slice(&dmin.to_le_bytes());
    block[4..16].copy_from_slice(&packed);
    for (run, q) in block[16..].as_chunks_mut::<32>().0.iter_mut().enumerate() {
        for l in 0..32 {
            q[l] = levels[64 * run + l] | (levels[64 * run + l + 32] << 4);
        }
    }
    block
}

/// ggml's `make_qkx2_quants`: the scale and minimum, returned as the scale and minus the
/// minimum, that quantize `x` to levels `0..=nmax` with the least weighted squared error,
/// searched over `nstep + 1` candidate scales from `(nmax + rmin) / (max - min)` up by
/// `rdelta`. Writes the levels into `levels`.
#[allow(
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss
)]
fn make_qkx2_quants<const N: usize>(
    nmax: i32,
    x: &[f32; N],
    weights: &[f32; N],
    levels: &mut [u8; N],
    rmin: f32,
    rdelta: f32,
    nstep: i32,
) -> (f32, f32) {
    let mut min = x[0];
    let mut max = x[0];
    let mut sum_w = weights[0];
    let mut sum_x = sum_w * x[0];
    for i in 1..N {
        min = min.min(x[i]);
        max = max.max(x[i]);
        sum_w += weights[i];
        sum_x += weights[i] * x[i];
    }
    if min > 0.0 {
        min = 0.0;
    }
    if max == min {
        levels.fill(0);
        return (0.0, -min);
    }
    let mut iscale = nmax as f32 / (max - min);
    let mut scale = 1.0 / iscale;
    let mut best_error = 0f32;
    for i in 0..N {
        let l = nearest_int(iscale * (x[i] - min)).clamp(0, nmax);
        levels[i] = l as u8;
        let diff = scale * l as f32 + min - x[i];
        best_error += weights[i] * diff * diff;
    }
    let mut aux = [0u8; N];
    for is in 0..=nstep {
        iscale = (rmin + rdelta * is as f32 + nmax as f32) / (max - min);
        let (mut sum_l, mut sum_l2, mut sum_xl) = (0f32, 0f32, 0f32);
        for i in 0..N {
            let l = nearest_int(iscale * (x[i] - min)).clamp(0, nmax);
            aux[i] = l as u8;
            let (w, l) = (weights[i], l as f32);
            sum_l += w * l;
            sum_l2 += w * l * l;
            sum_xl += w * l * x[i];
        }
        let det = sum_w * sum_l2 - sum_l * sum_l;
        if det > 0.0 {
            let mut this_scale = (sum_w * sum_xl - sum_x * sum_l) / det;
            let mut this_min = (sum_l2 * sum_x - sum_l * sum_xl) / det;
            if this_min > 0.0 {
                this_min = 0.0;
                this_scale = sum_xl / sum_l2;
            }
            let mut error = 0f32;
            for i in 0..N {
                let diff = this_scale * f32::from(aux[i]) + this_min - x[i];
                error += weights[i] * diff * diff;
            }
            if error < best_error {
                *levels = aux;
                best_error = error;
                scale = this_scale;
                min = this_min;
            }
        }
    }
    (scale, -min)
}

/// One Q6_K block: sixteen sub-blocks of 16 values, each given a signed scale by
/// [`make_qx_quants`], the scales quantized to eight signed bits under the block's f16 scale,
/// and the values quantized again against what the dequantizer will read.
#[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
fn q6k_block(x: &[f32; QK_K]) -> [u8; 210] {
    let mut levels = [0u8; QK_K];
    let mut scales = [0f32; QK_K / 16];
    let (mut max_scale, mut max_abs_scale) = (0f32, 0f32);
    for (ib, sub) in x.as_chunks::<16>().0.iter().enumerate() {
        let scale = make_qx_quants::<16>(
            32,
            sub,
            (&mut levels[16 * ib..16 * ib + 16]).try_into().expect("16"),
        );
        scales[ib] = scale;
        if scale.abs() > max_abs_scale {
            max_abs_scale = scale.abs();
            max_scale = scale;
        }
    }
    let mut block = [0u8; 210];
    if max_abs_scale < GROUP_MAX_EPS {
        return block;
    }
    let iscale = -128.0 / max_scale;
    let (d, d_read) = as_stored(1.0 / iscale);
    let mut sc = [0i8; QK_K / 16];
    for (ib, scale) in scales.iter().enumerate() {
        sc[ib] = nearest_int(iscale * scale).min(127) as i8;
    }
    for (j, &scale) in sc.iter().enumerate() {
        let d = d_read * f32::from(scale);
        if d == 0.0 {
            continue;
        }
        for l in 16 * j..16 * j + 16 {
            levels[l] = (nearest_int(x[l] / d).clamp(-32, 31) + 32) as u8;
        }
    }
    let (ql, rest) = block.split_at_mut(128);
    let (qh, rest) = rest.split_at_mut(64);
    for half in 0..2 {
        let (j, ql, qh) = (128 * half, &mut ql[64 * half..], &mut qh[32 * half..]);
        for l in 0..32 {
            let q = |at: usize| levels[j + l + at];
            ql[l] = (q(0) & 0xF) | ((q(64) & 0xF) << 4);
            ql[l + 32] = (q(32) & 0xF) | ((q(96) & 0xF) << 4);
            qh[l] = (q(0) >> 4) | ((q(32) >> 4) << 2) | ((q(64) >> 4) << 4) | ((q(96) >> 4) << 6);
        }
    }
    for (out, scale) in rest[..16].iter_mut().zip(sc) {
        *out = scale.cast_unsigned();
    }
    rest[16..18].copy_from_slice(&d.to_le_bytes());
    block
}

/// ggml's `make_qx_quants` with `rmse_type` 1: the signed scale that quantizes `x` to levels
/// `-nmax..nmax`, with the least squared error weighted by `x²`, searched over nineteen scales
/// around `nmax / max`. Writes the levels, offset by `nmax`, into `levels`.
#[allow(
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss
)]
fn make_qx_quants<const N: usize>(nmax: i32, x: &[f32; N], levels: &mut [u8; N]) -> f32 {
    let (mut max, mut amax) = (0f32, 0f32);
    for &v in x {
        if v.abs() > amax {
            amax = v.abs();
            max = v;
        }
    }
    if amax < GROUP_MAX_EPS {
        levels.fill(0);
        return 0.0;
    }
    let level = |iscale: f32, v: f32| nearest_int(iscale * v).clamp(-nmax, nmax - 1);
    let fit = |iscale: f32| {
        let (mut sum_lx, mut sum_l2) = (0f32, 0f32);
        for &v in x {
            let l = level(iscale, v) as f32;
            let w = v * v;
            sum_lx += w * v * l;
            sum_l2 += w * l * l;
        }
        (sum_lx, sum_l2)
    };
    let mut iscale = -(nmax as f32) / max;
    for (out, &v) in levels.iter_mut().zip(x) {
        *out = (level(iscale, v) + nmax) as u8;
    }
    let (sum_lx, sum_l2) = fit(iscale);
    let mut scale = if sum_l2 == 0.0 { 0.0 } else { sum_lx / sum_l2 };
    let mut best = scale * sum_lx;
    for is in -9..=9 {
        if is == 0 {
            continue;
        }
        iscale = -(nmax as f32 + 0.1 * is as f32) / max;
        let (sum_lx, sum_l2) = fit(iscale);
        if sum_l2 > 0.0 && sum_lx * sum_lx > best * sum_l2 {
            for (out, &v) in levels.iter_mut().zip(x) {
                *out = (level(iscale, v) + nmax) as u8;
            }
            scale = sum_lx / sum_l2;
            best = scale * sum_lx;
        }
    }
    scale
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Eight blocks of varied scales, a few outliers, one block of zeros and one of positive
    /// values only: the input ggml's quantizers were run on to give the hashes below.
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    fn values() -> Vec<f32> {
        let scales = [0.02, 1.0, 1e-3, 0.5, 3.0, 0.07, 0.0, 0.3];
        let mut state: u64 = 0x005E_ED0F_B10C;
        let mut out = Vec::with_capacity(8 * QK_K);
        for (b, scale) in scales.iter().enumerate() {
            for i in 0..QK_K {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let u = (state >> 40) as f64 / 16_777_216.0;
                let mut v = (u - 0.5) * scale;
                if (b * QK_K + i).is_multiple_of(37) {
                    v *= 8.0;
                }
                if b == 7 {
                    v = v.abs();
                }
                out.push(v as f32);
            }
        }
        out
    }

    fn fnv1a(bytes: &[u8]) -> u64 {
        bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| {
            (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
        })
    }

    /// The bytes are ggml's own: `quantize_row_q4_K_ref` and `quantize_row_q6_K_ref` of
    /// llama.cpp `bbad387` (2026-12-12) gave these hashes for [`values`].
    #[test]
    fn quantizes_as_ggml_does() {
        let x = values();
        assert_eq!(fnv1a(&quantize(BlockKind::Q4K, &x)), 0x4482_5554_5a57_947c);
        assert_eq!(fnv1a(&quantize(BlockKind::Q6K, &x)), 0x7f70_9d8b_7319_d1fd);
    }

    /// What the blocks dequantize to stays near the values: Q6_K much nearer than Q4_K.
    #[test]
    fn dequantizes_near_the_values() {
        let x = values();
        for (kind, bound) in [(BlockKind::Q4K, 0.12), (BlockKind::Q6K, 0.03)] {
            let back = crate::dequantize(kind, &quantize(kind, &x));
            for (block, (x, back)) in x.chunks(QK_K).zip(back.chunks(QK_K)).enumerate() {
                let norm = x.iter().map(|v| v * v).sum::<f32>().sqrt();
                let err = x
                    .iter()
                    .zip(back)
                    .map(|(a, b)| (a - b) * (a - b))
                    .sum::<f32>()
                    .sqrt();
                assert!(
                    err <= bound * norm,
                    "{kind:?} block {block}: error {err} against {norm}"
                );
            }
        }
    }

    #[test]
    fn zeros_stay_zeros() {
        for kind in [BlockKind::Q4K, BlockKind::Q6K] {
            let back = crate::dequantize(kind, &quantize(kind, &[0.0; QK_K]));
            assert!(back.iter().all(|v| *v == 0.0), "{kind:?}");
        }
    }
}
