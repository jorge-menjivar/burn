//! GGUF k-quant weights kept as blocks on the GPU, and the kernels that compute with them.
//!
//! A model shipped as a Q4_K_M GGUF stores most of its matrices as Q4_K blocks and the rest as
//! Q6_K: 4.5 and 6.6 bits a value. Dequantized into f16 they take three to four times the memory,
//! and every decode step reads all of it. This crate keeps the blocks instead:
//!
//! - [`KQuantLinear`] multiplies by a matrix of blocks. One row of activations, a decode step,
//!   reads each block once and unpacks it in registers ([`matvec`]). More rows, a prefill, run
//!   cubek's product by k-quant blocks ([`matmul`]), which decodes the blocks a stage at a time
//!   into shared memory beside the activations, rather than unpacking the whole matrix into the
//!   activations' type on every call.
//! - [`KQuantEmbedding`] looks its tokens up in a table of blocks, unpacking only their rows.
//! - [`norm_rope`] normalizes and rotates the query and key heads of a Qwen3 layer in one kernel,
//!   cubek's rotary embedding routine with its RMS norm stage. Burn's `rotary_encoding` op has no
//!   norm stage, so this crate reaches the routine through its backend extension.
//! - [`rms_norm`] is Burn's `rms_norm` as one launch of cubek's tuned routine, under fusion too,
//!   where Burn keeps the norm composed for its fused kernels.
//!
//! A model shipped in f16, bf16 or f32 has no blocks to keep, until [`quantize`] makes them:
//! llama.cpp's reference Q4_K and Q6_K quantizer, on the host, into the bytes a GGUF holds. With
//! the `loader` feature, `loader` makes them as a model is built from its safetensors, with
//! llama.cpp's Q4_K_M placement, on every core, and keeps them in a cache for the next load.
//! A model published as a GGUF needs none of that: with the `gguf` feature, `gguf` reads its
//! blocks as the file places them, and its other tensors dequantized, from the text model and
//! its `mmproj` alike.
//!
//! The blocks are repacked once, as they are read ([`repack`]): their f16 scales become f32 and
//! Q4_K's six-bit scales and minimums a byte each, so every block takes a whole number of 32-bit
//! words and the kernels only shift and mask words. A Q4_K block takes 152 bytes where the file
//! takes 144, a Q6_K block 212 where it takes 210.
//!
//! The kernels run on the CubeCL backends, enabled by this crate's feature of the same name as
//! Burn's (`cuda`, `rocm`, `metal`, `vulkan`, `wgpu`); [`available`] says whether a device has
//! them. Elsewhere, [`dequantize`] unpacks a tensor on the host, into the dense weights a CPU
//! build multiplies.

#[cfg(feature = "gpu")]
mod gpu;
#[cfg(feature = "gguf")]
pub mod gguf;
#[cfg(feature = "loader")]
pub mod loader;
mod quantize;
#[cfg(feature = "gpu")]
mod tune;

use burn::module::{Module, Param, ParamId};
use burn::tensor::{DType, Device, Int, Tensor, TensorData};
use half::f16;

pub use gpu_api::*;
pub use quantize::quantize;

/// Values in a k-quant block.
pub const QK_K: usize = 256;

/// The k-quant formats this crate keeps as blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockKind {
    /// GGUF's Q4_K: eight sub-blocks of 32 four-bit values, each with a six-bit scale and minimum
    /// under an f16 scale for each. Repacked, words 0–1 are `d` and `dmin` as f32 bits, words
    /// 2–3 the eight scales and 4–5 the eight minimums, a byte each, least significant first,
    /// and words 6–37 the 128 bytes of four-bit values as the file has them.
    Q4K,
    /// GGUF's Q6_K: sixteen sub-blocks of 16 six-bit values, each with a signed 8-bit scale,
    /// under an f16 scale. Repacked, words 0–31 are the 128 bytes of low nibbles, words 32–47 the
    /// 64 bytes of high bit pairs, words 48–51 the sixteen scales and word 52 `d` as f32 bits.
    Q6K,
}

impl BlockKind {
    /// The kind of GGML type id `ggml_type`, as a GGUF tensor names it: 12 for Q4_K, 14 for
    /// Q6_K, `None` for any other.
    pub const fn from_ggml_type(ggml_type: u32) -> Option<Self> {
        match ggml_type {
            12 => Some(Self::Q4K),
            14 => Some(Self::Q6K),
            _ => None,
        }
    }

    /// The bytes a block of [`QK_K`] values takes in a GGUF file.
    pub const fn file_bytes(self) -> usize {
        match self {
            Self::Q4K => 144,
            Self::Q6K => 210,
        }
    }

    /// The 32-bit words a repacked block of [`QK_K`] values takes.
    pub const fn words(self) -> usize {
        match self {
            Self::Q4K => 38,
            Self::Q6K => 53,
        }
    }

    /// The kind whose repacked blocks take `words` each.
    const fn from_words(words: usize) -> Option<Self> {
        match words {
            38 => Some(Self::Q4K),
            53 => Some(Self::Q6K),
            _ => None,
        }
    }

    /// The kind of `words` repacked words holding a `rows × cols` matrix.
    ///
    /// # Panics
    /// If they hold no k-quant matrix of that shape.
    pub fn of(words: usize, rows: usize, cols: usize) -> Self {
        let blocks = rows * (cols / QK_K);
        (blocks > 0 && words.is_multiple_of(blocks))
            .then(|| Self::from_words(words / blocks))
            .flatten()
            .unwrap_or_else(|| panic!("{words} words are no k-quant matrix of {rows} × {cols}"))
    }
}

/// `bytes`, a whole tensor stored as `kind` in a GGUF file, repacked into words (see
/// [`BlockKind`]).
///
/// # Panics
/// If `bytes` is not a whole number of `kind`'s blocks.
pub fn repack(kind: BlockKind, bytes: &[u8]) -> Vec<u32> {
    assert!(
        bytes.len().is_multiple_of(kind.file_bytes()),
        "{} bytes are no whole number of {kind:?} blocks",
        bytes.len()
    );
    let word = |b: &[u8; 4]| u32::from_le_bytes(*b);
    let mut words = Vec::with_capacity(bytes.len() / kind.file_bytes() * kind.words());
    match kind {
        BlockKind::Q4K => {
            for block in bytes.as_chunks::<144>().0 {
                let scales = &block[4..16];
                let (mut sc, mut m) = ([0u8; 8], [0u8; 8]);
                for j in 0..8 {
                    (sc[j], m[j]) = scale_min_k4(j, scales);
                }
                words.push(half_at(block, 0).to_bits());
                words.push(half_at(block, 2).to_bits());
                let (sc, m) = (sc.as_chunks::<4>().0, m.as_chunks::<4>().0);
                words.extend([word(&sc[0]), word(&sc[1]), word(&m[0]), word(&m[1])]);
                words.extend(block[16..].as_chunks::<4>().0.iter().map(word));
            }
        }
        BlockKind::Q6K => {
            for block in bytes.as_chunks::<210>().0 {
                words.extend(block[..208].as_chunks::<4>().0.iter().map(word));
                words.push(half_at(block, 208).to_bits());
            }
        }
    }
    words
}

/// `bytes`, a whole tensor stored as `kind` in a GGUF file, dequantized on the host as ggml
/// dequantizes it.
///
/// # Panics
/// If `bytes` is not a whole number of `kind`'s blocks.
pub fn dequantize(kind: BlockKind, bytes: &[u8]) -> Vec<f32> {
    assert!(
        bytes.len().is_multiple_of(kind.file_bytes()),
        "{} bytes are no whole number of {kind:?} blocks",
        bytes.len()
    );
    let mut out = vec![0f32; bytes.len() / kind.file_bytes() * QK_K];
    let outs = out.as_chunks_mut::<QK_K>().0.iter_mut();
    match kind {
        BlockKind::Q4K => {
            for (block, out) in bytes.as_chunks::<144>().0.iter().zip(outs) {
                q4k_block(block, out);
            }
        }
        BlockKind::Q6K => {
            for (block, out) in bytes.as_chunks::<210>().0.iter().zip(outs) {
                q6k_block(block, out);
            }
        }
    }
    out
}

/// The little-endian f16 at `at`, widened.
fn half_at(bytes: &[u8], at: usize) -> f32 {
    f16::from_le_bytes([bytes[at], bytes[at + 1]]).to_f32()
}

/// The scale and minimum of sub-block `j` of a Q4_K block: the first four in the low six bits of
/// bytes 0–3 and 4–7, the last four split between the nibbles of bytes 8–11 and the top two bits
/// of bytes 0–7.
fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// One Q4_K block. Each run of 64 values is two sub-blocks: the low nibbles of 32 bytes, then
/// their high nibbles.
fn q4k_block(block: &[u8; 144], out: &mut [f32; QK_K]) {
    let d = half_at(block, 0);
    let min = half_at(block, 2);
    let scales = &block[4..16];
    let runs = block[16..].as_chunks::<32>().0.iter();
    for (run, (quants, out)) in runs.zip(out.as_chunks_mut::<64>().0).enumerate() {
        let (sc, m) = scale_min_k4(2 * run, scales);
        let (d1, m1) = (d * f32::from(sc), min * f32::from(m));
        let (sc, m) = scale_min_k4(2 * run + 1, scales);
        let (d2, m2) = (d * f32::from(sc), min * f32::from(m));
        let (low, high) = out.split_at_mut(32);
        for ((q, low), high) in quants.iter().zip(low).zip(high) {
            *low = d1 * f32::from(q & 0xF) - m1;
            *high = d2 * f32::from(q >> 4) - m2;
        }
    }
}

/// One Q6_K block. Each half of 128 values takes 64 low-nibble bytes, 32 high-pair bytes and
/// eight scales.
fn q6k_block(block: &[u8; 210], out: &mut [f32; QK_K]) {
    let d = half_at(block, 208);
    for (half, out) in out.as_chunks_mut::<128>().0.iter_mut().enumerate() {
        let ql = &block[64 * half..64 * half + 64];
        let qh = &block[128 + 32 * half..128 + 32 * half + 32];
        let sc = &block[192 + 8 * half..192 + 8 * half + 8];
        let scale = |i: usize| f32::from(sc[i].cast_signed());
        for l in 0..32 {
            let is = l / 16;
            let six = |low: u8, shift: u8| {
                let q = (low | (((qh[l] >> shift) & 3) << 4)).cast_signed() - 32;
                f32::from(q)
            };
            out[l] = d * scale(is) * six(ql[l] & 0xF, 0);
            out[l + 32] = d * scale(is + 2) * six(ql[l + 32] & 0xF, 2);
            out[l + 64] = d * scale(is + 4) * six(ql[l] >> 4, 4);
            out[l + 96] = d * scale(is + 6) * six(ql[l + 32] >> 4, 6);
        }
    }
}

/// The `k` of a matvec of `x` (1, k), or (1, 2k) where `gated`, by `words` repacked words
/// holding `n` rows of `k` values.
///
/// # Panics
/// If `x` is not one row, a gated row is not two halves, `k` is no whole number of blocks, or
/// `words` are no k-quant matrix of `n × k`.
fn matvec_width([rows, width]: [usize; 2], words: usize, n: usize, gated: bool) -> usize {
    assert_eq!(
        rows, 1,
        "a k-quant matvec takes one row of activations, not {rows}"
    );
    assert!(
        !gated || width.is_multiple_of(2),
        "a gated k-quant matvec takes a gate then an up projection of one width, not a row of \
         {width} values"
    );
    let k = if gated { width / 2 } else { width };
    assert!(
        k > 0 && k.is_multiple_of(QK_K),
        "a k-quant matvec takes rows of whole {QK_K}-value blocks, not of {k} values"
    );
    BlockKind::of(words, n, k);
    k
}

/// The `k` of a product of `x` (m, k) by `words` repacked words holding `n` rows of `k` values.
///
/// # Panics
///
/// If `k` is no whole number of blocks, or `words` are no k-quant matrix of `n × k`.
fn matmul_width([_, k]: [usize; 2], words: usize, n: usize) -> usize {
    assert!(
        k > 0 && k.is_multiple_of(QK_K),
        "a k-quant product takes rows of whole {QK_K}-value blocks, not of {k} values"
    );
    BlockKind::of(words, n, k);
    k
}

/// A `rows × cols` matrix's repacked words as a one-dimensional `u32` tensor on `device`.
fn words_tensor(words: Vec<u32>, device: &Device) -> Tensor<1, Int> {
    let len = words.len();
    Tensor::from_data(TensorData::new(words, [len]), (device, DType::U32))
}

/// A bias-free linear layer whose weight is a matrix of k-quant blocks, as a GGUF stores a
/// `[d_output, d_input]` weight: `d_output` rows of `d_input` values.
#[derive(Module, Debug)]
pub struct KQuantLinear {
    /// The repacked words, `u32`.
    pub blocks: Param<Tensor<1, Int>>,
    /// The size of each input sample.
    pub d_input: usize,
    /// The size of each output sample.
    pub d_output: usize,
}

impl KQuantLinear {
    /// The layer whose weight is `bytes`, a GGUF tensor of `kind` holding `d_output` rows of
    /// `d_input` values, on `device`.
    ///
    /// # Panics
    /// If `d_input` is no multiple of [`QK_K`], or `bytes` is not `kind`'s blocks of that
    /// matrix.
    pub fn from_gguf(
        kind: BlockKind,
        bytes: &[u8],
        d_output: usize,
        d_input: usize,
        device: &Device,
    ) -> Self {
        Self::from_words(repack(kind, bytes), d_output, d_input, device)
    }

    /// The layer whose weight is `words`, repacked blocks (see [`repack`]) holding `d_output`
    /// rows of `d_input` values, on `device`.
    ///
    /// # Panics
    /// If `d_input` is no multiple of [`QK_K`], or `words` are no k-quant matrix of that shape.
    pub fn from_words(words: Vec<u32>, d_output: usize, d_input: usize, device: &Device) -> Self {
        assert!(
            d_input.is_multiple_of(QK_K),
            "a row of {d_input} values is no whole number of blocks"
        );
        BlockKind::of(words.len(), d_output, d_input);
        Self {
            blocks: Param::initialized(ParamId::new(), words_tensor(words, device)),
            d_input,
            d_output,
        }
    }

    /// `xs` (…, `d_input`) times the weight's transpose: (…, `d_output`), in `xs`'s type.
    ///
    /// # Panics
    /// If the device has no k-quant kernels (see [`available`]).
    pub fn forward<const D: usize>(&self, xs: Tensor<D>) -> Tensor<D> {
        let dims = xs.dims();
        let rows: usize = dims[..D - 1].iter().product();
        let xs = xs.reshape([rows, self.d_input]);
        let out = if rows == 1 {
            matvec(xs, self.blocks.val(), self.d_output)
        } else {
            matmul(xs, self.blocks.val(), self.d_output)
        };
        let mut shape = dims;
        shape[D - 1] = self.d_output;
        out.reshape(shape)
    }
}

/// A token embedding whose table is a matrix of k-quant blocks: `vocab` rows of `hidden` values.
#[derive(Module, Debug)]
pub struct KQuantEmbedding {
    /// The repacked words, `u32`.
    pub blocks: Param<Tensor<1, Int>>,
    /// The number of rows.
    pub vocab: usize,
    /// The size of each row.
    pub hidden: usize,
    /// What the rows are unpacked into.
    #[module(skip)]
    pub dtype: DType,
}

impl KQuantEmbedding {
    /// The table `bytes`, a GGUF tensor of `kind` holding `vocab` rows of `hidden` values, on
    /// `device`, its rows unpacked into `dtype`.
    ///
    /// # Panics
    /// If `hidden` is no multiple of [`QK_K`], or `bytes` is not `kind`'s blocks of that matrix.
    pub fn from_gguf(
        kind: BlockKind,
        bytes: &[u8],
        vocab: usize,
        hidden: usize,
        dtype: DType,
        device: &Device,
    ) -> Self {
        Self::from_words(repack(kind, bytes), vocab, hidden, dtype, device)
    }

    /// The table `words`, repacked blocks (see [`repack`]) holding `vocab` rows of `hidden`
    /// values, on `device`, its rows unpacked into `dtype`.
    ///
    /// # Panics
    /// If `hidden` is no multiple of [`QK_K`], or `words` are no k-quant matrix of that shape.
    pub fn from_words(
        words: Vec<u32>,
        vocab: usize,
        hidden: usize,
        dtype: DType,
        device: &Device,
    ) -> Self {
        assert!(
            hidden.is_multiple_of(QK_K),
            "a row of {hidden} values is no whole number of blocks"
        );
        BlockKind::of(words.len(), vocab, hidden);
        Self {
            blocks: Param::initialized(ParamId::new(), words_tensor(words, device)),
            vocab,
            hidden,
            dtype,
        }
    }

    /// The rows of `ids` (B, L): (B, L, `hidden`).
    ///
    /// # Panics
    /// If the device has no k-quant kernels (see [`available`]).
    pub fn forward(&self, ids: Tensor<2, Int>) -> Tensor<3> {
        let [b, l] = ids.dims();
        let rows = dequantize_rows(
            self.blocks.val(),
            ids.reshape([b * l]),
            self.vocab,
            self.hidden,
            self.dtype,
        );
        rows.reshape([b, l, self.hidden])
    }
}

#[cfg(feature = "gpu")]
mod gpu_api {
    use burn::backend::DispatchDevice;
    use burn::tensor::{DType, Device, Int, Tensor};

    /// Whether `device` runs the k-quant kernels: a device of a CubeCL GPU runtime, any this
    /// build of Burn has (this crate's backend features enable theirs). Not the CubeCL CPU
    /// runtime, which this crate does not run its kernels on.
    pub fn available(device: &Device) -> bool {
        matches!(device.as_dispatch(), DispatchDevice::Cube(device)
            if device.runtime() != cubecl::RuntimeId::Cpu)
    }

    /// `x` (1, k) times the transpose of `blocks`, repacked words holding an `n × k` matrix:
    /// (1, n), in `x`'s type.
    ///
    /// # Panics
    /// If `x` is not one row of whole blocks, or `blocks` are no k-quant matrix of `n × k`.
    pub fn matvec(x: Tensor<2>, blocks: Tensor<1, Int>, n: usize) -> Tensor<2> {
        crate::matvec_width(x.dims(), blocks.dims()[0], n, false);
        crate::gpu::matvec(x, blocks, n, false)
    }

    /// [`matvec`] of `silu(gate) * up`, given `x` (1, 2k), the gate then the up projection,
    /// as Burn's fusion computes `silu` (through Burn's default `sigmoid`) and the product in
    /// `x`'s type: one kernel, the product never written out.
    ///
    /// # Panics
    /// If `x` is not one row of two halves of whole blocks, or `blocks` are no k-quant matrix
    /// of `n × k`.
    pub fn matvec_gated(x: Tensor<2>, blocks: Tensor<1, Int>, n: usize) -> Tensor<2> {
        crate::matvec_width(x.dims(), blocks.dims()[0], n, true);
        crate::gpu::matvec(x, blocks, n, true)
    }

    /// `x` (m, k) times the transpose of `blocks`, repacked words holding an `n × k` matrix:
    /// (m, n), in `x`'s type, accumulated in f32. Cubek's product by k-quant blocks, tuned for
    /// `m`: the blocks decoded a stage at a time beside the activations, never unpacked whole.
    /// Up to 8 rows, where that is the faster, and where the routine does not take the operands
    /// (`n` no multiple of four), the blocks are unpacked into `x`'s type and multiplied by
    /// Burn's matmul instead.
    ///
    /// One row is [`matvec`]'s, which reads every block once and is faster there.
    ///
    /// # Panics
    ///
    /// If `x` is not rows of whole blocks, or `blocks` are no k-quant matrix of `n × k`.
    pub fn matmul(x: Tensor<2>, blocks: Tensor<1, Int>, n: usize) -> Tensor<2> {
        crate::matmul_width(x.dims(), blocks.dims()[0], n);
        crate::gpu::matmul(x, blocks, n)
    }

    /// Rows `ids` of `blocks`, repacked words holding an `n × k` matrix, unpacked into `dtype`:
    /// (len, k).
    pub fn dequantize_rows(
        blocks: Tensor<1, Int>,
        ids: Tensor<1, Int>,
        n: usize,
        k: usize,
        dtype: DType,
    ) -> Tensor<2> {
        crate::gpu::rows(blocks, ids, n, k, dtype)
    }

    /// All of `blocks`, repacked words holding an `n × k` matrix, unpacked into `dtype`: (n, k).
    pub fn dequantize_all(blocks: Tensor<1, Int>, n: usize, k: usize, dtype: DType) -> Tensor<2> {
        crate::gpu::dequantize(blocks, n, k, dtype)
    }

    /// Whether [`norm_rope`] runs as one kernel for these operands: on a device that runs the
    /// kernels and computes in `x`'s type, `x` of a half or single precision float, the rest of
    /// its type, the weight (d) or (heads, d), and integer positions the device reads.
    pub fn norm_rope_fused<const W: usize>(
        x: &Tensor<4>,
        weight: &Tensor<W>,
        cos: &Tensor<2>,
        sin: &Tensor<2>,
        positions: &Tensor<2, Int>,
    ) -> bool {
        let device = x.device();
        let DispatchDevice::Cube(cube) = device.as_dispatch() else {
            return false;
        };
        available(&device)
            && crate::gpu::norm_rope_takes(
                &cube.client(),
                (&x.dims(), x.dtype()),
                (&weight.dims(), weight.dtype()),
                [(&cos.dims(), cos.dtype()), (&sin.dims(), sin.dtype())],
                (&positions.dims(), positions.dtype()),
            )
    }

    /// Qwen3's query and key norm then `RoPE`: each head of `x` (batch, heads, seq, d) over its
    /// root mean square, plus `epsilon`, times its row of `weight` ((d) shared, or (heads, d)),
    /// then rotated, its halves paired, by the rows `positions` (batch or 1, seq) name of `cos`
    /// and `sin` (positions, rotary / 2). One kernel where [`norm_rope_fused`] says so; Burn's
    /// `rms_norm` then its `rotary_encoding` otherwise.
    pub fn norm_rope<const W: usize>(
        x: Tensor<4>,
        weight: Tensor<W>,
        epsilon: f64,
        cos: Tensor<2>,
        sin: Tensor<2>,
        positions: Tensor<2, Int>,
    ) -> Tensor<4> {
        if norm_rope_fused(&x, &weight, &cos, &sin, &positions) {
            #[allow(clippy::cast_possible_truncation)]
            return crate::gpu::norm_rope(x, weight, cos, sin, positions, epsilon as f32);
        }
        crate::norm_rope_composed(x, weight, epsilon, cos, sin, positions)
    }

    /// `x` over the root mean square of its last dimension, plus `epsilon`, times `gamma` (d), as
    /// Burn's `rms_norm` computes it. On a device that runs the kernels it is one launch of
    /// cubek's tuned RMS-norm routine, under fusion too, where Burn's `rms_norm` stays composed so
    /// it fuses with its neighbours. Burn's `rms_norm` elsewhere.
    pub fn rms_norm<const D: usize>(x: Tensor<D>, gamma: Tensor<1>, epsilon: f64) -> Tensor<D> {
        if available(&x.device()) {
            #[allow(clippy::cast_possible_truncation)]
            return crate::gpu::rms_norm(x, gamma, epsilon as f32);
        }
        burn::tensor::module::rms_norm(x, gamma, epsilon)
    }
}

/// [`norm_rope`] as Burn's ops: `rms_norm`, by a weight of ones then the heads' rows where there
/// is one a head, then `rotary_encoding`.
fn norm_rope_composed<const W: usize>(
    x: Tensor<4>,
    weight: Tensor<W>,
    epsilon: f64,
    cos: Tensor<2>,
    sin: Tensor<2>,
    positions: Tensor<2, Int>,
) -> Tensor<4> {
    use burn::tensor::module::{RotaryPairing, rms_norm, rotary_encoding};
    let [_, _, _, dim] = x.dims();
    let normed = match weight.dims()[..] {
        [_] => rms_norm(x, weight.reshape([dim]), epsilon),
        [1, _] => rms_norm(x, weight.reshape([dim]), epsilon),
        [rows, _] => {
            let ones = Tensor::<1>::ones([dim], &x.device()).cast(x.dtype());
            rms_norm(x, ones, epsilon) * weight.reshape([1, rows, 1, dim])
        }
        _ => panic!(
            "a norm weight of (d) or (heads, d), not {:?}",
            weight.dims()
        ),
    };
    rotary_encoding(normed, cos, sin, positions, RotaryPairing::Halves)
}

#[cfg(not(feature = "gpu"))]
mod gpu_api {
    use burn::tensor::{DType, Device, Int, Tensor};

    const NO_KERNELS: &str = "burn-kquant was built without a GPU backend feature";

    /// Whether `device` runs the k-quant kernels: never, without a GPU backend feature.
    pub fn available(_device: &Device) -> bool {
        false
    }

    /// `x` (1, k) times the transpose of `blocks`. Without a GPU backend feature: panics.
    pub fn matvec(x: Tensor<2>, blocks: Tensor<1, Int>, n: usize) -> Tensor<2> {
        crate::matvec_width(x.dims(), blocks.dims()[0], n, false);
        panic!("{NO_KERNELS}")
    }

    /// [`matvec`] of `silu(gate) * up`. Without a GPU backend feature: panics.
    pub fn matvec_gated(x: Tensor<2>, blocks: Tensor<1, Int>, n: usize) -> Tensor<2> {
        crate::matvec_width(x.dims(), blocks.dims()[0], n, true);
        panic!("{NO_KERNELS}")
    }

    /// `x` (m, k) times the transpose of `blocks`. Without a GPU backend feature: panics.
    pub fn matmul(x: Tensor<2>, blocks: Tensor<1, Int>, n: usize) -> Tensor<2> {
        crate::matmul_width(x.dims(), blocks.dims()[0], n);
        panic!("{NO_KERNELS}")
    }

    /// Rows `ids` of `blocks`, unpacked. Without a GPU backend feature: panics.
    pub fn dequantize_rows(
        _blocks: Tensor<1, Int>,
        _ids: Tensor<1, Int>,
        _n: usize,
        _k: usize,
        _dtype: DType,
    ) -> Tensor<2> {
        panic!("{NO_KERNELS}")
    }

    /// All of `blocks`, unpacked. Without a GPU backend feature: panics.
    pub fn dequantize_all(
        _blocks: Tensor<1, Int>,
        _n: usize,
        _k: usize,
        _dtype: DType,
    ) -> Tensor<2> {
        panic!("{NO_KERNELS}")
    }

    /// Whether [`norm_rope`] runs as one kernel: never, without a GPU backend feature.
    pub fn norm_rope_fused<const W: usize>(
        _x: &Tensor<4>,
        _weight: &Tensor<W>,
        _cos: &Tensor<2>,
        _sin: &Tensor<2>,
        _positions: &Tensor<2, Int>,
    ) -> bool {
        false
    }

    /// Qwen3's query and key norm then `RoPE`, as Burn's `rms_norm` then its
    /// `rotary_encoding`, without a GPU backend feature.
    pub fn norm_rope<const W: usize>(
        x: Tensor<4>,
        weight: Tensor<W>,
        epsilon: f64,
        cos: Tensor<2>,
        sin: Tensor<2>,
        positions: Tensor<2, Int>,
    ) -> Tensor<4> {
        crate::norm_rope_composed(x, weight, epsilon, cos, sin, positions)
    }

    /// `x` over the root mean square of its last dimension, plus `epsilon`, times `gamma`: Burn's
    /// `rms_norm`, without a GPU backend feature.
    pub fn rms_norm<const D: usize>(x: Tensor<D>, gamma: Tensor<1>, epsilon: f64) -> Tensor<D> {
        burn::tensor::module::rms_norm(x, gamma, epsilon)
    }
}

#[cfg(test)]
mod tests;
