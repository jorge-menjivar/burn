//! The kernels, reached through a backend extension so that they take their place in the fusion
//! stream, and a captured graph records them like any other operation.

use burn::backend::Dispatch;
use burn::backend::backend_extension;
use burn::backend::cubecl::dtype_to_storage_type;
use burn::backend::ops::{FloatTensorOps, RotaryPairing};
use burn::backend::tensor::{FloatTensor, IntTensor};
use burn::tensor::{DType, Int, IntDType, Shape, Tensor};
use burn_cubecl::{CubeBackend, kernel::into_contiguous, tensor::CubeTensor, tune::GroupPriority};
use cubecl::client::Client;
use cubecl::features::TypeUsage;
use cubecl::{CubeCount, CubeDim};
use cubek::kquant::kernels::{KQuantFormat, KQuantMatmulCall, KQuantMatmulTensors};
use cubek::microkernel::rope::RopePairing;
use cubek::rope::kernels::{RopeCall, RopeNorm};

use crate::{BlockKind, QK_K};
use kernels::{matvec_kernel, rows_kernel};

/// Groups of 32 units in one cube of [`matvec_kernel`].
const ROWS_PER_CUBE: u32 = 8;

/// Output rows each 32 units of [`matvec_kernel`] compute, one after the other: two halve the
/// cubes that stage `x`, and decode faster than one or four on an RDNA2 GPU.
const MATVEC_ROWS: u32 = 2;

/// The most blocks of `x` [`matvec_kernel`] stages at once, unrolled: a row of 4096 values.
/// Longer rows are staged a part at a time, so that the kernel's code does not grow with them.
const MAX_STAGED_SUPERS: u32 = 16;

// A cube of [`matvec_kernel`] stages a block of `x` a whole number of values a unit.
const _: () = assert!((QK_K as u32).is_multiple_of(32 * ROWS_PER_CUBE));

/// Shared memory a cube of [`matvec_kernel`] takes for `staged` blocks of `x` at once: `x` in
/// f32, the sums of its aligned fours for Q4_K, and a partial sum a unit for each of its rows.
const fn matvec_shared_bytes(staged: u32, q6: bool) -> usize {
    let staged = staged as usize;
    let fours = if q6 { 1 } else { staged * QK_K / 4 };
    4 * (staged * QK_K + fours + (32 * ROWS_PER_CUBE * MATVEC_ROWS) as usize)
}

/// How many of a row's `supers` blocks [`matvec_kernel`] stages at once with `shared` bytes of
/// shared memory: the most that fit, at most [`MAX_STAGED_SUPERS`], and a divisor of `supers`,
/// so that every part is whole.
///
/// # Panics
/// If not even one block fits.
fn staged_supers(supers: u32, shared: usize, q6: bool) -> u32 {
    let fit = (1..=supers.min(MAX_STAGED_SUPERS))
        .rev()
        .find(|&staged| supers.is_multiple_of(staged) && matvec_shared_bytes(staged, q6) <= shared);
    fit.unwrap_or_else(|| {
        panic!(
            "a k-quant matvec takes {} bytes of shared memory for one block, the device has {shared}",
            matvec_shared_bytes(1, q6)
        )
    })
}

/// Units in a cube of [`rows_kernel`].
const ROWS_UNITS: u32 = 256;

/// Cubes along one dimension of a launch, the least every API allows.
const MAX_CUBES: u32 = 65_535;

#[backend_extension(Cube: cfg(feature = "gpu"), Fusion: cfg(feature = "gpu"))]
pub trait KQuantBackend: burn::backend::Backend {
    /// `x` (1, k) times the transpose of `blocks`, an `n × k` matrix. With `gated`, `x` is
    /// (1, 2k), a gate then what it gates, and the row multiplied is `silu(gate) * up`.
    #[fusion(dtype = x, shape = Shape::new([1, *n]))]
    fn kq_matvec(
        x: FloatTensor<Self>,
        blocks: IntTensor<Self>,
        n: usize,
        gated: bool,
    ) -> FloatTensor<Self>;

    /// `x` (m, k) times the transpose of `blocks`, an `n × k` matrix: (m, n), in `x`'s type.
    /// Cubek's product by k-quant blocks, tuned for the rows, which decodes the blocks a stage at
    /// a time as it multiplies; the blocks unpacked then Burn's matmul where the routine does not
    /// take the operands.
    #[fusion(dtype = x, shape = Shape::new([x[0], *n]))]
    fn kq_matmul(x: FloatTensor<Self>, blocks: IntTensor<Self>, n: usize) -> FloatTensor<Self>;

    /// Rows `ids` (u32) of `blocks`, an `n × k` matrix, in `dtype`.
    #[fusion(dtype = *dtype, shape = Shape::new([ids[0], *k]))]
    fn kq_rows(
        blocks: IntTensor<Self>,
        ids: IntTensor<Self>,
        n: usize,
        k: usize,
        dtype: DType,
    ) -> FloatTensor<Self>;

    /// All of `blocks`, an `n × k` matrix, in `dtype`.
    #[fusion(dtype = *dtype, shape = Shape::new([*n, *k]))]
    fn kq_dequantize(
        blocks: IntTensor<Self>,
        n: usize,
        k: usize,
        dtype: DType,
    ) -> FloatTensor<Self>;

    /// Each head of `x` (batch, heads, seq, d) over its root mean square, plus `epsilon`, times
    /// its row of `weight` ((d) shared, or (heads, d)), as Burn's `rms_norm` computes it, then
    /// rotated by the rows `positions` (batch or 1, seq) name of `cos` and `sin`
    /// (positions, rotary / 2), its halves paired: Qwen3's query and key norm and `RoPE`, one
    /// kernel. Cubek's rotary embedding routine with its norm stage, tuned like Burn's
    /// `rotary_encoding`; burn-cubecl's `rms_norm` then `rotary_encoding` where the routine does
    /// not take the operands on the device ([`norm_rope_takes`]).
    #[fusion(dtype = x, shape = x)]
    fn kq_norm_rope(
        x: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        cos: FloatTensor<Self>,
        sin: FloatTensor<Self>,
        positions: IntTensor<Self>,
        epsilon: f32,
    ) -> FloatTensor<Self>;

    /// `x` over the root mean square of its last dimension, plus `epsilon`, times `gamma` (d), as
    /// Burn's `rms_norm` computes it: one launch of cubek's tuned RMS-norm routine, Burn's own
    /// composition where the routine does not take the operands.
    #[fusion(dtype = x, shape = x)]
    fn kq_rms_norm(
        x: FloatTensor<Self>,
        gamma: FloatTensor<Self>,
        epsilon: f32,
    ) -> FloatTensor<Self>;
}

/// See [`KQuantBackend::kq_rms_norm`].
pub(crate) fn rms_norm<const D: usize>(x: Tensor<D>, gamma: Tensor<1>, epsilon: f32) -> Tensor<D> {
    Tensor::from_dispatch(<Dispatch as KQuantBackend>::kq_rms_norm(
        x.into_dispatch(),
        gamma.into_dispatch(),
        epsilon,
    ))
}

/// Whether cubek's rotary embedding routine, with its norm stage, takes these operands on
/// `client`'s device, as burn-cubecl asks of the rotation alone: `x` (batch, heads, seq, d) of a
/// half or single precision float the device computes in, the weight ((d), (1, d) or (heads, d))
/// and the tables ((positions, half), `0 < 2 · half ≤ d`) of its type, and integer positions
/// (batch or 1, seq) the device reads.
pub(crate) fn norm_rope_takes(
    client: &Client,
    x: (&[usize], DType),
    weight: (&[usize], DType),
    [cos, sin]: [(&[usize], DType); 2],
    positions: (&[usize], DType),
) -> bool {
    let usage = |dtype: DType| client.properties().type_usage(dtype_to_storage_type(dtype));
    let ([batch, heads, seq, dim], [rows, half], [entries, length]) = (x.0, cos.0, positions.0)
    else {
        return false;
    };
    let weight_rows = match weight.0 {
        [channels] if channels == dim => 1,
        [rows, channels] if channels == dim => *rows,
        _ => 0,
    };
    *rows > 0
        && *half > 0
        && 2 * half <= *dim
        && sin.0 == cos.0
        && (weight_rows == 1 || weight_rows == *heads)
        && length == seq
        && (*entries == 1 || entries == batch)
        && matches!(x.1, DType::F16 | DType::BF16 | DType::F32)
        && [weight.1, cos.1, sin.1] == [x.1; 3]
        && matches!(
            positions.1,
            DType::I32 | DType::U32 | DType::I64 | DType::U64
        )
        && usage(x.1).is_superset(TypeUsage::Arithmetic | TypeUsage::Buffer)
        && usage(positions.1).is_superset(TypeUsage::Conversion | TypeUsage::Buffer)
}

/// [`KQuantBackend::kq_norm_rope`] as burn-cubecl's ops: `rms_norm`, by a weight of ones then the
/// heads' rows where there is one a head, then `rotary_encoding`, each cubek's routine where it
/// takes its operands and Burn's composition where not.
fn norm_rope_composed(
    x: CubeTensor,
    weight: CubeTensor,
    cos: CubeTensor,
    sin: CubeTensor,
    positions: CubeTensor,
    epsilon: f32,
) -> CubeTensor {
    use burn_cubecl::kernel::{rms_norm::rms_norm, rope::rotary_encoding};
    let dim = x.meta.shape()[3];
    let rows = weight.meta.shape().num_elements() / dim.max(1);
    let epsilon = f64::from(epsilon);
    let normed = if rows == 1 {
        rms_norm(
            x,
            CubeBackend::float_reshape(weight, Shape::new([dim])),
            epsilon,
        )
    } else {
        let ones = CubeBackend::float_ones(Shape::new([dim]), &x.device, x.dtype.into());
        CubeBackend::float_mul(
            rms_norm(x, ones, epsilon),
            CubeBackend::float_reshape(weight, Shape::new([1, rows, 1, dim])),
        )
    };
    rotary_encoding(normed, cos, sin, positions, RotaryPairing::Halves)
}

/// See [`KQuantBackend::kq_norm_rope`].
pub(crate) fn norm_rope<const W: usize>(
    x: Tensor<4>,
    weight: Tensor<W>,
    cos: Tensor<2>,
    sin: Tensor<2>,
    positions: Tensor<2, Int>,
    epsilon: f32,
) -> Tensor<4> {
    Tensor::from_dispatch(<Dispatch as KQuantBackend>::kq_norm_rope(
        x.into_dispatch(),
        weight.into_dispatch(),
        cos.into_dispatch(),
        sin.into_dispatch(),
        positions.into_dispatch(),
        epsilon,
    ))
}

pub(crate) fn matvec(x: Tensor<2>, blocks: Tensor<1, Int>, n: usize, gated: bool) -> Tensor<2> {
    Tensor::from_dispatch(<Dispatch as KQuantBackend>::kq_matvec(
        x.into_dispatch(),
        blocks.into_dispatch(),
        n,
        gated,
    ))
}

/// The fewest rows cubek's product by the blocks takes; fewer are unpacked then multiplied.
///
/// Below it, a cube of the product has too few rows to fill and walks the whole of `k` alone, while
/// the unpacking is cheap: on wukong (RDNA2, RADV), at the projections of Voxtral Mini, Qwen3-ASR
/// 1.7B and Qwen3 0.6B in f16, unpacking then Burn's matmul took 0.3 to 0.9 times the product's
/// time up to 8 rows, and from 16 rows the product was the faster, by 1.2 to 3.3 times there.
const FUSED_MIN_ROWS: usize = 9;

pub(crate) fn matmul(x: Tensor<2>, blocks: Tensor<1, Int>, n: usize) -> Tensor<2> {
    Tensor::from_dispatch(<Dispatch as KQuantBackend>::kq_matmul(
        x.into_dispatch(),
        blocks.into_dispatch(),
        n,
    ))
}

pub(crate) fn rows(
    blocks: Tensor<1, Int>,
    ids: Tensor<1, Int>,
    n: usize,
    k: usize,
    dtype: DType,
) -> Tensor<2> {
    let ids = ids.cast(IntDType::U32);
    Tensor::from_dispatch(<Dispatch as KQuantBackend>::kq_rows(
        blocks.into_dispatch(),
        ids.into_dispatch(),
        n,
        k,
        dtype,
    ))
}

pub(crate) fn dequantize(blocks: Tensor<1, Int>, n: usize, k: usize, dtype: DType) -> Tensor<2> {
    Tensor::from_dispatch(<Dispatch as KQuantBackend>::kq_dequantize(
        blocks.into_dispatch(),
        n,
        k,
        dtype,
    ))
}

/// Launches [`rows_kernel`]: rows `ids` of `blocks`, or all `n` of them
/// without.
fn unpack_rows(
    blocks: CubeTensor,
    ids: Option<CubeTensor>,
    n: usize,
    k: usize,
    dtype: DType,
) -> CubeTensor {
    assert_eq!(blocks.dtype, DType::U32, "blocks are u32 words");
    let blocks = into_contiguous(blocks);
    let ids = ids.map(into_contiguous);
    let len = ids.as_ref().map_or(n, |ids| ids.meta.shape()[0]);
    let kind = BlockKind::of(blocks.meta.shape()[0], n, k);
    let client = blocks.client.clone();
    let out = CubeTensor::new_contiguous(
        client.clone(),
        blocks.device.clone(),
        Shape::new([len, k]),
        client.empty(len * k * dtype.size()),
        dtype,
    );
    let units = u32::try_from(len * k / 4).expect("units fit in u32");
    let indexed = ids.is_some();
    // Without ids the kernel never reads its `ids`: the blocks stand in.
    let ids = ids.unwrap_or_else(|| blocks.clone());
    assert_eq!(ids.dtype, DType::U32, "ids are u32");
    rows_kernel::launch(
        &client,
        grid(units.div_ceil(ROWS_UNITS)),
        CubeDim::new_1d(ROWS_UNITS),
        blocks.into_tensor_arg(),
        ids.into_tensor_arg(),
        out.clone().into_tensor_arg(),
        units,
        u32::try_from(k / QK_K).expect("blocks fit in u32"),
        kind == BlockKind::Q6K,
        indexed,
        dtype_to_storage_type(dtype),
    );
    out
}

/// A 1D or 2D grid of `cubes` cubes: some APIs launch at most
/// [`MAX_CUBES`] along a dimension.
fn grid(cubes: u32) -> CubeCount {
    if cubes <= MAX_CUBES {
        CubeCount::Static(cubes, 1, 1)
    } else {
        CubeCount::Static(MAX_CUBES, cubes.div_ceil(MAX_CUBES), 1)
    }
}

impl KQuantBackend for CubeBackend {
    fn kq_matvec(
        x: FloatTensor<Self>,
        blocks: IntTensor<Self>,
        n: usize,
        gated: bool,
    ) -> FloatTensor<Self> {
        assert_eq!(blocks.dtype, DType::U32, "blocks are u32 words");
        let x = into_contiguous(x);
        let blocks = into_contiguous(blocks);
        let k = x.meta.shape()[1] / if gated { 2 } else { 1 };
        assert_eq!(x.meta.shape()[0], 1, "a matvec takes one row");
        let kind = BlockKind::of(blocks.meta.shape()[0], n, k);
        let dtype = x.dtype;
        let client = x.client.clone();
        let out = CubeTensor::new_contiguous(
            client.clone(),
            x.device.clone(),
            Shape::new([1, n]),
            client.empty(n * dtype.size()),
            dtype,
        );
        let rows = MATVEC_ROWS;
        let cubes = u32::try_from(n)
            .expect("rows fit in u32")
            .div_ceil(ROWS_PER_CUBE * rows);
        let supers = u32::try_from(k / QK_K).expect("blocks fit in u32");
        let q6 = kind == BlockKind::Q6K;
        let shared = client.properties().hardware.max_shared_memory_size;
        let staged = staged_supers(supers, shared, q6);
        matvec_kernel::launch(
            &client,
            grid(cubes),
            CubeDim::new_1d(32 * ROWS_PER_CUBE),
            x.into_tensor_arg(),
            blocks.into_tensor_arg(),
            out.clone().into_tensor_arg(),
            u32::try_from(n).expect("rows fit in u32"),
            supers,
            staged,
            q6,
            rows,
            ROWS_PER_CUBE,
            gated,
            dtype_to_storage_type(dtype),
        );
        out
    }

    fn kq_matmul(x: FloatTensor<Self>, blocks: IntTensor<Self>, n: usize) -> FloatTensor<Self> {
        assert_eq!(blocks.dtype, DType::U32, "blocks are u32 words");
        let x = into_contiguous(x);
        let blocks = into_contiguous(blocks);
        let k = x.meta.shape()[1];
        let format = match BlockKind::of(blocks.meta.shape()[0], n, k) {
            BlockKind::Q4K => KQuantFormat::Q4K,
            BlockKind::Q6K => KQuantFormat::Q6K,
        };
        let (client, device, dtype) = (x.client.clone(), x.device.clone(), x.dtype);
        let call = KQuantMatmulCall {
            client: client.clone(),
            lhs: x.clone().plain(),
            blocks: blocks.clone().plain(),
            n,
            format,
        };
        if x.meta.shape()[0] < FUSED_MIN_ROWS || KQuantMatmulTensors::problem_of(&call).is_err() {
            // The blocks unpacked into a temporary the tuned matmul reads as a dense weight.
            let weight = unpack_rows(blocks, None, n, k, dtype);
            return CubeBackend::float_matmul(x, CubeBackend::float_transpose(weight));
        }
        let out = crate::tune::launch_tuned(call, &device);
        CubeTensor::new(client, out.handle, *out.metadata, device, dtype)
    }

    fn kq_rows(
        blocks: IntTensor<Self>,
        ids: IntTensor<Self>,
        n: usize,
        k: usize,
        dtype: DType,
    ) -> FloatTensor<Self> {
        unpack_rows(blocks, Some(ids), n, k, dtype)
    }

    fn kq_dequantize(
        blocks: IntTensor<Self>,
        n: usize,
        k: usize,
        dtype: DType,
    ) -> FloatTensor<Self> {
        unpack_rows(blocks, None, n, k, dtype)
    }

    fn kq_norm_rope(
        x: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        cos: FloatTensor<Self>,
        sin: FloatTensor<Self>,
        positions: IntTensor<Self>,
        epsilon: f32,
    ) -> FloatTensor<Self> {
        let served = norm_rope_takes(
            &x.client,
            (&x.meta.shape()[..], x.dtype),
            (&weight.meta.shape()[..], weight.dtype),
            [
                (&cos.meta.shape()[..], cos.dtype),
                (&sin.meta.shape()[..], sin.dtype),
            ],
            (&positions.meta.shape()[..], positions.dtype),
        );
        if !served {
            return norm_rope_composed(x, weight, cos, sin, positions, epsilon);
        }
        let (client, device, dtype) = (x.client.clone(), x.device.clone(), x.dtype);
        let call = RopeCall {
            client: client.clone(),
            input: x.plain(),
            cos: cos.plain(),
            sin: sin.plain(),
            positions: positions.plain(),
            pairing: RopePairing::Halves,
            norm: Some(RopeNorm {
                weight: weight.plain(),
                epsilon,
            }),
        };
        let out = burn_cubecl::kernel::rope::launch_tuned(call, &device, GroupPriority::DEFAULT);
        CubeTensor::new(client, out.handle, *out.metadata, device, dtype)
    }

    fn kq_rms_norm(
        x: FloatTensor<Self>,
        gamma: FloatTensor<Self>,
        epsilon: f32,
    ) -> FloatTensor<Self> {
        burn_cubecl::kernel::rms_norm::rms_norm(x, gamma, f64::from(epsilon))
    }
}

/// The kernels themselves, apart from Burn's names that CubeCL's prelude
/// would shadow.
mod kernels {
    // `#[cube(launch)]` reads `_dtype`, and the kernels name their
    // indices as the ggml layouts do.
    #![allow(clippy::used_underscore_binding, clippy::many_single_char_names)]

    use cubecl::prelude::*;

    /// Byte `b` of `word`.
    #[cube]
    fn byte(word: u32, b: u32) -> u32 {
        (word >> (8 * b)) & 0xFF
    }

    /// Byte `b` of `word` as a signed value.
    #[cube]
    fn signed_byte(word: u32, b: u32) -> f32 {
        let v = byte(word, b);
        f32::cast_from(v) - select(v >= 128, 256.0f32, 0.0f32)
    }

    /// The linear position of this unit in a [`grid`].
    #[cube]
    fn unit_index() -> u32 {
        (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM + UNIT_POS
    }

    /// Lane `lane`'s share of the Q4_K block at word `base` of `blocks`: eight of its values,
    /// unpacked, times `x` at their place after `xb`, summed; `x4` holds the sums of `x`'s
    /// aligned fours.
    #[cube]
    fn q4k_dot(
        blocks: &Tensor<u32>,
        base: usize,
        x: &[f32],
        x4: &[f32],
        xb: usize,
        lane: u32,
    ) -> f32 {
        let d = f32::reinterpret(blocks[base]);
        let dmin = f32::reinterpret(blocks[base + 1]);
        let j = lane / 8;
        let l0 = ((lane % 8) * 4) as usize;
        // Sub-blocks 2j and 2j + 1, bytes 2(j % 2) and 2(j % 2) + 1 of a word.
        let sw = blocks[base + 2 + (j / 2) as usize];
        let mw = blocks[base + 4 + (j / 2) as usize];
        let b0 = 2 * (j % 2);
        let s1 = d * f32::cast_from(byte(sw, b0));
        let s2 = d * f32::cast_from(byte(sw, b0 + 1));
        let m1 = dmin * f32::cast_from(byte(mw, b0));
        let m2 = dmin * f32::cast_from(byte(mw, b0 + 1));
        let q = blocks[base + 6 + lane as usize];
        // The low and the high nibbles, a byte each.
        let q_lo = q & 0x0F0F_0F0F;
        let q_hi = (q >> 4) & 0x0F0F_0F0F;
        let at = xb + 64 * j as usize + l0;
        let mut lo = 0.0f32.runtime();
        let mut hi = 0.0f32.runtime();
        #[unroll]
        for b in 0..4u32 {
            lo += f32::cast_from(byte(q_lo, b)) * x[at + b as usize];
            hi += f32::cast_from(byte(q_hi, b)) * x[at + 32 + b as usize];
        }
        s1 * lo - m1 * x4[at / 4] + s2 * hi - m2 * x4[(at + 32) / 4]
    }

    /// Lane `lane` of the Q6_K block at word `base`, as [`q4k_dot`].
    #[cube]
    fn q6k_dot(blocks: &Tensor<u32>, base: usize, x: &[f32], xb: usize, lane: u32) -> f32 {
        let d = f32::reinterpret(blocks[base + 52]);
        let n = lane / 16;
        let part = (lane % 16) / 8;
        let l0 = (lane % 8) * 4;
        let ql = blocks[base + (16 * n + 8 * part + l0 / 4) as usize];
        let qh = blocks[base + (32 + 8 * n + l0 / 4) as usize];
        let is_lo = 8 * n + l0 / 16 + 2 * part;
        let is_hi = is_lo + 4;
        let sc_lo = signed_byte(blocks[base + 48 + (is_lo / 4) as usize], is_lo % 4);
        let sc_hi = signed_byte(blocks[base + 48 + (is_hi / 4) as usize], is_hi % 4);
        // The six-bit values, a byte each.
        let q_lo = (ql & 0x0F0F_0F0F) | (((qh >> (2 * part)) & 0x0303_0303) << 4);
        let q_hi = ((ql >> 4) & 0x0F0F_0F0F) | (((qh >> (4 + 2 * part)) & 0x0303_0303) << 4);
        let at = xb + (128 * n + l0 + 32 * part) as usize;
        let mut lo = 0.0f32.runtime();
        let mut hi = 0.0f32.runtime();
        #[unroll]
        for b in 0..4u32 {
            lo += (f32::cast_from(byte(q_lo, b)) - 32.0) * x[at + b as usize];
            hi += (f32::cast_from(byte(q_hi, b)) - 32.0) * x[at + 64 + b as usize];
        }
        d * (sc_lo * lo + sc_hi * hi)
    }

    /// `out` (1, n) = `x` (1, k) times the transpose of `blocks`, `supers`
    /// blocks a row: 32 units to a row, each unpacking eight values of every
    /// block of it, and their sums added up in shared memory. The cube stages
    /// `x` in f32, and for Q4_K the sums of its aligned fours, in shared
    /// memory, `staged` blocks at a time, a divisor of `supers`. A row staged at once runs as
    /// one unrolled pass; a longer one loops over its parts, adding each part's sums.
    #[cube(launch)]
    pub fn matvec_kernel<F: Float>(
        x: &Tensor<F>,
        blocks: &Tensor<u32>,
        out: &mut Tensor<F>,
        n: u32,
        #[comptime] supers: u32,
        #[comptime] staged: u32,
        #[comptime] q6: bool,
        #[comptime] rows: u32,
        #[comptime] groups: u32,
        #[comptime] gated: bool,
        #[define(F)] _dtype: ElemType,
    ) {
        let units = comptime!(32 * groups);
        let span = comptime!(staged as usize * 256);
        let mut partial = Shared::<[f32]>::new_slice(comptime!((units * rows) as usize));
        let mut xs = Shared::<[f32]>::new_slice(span);
        // Q6_K reads no sums of fours.
        let mut x4 = Shared::<[f32]>::new_slice(comptime!(if q6 { 1 } else { span / 4 }));
        let unit = UNIT_POS as usize;
        let lane = UNIT_POS % 32;
        let local = UNIT_POS / 32;
        let first = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * groups + local) * rows;
        let words = comptime!(if q6 { 53usize } else { 38usize });
        let k = comptime!(supers as usize * 256);
        let parts = comptime!(supers / staged);
        if parts > 1 {
            #[unroll]
            for r in 0..rows {
                partial[((local * rows + r) * 32 + lane) as usize] = 0.0;
            }
        }
        #[unroll(parts == 1)]
        for part in 0..parts {
            let from = (part * staged) as usize * 256;
            #[unroll]
            for i in 0..comptime!(span / units as usize) {
                let at = i * comptime!(units as usize) + unit;
                if gated {
                    // Burn's `silu(gate) * up` in `F` as its fusion computes it, through Burn's
                    // default `sigmoid`: `exp(-ln(1 + exp(-gate)))` in f32, three
                    // transcendentals, then two products rounded to `F`.
                    let gate = x[from + at];
                    let up = x[k + from + at];
                    let g = f32::cast_from(gate);
                    let sigmoid = F::cast_from(f32::exp(-f32::ln(f32::exp(-g) + 1.0)));
                    xs[at] = f32::cast_from(gate * sigmoid * up);
                } else {
                    xs[at] = f32::cast_from(x[from + at]);
                }
            }
            sync_cube();
            if !q6 {
                // Summed in the order a lane once summed its four.
                for i in range_stepped(unit, comptime!(span / 4), comptime!(units as usize)) {
                    x4[i] = xs[4 * i] + xs[4 * i + 1] + xs[4 * i + 2] + xs[4 * i + 3];
                }
                sync_cube();
            }
            #[unroll]
            for r in 0..rows {
                let row = first + r;
                let mut acc = 0.0f32.runtime();
                if row < n {
                    #[unroll]
                    for s in 0..staged {
                        let base = ((row * supers + part * staged + s) as usize) * words;
                        let xb = (s as usize) * 256;
                        if q6 {
                            acc += q6k_dot(blocks, base, &xs, xb, lane);
                        } else {
                            acc += q4k_dot(blocks, base, &xs, &x4, xb, lane);
                        }
                    }
                }
                let at = ((local * rows + r) * 32 + lane) as usize;
                if parts == 1 {
                    partial[at] = acc;
                } else {
                    partial[at] += acc;
                }
            }
            // The next part overwrites what this one read, and the sums below read every lane's.
            sync_cube();
        }
        if lane < rows && first + lane < n {
            let mut sum = 0.0f32.runtime();
            for i in 0..32u32 {
                sum += partial[((local * rows + lane) * 32 + i) as usize];
            }
            out[(first + lane) as usize] = F::cast_from(sum);
        }
    }

    /// `out` (len, k) = rows `ids` of `blocks`, or every row in order when
    /// not `indexed`: one unit to every four values, so that neighbouring
    /// units write neighbouring values.
    #[cube(launch)]
    pub fn rows_kernel<F: Float>(
        blocks: &Tensor<u32>,
        ids: &Tensor<u32>,
        out: &mut Tensor<F>,
        units: u32,
        supers: u32,
        #[comptime] q6: bool,
        #[comptime] indexed: bool,
        #[define(F)] _dtype: ElemType,
    ) {
        let unit = unit_index();
        if unit < units {
            // 64 units to a block of 256 values.
            let per_row = supers * 64;
            let i = unit / per_row;
            let s = (unit % per_row) / 64;
            let u = unit % 64;
            let row = if indexed { ids[i as usize] } else { i };
            let words = if q6 { 53usize } else { 38usize };
            let base = ((row * supers + s) as usize) * words;
            let at = (i * supers * 256 + s * 256 + 4 * u) as usize;
            if q6 {
                // Values 128n + 32 quarter + l0 .. + 4.
                let d = f32::reinterpret(blocks[base + 52]);
                let n = u / 32;
                let quarter = (u % 32) / 8;
                let l0 = (u % 8) * 4;
                let ql = blocks[base + (16 * n + 8 * (quarter % 2) + l0 / 4) as usize];
                let qh = blocks[base + (32 + 8 * n + l0 / 4) as usize];
                let is = 8 * n + l0 / 16 + 2 * quarter;
                let scale = d * signed_byte(blocks[base + 48 + (is / 4) as usize], is % 4);
                let low_shift = 4 * (quarter / 2);
                #[unroll]
                for b in 0..4u32 {
                    let q = ((byte(ql, b) >> low_shift) & 0xF)
                        | (((byte(qh, b) >> (2 * quarter)) & 3) << 4);
                    out[at + b as usize] = F::cast_from(scale * (f32::cast_from(q) - 32.0));
                }
            } else {
                // Values 64j + 32 half + l0 .. + 4: sub-block 2j + half.
                let j = u / 16;
                let half = (u % 16) / 8;
                let l0 = (u % 8) * 4;
                let sb = 2 * j + half;
                let scale = f32::reinterpret(blocks[base])
                    * f32::cast_from(byte(blocks[base + 2 + (sb / 4) as usize], sb % 4));
                let min = f32::reinterpret(blocks[base + 1])
                    * f32::cast_from(byte(blocks[base + 4 + (sb / 4) as usize], sb % 4));
                let q = blocks[base + (6 + 8 * j + l0 / 4) as usize] >> (4 * half);
                #[unroll]
                for b in 0..4u32 {
                    out[at + b as usize] =
                        F::cast_from(scale * f32::cast_from((q >> (8 * b)) & 0xF) - min);
                }
            }
        }
    }
}
