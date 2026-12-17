//! The kernels, reached through a backend extension so that they take their place in the fusion
//! stream, and a captured graph records them like any other operation.

use burn::backend::Dispatch;
use burn::backend::backend_extension;
use burn::backend::cubecl::dtype_to_storage_type;
use burn::backend::tensor::{FloatTensor, IntTensor};
use burn::tensor::{DType, Int, IntDType, Shape, Tensor};
use burn_cubecl::{CubeBackend, kernel::into_contiguous, tensor::CubeTensor};
use cubecl::{CubeCount, CubeDim};

use crate::{BlockKind, QK_K};
use kernels::{matvec_kernel, rows_kernel};

/// Output rows one cube of [`matvec_kernel`] computes, 32 units each.
const ROWS_PER_CUBE: u32 = 8;

/// Units in a cube of [`rows_kernel`].
const ROWS_UNITS: u32 = 256;

/// Cubes along one dimension of a launch, the least every API allows.
const MAX_CUBES: u32 = 65_535;

#[backend_extension(Cube: cfg(feature = "gpu"), Fusion: cfg(feature = "gpu"))]
pub trait KQuantBackend: burn::backend::Backend {
    /// `x` (1, k) times the transpose of `blocks`, an `n × k` matrix.
    #[fusion(dtype = x, shape = Shape::new([1, *n]))]
    fn kq_matvec(x: FloatTensor<Self>, blocks: IntTensor<Self>, n: usize) -> FloatTensor<Self>;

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
}

pub(crate) fn matvec(x: Tensor<2>, blocks: Tensor<1, Int>, n: usize) -> Tensor<2> {
    Tensor::from_dispatch(<Dispatch as KQuantBackend>::kq_matvec(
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
    fn kq_matvec(x: FloatTensor<Self>, blocks: IntTensor<Self>, n: usize) -> FloatTensor<Self> {
        assert_eq!(blocks.dtype, DType::U32, "blocks are u32 words");
        let x = into_contiguous(x);
        let blocks = into_contiguous(blocks);
        let k = x.meta.shape()[1];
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
        let cubes = u32::try_from(n)
            .expect("rows fit in u32")
            .div_ceil(ROWS_PER_CUBE);
        matvec_kernel::launch(
            &client,
            grid(cubes),
            CubeDim::new_1d(32 * ROWS_PER_CUBE),
            x.into_tensor_arg(),
            blocks.into_tensor_arg(),
            out.clone().into_tensor_arg(),
            u32::try_from(n).expect("rows fit in u32"),
            u32::try_from(k / QK_K).expect("blocks fit in u32"),
            kind == BlockKind::Q6K,
            dtype_to_storage_type(dtype),
        );
        out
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

    /// Lane `lane` of the Q4_K block at word `base`: its eight values, each
    /// times `x` at its place after `xb`, summed.
    #[cube]
    fn q4k_dot<F: Float>(
        blocks: &Tensor<u32>,
        base: usize,
        x: &Tensor<F>,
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
        let at = xb + 64 * j as usize + l0;
        let mut lo = 0.0f32.runtime();
        let mut hi = 0.0f32.runtime();
        let mut x_lo = 0.0f32.runtime();
        let mut x_hi = 0.0f32.runtime();
        #[unroll]
        for b in 0..4u32 {
            let xl = f32::cast_from(x[at + b as usize]);
            let xh = f32::cast_from(x[at + 32 + b as usize]);
            lo += f32::cast_from((q >> (8 * b)) & 0xF) * xl;
            hi += f32::cast_from((q >> (8 * b + 4)) & 0xF) * xh;
            x_lo += xl;
            x_hi += xh;
        }
        s1 * lo - m1 * x_lo + s2 * hi - m2 * x_hi
    }

    /// Lane `lane` of the Q6_K block at word `base`, as [`q4k_dot`].
    #[cube]
    fn q6k_dot<F: Float>(
        blocks: &Tensor<u32>,
        base: usize,
        x: &Tensor<F>,
        xb: usize,
        lane: u32,
    ) -> f32 {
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
        let at = xb + (128 * n + l0 + 32 * part) as usize;
        let mut lo = 0.0f32.runtime();
        let mut hi = 0.0f32.runtime();
        #[unroll]
        for b in 0..4u32 {
            let qb = byte(ql, b);
            let hb = byte(qh, b);
            let q_lo = (qb & 0xF) | (((hb >> (2 * part)) & 3) << 4);
            let q_hi = (qb >> 4) | (((hb >> (4 + 2 * part)) & 3) << 4);
            lo += (f32::cast_from(q_lo) - 32.0) * f32::cast_from(x[at + b as usize]);
            hi += (f32::cast_from(q_hi) - 32.0) * f32::cast_from(x[at + 64 + b as usize]);
        }
        d * (sc_lo * lo + sc_hi * hi)
    }

    /// `out` (1, n) = `x` (1, k) times the transpose of `blocks`: 32 units to
    /// a row, each unpacking eight values of every block of it, and their
    /// sums added up in shared memory.
    #[cube(launch)]
    pub fn matvec_kernel<F: Float>(
        x: &Tensor<F>,
        blocks: &Tensor<u32>,
        out: &mut Tensor<F>,
        n: u32,
        supers: u32,
        #[comptime] q6: bool,
        #[define(F)] _dtype: ElemType,
    ) {
        let mut partial = Shared::<[f32]>::new_slice(256usize);
        let lane = UNIT_POS % 32;
        let local = UNIT_POS / 32;
        let row = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * 8 + local;
        let words = if q6 { 53usize } else { 38usize };
        let mut acc = 0.0f32.runtime();
        if row < n {
            for s in 0..supers {
                let base = ((row * supers + s) as usize) * words;
                let xb = (s as usize) * 256;
                if q6 {
                    acc += q6k_dot(blocks, base, x, xb, lane);
                } else {
                    acc += q4k_dot(blocks, base, x, xb, lane);
                }
            }
        }
        partial[UNIT_POS as usize] = acc;
        sync_cube();
        if lane == 0 && row < n {
            let mut sum = 0.0f32.runtime();
            for i in 0..32u32 {
                sum += partial[(local * 32 + i) as usize];
            }
            out[row as usize] = F::cast_from(sum);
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
