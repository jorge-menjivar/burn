use alloc::vec;
use burn_std::{DType, FloatDType, Shape, Slice};

use super::RotaryPairing;
use crate::{
    Backend, TensorMetadata,
    tensor::{FloatTensor, IntTensor},
};

/// [rotary_encoding](crate::ops::ModuleOps::rotary_encoding) composed from tensor operations: the
/// rows of the tables each position names gathered, every pair turned in `f32` (in `f64` for an
/// `f64` input), and the result cast to the input's dtype once.
pub fn rotary_encoding_default<B: Backend>(
    tensor: FloatTensor<B>,
    cos: FloatTensor<B>,
    sin: FloatTensor<B>,
    positions: IntTensor<B>,
    pairing: RotaryPairing,
) -> FloatTensor<B> {
    let [batch, heads, seq, dim] = tensor.shape().dims();
    let [_, half] = cos.shape().dims();
    let [entries, _] = positions.shape().dims();
    let rotary = 2 * half;
    let dtype = tensor.dtype();
    // A half-precision input and its tables are turned in `f32`.
    let widen = |tensor: FloatTensor<B>| match dtype {
        DType::F32 | DType::F64 => tensor,
        _ => B::float_cast(tensor, FloatDType::F32),
    };

    // The angles of every position, `[entries, 1, seq, half]`: one row each, shared by the heads,
    // gathered before they are widened, so that only the rows read are cast.
    let positions = B::int_reshape(positions, Shape::new([entries * seq]));
    let angles = |table: FloatTensor<B>| {
        let rows = widen(B::float_select(table, 0, positions.clone()));
        B::float_reshape(rows, Shape::new([entries, 1, seq, half]))
    };
    let (cos, sin) = (angles(cos), angles(sin));

    let x = widen(tensor);
    let part = |x: &FloatTensor<B>, from: usize, to: usize| {
        let mut slices = vec![Slice::full(); 4];
        slices[3] = Slice::from(from..to);
        B::float_slice(x.clone(), &slices)
    };
    let turning = match rotary < dim {
        true => part(&x, 0, rotary),
        false => x.clone(),
    };
    // Every channel times the cosine of its pair, plus its partner times the sine, negated for
    // the first of the pair: `[x0 cos - x1 sin, x1 cos + x0 sin]`. The tables are laid out per
    // channel, `[entries, 1, seq, rotary]`, and the partners swapped, so that the input is read
    // by three element-wise operations.
    let (cos, sin, partners) = match pairing {
        RotaryPairing::Halves => (
            B::float_cat(vec![cos.clone(), cos], 3),
            B::float_cat(vec![B::float_neg(sin.clone()), sin], 3),
            B::float_cat(
                vec![part(&turning, half, rotary), part(&turning, 0, half)],
                3,
            ),
        ),
        RotaryPairing::Interleaved => {
            let interleave = |first: FloatTensor<B>, second: FloatTensor<B>| {
                let lane =
                    |tensor| B::float_reshape(tensor, Shape::new([entries, 1, seq, half, 1]));
                let pairs = B::float_cat(vec![lane(first), lane(second)], 4);
                B::float_reshape(pairs, Shape::new([entries, 1, seq, rotary]))
            };
            let pairs = B::float_reshape(turning.clone(), Shape::new([batch, heads, seq, half, 2]));
            let swapped = B::float_flip(pairs, &[4]);
            (
                interleave(cos.clone(), cos),
                interleave(B::float_neg(sin.clone()), sin),
                B::float_reshape(swapped, Shape::new([batch, heads, seq, rotary])),
            )
        }
    };
    let turned = B::float_add(B::float_mul(turning, cos), B::float_mul(partners, sin));
    let out = match rotary < dim {
        true => B::float_cat(vec![turned, part(&x, rotary, dim)], 3),
        false => turned,
    };
    match dtype {
        DType::F32 | DType::F64 => out,
        _ => B::float_cast(out, dtype.into()),
    }
}
