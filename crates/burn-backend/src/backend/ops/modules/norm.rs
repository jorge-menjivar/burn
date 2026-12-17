use alloc::vec::Vec;
use burn_std::{DType, FloatDType, Shape};

use crate::{Backend, TensorMetadata, tensor::FloatTensor};

/// [rms_norm](crate::ops::ModuleOps::rms_norm) composed from tensor operations: the root mean
/// square in `f32` (in `f64` for an `f64` input), cast to the input's dtype, divides the input, and
/// the quotient is scaled by `gamma`.
pub fn rms_norm_default<B: Backend>(
    tensor: FloatTensor<B>,
    gamma: FloatTensor<B>,
    epsilon: f64,
) -> FloatTensor<B> {
    let shape = tensor.shape();
    let rank = shape.num_dims();
    let last_dim = rank - 1;
    let d_model = shape[last_dim];
    let dtype = tensor.dtype();
    // A half-precision input is squared and summed in `f32`.
    let widen = !matches!(dtype, DType::F32 | DType::F64);

    let squared = match widen {
        true => B::float_cast(tensor.clone(), FloatDType::F32),
        false => tensor.clone(),
    };
    let mean = B::float_mean_dim(B::float_mul(squared.clone(), squared), last_dim);
    let rms = B::float_sqrt(B::float_add_scalar(mean, epsilon.into()));
    let rms = match widen {
        true => B::float_cast(rms, dtype.into()),
        false => rms,
    };
    let normalized = B::float_div(tensor, rms);

    let broadcast_dims: Vec<usize> = (0..rank)
        .map(|i| if i == last_dim { d_model } else { 1 })
        .collect();
    B::float_mul(
        normalized,
        B::float_reshape(gamma, Shape::from(broadcast_dims)),
    )
}
