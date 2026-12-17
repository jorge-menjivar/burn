//! The RMS norm, through the autotune of cubek's RMS-norm routines.

mod tune;

pub use tune::{fastest_rms_norm_routine, launch_into_tuned, launch_tuned};

use crate::{CubeBackend, tensor::CubeTensor, tune::GroupPriority};
use burn_backend::{DType, cubecl::dtype_to_storage_type, ops::norm::rms_norm_default};
use cubecl::features::TypeUsage;
use cubek::rms_norm::kernels::RmsNormCall;

/// `input / sqrt(mean(input², last) + epsilon) · gamma` in one launch, the routine the autotune
/// measured fastest for the input's rows; composed from tensor operations where cubek's routines
/// do not take the operands ([`routines_take`]).
pub fn rms_norm(input: CubeTensor, gamma: CubeTensor, epsilon: f64) -> CubeTensor {
    if !routines_take(&input, &gamma) {
        return rms_norm_default::<CubeBackend>(input, gamma, epsilon);
    }
    let (client, device, dtype) = (input.client.clone(), input.device.clone(), input.dtype);
    let call = RmsNormCall {
        client: client.clone(),
        input: input.plain(),
        weight: gamma.plain(),
        epsilon: epsilon as f32,
    };
    let out = launch_tuned(call, &device, GroupPriority::DEFAULT);
    CubeTensor::new(client, out.handle, *out.metadata, device, dtype)
}

/// Whether cubek's RMS-norm routines take `input` and `gamma`: one half or single precision
/// element, which the device computes in, and a last dimension of at least one element.
pub(crate) fn routines_take(input: &CubeTensor, gamma: &CubeTensor) -> bool {
    let element = dtype_to_storage_type(input.dtype);
    matches!(input.dtype, DType::F16 | DType::BF16 | DType::F32)
        && gamma.dtype == input.dtype
        && input.meta.shape().last().is_some_and(|&dim| dim > 0)
        && input
            .client
            .properties()
            .type_usage(element)
            .is_superset(TypeUsage::Arithmetic | TypeUsage::Buffer)
}
