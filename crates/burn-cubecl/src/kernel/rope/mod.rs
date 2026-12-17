//! The rotary position embedding, through the autotune of cubek's rotary embedding routine.

mod tune;

pub use tune::launch_tuned;

use crate::{CubeBackend, tensor::CubeTensor, tune::GroupPriority};
use burn_backend::{
    DType, TensorMetadata,
    cubecl::dtype_to_storage_type,
    ops::{RotaryPairing, rotary::rotary_encoding_default},
};
use cubecl::features::TypeUsage;
use cubek::microkernel::rope::RopePairing;
use cubek::rope::kernels::RopeCall;

/// The heads of `input` turned at the angles `cos` and `sin` hold for `positions`, in one launch:
/// the setting the autotune measured fastest for the heads; composed from tensor operations where
/// cubek's routine does not take the operands ([`routine_takes`]).
pub fn rotary_encoding(
    input: CubeTensor,
    cos: CubeTensor,
    sin: CubeTensor,
    positions: CubeTensor,
    pairing: RotaryPairing,
) -> CubeTensor {
    if !routine_takes(&input, &cos, &sin, &positions) {
        return rotary_encoding_default::<CubeBackend>(input, cos, sin, positions, pairing);
    }
    let (client, device, dtype) = (input.client.clone(), input.device.clone(), input.dtype);
    let call = RopeCall {
        client: client.clone(),
        input: input.plain(),
        cos: cos.plain(),
        sin: sin.plain(),
        positions: positions.plain(),
        pairing: match pairing {
            RotaryPairing::Halves => RopePairing::Halves,
            RotaryPairing::Interleaved => RopePairing::Interleaved,
        },
        norm: None,
    };
    let out = launch_tuned(call, &device, GroupPriority::DEFAULT);
    CubeTensor::new(client, out.handle, *out.metadata, device, dtype)
}

/// Whether cubek's rotary embedding routine takes the operands: rows of one half or single
/// precision element, which the device computes in, tables of that element and of a column at
/// least, no wider than half a row, and integer positions the device reads, one for each of the
/// input's positions.
pub(crate) fn routine_takes(
    input: &CubeTensor,
    cos: &CubeTensor,
    sin: &CubeTensor,
    positions: &CubeTensor,
) -> bool {
    let usage = |dtype: DType| {
        input
            .client
            .properties()
            .type_usage(dtype_to_storage_type(dtype))
    };
    let shapes = (input.shape(), cos.shape(), sin.shape(), positions.shape());
    let fits = match (&shapes.0[..], &shapes.1[..], &shapes.3[..]) {
        ([batch, _, seq, dim], [rows, half], [entries, length]) => {
            *rows > 0
                && *half > 0
                && 2 * half <= *dim
                && length == seq
                && (*entries == 1 || entries == batch)
                && shapes.2 == shapes.1
        }
        _ => false,
    };
    fits && matches!(input.dtype, DType::F16 | DType::BF16 | DType::F32)
        && cos.dtype == input.dtype
        && sin.dtype == input.dtype
        && matches!(
            positions.dtype,
            DType::I32 | DType::U32 | DType::I64 | DType::U64
        )
        && usage(input.dtype).is_superset(TypeUsage::Arithmetic | TypeUsage::Buffer)
        && usage(positions.dtype).is_superset(TypeUsage::Conversion | TypeUsage::Buffer)
}
