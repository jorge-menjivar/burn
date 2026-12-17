//! The many-rows autotune's staged unit candidates: cubek's multi-level unit routines, whose
//! cubes stage both operands in shared memory and whose units each multiply a register tile out
//! of the stage ([`MultiLevelStrategy::SimpleUnit`], [`MultiLevelStrategy::DoubleUnit`]).
//!
//! Where a device offers no matrix instruction the tile-DSL routines leave a many-rows product
//! one candidate family, [`UnitRegistersMatmulRoutine`](cubek::matmul::kernels::UnitRegistersMatmulRoutine),
//! whose units read both operands straight from global memory: every value of the rhs is fetched
//! once per block of rows instead of once per stage. On an RDNA2 GPU under Vulkan (BC-250, RADV)
//! that runs a prefill's projections three to six times slower than these staged routines did
//! before the tile-DSL routines replaced them in the autotune.

use super::base::{MatmulProduct, MatmulTunable, RoutineIdentity};
use crate::tune::CandidateIdentity;
use cubecl::tune::Tunable;
use cubek::matmul::definition::{MatmulElems, MatmulGlobalElems};
use cubek::matmul::kernels::plan::{MatmulCall, MatmulCallInput};
use cubek::matmul::kernels::tensor::StoredRead;
use cubek::matmul::multi_level::Strategy as MultiLevelStrategy;
use cubek::matmul::multi_level::routines::TileSizeSelection;
use cubek::matmul::multi_level::routines::batch::double_unit::DoubleUnitSelectionArgs;
use cubek::matmul::multi_level::routines::batch::simple_unit::SimpleUnitSelectionArgs;
use cubek::matmul::routine::BlueprintStrategy;
use cubek::matmul::strategy::Strategy;
use cubek::std::InputBinding;

/// Both staged unit routines at both tile sizes, as the autotune before the tile-DSL routines
/// raced them.
pub(super) fn candidates() -> Vec<MatmulTunable> {
    [TileSizeSelection::MaxTileSize, TileSizeSelection::MinTileSize]
        .into_iter()
        .flat_map(|tile_size| {
            [
                MultiLevelStrategy::SimpleUnit(BlueprintStrategy::Inferred(
                    SimpleUnitSelectionArgs { tile_size },
                )),
                MultiLevelStrategy::DoubleUnit(BlueprintStrategy::Inferred(
                    DoubleUnitSelectionArgs { tile_size },
                )),
            ]
        })
        .map(candidate)
        .collect()
}

/// `strategy` as a candidate, named by it: float products only, written into the call's
/// destination.
fn candidate(strategy: MultiLevelStrategy) -> MatmulTunable {
    let identity: RoutineIdentity = CandidateIdentity::Named(strategy.to_string());
    let strategy = Strategy::MultiLevel(strategy);
    Tunable::identified(identity, move |call: MatmulCall| {
        let call = call.with_destination();
        let (lhs, rhs) = (float_input(&call.lhs)?, float_input(&call.rhs)?);
        let out = call
            .destination
            .clone()
            .expect("a call with its destination has one");
        let mut dtypes = MatmulElems::from_globals(&MatmulGlobalElems {
            lhs: call.lhs.tensor.values().elem,
            rhs: call.rhs.tensor.values().elem,
            out: out.dtype,
        });
        cubek::matmul::launch::launch_ref(
            &strategy,
            &call.client,
            lhs,
            rhs,
            out.clone().binding(),
            &mut dtypes,
        )
        .map_err(|err| format!("{err:?}"))?;
        Ok::<_, String>(MatmulProduct {
            client: call.client.clone(),
            handle: out,
        })
    })
}

/// `input` bound as its caller states it, where it holds float values; a packed input is declined,
/// since these routines read none.
fn float_input(input: &MatmulCallInput) -> Result<InputBinding, String> {
    if input.tensor.read() != StoredRead::Float {
        return Err("the staged unit routines read float operands only".into());
    }
    let values = input.tensor.values();
    Ok(InputBinding::Normal(
        values.bound_as(input.meta.clone()),
        values.elem,
    ))
}
