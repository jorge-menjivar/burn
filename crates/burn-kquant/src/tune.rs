//! The autotune of cubek's product by k-quant blocks: every setting of its cube routine, raced per
//! key, the floor among them.

use cubecl::std::tensor::TensorHandle;
use cubecl::tune::{AutotuneOutput, LocalTuner, Tunable, TunableSet, local_tuner};
use cubecl::{CubeTuneId, Device};
use cubek::kquant::kernels::{
    CubeKQuantMatmulRoutine, KQuantMatmulCall, KQuantMatmulKey, KQuantMatmulRoutineCandidate,
    KQuantMatmulTensors,
};
use cubek::std::Hardware;

/// What the candidates run on: the call, and the output every one of them writes into, allocated
/// once before the race.
#[derive(Clone)]
struct Race {
    call: KQuantMatmulCall,
    out: TensorHandle,
}

/// What a candidate hands back: the product.
#[derive(Clone)]
struct Product(TensorHandle);

impl AutotuneOutput for Product {}

static TUNER: LocalTuner<KQuantMatmulKey, CubeTuneId> = local_tuner!("kquant-matmul");

/// The product of `call` through the autotune, on `device`.
///
/// # Panics
///
/// Where cubek's routine does not take the operands
/// ([`KQuantMatmulTensors::problem_of`]), which the caller rules out.
pub(crate) fn launch_tuned(call: KQuantMatmulCall, device: &Device) -> TensorHandle {
    let client = call.client.clone();
    let out = KQuantMatmulTensors::allocate_out(&client, &call)
        .unwrap_or_else(|why| panic!("no k-quant product serves these operands: {why}"));
    // Keyed by the device: the set is built from what this device supports.
    let id = CubeTuneId::new(&client, device);
    let hw = Hardware::from_client(&client);
    let tunables = TUNER.init(&id, move || candidates(&hw));
    TUNER.execute(&id, &client, tunables, Race { call, out }).0
}

/// Every setting of the cube routine on `hw`, identified by its name.
fn candidates(hw: &Hardware) -> TunableSet<KQuantMatmulKey, Race, Product> {
    let set = TunableSet::new_cloning_inputs(|race: &Race| KQuantMatmulKey::from(&race.call));
    KQuantMatmulRoutineCandidate::list(CubeKQuantMatmulRoutine, hw)
        .into_iter()
        .fold(set, |set, candidate| {
            let name = candidate.to_string();
            set.with(Tunable::new(&name, move |race: Race| {
                candidate
                    .launch_contiguous(&race.call, race.out)
                    .map(Product)
                    .map_err(|why| why.to_string())
            }))
        })
}
