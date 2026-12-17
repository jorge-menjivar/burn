//! The rotary embedding autotune: the cube routine's settings, raced per key, over its default as
//! the floor.
//!
//! The autotune is not bounded: the rotation reads the projection the step just wrote, so a caller
//! meets it warm, and a round read cold would time a kernel nobody runs.

use crate::tune::{
    Arithmetic, Autotune, CandidateIdentity, CandidatePriority, GroupPriority, Identity, Predictor,
    TuneCandidate,
};
use cubecl::client::Client;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::std::tensor::TensorHandle;
use cubecl::tune::{AutotuneOutput, LocalTuner, TunableSet, local_tuner};
use cubecl::{CubeTuneId, Device};
use cubek::rope::kernels::{
    CubeRopeRoutine, RopeBlueprint, RopeCall, RopeKey, RopeRoutine, RopeRoutineCandidate,
    RopeRoutinePrepared, RopeRoutineProblem, RopeTensors,
};
use cubek::std::Hardware;
use cubek::std::routine::Routine;
use std::sync::Arc;

/// What an autotune's candidates run on: the call, and the output every one of them writes into,
/// allocated once before the race.
#[derive(Clone)]
struct RopeRace {
    pub call: RopeCall,
    pub out: TensorHandle,
}

/// What an autotune's candidate hands back: the turned heads, and the client they live on, which
/// the autotune checks read two candidates' outputs through.
#[derive(Clone)]
struct RopeOutput {
    /// Read only by the autotune checks.
    #[cfg_attr(not(feature = "autotune-checks"), allow(dead_code))]
    pub client: Client,
    pub handle: TensorHandle,
}

impl AutotuneOutput for RopeOutput {
    #[cfg(feature = "autotune-checks")]
    fn check_equivalence(&self, other: Self) -> Result<(), String> {
        crate::tune::check_equivalent(&self.client, self.handle.clone(), other.handle)
    }
}

/// What a candidate of the autotune is identified by: the candidate itself, or the floor by name.
type RopeIdentity = CandidateIdentity<RopeRoutineCandidate<CubeRopeRoutine>>;

/// The autotune's candidates, as the tuner holds them.
type RopeTunables = Arc<TunableSet<RopeKey, RopeRace, RopeOutput, RopeIdentity>>;

static TUNER: LocalTuner<RopeKey, CubeTuneId> = local_tuner!("rope");

/// The rotation of `call` through the autotune, its candidates grouped at priority `tile` on
/// `device`.
///
/// # Guarantees
///
/// - The output is allocated once, before the race: every candidate of a round writes into it,
///   and so does the winner's run on the call.
/// - Heads with no elements are not tuned: the floor hands back an empty output of the input's
///   shape.
///
/// # Panics
///
/// Where cubek's routine declines the call whatever the device: rows that are not floats, or
/// tables and positions that do not fit them, which
/// [`routine_takes`](super::routine_takes) rules out.
pub fn launch_tuned(call: RopeCall, device: &Device, tile: GroupPriority) -> TensorHandle {
    // Nothing to turn is nothing to tune: an empty input shares the key of a single head, and a
    // round measured on it would time no launch and keep a winner for the decode bucket.
    if call.input.binding().shape.contains(&0) {
        let hw = Hardware::from_client(&call.client);
        return RopeRoutineCandidate::floor(&hw)
            .launch(&call)
            .unwrap_or_else(|why| panic!("no rotary embedding serves these heads: {why}"));
    }
    let client = call.client.clone();
    let out = RopeTensors::allocate_out(&client, &call)
        .unwrap_or_else(|why| panic!("no rotary embedding serves these heads: {why}"));
    // Keyed by the device: the set is built from what this device supports.
    let id = CubeTuneId::new(&client, device);
    let tunables = tunables(&id, &client, tile);
    TUNER
        .execute(&id, &client, tunables, RopeRace { call, out })
        .handle
}

/// The autotune for the device `id` names, built on first touch, its candidates grouped at
/// priority `tile`. The one place it is built: a tuner caches a set per initializer *type*, so a
/// second `init` site would build a second set.
fn tunables(id: &CubeTuneId, client: &Client, tile: GroupPriority) -> RopeTunables {
    let predictor = Predictor::on_device(client);
    TUNER.init(id, move || candidates(predictor.clone(), tile))
}

/// The routine's candidates on `predictor`'s device, identified by their setting, over its
/// default as the floor.
fn candidates(
    predictor: Predictor,
    priority: GroupPriority,
) -> TunableSet<RopeKey, RopeRace, RopeOutput, RopeIdentity> {
    let mut autotune =
        Autotune::<RopeKey, RopeRace, RopeOutput, RopeIdentity>::new(|race: &RopeRace| {
            RopeKey::from(&race.call)
        });
    let tile = autotune.group("tile", priority);
    let floor = RopeTuneCandidate::floor(&predictor);
    autotune
        .identified(
            &tile,
            RopeTuneCandidate::list(CubeRopeRoutine, &predictor),
            |raced| RopeIdentity::Routine(raced.candidate.clone()),
            RopeTuneCandidate::run,
        )
        // The default, which runs everywhere: taking `tile` out of the autotune stops the family
        // being measured, not being served.
        .floor(RopeIdentity::named(
            "cube-rope-floor",
            move |race: RopeRace| floor.run(race),
        ))
        .finish()
}

/// One setting of a rotary embedding routine, as the autotune races it, on the device it was
/// listed for.
///
/// Its priority is how far its routine's estimate, timed at the device's peaks, sits above the
/// rotation's own roofline ([`Predictor::predict_priority`]).
#[derive(Clone)]
struct RopeTuneCandidate<R: Routine> {
    candidate: RopeRoutineCandidate<R>,
    predictor: Predictor,
}

impl RopeTuneCandidate<CubeRopeRoutine> {
    /// The cube routine at its default: the autotune's floor.
    fn floor(predictor: &Predictor) -> Self {
        Self {
            candidate: RopeRoutineCandidate::floor(predictor.hardware()),
            predictor: predictor.clone(),
        }
    }
}

impl<R: Routine + Copy> RopeTuneCandidate<R> {
    /// Every setting `routine` lists on `predictor`'s device, its default first.
    fn list(routine: R, predictor: &Predictor) -> Vec<Self> {
        RopeRoutineCandidate::list(routine, predictor.hardware())
            .into_iter()
            .map(|candidate| Self {
                candidate,
                predictor: predictor.clone(),
            })
            .collect()
    }
}

impl<R, M> RopeTuneCandidate<R>
where
    R: RopeRoutine<M> + Routine<Microkernel = M, Blueprint = RopeBlueprint<M>>,
{
    /// The rotation of `race`'s call at this candidate's setting, written into the race's output.
    fn run(&self, race: RopeRace) -> Result<RopeOutput, String> {
        let RopeRace { call, out } = race;
        self.candidate
            .launch_contiguous(&call, out)
            .map(|handle| RopeOutput {
                client: call.client.clone(),
                handle,
            })
            .map_err(|error| error.to_string())
    }
}

impl<R, M: PartialEq> TuneCandidate for RopeTuneCandidate<R>
where
    R: RopeRoutine<M>
        + Routine<Problem = RopeRoutineProblem, Microkernel = M, Blueprint = RopeBlueprint<M>>,
{
    type Strategy = R::Settings;
    type Key = RopeKey;
    type Blueprint = RopeRoutinePrepared<M>;

    fn strategy(&self) -> &R::Settings {
        self.candidate.settings()
    }

    /// The routine's estimate at this setting, timed at the device's peaks, against the
    /// rotation's roofline, the arithmetic counted in `f32`, which the rotation computes in.
    fn priority(&self, key: &RopeKey) -> CandidatePriority {
        self.predictor.predict_priority::<R>(
            &RopeRoutineProblem::from(key),
            self.candidate.settings(),
            Arithmetic::plain(ElemType::Float(FloatKind::F32)),
        )
    }

    fn blueprint(&self, key: &RopeKey) -> Option<RopeRoutinePrepared<M>> {
        self.candidate.prepared(key)
    }
}
