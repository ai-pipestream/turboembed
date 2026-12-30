//! A device that stops answering and comes back, as the health answers
//! tell it: servers on the CPU backend with a forward pass that fails on
//! demand.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use tokio_stream::StreamExt as _;
use tonic::transport::Channel;
use tonic::{Code, Status};
use turbo::backend::{
    refuse, turbo_backend, turbo_backend_embed_rows, turbo_backend_run, turbo_backend_session_desc,
    turbo_backend_tuning,
};
use turbo::{status, turbo_error};

use super::*;
use crate::config::{DEFAULT_MAX_MESSAGE_BYTES as MAX, Device, ModelConfig};
use crate::probes;
#[cfg(feature = "full")]
use crate::progressive::busy_step_tests as pipeline;
use crate::proto::grpc_inference_service_client::GrpcInferenceServiceClient;
use crate::proto::health::HealthCheckRequest;
use crate::proto::health::health_check_response::ServingStatus;
use crate::proto::health::health_client::HealthClient;
use crate::proto::model_infer_request::InferInputTensor;
use crate::proto::{InferTensorContents, ModelInferRequest, ModelReadyRequest, ServerReadyRequest};
use crate::state::warm::{IDLE, PASSES};
use crate::{Serve, Server};

const TINY: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../testdata/tiny-bert-bundle");
/// How long a test waits for something that must happen.
const PATIENCE: Duration = Duration::from_secs(120);

/// Whether the device of test `N` answers no forward pass now.
static GONE: [AtomicBool; 8] = [const { AtomicBool::new(false) }; 8];
/// The device of the test about one that takes long to fail, and how long.
const SLOW: usize = 4;
const LONG: Duration = Duration::from_millis(50);
/// The device of the test about calls that fail before their pass: gone, it
/// takes no rows and makes no session either.
const EARLY: usize = 6;
/// How often it refused rows, and to make a session.
static REFUSED: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];

unsafe extern "C" fn run<const N: usize>(
    session: *mut c_void,
    out: *mut turbo_backend_run,
    err: *mut turbo_error,
) -> i32 {
    if GONE[N].load(Ordering::SeqCst) {
        if N == SLOW {
            std::thread::sleep(LONG);
        }
        return unsafe { refuse(err, status::RUNTIME, "the device does not answer") };
    }
    let cpu = turbo::cpu::BACKEND.session_run.expect("the CPU backend runs a session");
    unsafe { cpu(session, out, err) }
}

unsafe extern "C" fn write<const N: usize>(
    session: *mut c_void,
    rows: *const turbo_backend_embed_rows,
    err: *mut turbo_error,
) -> i32 {
    if N == EARLY && GONE[N].load(Ordering::SeqCst) {
        REFUSED[0].fetch_add(1, Ordering::SeqCst);
        return unsafe { refuse(err, status::RUNTIME, "the device takes no rows") };
    }
    let cpu = turbo::cpu::BACKEND.embed_write.expect("the CPU backend takes rows");
    unsafe { cpu(session, rows, err) }
}

unsafe extern "C" fn open<const N: usize>(
    model: *mut c_void,
    desc: *const turbo_backend_session_desc,
    tuning: *mut turbo_backend_tuning,
    compute_dtype: *mut u32,
    out: *mut *mut c_void,
    err: *mut turbo_error,
) -> i32 {
    if N == EARLY && GONE[N].load(Ordering::SeqCst) {
        REFUSED[1].fetch_add(1, Ordering::SeqCst);
        return unsafe { refuse(err, status::RUNTIME, "the device makes no session") };
    }
    let cpu = turbo::cpu::BACKEND.session_open.expect("the CPU backend makes sessions");
    unsafe { cpu(model, desc, tuning, compute_dtype, out, err) }
}

trait Frail {
    const BACKEND: &'static turbo_backend;
}

struct Device0<const N: usize>;

impl<const N: usize> Frail for Device0<N> {
    const BACKEND: &'static turbo_backend = &turbo_backend {
        session_open: Some(open::<N>),
        embed_write: Some(write::<N>),
        session_run: Some(run::<N>),
        ..turbo::cpu::BACKEND
    };
}

fn model(name: &str, bundle: &str, sessions: u32) -> ModelConfig {
    ModelConfig {
        name: Some(name.into()),
        bundle: bundle.into(),
        device: Device::Index(0),
        precision: turbo::TURBO_PRECISION_MODEL,
        max_batch: 0,
        max_seq: 0,
        sessions,
    }
}

/// A server of `models` on the device of test `N`. It makes no rounds: the
/// test asks by itself, when it means to.
async fn serve<const N: usize>(models: Vec<ModelConfig>) -> Server {
    let server = Server::start("127.0.0.1:0".parse().unwrap(), models, MAX, Serve::default()).await.unwrap();
    let runtime = unsafe { crate::api::Runtime::with_test_backends(&[<Device0<N> as Frail>::BACKEND]) }.unwrap();
    assert!(server.state.runtime.set(runtime).is_ok(), "nothing made the runtime before the test");
    server.load().await.unwrap();
    server.rounds.abort();
    server
}

async fn channel(server: &Server) -> Channel {
    Channel::from_shared(format!("http://{}", server.local_addr())).unwrap().connect().await.unwrap()
}

/// One embedding call to `name`.
async fn call(channel: &Channel, name: &str) -> Result<(), Status> {
    let texts = InferInputTensor {
        name: "texts".into(),
        datatype: "BYTES".into(),
        shape: vec![1],
        contents: Some(InferTensorContents { bytes_contents: vec![b"one short text".to_vec()], ..Default::default() }),
        ..Default::default()
    };
    let req = ModelInferRequest { model_name: name.into(), inputs: vec![texts], ..Default::default() };
    GrpcInferenceServiceClient::new(channel.clone()).model_infer(req).await.map(drop)
}

/// What every health answer about `name` says, all of them the same:
/// `ModelReady`, the health service and `/readyz`; about the server when
/// `name` is empty.
async fn ready(server: &Server, channel: &Channel, name: &str) -> bool {
    let mut kserve = GrpcInferenceServiceClient::new(channel.clone());
    let query = (!name.is_empty()).then(|| format!("model={name}"));
    let probe = probes::check(&server.state, probes::READYZ, query.as_deref()).unwrap().status;
    let ready = match name {
        "" => kserve.server_ready(ServerReadyRequest {}).await.unwrap().into_inner().ready,
        name => {
            let req = ModelReadyRequest { name: name.into(), ..Default::default() };
            kserve.model_ready(req).await.unwrap().into_inner().ready
        }
    };
    let check = HealthCheckRequest { service: name.into() };
    let health = HealthClient::new(channel.clone()).check(check).await.unwrap().into_inner().status();
    let expected = if ready { (ServingStatus::Serving, 200) } else { (ServingStatus::NotServing, 503) };
    assert_eq!((health, probe), expected, "the health answers about {name:?} differ");
    ready
}

/// Returns once the model `name` is up, or down, by another thread's asking.
async fn wait_until(server: &Server, name: &str, up: bool) {
    let (served, _) = server.state.peek(name).unwrap();
    let until = Instant::now() + PATIENCE;
    while served.is_up() != up {
        assert!(Instant::now() < until, "{name:?} never came to be up: {up}");
        tokio::time::sleep(Duration::from_millis(1)).await;
    }
}

/// Leaves a model that is down alone for `time` from now on.
fn rest(served: &Served, time: Duration) {
    *served.standing.rest().unwrap() = Some(Instant::now() + time);
}

/// Returns once another thread asks this model and waits for a session that
/// a call has.
fn wait_for_ask(served: &Served) {
    let pool = || {
        #[cfg(feature = "full")]
        if let Some(lanes) = served.package_lanes.get() {
            return lanes.pool();
        }
        &served.loaded.get().unwrap().pool
    };
    let until = Instant::now() + PATIENCE;
    while !pool().own_waits() {
        assert!(Instant::now() < until, "no pass ever began");
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// Asks a model on a device that is gone while a call has its session,
/// `held`: the wait for the session adds nothing to the rest after the pass.
fn rests_for_its_pass_alone<H>(server: &Server, served: &Served, held: H) {
    let released = std::thread::scope(|scope| {
        scope.spawn(|| server.state.ask(served));
        wait_for_ask(served);
        std::thread::sleep(REST * LONG);
        let released = Instant::now();
        drop(held);
        released
    });
    let (until, ended) = (served.standing.rest().unwrap().expect("the pass failed"), Instant::now());
    assert!(until <= ended + REST * (ended - released), "{:?} after {:?}", until - ended, ended - released);
}

/// Asks a model that runs while a call has its session, `held`, and fails on
/// it: the own pass that succeeds afterwards does not settle that.
fn keeps_what_a_call_finds_meanwhile<H>(server: &Server, served: &Served, held: H) {
    std::thread::scope(|scope| {
        scope.spawn(|| server.state.ask(served));
        wait_for_ask(served);
        served.series().unwrap().encoder_ran(false);
        drop(held);
    });
    assert!(served.is_up() && served.is_in_doubt(), "the call's failure is forgotten");
}

/// A round's part for `name`, on this thread, any rest over: how many
/// passes it made.
fn ask(server: &Server, name: &str) -> usize {
    let (served, _) = server.state.peek(name).unwrap();
    *served.standing.rest().unwrap() = None;
    let before = PASSES.with(|p| p.get());
    if served.is_in_doubt() {
        server.state.ask(&served);
    }
    PASSES.with(|p| p.get()) - before
}

/// One failed pass is its own call's error and changes no health answer.
/// A pass of the server's own settles the doubt it leaves, and none is
/// made when the next call has settled it already.
#[tokio::test]
async fn one_failed_pass_changes_no_health_answer() {
    let server = serve::<0>(vec![model("m", TINY, 2)]).await;
    let channel = channel(&server).await;
    assert_eq!(ask(&server, "m"), 0, "a model no call has run is not in doubt");
    call(&channel, "m").await.unwrap();
    assert_eq!(ask(&server, "m"), 0, "nor one whose last pass succeeded");

    GONE[0].store(true, Ordering::SeqCst);
    let failed = call(&channel, "m").await.unwrap_err();
    GONE[0].store(false, Ordering::SeqCst);
    assert_eq!(failed.code(), Code::Internal, "{failed:?}");
    assert!(ready(&server, &channel, "m").await && ready(&server, &channel, "").await);
    assert_eq!(ask(&server, "m"), 2, "each session passes once");
    assert_eq!(IDLE.get(), 1, "no call can have the session a pass runs on");
    assert!(ready(&server, &channel, "m").await && ready(&server, &channel, "").await);
    assert_eq!(ask(&server, "m"), 0, "the doubt is settled");

    GONE[0].store(true, Ordering::SeqCst);
    call(&channel, "m").await.unwrap_err();
    GONE[0].store(false, Ordering::SeqCst);
    call(&channel, "m").await.unwrap();
    assert_eq!(ask(&server, "m"), 0, "the next call settled it");
    // The server's own passes are in no series of the model.
    let scrape = server.metrics();
    for line in [
        "turbo_kserve_model_run_failures_total{model=\"m\"} 2",
        "turbo_kserve_model_device_seconds_count{model=\"m\"} 4",
        "turbo_kserve_model_session_hold_seconds_count{model=\"m\"} 4",
    ] {
        assert!(scrape.lines().any(|l| l == line), "no {line} in\n{scrape}");
    }
    server.stop().await;
}

/// While the device of a model does not answer, the health answers about
/// it and about the server say so, those about another model do not, and
/// its calls fail with the device's own error. The first own pass after
/// the device is back turns them all.
#[tokio::test]
async fn a_model_is_down_until_its_device_answers_again() {
    let server = serve::<1>(vec![model("m", TINY, 1), model("other", TINY, 1)]).await;
    let channel = channel(&server).await;
    let mut health = HealthClient::new(channel.clone());
    let mut watch_all = health.watch(HealthCheckRequest::default()).await.unwrap().into_inner();
    let mut watch_m = health.watch(HealthCheckRequest { service: "m".into() }).await.unwrap().into_inner();
    let mut told = async || {
        let next = tokio::time::timeout(PATIENCE, async { (watch_all.next().await, watch_m.next().await) }).await;
        let (all, m) = next.expect("both watches tell each change");
        (all.unwrap().unwrap().status(), m.unwrap().unwrap().status())
    };
    assert_eq!(told().await, (ServingStatus::Serving, ServingStatus::Serving));

    GONE[1].store(true, Ordering::SeqCst);
    call(&channel, "m").await.unwrap_err();
    ask(&server, "m");
    assert_eq!(told().await, (ServingStatus::NotServing, ServingStatus::NotServing));
    assert!(!ready(&server, &channel, "m").await && !ready(&server, &channel, "").await);
    assert!(ready(&server, &channel, "other").await, "no call to it has failed");
    let failed = call(&channel, "m").await.unwrap_err();
    assert!(failed.message().contains("the device does not answer"), "{failed:?}");
    ask(&server, "m");
    assert!(!ready(&server, &channel, "m").await, "asked again, it still fails");

    GONE[1].store(false, Ordering::SeqCst);
    call(&channel, "m").await.unwrap();
    assert_eq!(ask(&server, "m"), 1, "a model that is down is asked though its last call succeeded");
    assert_eq!(told().await, (ServingStatus::Serving, ServingStatus::Serving));
    assert!(ready(&server, &channel, "m").await && ready(&server, &channel, "").await);
    assert_eq!(ask(&server, "m"), 0);
    server.stop().await;
}

/// A model whose own pass took long to fail is left alone for several times
/// as long, or its device would have little time for other models. A call
/// that succeeds ends that rest, and one that fails does not.
#[tokio::test]
async fn a_model_that_took_long_to_fail_rests() {
    let server = serve::<SLOW>(vec![model("m", TINY, 1)]).await;
    let channel = channel(&server).await;
    let (served, _) = server.state.peek("m").unwrap();
    GONE[SLOW].store(true, Ordering::SeqCst);
    call(&channel, "m").await.unwrap_err();
    let asked = Instant::now();
    ask(&server, "m");
    let until = served.standing.rest().unwrap().expect("the pass failed");
    assert!(served.is_down() && until >= asked + LONG + REST * LONG, "{:?}", until - asked);

    rest(&served, PATIENCE);
    assert!(!served.is_in_doubt());
    call(&channel, "m").await.unwrap_err();
    assert!(!served.is_in_doubt(), "the device still fails");
    rest(&served, Duration::ZERO);
    assert!(served.is_in_doubt(), "the rest is over");
    rests_for_its_pass_alone(&server, &served, server.hold("m").unwrap());

    rest(&served, PATIENCE);
    GONE[SLOW].store(false, Ordering::SeqCst);
    call(&channel, "m").await.unwrap();
    assert!(served.is_in_doubt(), "a call got through");
    assert_eq!(ask(&server, "m"), 1);
    assert!(served.is_up() && !served.is_in_doubt() && served.standing.rest().unwrap().is_none());
    server.stop().await;
}

/// The rounds find a model that went down and one that is back, with no
/// call to it in between, and end once the server is gone.
#[tokio::test]
async fn rounds_ask_the_models_in_doubt() {
    let server = serve::<2>(vec![model("m", TINY, 1)]).await;
    let channel = channel(&server).await;
    let rounds = tokio::spawn(rounds(Arc::downgrade(&server.state), Duration::from_millis(1)));
    for _ in 0..3 {
        GONE[2].store(true, Ordering::SeqCst);
        call(&channel, "m").await.unwrap_err();
        wait_until(&server, "m", false).await;
        assert!(!ready(&server, &channel, "").await);
        GONE[2].store(false, Ordering::SeqCst);
        wait_until(&server, "m", true).await;
        assert!(ready(&server, &channel, "").await);
    }
    assert!(!rounds.is_finished());
    server.stop().await;
    tokio::time::timeout(PATIENCE, rounds).await.expect("no server, no rounds").unwrap();
}

/// A server makes rounds from its start to its stop. A model it has not
/// loaded yet is neither up nor in doubt.
#[tokio::test]
async fn a_started_server_makes_rounds() {
    let models = vec![model("m", TINY, 1)];
    let server = Server::start("127.0.0.1:0".parse().unwrap(), models, MAX, Serve::default()).await.unwrap();
    let rounds = server.rounds.abort_handle();
    let listed = server.state.listing();
    assert!(!listed[0].is_up() && !listed[0].is_in_doubt());
    let probe = probes::check(&server.state, probes::READYZ, Some("model=m")).unwrap();
    assert_eq!(probe.status, 503);
    tokio::time::sleep(Duration::from_millis(20)).await;
    assert!(!rounds.is_finished());
    server.stop().await;
    assert!(rounds.is_finished());
}

/// A device that takes long to fail holds up one model's rounds: a round
/// that finds it still being asked passes it by. What a call finds while
/// the model is asked is for the next round.
#[tokio::test]
async fn a_model_being_asked_is_not_asked_a_second_time() {
    let server = serve::<3>(vec![model("m", TINY, 1)]).await;
    let (served, loaded) = server.state.peek("m").unwrap();
    let loaded = loaded.unwrap();
    loaded.series.encoder_ran(false);
    let held = server.hold("m").unwrap();
    std::thread::scope(|scope| {
        let first = scope.spawn(|| server.state.ask(&served));
        wait_for_ask(&served);
        let until = Instant::now() + PATIENCE;
        let second = scope.spawn(|| server.state.ask(&served));
        while !second.is_finished() && Instant::now() < until {
            std::thread::sleep(Duration::from_millis(1));
        }
        let (passed_by, waits) = (second.is_finished(), !first.is_finished());
        loaded.series.encoder_ran(true);
        drop(held);
        assert!(waits, "the first pass waits for the session a call has");
        assert!(passed_by, "the second waited for the first");
    });
    assert!(served.is_up() && !served.is_in_doubt());
    assert_eq!(loaded.idle_len(), 1, "the session is back in its pool");
    keeps_what_a_call_finds_meanwhile(&server, &served, server.hold("m").unwrap());
    server.stop().await;
}

/// A device that is gone can fail a call before its forward pass starts, as
/// it takes the call's rows or makes the session larger for a pipeline step.
/// With no other call the health answers follow it as well.
#[cfg(feature = "full")]
#[tokio::test]
async fn calls_that_get_to_no_pass_show_a_model_that_is_down() {
    let grows = ModelConfig { max_batch: 4, ..model("grows", TINY, 1) };
    let server = serve::<EARLY>(vec![model("m", TINY, 1), grows]).await;
    let channel = channel(&server).await;
    let answered = async |name: &str| match name {
        "m" => call(&channel, name).await.is_ok(),
        _ => {
            let mut request = pipeline::request(&["turbo:subwords"], "turbo:subword-vectors");
            request.model = name.into();
            pipeline::call(server.local_addr(), request).await.0.is_empty()
        }
    };
    for (name, refused) in [("m", [2, 0]), ("grows", [0, 2])] {
        let (served, _) = server.state.peek(name).unwrap();
        REFUSED.iter().for_each(|n| n.store(0, Ordering::SeqCst));
        GONE[EARLY].store(true, Ordering::SeqCst);
        assert!(!answered(name).await && !answered(name).await, "{name}");
        assert_eq!(REFUSED.each_ref().map(|n| n.load(Ordering::SeqCst)), refused, "{name}: rows, sessions");
        assert!(ready(&server, &channel, name).await && served.is_in_doubt(), "{name}: the calls' own failures");
        ask(&server, name);
        assert!(!ready(&server, &channel, name).await && !ready(&server, &channel, "").await, "{name} is down");

        rest(&served, PATIENCE);
        GONE[EARLY].store(false, Ordering::SeqCst);
        assert!(answered(name).await, "{name}");
        assert!(served.is_in_doubt(), "{name}: a call got through");
        assert_eq!(ask(&server, name), 1);
        assert!(ready(&server, &channel, name).await && ready(&server, &channel, "").await, "{name} is up again");
    }
    server.stop().await;
}

/// A pipeline step makes its pass inside the analysis library, on a session
/// the server lends it. With no other call the health answers follow the
/// device all the same.
#[cfg(feature = "full")]
#[tokio::test]
async fn pipeline_calls_alone_show_a_model_that_is_down() {
    let server = serve::<5>(vec![model("m", TINY, 1)]).await;
    let channel = channel(&server).await;
    let (served, _) = server.state.peek("m").unwrap();
    let failed = async || {
        let mut request = pipeline::request(&["turbo:subwords"], "turbo:sentence-vectors");
        request.model = "m".into();
        let (failed, _) = pipeline::call(server.local_addr(), request).await;
        failed.into_iter().map(|step| step.step_id).collect::<Vec<_>>()
    };
    GONE[5].store(true, Ordering::SeqCst);
    assert_eq!(failed().await, ["turbo:sentence-vectors"]);
    assert!(ready(&server, &channel, "m").await && served.is_in_doubt(), "one failed pass");
    ask(&server, "m");
    assert!(!ready(&server, &channel, "m").await && !ready(&server, &channel, "").await);

    rest(&served, PATIENCE);
    GONE[5].store(false, Ordering::SeqCst);
    assert_eq!(failed().await, [""; 0]);
    assert!(served.is_in_doubt(), "a call got through");
    assert_eq!(ask(&server, "m"), 1);
    assert!(ready(&server, &channel, "m").await && ready(&server, &channel, "").await);
    server.stop().await;
}

/// A package's encoder sessions stand behind the same rule: a call whose
/// encoder run fails puts each kind of package in doubt, and the server's
/// own pass decides, which no call hears of.
#[cfg(feature = "full")]
#[tokio::test]
async fn a_package_is_down_while_its_encoder_cannot_run() {
    use turbo_analysis_embed::encoder::RunGate;

    use crate::metrics::package_tests::{gliner, gliner2, glirel};
    let packages =
        [("a", gliner::package_with_core()), ("b", gliner2::package_with_core()), ("c", glirel::package_with_core())];
    let models = packages.iter().map(|(name, at)| model(name, at.to_str().unwrap(), 2)).collect();
    let server = Server::start("127.0.0.1:0".parse().unwrap(), models, MAX, Serve::default()).await.unwrap();
    server.load().await.unwrap();
    server.rounds.abort();
    let channel = channel(&server).await;
    for (name, _) in &packages {
        let (served, _) = server.state.peek(name).unwrap();
        let lanes = served.package_lanes.get().unwrap();
        let answers = |code| match (served.gliner.get(), served.relations.get()) {
            (Some(model), _) => model.fail_encoder_for_test(code),
            (None, Some(model)) => model.fail_encoder_for_test(code),
            (None, None) => panic!("{name} is a package"),
        };
        let failed = async || {
            let one = if served.gliner.get().is_some() { pipeline::entities_of } else { pipeline::relations_of };
            pipeline::call(server.local_addr(), one(name)).await.0.len()
        };
        assert!(!served.is_in_doubt(), "{name}: nothing has run");
        answers(Some(status::RUNTIME));
        assert_eq!(failed().await, 1, "{name}: the step that encodes");
        assert!(ready(&server, &channel, name).await && served.is_in_doubt(), "{name}: one failed pass");
        assert_eq!(ask(&server, name), 0);
        assert!(!ready(&server, &channel, name).await && !ready(&server, &channel, "").await, "{name} is down");
        rests_for_its_pass_alone(&server, &served, lanes.own_all());
        assert_eq!(served.series().unwrap().last_pass(), None, "{name}: no call has run since");

        rest(&served, PATIENCE);
        answers(None);
        assert_eq!(failed().await, 0, "{name}");
        assert!(served.is_in_doubt(), "{name}: a call got through");
        assert_eq!(ask(&server, name), 1);
        assert_eq!(IDLE.get(), 0, "{name}: no call can have a session meanwhile");
        assert!(ready(&server, &channel, name).await && ready(&server, &channel, "").await, "{name} is up again");
        assert!(!served.is_in_doubt());
        let leave = lanes.admit().map_err(|refused| refused.message).expect("an idle session");
        keeps_what_a_call_finds_meanwhile(&server, &served, leave);
        // Both sessions went back to the package's lanes.
        assert_eq!(lanes.own_all().len(), 2);
    }
    server.stop().await;
}

/// The probe text takes three tokens. Even a session too short for it
/// serves a caller's token, and a probe must run on that session too.
#[tokio::test]
async fn a_short_token_session_can_answer_the_probe() {
    let models = (1..=4).map(|n| ModelConfig { max_seq: n, ..model(&format!("m{n}"), TINY, 1) }).collect();
    let server = serve::<7>(models).await;
    let ch = channel(&server).await;
    for n in 1..=4 {
        let name = format!("m{n}");
        let token = |key: &str, value| InferInputTensor {
            name: key.into(),
            datatype: "INT32".into(),
            shape: vec![1, 1],
            contents: Some(InferTensorContents { int_contents: vec![value], ..Default::default() }),
            ..Default::default()
        };
        let req = ModelInferRequest {
            model_name: name.clone(),
            inputs: vec![token("ids", 101), token("mask", 1)],
            ..Default::default()
        };
        let mut client = GrpcInferenceServiceClient::new(ch.clone());
        client.model_infer(req.clone()).await.unwrap();
        assert_eq!(call(&ch, &name).await.unwrap_err().code(), Code::OutOfRange);
        assert_eq!(ask(&server, &name), 1, "max_seq {n}");
        assert!(ready(&server, &ch, &name).await && ready(&server, &ch, "").await);

        GONE[7].store(true, Ordering::SeqCst);
        assert_eq!(client.model_infer(req.clone()).await.unwrap_err().code(), Code::Internal);
        ask(&server, &name);
        assert!(!ready(&server, &ch, &name).await && !ready(&server, &ch, "").await);
        GONE[7].store(false, Ordering::SeqCst);
        assert_eq!(ask(&server, &name), 1);
        assert!(ready(&server, &ch, &name).await && ready(&server, &ch, "").await);
        client.model_infer(req).await.unwrap();
    }
    server.stop().await;
}
