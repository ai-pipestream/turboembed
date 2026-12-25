//! What the `tiers` and `trips` examples share: the served names that a
//! block compares and what each of them runs on, a call with its round
//! trip, and the angle between two vectors.

use std::error::Error;
use std::time::Duration;

use tokio::time::Instant;
use turbo_client::proto::model_infer_request::InferInputTensor;
use turbo_client::proto::result::analysis_service_client::AnalysisServiceClient;
use turbo_client::proto::result::{
    BundleExecution, CapabilitiesRequest, CapabilitiesResponse, DeviceBackend, DeviceKind, Dtype,
};
use turbo_client::proto::{InferTensorContents, ModelInferRequest, ModelInferResponse};

use crate::Settings;

/// The most names a block compares.
pub const MOST_NAMES: usize = 4;

/// How often a call is sent while every session of the model is in use,
/// and how long the program waits after the first time.
const TRIES: u32 = 8;
const PAUSE: Duration = Duration::from_millis(100);

/// One served name, what it runs on and the type it computes in.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Served {
    pub name: String,
    /// `CPU` or `GPU`, and `float32` or `int8`.
    pub on: &'static str,
    pub computes: &'static str,
}

/// The served names in `--models`, separated by commas. The first is the
/// one that the others are compared with.
pub fn names(settings: &Settings) -> Result<Vec<&str>, String> {
    let given = settings.one("models").unwrap_or_default();
    let names: Vec<&str> = given.split(',').map(str::trim).filter(|name| !name.is_empty()).collect();
    if let Some(again) = names.iter().enumerate().find_map(|(i, name)| names[..i].contains(name).then_some(name)) {
        return Err(format!("--models has {again} twice"));
    }
    match names.len() {
        0 | 1 => Err("--models needs two served names or more, separated by commas".into()),
        n if n > MOST_NAMES => Err(format!("--models has {n} names, and this block compares at most {MOST_NAMES}")),
        _ => Ok(names),
    }
}

/// The served names of the block and what each runs on, as the server
/// describes itself. With `--device gpu` a server without a GPU is a
/// refusal that says what it lacks.
pub async fn copies(settings: &Settings) -> Result<Vec<Served>, Box<dyn Error>> {
    let names = names(settings)?;
    let gpu = match settings.one("device") {
        None => false,
        Some("gpu") => true,
        Some(other) => return Err(format!("--device is {other}, and the only one a block can ask for is gpu").into()),
    };
    let mut client = AnalysisServiceClient::connect(settings.server()).await?;
    let served = client.capabilities(CapabilitiesRequest::default()).await?.into_inner();
    if let Some(why) = gpu.then(|| no_gpu(&served)).flatten() {
        return Err(why.into());
    }
    let found = |name: &&str| served.bundles.iter().find(|b| b.name == **name && b.task == "TASK_EMBED");
    let missing: Vec<&str> = names.iter().copied().filter(|name| found(name).is_none()).collect();
    if !missing.is_empty() {
        return Err(format!("the server has no embedding model under the name {}", missing.join(" or ")).into());
    }
    let copy = |name: &&str| {
        let run = found(name).and_then(|bundle| bundle.execution.clone()).unwrap_or_default();
        Served { name: (*name).to_owned(), on: device_of(&run), computes: type_of(&run) }
    };
    Ok(names.iter().map(copy).collect())
}

/// Why this server has no GPU to run a model on, or none when it has one.
pub fn no_gpu(served: &CapabilitiesResponse) -> Option<String> {
    const GPUS: [DeviceBackend; 3] = [DeviceBackend::Cuda, DeviceBackend::Metal, DeviceBackend::Levelzero];
    let built: Vec<_> = served.backends.iter().filter(|b| b.linked && GPUS.contains(&b.backend())).collect();
    if built.is_empty() {
        return Some("this server is built for the CPU alone".into());
    }
    if built.iter().any(|b| b.devices > 0) {
        return None;
    }
    let failed = built.iter().find(|b| !b.probe_failure.is_empty());
    Some(failed.map_or("the server found no GPU on this machine".into(), |b| {
        format!("the server cannot use the GPU: {}", b.probe_failure)
    }))
}

fn device_of(run: &BundleExecution) -> &'static str {
    match run.kind() {
        DeviceKind::Cpu => "CPU",
        DeviceKind::Gpu => "GPU",
        DeviceKind::Igpu => "integrated GPU",
        DeviceKind::Npu => "NPU",
        DeviceKind::Unspecified => "server",
    }
}

fn type_of(run: &BundleExecution) -> &'static str {
    match run.compute_dtype() {
        Dtype::I8 => "int8",
        Dtype::U8 => "uint8",
        Dtype::F16 => "float16",
        Dtype::Bf16 => "bfloat16",
        Dtype::F32 => "float32",
        Dtype::F64 => "float64",
        Dtype::Unspecified | Dtype::I32 | Dtype::I64 => "a type this program has no name for",
    }
}

/// One line for each copy: its name, what it runs on and the type it computes in.
pub fn described(copies: &[Served]) -> String {
    copies.iter().map(|c| format!("{}: {}, {}\n", c.name, c.on, c.computes)).collect()
}

/// The request for the vectors of `texts` from the served name `name`.
pub fn texts_request(name: &str, texts: &[&str]) -> ModelInferRequest {
    ModelInferRequest {
        model_name: name.to_owned(),
        inputs: vec![InferInputTensor {
            name: "texts".into(),
            datatype: "BYTES".into(),
            shape: vec![texts.len() as i64],
            contents: Some(InferTensorContents {
                bytes_contents: texts.iter().map(|text| text.as_bytes().to_vec()).collect(),
                ..Default::default()
            }),
            ..Default::default()
        }],
        ..Default::default()
    }
}

/// Makes the call `send` and gives its answer with its round trip in
/// milliseconds. A server has few sessions of a model and refuses a call
/// while all of them are in use, so the call is sent again after a
/// pause, and only the one that was answered is timed.
pub async fn timed<E: Error + 'static>(
    mut send: impl AsyncFnMut() -> Result<ModelInferResponse, E>,
) -> Result<(ModelInferResponse, f64), Box<dyn Error>> {
    let mut tried = 1;
    loop {
        let sent = Instant::now();
        match send().await {
            Err(why) if tried < TRIES && why.to_string().contains("TURBO_E_BUSY") => {
                tokio::time::sleep(PAUSE * tried).await;
                tried += 1;
            }
            answer => return Ok((answer?, sent.elapsed().as_secs_f64() * 1000.0)),
        }
    }
}

/// The cosine of two vectors and the angle between them in degrees.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Apart {
    pub cosine: f64,
    pub degrees: f64,
}

/// How far apart two vectors point. Near 0 degrees the cosine is so
/// close to 1 that its arc cosine has few digits left, so the angle is
/// taken from the distance between the two vectors at length 1: the
/// chord of an angle is twice the sine of its half.
pub fn apart(a: &[f32], b: &[f32]) -> Result<Apart, String> {
    if a.len() != b.len() {
        return Err(format!("one vector has {} numbers and the other {}", a.len(), b.len()));
    }
    let length = |v: &[f32]| v.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>().sqrt();
    let (la, lb) = (length(a), length(b));
    if la == 0.0 || lb == 0.0 {
        return Err("a vector is all zeros: the model knows no word of the text".into());
    }
    let pairs = || a.iter().zip(b).map(|(&x, &y)| (f64::from(x) / la, f64::from(y) / lb));
    let chord = pairs().map(|(x, y)| (x - y).powi(2)).sum::<f64>().sqrt();
    let cosine = pairs().map(|(x, y)| x * y).sum::<f64>().clamp(-1.0, 1.0);
    Ok(Apart { cosine, degrees: 2.0 * (chord / 2.0).min(1.0).asin().to_degrees() })
}

/// `x` with two digits that count, never with an exponent: `0.00061`.
fn counting(x: f64) -> String {
    // Written with an exponent the number is rounded first: 0.0999 is 1.0e-1.
    let exponent = format!("{x:.1e}").split_once('e').and_then(|(_, e)| e.parse::<i32>().ok()).unwrap_or(0);
    format!("{x:.*}", usize::try_from(1 - exponent).unwrap_or(0))
}

/// An angle: `24.16°`, `0.49°`. Below a tenth of a degree two decimals
/// would hide it, so there it has two digits that count: `0.000061°`.
pub fn degrees_of(degrees: f64) -> String {
    match degrees {
        0.0 => "0°".into(),
        d if d < 0.095 => format!("{}°", counting(d)),
        d => format!("{d:.2}°"),
    }
}

/// A round trip: `0.31 ms`, `1.6 ms`, `24 ms`.
pub fn trip_of(ms: f64) -> String {
    let places = if ms < 0.995 { 2 } else { usize::from(ms < 9.95) };
    format!("{ms:.places$} ms")
}

#[cfg(test)]
mod tests {
    use turbo_client::proto::result::BackendStatus;

    use super::*;

    fn asked(models: &str) -> Result<Vec<String>, String> {
        let settings = Settings::of(&[("models", models)]);
        names(&settings).map(|names| names.into_iter().map(str::to_owned).collect())
    }

    #[test]
    fn the_names_are_separated_by_commas_and_there_are_two_to_four() {
        assert_eq!(asked("a, b").unwrap(), ["a", "b"]);
        assert_eq!(asked(" a ,b,, c,d ").unwrap(), ["a", "b", "c", "d"]);
        let few = "--models needs two served names or more, separated by commas";
        assert_eq!(asked("a").unwrap_err(), few);
        assert_eq!(names(&Settings::default()).unwrap_err(), few);
        assert_eq!(asked("a,b,c,d,e").unwrap_err(), "--models has 5 names, and this block compares at most 4");
        assert_eq!(asked("a,b,a").unwrap_err(), "--models has a twice");
    }

    #[test]
    fn a_server_without_a_gpu_says_what_it_lacks() {
        let status = |backend: DeviceBackend, linked, devices, failure: &str| BackendStatus {
            backend: backend.into(),
            linked,
            devices,
            probe_failure: failure.into(),
        };
        let served = |backends| CapabilitiesResponse { backends, ..Default::default() };
        let cpu = status(DeviceBackend::Cpu, true, 1, "");
        let alone = served(vec![cpu.clone(), status(DeviceBackend::Cuda, false, 0, "")]);
        assert_eq!(no_gpu(&alone).as_deref(), Some("this server is built for the CPU alone"));
        let none = served(vec![cpu.clone(), status(DeviceBackend::Metal, true, 0, "")]);
        assert_eq!(no_gpu(&none).as_deref(), Some("the server found no GPU on this machine"));
        let old = served(vec![cpu, status(DeviceBackend::Cuda, true, 0, "the driver is too old")]);
        assert_eq!(no_gpu(&old).as_deref(), Some("the server cannot use the GPU: the driver is too old"));
        assert_eq!(no_gpu(&served(vec![status(DeviceBackend::Levelzero, true, 1, "")])), None);
        // An NPU is not a GPU.
        assert!(no_gpu(&served(vec![status(DeviceBackend::Npu, true, 1, "")])).is_some());
    }

    #[test]
    fn the_angle_does_not_depend_on_the_lengths_and_keeps_its_digits_when_it_is_tiny() {
        let near = |got: f64, want: f64| assert!((got - want).abs() < 1e-6, "{got} is not {want}");
        near(apart(&[1.0, 0.0], &[0.0, 5.0]).unwrap().degrees, 90.0);
        near(apart(&[1.0, 0.0], &[3.0, 3.0]).unwrap().degrees, 45.0);
        near(apart(&[2.0, 0.0], &[-1.0, 0.0]).unwrap().degrees, 180.0);
        assert_eq!(apart(&[1.0, 2.0], &[1.0, 2.0]).unwrap().degrees, 0.0);
        let tiny = apart(&[1.0, 0.0], &[1.0, 1e-6]).unwrap();
        assert_eq!(format!("{:.6}", tiny.cosine), "1.000000");
        assert!((tiny.degrees / 1e-6f64.to_degrees() - 1.0).abs() < 1e-5, "{tiny:?}");
        assert_eq!(apart(&[1.0], &[1.0, 2.0]).unwrap_err(), "one vector has 1 numbers and the other 2");
        assert!(apart(&[0.0, 0.0], &[1.0, 0.0]).unwrap_err().contains("all zeros"));
    }

    // The page writes the same angles in the same way (demo/web/test/vizwatch.test.ts).
    #[test]
    fn angles_and_round_trips_are_written_as_the_page_writes_them() {
        let angles = [0.0, 0.000061, 0.04467, 0.0949, 0.0951, 0.0999, 0.48936, 7.0082, 24.1573, 180.0];
        assert_eq!(
            angles.map(degrees_of),
            ["0°", "0.000061°", "0.045°", "0.095°", "0.10°", "0.10°", "0.49°", "7.01°", "24.16°", "180.00°"]
        );
        assert_eq!(
            [0.314, 0.996, 1.64, 9.94, 9.96, 61.7].map(trip_of),
            ["0.31 ms", "1.0 ms", "1.6 ms", "9.9 ms", "10 ms", "62 ms"]
        );
    }

    // The clock stands still but for what the test and the pauses wait for.
    #[tokio::test(start_paused = true)]
    async fn a_busy_server_is_asked_again_and_any_other_refusal_is_not() {
        let mut calls = 0;
        let busy = async || {
            calls += 1;
            tokio::time::sleep(Duration::from_millis(7)).await;
            if calls < 3 {
                Err(std::io::Error::other("TURBO_E_BUSY: every session is in use"))
            } else {
                Ok(ModelInferResponse::default())
            }
        };
        let began = Instant::now();
        let (_, ms) = timed(busy).await.unwrap();
        assert_eq!(calls, 3);
        // Three calls and the pauses of 100 and 200 ms went by, and only the last call is the round trip.
        assert_eq!((began.elapsed().as_millis(), ms.round()), (321, 7.0));
        let mut calls = 0;
        let refused = timed(async || {
            calls += 1;
            Err::<ModelInferResponse, _>(std::io::Error::other("no such model"))
        });
        assert_eq!(refused.await.unwrap_err().to_string(), "no such model");
        assert_eq!(calls, 1);
    }
}
