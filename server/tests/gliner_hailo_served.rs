//! A sealed GLiNER package served on a Hailo (#2923): what Capabilities says
//! of it, and the entities of a sentence longer than the HEF's window beside
//! the CPU's. GLINER_PACKAGE names a package with a HEF for the device
//! TURBO_TEST_DEVICE names (docs/hailo.md). Ignored: it needs the chip and
//! the checkpoint.
//!
//! ```sh
//! GLINER_PACKAGE=<package> TURBO_TEST_DEVICE=hailo cargo test --release -p turbo-kserve \
//!     --features hailo --test suite gliner_hailo_served:: -- --ignored --nocapture
//! ```

#![cfg(feature = "full")]

use crate::common;
use crate::gliner_compiled;

use std::path::PathBuf;

use common::{cpu_name, serve};
use gliner_compiled::{Row, TEXT, entities, load};
use turbo_kserve::api::TURBO_E_CAPACITY;
use turbo_kserve::proto::result::*;

/// The CPU's probability from which the Hailo must find an entity too.
const SURE: f64 = 0.8;

#[tokio::test]
#[ignore = "needs a Hailo and GLINER_PACKAGE; see docs/hailo.md"]
async fn a_package_is_served_on_the_hailo() {
    let named = std::env::var("TURBO_TEST_DEVICE").unwrap_or_default();
    turbo_pins::check_test_device(Some(&named), Some("hailo")).unwrap();
    let package = std::env::var("GLINER_PACKAGE").expect("GLINER_PACKAGE names a sealed package with a HEF");
    let package = turbo_pins::require(PathBuf::from(package));
    let (server, mut client) = serve().await;

    let hailo = DeviceName { backend: DeviceBackend::Hailo as i32, ordinal: 0 };
    let on = load(&mut client, &package, "hailo", Some(hailo), 0, 1).await;
    let run = on.execution.expect("the placement");
    println!("{:?} on {} at {} tokens, {:?}", on.model, run.device_name, on.context_limit, run.parts);
    assert_eq!((run.backend(), run.compute_dtype()), (DeviceBackend::Hailo, Dtype::I8));
    let bundle = turbo::bundle::Bundle::open(&package.join("encoder-bundle")).unwrap();
    let mut hefs = bundle.manifest.artifacts.iter().filter(|a| a.backends.iter().any(|b| b == "hailo"));
    assert!(hefs.any(|a| a.fixed_seq == on.context_limit), "the frame of the package's HEF");
    // The recurrent layers and the heads have no HEF.
    let parts = run.parts.expect("the placement of each part");
    assert_eq!((parts.encoder, parts.recurrent, parts.heads), (Some(hailo), cpu_name(), cpu_name()));

    // A sentence over the frame is refused, unless the call lets windows
    // split it.
    let refused = entities(&mut client, "hailo", TEXT, false).await.expect_err("a sentence over the frame");
    assert_eq!(refused.failure.as_ref().unwrap().turbo_code, TURBO_E_CAPACITY, "{refused:?}");
    let got = entities(&mut client, "hailo", TEXT, true).await.unwrap();
    load(&mut client, &package, "cpu", cpu_name(), on.context_limit, 1).await;
    let want = entities(&mut client, "cpu", TEXT, true).await.unwrap();
    let find = |rows: &[Row], r: &Row| rows.iter().find(|x| (&x.1, &x.2) == (&r.1, &r.2)).map(|x| x.3);
    for r in &want {
        let near = find(&got, r);
        println!("  {:?} {} {:.3}, hailo {near:.3?}", r.1, r.2, r.3);
        assert!(near.is_some() || r.3 < SURE, "{r:?} is not on the Hailo");
    }
    let extra: Vec<_> = got.iter().filter(|r| find(&want, r).is_none()).collect();
    println!("  on the Hailo alone: {extra:?}");
    assert!(want.iter().any(|r| r.3 >= SURE) && extra.iter().all(|r| r.3 < SURE), "{extra:?}");
    server.stop().await;
}
