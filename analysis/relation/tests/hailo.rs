//! The encoder that the GLiNER2 and GLiREL heads read, from a core bundle
//! with a HEF. No GLiNER2 or GLiREL checkpoint has one (#3932), so this
//! opens the encoder of the GLiNER package that GLINER_PACKAGE names, which
//! is of the same family (docs/hailo.md). Ignored: it needs the chip.
//!
//! ```sh
//! GLINER_PACKAGE=<package> TURBO_TEST_DEVICE=hailo cargo test --release -p turbo-relation \
//!     --features turbo/hailo --test hailo -- --ignored --nocapture
//! ```

use turbo_relation::encoder::{DebertaEncoder, Device, EncoderOptions, EncoderStates};

/// Opened without a window, the encoder runs the HEF's, which is shorter
/// than its bundle's, and gives a state for every token of a full one.
#[test]
#[ignore = "needs a Hailo and GLINER_PACKAGE; see docs/hailo.md"]
fn an_encoder_opens_with_the_window_of_its_hef() {
    let named = std::env::var("TURBO_TEST_DEVICE").unwrap_or_default();
    turbo_pins::check_test_device(Some(&named), Some("hailo")).unwrap();
    let package = std::env::var("GLINER_PACKAGE").expect("GLINER_PACKAGE names a sealed package with a HEF");
    let dir = turbo_pins::require(package).join("encoder-bundle");
    let bundle = turbo::bundle::Bundle::open(&dir).unwrap();

    let options = EncoderOptions { device: Device::Backend(named), ..EncoderOptions::default() };
    let hailo = DebertaEncoder::open(&dir, &options).unwrap();
    let window = hailo.session_placement().unwrap().max_seq;
    println!("a window of {window} tokens on {}", hailo.execution().unwrap().device);
    let hefs = bundle.manifest.artifacts.iter().filter(|a| a.backends.iter().any(|b| b == "hailo"));
    assert!(hefs.map(|a| a.fixed_seq).any(|seq| seq == window));
    assert!(window < bundle.manifest.embed.as_ref().unwrap().max_seq);
    assert_eq!(hailo.config().max_sequence, window as usize);

    let ids: Vec<u32> = (0..window).map(|i| 1000 + 7 * i).collect();
    let at: Vec<usize> = (0..ids.len()).collect();
    let mut states = Vec::new();
    hailo.states(&ids, &at, &mut states).unwrap();
    assert_eq!(states.len(), ids.len() * hailo.config().hidden);
    assert!(states.iter().all(|v| v.is_finite()));
}
