//! A request building its head group must not wait for another request's
//! encode: the async handler builds the group on a Tokio worker, so a wait
//! there parks the worker for as long as the other request runs and waits
//! for a session.

#[path = "../../../../tests/progressive_heads/bundle.rs"]
pub(crate) mod fixture;

use std::sync::{Arc, mpsc};
use std::time::Duration;

use turbo::bundle::Bundle;
use turbo_analysis_embed::{Device, EncoderOptions};
use turbo_tagger::WordEncoder;
use turbo_tagger::annotate::find_head;

use super::{GroupHead, HeadGroup, SharedWords, open_head};
use crate::progressive::cache::CallScope;
use crate::progressive::steps::heads::HeadStep;

fn pos_head(bundle: &Bundle) -> Arc<GroupHead> {
    let spec = find_head(bundle, None, HeadStep::Pos.layer(), HeadStep::Pos.kind()).unwrap();
    Arc::new(open_head(HeadStep::Pos, bundle, spec).unwrap())
}

#[test]
fn building_a_group_does_not_wait_for_a_running_encode() {
    let dir = fixture::bundle("group-no-wait", |_| {});
    let bundle = Bundle::open(&dir).unwrap();
    let o = EncoderOptions { device: Device::Cpu, ..EncoderOptions::default() };
    let words = SharedWords::new(WordEncoder::open(&dir, &o).unwrap());
    let head = pos_head(&bundle);

    // Another request's encode holds the shared encoder.
    let busy = words.lock();
    let (tx, rx) = mpsc::channel();
    let (w, path) = (Arc::clone(&words), dir.to_path_buf());
    let builder = std::thread::spawn(move || {
        let b = Bundle::open(&path).unwrap();
        let group = HeadGroup::from_cached(&b, w, vec![(HeadStep::Pos, head)], CallScope::default());
        let _ = tx.send(group.map(|g| (g.width, g.hidden)));
    });
    let built = rx.recv_timeout(Duration::from_secs(20));
    drop(busy);
    builder.join().unwrap();
    let (width, hidden) = built.expect("from_cached waited on the shared encoder's lock").unwrap();
    assert!(width > 0 && hidden > 0);
}

#[test]
fn a_group_refuses_more_taps_than_the_model_has() {
    let dir = fixture::bundle("group-taps", |_| {});
    let bundle = Bundle::open(&dir).unwrap();
    let o = EncoderOptions { device: Device::Cpu, ..EncoderOptions::default() };
    let words = SharedWords::new(WordEncoder::open(&dir, &o).unwrap());
    assert!(words.check_taps(1).is_ok());
    assert!(words.check_taps(10_000).is_err());
    let group = HeadGroup::from_cached(&bundle, words, vec![(HeadStep::Pos, pos_head(&bundle))], CallScope::default());
    assert!(group.is_ok());
}
