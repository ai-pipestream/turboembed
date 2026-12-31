//! Printed times on a busy worker can exceed the heading's width.
use super::{AnalysisLayerBatch, Event, LayerInfo};
use super::{Line, stream};

/// Take one field, leaving the rest of the line (possibly a sentence).
/// The padding and separators are checked against the full line below.
fn field<'a>(rest: &mut &'a str) -> &'a str {
    let (value, tail) = rest.split_once(' ').unwrap_or((rest, ""));
    *rest = tail.trim_start_matches(' ');
    value
}

pub(super) fn columns(lines: &[&str]) -> Vec<Line> {
    let mut read = Vec::new();
    for &line in lines.iter().take_while(|l| !l.is_empty()) {
        assert_eq!(line.trim_end(), line, "a trailing space: {line:?}");
        let mut rest = line.trim_start_matches(' ');
        let ms: u128 = field(&mut rest).parse().expect("arrival time");
        let sequence: u64 = field(&mut rest).parse().expect("event number");
        let event = field(&mut rest);
        let front = format!("{ms:>6}  {sequence:>2}  {event:<12}  ");
        let mut parsed = Line {
            ms,
            sequence,
            event: event.to_owned(),
            step: String::new(),
            stage: None,
            ran: None,
            wrote: String::new(),
        };
        if matches!(event, "layers_ready" | "step_failed") {
            let step = field(&mut rest);
            let stage: u32 = field(&mut rest).parse().expect("stage number");
            let time = field(&mut rest);
            let (whole, digit) = time.split_once('.').expect("run time in tenths of a millisecond");
            assert!(
                !whole.is_empty() && digit.len() == 1 && whole.bytes().chain(digit.bytes()).all(|b| b.is_ascii_digit()),
                "{line:?}"
            );
            let expected = format!("{front}{step:<28}  {stage:>5}  {time:>6}  {rest}");
            assert_eq!(line, expected.trim_end());
            parsed.step = step.to_owned();
            parsed.stage = Some(stage);
            parsed.ran = Some(time.to_owned());
            parsed.wrote = rest.to_owned();
        } else {
            assert_eq!(line, format!("{front}{rest}").trim_end());
            parsed.step = rest.to_owned();
        }
        read.push(parsed);
    }
    read
}

#[test]
fn a_wide_time_moves_the_columns_that_follow() {
    let windows =
        " 14185  10  layers_ready  turbo:chunk-vectors               4  12966.3  turbo:embeddings<turbo:chunks> 888";
    let got = columns(&[windows]).pop().unwrap();
    assert_eq!((got.ms, got.sequence, got.stage), (14185, 10, Some(4)));
    assert_eq!(got.ran.as_deref(), Some("12966.3"));
    assert_eq!(got.wrote, "turbo:embeddings<turbo:chunks> 888");
    for (us, ran) in [(9_999_949, "9999.9"), (9_999_950, "10000.0"), (136_403_000, "136403.0")] {
        let batch = AnalysisLayerBatch {
            completed_step: "step".into(),
            stage: 4,
            duration_us: us,
            layers: vec![LayerInfo { layer: "test".into(), items: 3, ..Default::default() }],
            ..Default::default()
        };
        let text = stream::line(1_000_000, 10, Some(&Event::LayersReady(batch)));
        let got = columns(&[&text]).pop().unwrap();
        assert_eq!(got.ms, 1_000_000);
        assert_eq!(got.ran.as_deref(), Some(ran));
        assert_eq!(got.wrote, "test 3");
    }
}
