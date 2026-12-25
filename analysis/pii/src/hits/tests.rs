use super::*;
use turbo_analysis::{Layer, ViewId};
use turbo_analysis_layers::PiiEvidence;

#[test]
fn order_is_start_then_longer_then_priority_and_repeats_go() {
    let mut h = Hits::default();
    let f = PiiEvidence::Shape;
    h.begin_detector("test", "1");
    h.add(4, 6, PiiKind::Phone, f, |s| s.push('a'));
    h.add(0, 3, PiiKind::Phone, f, |s| s.push('b'));
    h.add(0, 5, PiiKind::Phone, f, |s| s.push('c'));
    h.add(0, 5, PiiKind::Email, f, |s| s.push('d'));
    h.add(0, 5, PiiKind::Email, f, |s| s.push('d'));
    h.add(0, 5, PiiKind::Email, f, |s| s.push('e'));
    let p = h.into_layer(true, ViewId::SOURCE);
    assert_eq!(p.check(), Ok(()));
    let rows: Vec<_> = p.mentions().map(|m| (m.span.start, m.span.end, m.kind, m.normalized.to_owned())).collect();
    assert_eq!(
        rows,
        [
            (0, 5, PiiKind::Email, "d".to_owned()),
            (0, 5, PiiKind::Email, "e".to_owned()),
            (0, 5, PiiKind::Phone, "c".to_owned()),
            (0, 3, PiiKind::Phone, "b".to_owned()),
            (4, 6, PiiKind::Phone, "a".to_owned()),
        ]
    );
}

fn resolved_with(keep_nested: bool, adds: &[(u32, u32, PiiKind, &str)]) -> Vec<(u32, u32, PiiKind, String)> {
    let mut h = Hits::default();
    h.begin_detector("test", "1");
    for &(start, end, kind, value) in adds {
        h.add(start as usize, end as usize, kind, PiiEvidence::Shape, |s| s.push_str(value));
    }
    h.into_layer(keep_nested, ViewId::SOURCE)
        .mentions()
        .map(|m| (m.span.start, m.span.end, m.kind, m.normalized.to_owned()))
        .collect()
}

fn resolved(adds: &[(u32, u32, PiiKind, &str)]) -> Vec<(u32, u32, PiiKind, String)> {
    resolved_with(true, adds)
}

fn row(start: u32, end: u32, kind: PiiKind, value: &str) -> (u32, u32, PiiKind, String) {
    (start, end, kind, value.to_owned())
}

#[test]
fn nested_candidates_drop_by_default_and_same_or_crossing_spans_stay() {
    use PiiKind::*;
    // Prefix, interior and suffix spans inside 2..10 drop; a second
    // kind on 2..10 and a crossing span 8..14 stay.
    let adds = [
        (2, 10, Iban, "iban"),
        (2, 10, Card, "same-span"),
        (2, 6, Phone, "prefix"),
        (4, 8, Phone, "interior"),
        (4, 10, UkNhs, "suffix"),
        (8, 14, Email, "crossing"),
        (9, 12, Phone, "inside-crossing"),
    ];
    assert_eq!(
        resolved_with(false, &adds),
        [row(2, 10, Iban, "iban"), row(2, 10, Card, "same-span"), row(8, 14, Email, "crossing")]
    );
}

#[test]
fn composite_orders() {
    use PiiKind::*;
    // Crossing candidates, in either order found.
    for adds in [[(4, 12, Email, "e"), (0, 8, Card, "c")], [(0, 8, Card, "c"), (4, 12, Email, "e")]] {
        assert_eq!(resolved(&adds), [row(0, 8, Card, "c"), row(4, 12, Email, "e")]);
    }
    assert_eq!(resolved(&[(2, 6, Phone, "p"), (2, 10, Card, "c")]), [row(2, 10, Card, "c"), row(2, 6, Phone, "p")]);
    // The priority decides an exact span tie, in either order found.
    for adds in [[(2, 10, Phone, "p"), (2, 10, Card, "c")], [(2, 10, Card, "c"), (2, 10, Phone, "p")]] {
        assert_eq!(resolved(&adds), [row(2, 10, Card, "c"), row(2, 10, Phone, "p")]);
    }
    // Equal kinds keep the order found.
    assert_eq!(resolved(&[(0, 5, Email, "b"), (0, 5, Email, "a")]), [row(0, 5, Email, "b"), row(0, 5, Email, "a")]);
    assert_eq!(resolved(&[(0, 4, Card, "c"), (4, 8, Phone, "p")]), [row(0, 4, Card, "c"), row(4, 8, Phone, "p")]);
    assert_eq!(
        resolved(&[(0, 6, Card, "a"), (10, 16, Card, "b"), (4, 12, Phone, "p"), (5, 7, Ipv4, "i")]),
        [row(0, 6, Card, "a"), row(4, 12, Phone, "p"), row(5, 7, Ipv4, "i"), row(10, 16, Card, "b")]
    );
    assert_eq!(resolved(&[(9, 25, Email, "x"), (9, 25, Email, "x")]), [row(9, 25, Email, "x")]);
    // Every pair of kinds on one span: the smaller priority first.
    let mut by_priority: Vec<PiiKind> = PiiKind::builtins().collect();
    by_priority.sort_by_key(|k| k.priority());
    for (i, &a) in by_priority.iter().enumerate() {
        for &b in &by_priority[i + 1..] {
            let want = [row(0, 5, a, "higher"), row(0, 5, b, "lower")];
            assert_eq!(resolved(&[(0, 5, a, "higher"), (0, 5, b, "lower")]), want);
            assert_eq!(resolved(&[(0, 5, b, "lower"), (0, 5, a, "higher")]), want);
        }
    }
}

#[test]
fn a_repeat_is_matched_to_the_admitted_twin_past_a_rejected_one() {
    use turbo_analysis_layers::{PiiDisposition, PiiScore, PiiScoreKind, RejectReason};
    // Three hits with one span, kind and value: the first is rejected by
    // the threshold, the second is kept, the third repeats the second.
    // Matching the third to the first would make it a new mention and a
    // duplicate `Pii::check` refuses.
    let mut h = Hits::default();
    h.begin_detector("test", "1");
    let model = h.current;
    let score = |value| Some(PiiScore { value, kind: PiiScoreKind::Probability, model, calibrated: false });
    for value in [0.1, 0.9, 0.9] {
        assert!(h.add_candidate(0, 4, PiiKind::Phone, &[PiiEvidence::Shape], score(value), |s| s.push_str("1234")));
    }
    h.apply_threshold(0.5);
    let mut out = Pii::new(ViewId::SOURCE);
    let mut candidates = PiiCandidates::new(ViewId::SOURCE);
    h.resolve(true, |_, _, _, _| None, &mut out, &mut candidates);
    assert_eq!(out.check(), Ok(()));
    assert_eq!(out.len(), 1);
    assert_eq!(
        candidates.disposition,
        [
            PiiDisposition::RejectedByRule { reason: RejectReason::Threshold },
            PiiDisposition::Kept { mention: Ix::new(0) },
            PiiDisposition::Repeats { mention: Ix::new(0) },
        ]
    );
    assert_eq!(candidates.check_against(&out), Ok(()));
}

#[test]
fn rejecting_detector_spans_preserves_earlier_reasons_and_other_detectors() {
    let mut hits = Hits::default();
    hits.begin_detector("places", "1");
    let places = hits.current_detector();
    let span = Span::new(0, 5);
    for _ in 0..2 {
        hits.add(0, 5, PiiKind::City, PiiEvidence::Shape, |s| s.push_str("Paris"));
    }
    hits.reject_last(RejectReason::LabelRequired);
    hits.begin_detector("other", "1");
    hits.add(0, 5, PiiKind::City, PiiEvidence::Shape, |s| s.push_str("Paris"));

    hits.reject_spans(places, &[span], RejectReason::RulePrecedence);
    assert_eq!(
        hits.hits.iter().map(|h| h.rejected).collect::<Vec<_>>(),
        [Some(RejectReason::RulePrecedence), Some(RejectReason::LabelRequired), None]
    );
}

/// Digits long enough for the spans below, with a `+` at 40.
const DIGITS: &str = "0000000000000000000000000000000000000000+0000000000";

/// The candidates left after the first pass found `first` and the second
/// `more`; `by` is the detector of the first.
fn settled(by: &str, first: &[(u32, u32, PiiKind)], more: &[(u32, u32, PiiKind)]) -> Vec<(u32, u32, PiiKind)> {
    let mut h = Hits::for_both_passes();
    h.begin_detector(by, "1");
    for &(start, end, kind) in first {
        h.add(start as usize, end as usize, kind, PiiEvidence::Shape, |s| s.push('1'));
    }
    for &(start, end, kind) in more {
        h.add_more(start as usize, end as usize, kind, PiiEvidence::Shape, |s| s.push('1'));
    }
    h.settle_added(DIGITS);
    h.hits.iter().map(|h| (h.start, h.end, h.kind)).collect()
}

#[test]
fn a_phone_gives_way_to_a_persons_number_and_to_no_other() {
    use PiiKind::*;
    let cursor = crate::scan::Extractor::Cursor.id();
    let person = (10, 21, DkCpr);
    for phone in [(10, 21, Phone), (4, 11, Phone), (20, 30, Phone), (12, 15, Phone)] {
        assert_eq!(settled(cursor, &[phone], &[person]), [person], "{phone:?}");
        assert_eq!(settled(cursor, &[phone], &[(10, 21, Card)]), [phone, (10, 21, Card)]);
        // What a caller's list or extractor calls a phone stays one.
        assert_eq!(settled("turbo-pii:deny-list", &[phone], &[person]), [phone, person]);
    }
    for beside in [(4, 10, Phone), (21, 30, Phone), (10, 21, UkNhs), (40, 51, Phone)] {
        assert_eq!(settled(cursor, &[beside], &[person]), [beside, person], "{beside:?}");
    }
    // A phone with a `+` is one whatever the digits after it are.
    assert_eq!(settled(cursor, &[(40, 51, Phone)], &[(41, 51, DkCpr)]), [(40, 51, Phone), (41, 51, DkCpr)]);
    // A person's number inside a longer hit is not reported, so nothing goes.
    let link = [(8, 25, Url), (22, 32, Phone), (10, 21, Phone)];
    assert_eq!(settled(cursor, &link, &[(12, 24, DkCpr)]), [link[0], link[1], link[2], (12, 24, DkCpr)]);
    // The longer of two hits that overlap counts to its end.
    let two = [(8, 25, Url), (9, 12, Url), (22, 32, Phone)];
    assert_eq!(settled(cursor, &two, &[(13, 24, DkCpr)]), [two[0], two[1], two[2], (13, 24, DkCpr)]);
}

#[test]
fn a_second_reading_of_the_same_kind_goes() {
    use PiiKind::*;
    for kind in [StreetAddress, PassportNumber, Card] {
        assert_eq!(
            settled("test", &[(4, 12, kind)], &[(8, 14, kind), (12, 20, kind)]),
            [(4, 12, kind), (12, 20, kind)]
        );
    }
    assert_eq!(settled("test", &[(4, 12, StreetAddress)], &[(8, 14, Card)]), [(4, 12, StreetAddress), (8, 14, Card)]);
}

#[test]
fn the_first_pass_alone_takes_nothing_from_the_second() {
    let mut h = Hits::default();
    h.begin_detector("test", "1");
    h.add_more(0, 5, PiiKind::DkCpr, PiiEvidence::Shape, |_| panic!("not written"));
    assert!(h.hits.is_empty());
}

/// A longer mention of the second pass does not hide one of the first, and one
/// of the first hides both.
#[test]
fn an_added_mention_hides_none_of_the_first_pass() {
    use PiiKind::*;
    let mut h = Hits::for_both_passes();
    h.begin_detector("test", "1");
    let f = PiiEvidence::Shape;
    h.add(4, 10, Phone, f, |s| s.push('1'));
    h.add(20, 40, Url, f, |s| s.push('1'));
    h.add(22, 30, Phone, f, |s| s.push('1'));
    h.add_more(0, 12, StreetAddress, f, |s| s.push('1'));
    h.add_more(2, 6, DkCpr, f, |s| s.push('1'));
    h.add_more(24, 34, DkCpr, f, |s| s.push('1'));
    let p = h.into_layer(false, ViewId::SOURCE);
    let rows: Vec<_> = p.mentions().map(|m| (m.span.start, m.span.end, m.kind)).collect();
    assert_eq!(rows, [(0, 12, StreetAddress), (4, 10, Phone), (20, 40, Url)]);
}

/// Both passes find one address: it is one of the first, which hides the phone
/// in it, in whichever order they came.
#[test]
fn a_mention_of_both_passes_is_one_of_the_first() {
    use PiiKind::*;
    let mut h = Hits::for_both_passes();
    h.begin_detector("test", "1");
    let f = PiiEvidence::Shape;
    h.add_more(0, 12, StreetAddress, f, |s| s.push('1'));
    h.add(0, 12, StreetAddress, f, |s| s.push('1'));
    h.add(4, 10, Phone, f, |s| s.push('1'));
    let p = h.into_layer(false, ViewId::SOURCE);
    let rows: Vec<_> = p.mentions().map(|m| (m.span.start, m.span.end, m.kind)).collect();
    assert_eq!(rows, [(0, 12, StreetAddress)]);
}

/// A label of the second pass makes a candidate one of that pass where the
/// kind needs a label, and only there.
#[test]
fn a_label_of_the_second_pass_makes_an_added_candidate() {
    use PiiKind::{PassportNumber, Phone};
    let added = |text: &str, kind: PiiKind, window: &WindowConfig| {
        let mut h = Hits::for_both_passes();
        h.begin_detector("test", "1");
        let start = text.find(|c: char| c.is_ascii_digit()).unwrap();
        h.add(start, start + 9, kind, PiiEvidence::Shape, |s| s.push('1'));
        h.apply_label_policy(0, text, window);
        (h.hits[0].added, h.hits[0].label.is_some())
    };
    let mut window = WindowConfig::default();
    assert_eq!(added("paszport 123456789", PassportNumber, &window), (true, true));
    assert_eq!(added("passport 123456789", PassportNumber, &window), (false, true));
    // The label of the first pass counts where both are near.
    assert_eq!(added("paszport 123456789 passport", PassportNumber, &window), (false, true));
    window.set_policy(Phone, LabelPolicy::Boosts);
    assert_eq!(added("telefonu 601555012", Phone, &window), (false, true));
}
