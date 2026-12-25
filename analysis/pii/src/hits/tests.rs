use super::*;
use turbo_analysis::{Layer, ViewId};
use turbo_analysis_layers::{PiiDisposition, PiiEvidence};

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
    use turbo_analysis_layers::{PiiScore, PiiScoreKind};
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

type Found = (u32, u32, PiiKind);
type Decided = (u32, u32, PiiKind, PiiDisposition);

/// The mentions and the decision on each candidate, after the first pass, by
/// the detector `by`, found `first` and the second `more`. The value of each is
/// its digits.
fn both_passes(by: &str, first: &[Found], more: &[Found], allowed: PiiKind) -> (Vec<Found>, Vec<Decided>) {
    both_kept(false, by, first, more, allowed)
}

fn both_kept(
    keep_nested: bool,
    by: &str,
    first: &[Found],
    more: &[Found],
    allowed: PiiKind,
) -> (Vec<Found>, Vec<Decided>) {
    const DIGITS: &str = "+0000000000000000000000000000000000000000000000000";
    let value = |start: u32, end: u32| move |s: &mut String| s.push_str(&DIGITS[start as usize..end as usize]);
    let mut h = Hits::for_both_passes();
    h.begin_detector(by, "1");
    for &(start, end, kind) in first {
        h.add(start as usize, end as usize, kind, PiiEvidence::Shape, value(start, end));
    }
    for &(start, end, kind) in more {
        h.add_more(start as usize, end as usize, kind, PiiEvidence::Shape, value(start, end));
    }
    h.settle_added();
    let mut out = Pii::new(ViewId::SOURCE);
    let mut candidates = PiiCandidates::new(ViewId::SOURCE);
    let rule = Some((AllowScope::Global, AllowRule::Term(0)));
    h.resolve(keep_nested, |kind, _, _, _| rule.filter(|_| kind == allowed), &mut out, &mut candidates);
    assert_eq!(candidates.check_against(&out), Ok(()));
    (
        out.mentions().map(|m| (m.span.start, m.span.end, m.kind)).collect(),
        candidates.candidates().map(|c| (c.span.start, c.span.end, c.kind, c.disposition)).collect(),
    )
}

const PRECEDENCE: PiiDisposition = PiiDisposition::RejectedByRule { reason: RejectReason::RulePrecedence };

#[test]
fn a_phone_gives_way_to_a_persons_number_on_its_digits() {
    use PiiKind::*;
    let cursor = crate::scan::Extractor::Cursor.id();
    let (phone, person) = ((10, 20, Phone), (10, 20, DkCpr));
    let (mentions, candidates) = both_passes(cursor, &[phone, phone], &[person], Url);
    assert_eq!(mentions, [person]);
    // It keeps its row, and so does a second reading of it.
    let rejected: Vec<_> = candidates.iter().filter(|c| c.2 == Phone).map(|c| c.3).collect();
    assert_eq!(rejected, [PRECEDENCE; 2]);
    // To no other kind, and not where a caller's list or extractor calls it a phone.
    assert_eq!(both_passes(cursor, &[phone], &[(10, 20, Card)], Url).0, [(10, 20, Card), phone]);
    assert_eq!(both_passes("turbo-pii:deny-list", &[phone], &[person], Url).0.len(), 2);
    // A phone with a `+` is one whatever its digits are.
    assert_eq!(both_passes(cursor, &[(0, 11, Phone)], &[(1, 11, DkCpr)], Url).0, [(0, 11, Phone)]);
    // Only for a number that is reported.
    assert_eq!(both_passes(cursor, &[phone], &[person], DkCpr).0, [phone]);
}

/// The digits of a phone that the number leaves out stay under the phone.
#[test]
fn a_phone_of_other_digits_stays() {
    use PiiKind::*;
    let cursor = crate::scan::Extractor::Cursor.id();
    let person = (12, 21, NlBsn);
    // Around the number, which is not reported then.
    for phone in [(11, 21, Phone), (12, 22, Phone), (10, 23, Phone)] {
        assert_eq!(both_passes(cursor, &[phone], &[person], Url).0, [phone]);
    }
    // Across one end of it.
    assert_eq!(both_passes(cursor, &[(8, 18, Phone)], &[person], Url).0, [(8, 18, Phone), person]);
    assert_eq!(both_passes(cursor, &[(16, 26, Phone)], &[person], Url).0, [person, (16, 26, Phone)]);
    // Inside it: a longer mention of the second pass hides none of the first.
    assert_eq!(both_passes(cursor, &[(12, 20, Phone)], &[person], Url).0, [person, (12, 20, Phone)]);
}

/// A person's number in a longer mention of the first pass is not reported, so
/// no phone goes. A longer card or street of the second pass does not hide it.
#[test]
fn a_phone_goes_only_for_a_number_that_is_reported() {
    use PiiKind::*;
    let cursor = crate::scan::Extractor::Cursor.id();
    let (phone, person) = ((10, 20, Phone), (10, 20, DkCpr));
    assert_eq!(both_passes(cursor, &[(8, 25, Url), phone], &[person], Card).0, [(8, 25, Url)]);
    // Nor for one in a longer number of a person, unless both are mentions.
    let longer = (8, 22, PlPesel);
    assert_eq!(both_passes(cursor, &[phone], &[person, longer], Url).0, [longer, phone]);
    assert_eq!(both_kept(true, cursor, &[phone], &[person, longer], Url).0, [longer, person]);
    for kind in [Card, StreetAddress] {
        assert_eq!(both_passes(cursor, &[phone], &[person, (6, 24, kind)], Url).0, [(6, 24, kind), person]);
        assert_eq!(both_passes(cursor, &[phone], &[(6, 24, kind)], Url).0, [(6, 24, kind), phone]);
    }
}

#[test]
fn what_is_taken_is_read_once() {
    let mut h = Hits::for_both_passes();
    h.begin_detector("test", "1");
    // One inside another, one across its end, and one on its own.
    for (start, end) in [(4, 20), (6, 9), (18, 24), (30, 33)] {
        h.add(start, end, PiiKind::Url, PiiEvidence::Shape, |s| s.push('x'));
    }
    let taken = h.taken();
    let after: Vec<_> = [0, 4, 9, 23, 24, 32].iter().map(|&at| taken.after(at)).collect();
    assert_eq!(after, [(4, 24), (4, 24), (4, 24), (4, 24), (30, 33), (30, 33)]);
    assert!(taken.after(33).0 > 1000);
}

#[test]
fn a_second_reading_of_the_same_kind_goes() {
    use PiiKind::*;
    for kind in [StreetAddress, PassportNumber, Card] {
        let more = [(1, 4, kind), (8, 14, kind), (12, 20, kind)];
        let (mentions, candidates) = both_passes("test", &[(4, 12, kind)], &more, Url);
        assert_eq!(mentions, [(1, 4, kind), (4, 12, kind), (12, 20, kind)]);
        assert_eq!(candidates[2], (8, 14, kind, PRECEDENCE));
    }
    let both = [(4, 12, StreetAddress), (8, 14, Card)];
    assert_eq!(both_passes("test", &both[..1], &both[1..], Url).0, both);
}

/// A rejected candidate takes no text, and keeps the reason it was rejected for.
#[test]
fn a_rejected_reading_neither_counts_nor_changes() {
    use PiiKind::Card;
    let settled = |first_goes: bool, added_goes: bool| {
        let mut h = Hits::for_both_passes();
        h.begin_detector("test", "1");
        h.add(4, 12, Card, PiiEvidence::Shape, |s| s.push('1'));
        if first_goes {
            h.reject_last(RejectReason::Threshold);
        }
        h.add_more(8, 14, Card, PiiEvidence::Shape, |s| s.push('1'));
        if added_goes {
            h.reject_last(RejectReason::LabelRequired);
        }
        h.settle_added();
        h.hits[1].rejected
    };
    assert_eq!(settled(false, false), Some(RejectReason::RulePrecedence));
    assert_eq!(settled(true, false), None);
    assert_eq!(settled(false, true), Some(RejectReason::LabelRequired));
}

#[test]
fn the_first_pass_alone_takes_nothing_from_the_second() {
    let mut h = Hits::default();
    h.begin_detector("test", "1");
    h.add_more(0, 5, PiiKind::DkCpr, PiiEvidence::Shape, |_| panic!("not written"));
    assert!(h.hits.is_empty());
}

/// A longer street of the second pass hides neither a mention of the first nor
/// a person's number, and a longer mention of the first hides both.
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
    assert_eq!(rows, [(0, 12, StreetAddress), (2, 6, DkCpr), (4, 10, Phone), (20, 40, Url)]);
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
        (h.hits[0].rank == Rank::Added, h.hits[0].label.is_some())
    };
    let mut window = WindowConfig::default();
    assert_eq!(added("paszport 123456789", PassportNumber, &window), (true, true));
    assert_eq!(added("passport 123456789", PassportNumber, &window), (false, true));
    // The label of the first pass counts where both are near.
    assert_eq!(added("paszport 123456789 passport", PassportNumber, &window), (false, true));
    window.set_policy(Phone, LabelPolicy::Boosts);
    assert_eq!(added("telefonu 601555012", Phone, &window), (false, true));
}
