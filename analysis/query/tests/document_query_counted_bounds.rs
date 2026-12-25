//! A counted range or a bare duration after a sign or a relation word
//! bounds the same span in a document as in a query (#4729): `>= next 3
//! days`, `before the next 3 days`, `after the last 2 weeks`, Spanish
//! `> los proximos 3 dias` and `después de los próximos 3 días`, and bare
//! durations `> 3 days`, `<= the 3 days`, Dutch `> 3 dagen`. A counted
//! move, a two-bound range and a plain stretch stay as they read without
//! a sign. A negated relation word bounds a counted stretch as the query
//! negates it (`not before the next 3 days` is from the stretch on), and a
//! Dutch sign before `geleden` compares with the point, as in English.
//! Reference: 2026-07-14.

use turbo_analysis::ViewId;
use turbo_analysis_layers::Relation;
use turbo_grammar::TimeAnnotator;
use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

/// A mention's surface, the document's relation and the query's comparison.
type Want = (&'static str, Relation, QueryComparisonOp);

fn document(lang: &str) -> TimeAnnotator {
    match lang {
        "es" => TimeAnnotator::spanish(),
        "nl" => TimeAnnotator::dutch(),
        _ => TimeAnnotator::english(),
    }
}

fn query(lang: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(lang)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

/// Every row must read `want` on both paths; every miss is listed.
fn check(lang: &str, rows: &[(&str, &[Want])]) {
    let reference = DateTime::parse("2026-07-14T00:00").unwrap();
    let (document, query) = (document(lang), query(lang));
    let mut misses = Vec::new();
    for &(text, want) in rows {
        let times = document.find(text, ViewId::SOURCE, Some(reference));
        let doc: Vec<(&str, Relation)> =
            times.spans.iter().map(|(i, span)| (&text[span.range()], times.get(i).modifier.relation)).collect();
        let plan = query.analyze(text).unwrap();
        let filters: Vec<(&str, QueryComparisonOp)> = plan
            .filters
            .iter()
            .filter(|f| matches!(f.payload, StructuredFilterPayload::Temporal(_)))
            .map(|f| (f.surface.as_str(), f.comparison))
            .collect();
        let want_doc: Vec<_> = want.iter().map(|&(s, r, _)| (s, r)).collect();
        let want_query: Vec<_> = want.iter().map(|&(s, _, op)| (s, op)).collect();
        if doc != want_doc || filters != want_query {
            misses.push(format!("{lang} {text:?}: document {doc:?}, query {filters:?}, want {want:?}"));
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// The document TIMEX bounds and the query's epoch bounds name the same
/// span on every row.
fn bounds(lang: &str, rows: &[&str]) {
    let reference = DateTime::parse("2026-07-14T00:00").unwrap();
    let mut misses = Vec::new();
    for &text in rows {
        let times = document(lang).find(text, ViewId::SOURCE, Some(reference));
        let doc: Vec<_> = times.spans.iter().map(|(i, _)| (times.get(i).start, times.get(i).end)).collect();
        let plan = query(lang).analyze(text).unwrap();
        let filters: Vec<_> = plan
            .filters
            .iter()
            .filter_map(|f| match &f.payload {
                StructuredFilterPayload::Temporal(t) => Some((t.start_epoch_seconds, t.end_epoch_seconds)),
                _ => None,
            })
            .collect();
        if doc != filters {
            misses.push(format!("{lang} {text:?}: document {doc:?}, query {filters:?}"));
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// A signed length in hours reads as a length on both paths, with no
/// epoch bound in the document or the query, where a signed clock
/// (`> 5 uur` alone in a document) would bound the time of day.
fn lengths(lang: &str, rows: &[(&str, &str)]) {
    let reference = DateTime::parse("2026-07-14T00:00").unwrap();
    let (document, query) = (document(lang), query(lang));
    let mut misses = Vec::new();
    for &(text, surface) in rows {
        let times = document.find(text, ViewId::SOURCE, Some(reference));
        let doc: Vec<_> = times
            .spans
            .iter()
            .filter(|(_, span)| &text[span.range()] == surface)
            .map(|(i, _)| (times.get(i).start, times.get(i).end))
            .collect();
        let plan = query.analyze(text).unwrap();
        let filters: Vec<_> = plan
            .filters
            .iter()
            .filter(|f| f.surface == surface)
            .filter_map(|f| match &f.payload {
                StructuredFilterPayload::Temporal(t) => Some((t.start_epoch_seconds, t.end_epoch_seconds)),
                _ => None,
            })
            .collect();
        if doc != [(None, None)] || filters != [(None, None)] {
            misses.push(format!("{lang} {text:?} {surface:?}: document {doc:?}, query {filters:?}"));
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// An English sign or relation word before a counted stretch keeps the
/// bound in a document, as in a query (#4729).
#[test]
fn english_signs_and_relation_words_bound_a_counted_stretch() {
    use QueryComparisonOp::{Gt, Gte, Lt, Lte, Range};
    use Relation::{After, Before, Less, More, None as Plain, Since, Until};
    check(
        "en",
        &[
            (">= next 3 days", &[(">= next 3 days", Since, Gte)]),
            ("> the next 3 days", &[("> the next 3 days", After, Gte)]),
            ("before the next 3 days", &[("before the next 3 days", Before, Lt)]),
            ("after the last 2 weeks", &[("after the last 2 weeks", After, Gte)]),
            ("<= next 2 hours", &[("<= next 2 hours", Until, Lt)]),
            ("> 3 days", &[("> 3 days", More, Gt)]),
            ("<= the 3 days", &[("<= the 3 days", Until, Lte)]),
            // The plain stretch and its neighbors read as before.
            ("next 3 days", &[("next 3 days", Plain, Range)]),
            ("3 days after 2026-07-14T15:00", &[("3 days after 2026-07-14T15:00", Plain, Range)]),
            ("from 3 to 5 days after 2026-07-14", &[("from 3 to 5 days after 2026-07-14", Plain, Range)]),
            // A comparison word keeps the duration it compared before.
            ("more than 3 days", &[("more than 3 days", More, Gt)]),
            ("less than 3 days", &[("less than 3 days", Less, Lt)]),
            // A negated relation word bounds the stretch as the query negates it.
            ("not before the next 3 days", &[("not before the next 3 days", Since, Gte)]),
            ("not after the last 3 days", &[("not after the last 3 days", Until, Lt)]),
            ("no earlier than the next 3 days", &[("no earlier than the next 3 days", Since, Gte)]),
            ("not later than the last 3 days", &[("not later than the last 3 days", Until, Lt)]),
        ],
    );
    bounds(
        "en",
        &[
            ">= next 3 days",
            "> the next 3 days",
            "before the next 3 days",
            "after the last 2 weeks",
            "<= next 2 hours",
            "> 3 days",
            "<= the 3 days",
            "not before the next 3 days",
            "not after the last 3 days",
            "no earlier than the next 3 days",
            "not later than the last 3 days",
        ],
    );
}

/// A Spanish sign or relation word before a counted stretch keeps the
/// bound in a document, as in a query (#4729).
#[test]
fn spanish_signs_and_relation_words_bound_a_counted_stretch() {
    use QueryComparisonOp::{Gte, Lt, Range};
    use Relation::{After, None as Plain, Since, Until};
    check(
        "es",
        &[
            ("> los próximos 3 días", &[("> los próximos 3 días", After, Gte)]),
            (">= los últimos 2 días", &[(">= los últimos 2 días", Since, Gte)]),
            ("después de los próximos 3 días", &[("después de los próximos 3 días", After, Gte)]),
            // The plain stretch reads as before.
            ("próximos 3 días", &[("próximos 3 días", Plain, Range)]),
            // A negated relation word bounds the stretch as the query negates it.
            ("no antes de los próximos 3 días", &[("no antes de los próximos 3 días", Since, Gte)]),
            ("no después de los últimos 3 días", &[("no después de los últimos 3 días", Until, Lt)]),
        ],
    );
    bounds(
        "es",
        &[
            "> los próximos 3 días",
            ">= los últimos 2 días",
            "después de los próximos 3 días",
            "no antes de los próximos 3 días",
            "no después de los últimos 3 días",
        ],
    );
}

/// A Dutch sign before a bare duration keeps the bound in a document, as
/// in a query (#4729), and before `geleden`, `later` or `vanaf` it
/// compares with the point the length moves to, as in English.
#[test]
fn dutch_signs_bound_a_counted_duration() {
    use QueryComparisonOp::{Eq, Gt, Gte, Lt, Lte, Range};
    use Relation::{After, Before, Less, More, None as Plain, Since, Until};
    check(
        "nl",
        &[
            ("> 3 dagen", &[("> 3 dagen", More, Gt)]),
            ("<= 3 dagen", &[("<= 3 dagen", Until, Lte)]),
            // The plain duration reads as before.
            ("3 dagen", &[("3 dagen", Plain, Eq)]),
            // Before `geleden` the sign compares with the point, as in English.
            ("> 3 dagen geleden", &[("> 3 dagen geleden", After, Gte)]),
            ("< 3 dagen geleden", &[("< 3 dagen geleden", Before, Lt)]),
            ("> 2 weken geleden", &[("> 2 weken geleden", After, Gte)]),
            ("< 5 uur geleden", &[("< 5 uur geleden", Before, Lt)]),
            ("< 3 dagen later", &[("< 3 dagen later", Before, Lt)]),
            ("< 3 dagen vanaf nu", &[("< 3 dagen vanaf nu", Before, Lt)]),
            ("> 3 dagen later", &[("> 3 dagen later", After, Gte)]),
            ("< 3 dagen vanaf morgen", &[("< 3 dagen vanaf morgen", Before, Lt)]),
            // `vanaf` before a place or an event moves nothing: the sign keeps its length.
            ("rit > 5 uur vanaf Brussel", &[("> 5 uur", More, Gt)]),
            ("bezorging < 2 uur vanaf bestelling", &[("< 2 uur", Less, Lt)]),
            ("garantie > 2 jaar vanaf aankoop", &[("> 2 jaar", More, Gt)]),
            // A month, a week or a year after `vanaf` is no point to move from.
            ("rit > 5 uur vanaf juli", &[("> 5 uur", More, Gt), ("vanaf juli", Since, Gte)]),
            ("rit > 5 uur vanaf volgende week", &[("> 5 uur", More, Gt), ("vanaf volgende week", Since, Gte)]),
            ("rit > 5 uur vanaf 2026", &[("> 5 uur", More, Gt), ("vanaf 2026", Since, Gte)]),
            ("rit > 5 uur vanaf 1 juli", &[("> 5 uur vanaf 1 juli", After, Gt)]),
            ("rit \u{2265} 5 uur", &[("\u{2265} 5 uur", Since, Gte)]),
            ("rit \u{2264} 2 uur vanaf Brussel", &[("\u{2264} 2 uur", Until, Lte)]),
            // A day that opens a range after `vanaf` is no point to move from either.
            (
                "rit > 5 uur vanaf 1 juli tot 1 september",
                &[("> 5 uur", More, Gt), ("vanaf 1 juli tot 1 september", Plain, Range)],
            ),
            (
                "rit > 5 uur vanaf maandag t/m vrijdag",
                &[("> 5 uur", More, Gt), ("vanaf maandag t/m vrijdag", Plain, Range)],
            ),
            (
                "bezorging < 2 uur vanaf 1 juli 2026 tot 1 september 2026",
                &[("< 2 uur", Less, Lt), ("vanaf 1 juli 2026 tot 1 september 2026", Plain, Range)],
            ),
            ("rit > 5 uur vanaf maandag", &[("> 5 uur vanaf maandag", After, Gt)]),
            ("rit > 5 uur vanaf zondagavond", &[("> 5 uur vanaf zondagavond", After, Gt)]),
            ("< 3 dagen vanaf kerst", &[("< 3 dagen vanaf kerst", Before, Lt)]),
            // A negated relation word bounds a counted stretch as the query negates it.
            ("niet na de afgelopen 3 dagen", &[("niet na de afgelopen 3 dagen", Until, Lt)]),
            ("niet voor komende 3 dagen", &[("niet voor komende 3 dagen", Since, Gte)]),
        ],
    );
    check(
        "en",
        &[
            ("> 3 days ago", &[("> 3 days ago", After, Gte)]),
            ("< 3 days ago", &[("< 3 days ago", Before, Lt)]),
            ("< 3 days later", &[("< 3 days later", Before, Lt)]),
        ],
    );
    bounds("nl", &["> 3 dagen", "<= 3 dagen", "niet na de afgelopen 3 dagen", "niet voor komende 3 dagen"]);
    lengths(
        "nl",
        &[
            ("rit > 5 uur vanaf Brussel", "> 5 uur"),
            ("rit >= 5 uur", ">= 5 uur"),
            ("rit \u{2265} 5 uur", "\u{2265} 5 uur"),
            ("rit \u{2264} 2 uur", "\u{2264} 2 uur"),
            ("ritten \u{2264} 2 uur in juli", "\u{2264} 2 uur"),
            ("\u{2264} 2 uur vanaf Utrecht", "\u{2264} 2 uur"),
            ("rit \u{2265} 5 uur vanaf juli", "\u{2265} 5 uur"),
            ("rit > 5 uur vanaf 1 juli tot 1 september", "> 5 uur"),
            ("rit > 5 uur vanaf maandag t/m vrijdag", "> 5 uur"),
        ],
    );
}

/// A Spanish relation word or counted move before a timestamp reads the
/// whole literal, its seconds, fraction and zone with it, on both paths,
/// as `before` and `3 days before` do in English.
#[test]
fn spanish_bounds_before_a_timestamp_keep_its_seconds_and_zone() {
    use QueryComparisonOp::{Lt, Range};
    use Relation::{Before, None as Plain};
    let rows: &[(&str, &[Want])] = &[
        ("antes de 2026-07-14T15:00:30", &[("antes de 2026-07-14T15:00:30", Before, Lt)]),
        ("antes de 2026-07-14T15:00:30Z", &[("antes de 2026-07-14T15:00:30Z", Before, Lt)]),
        ("antes del 2026-07-14T15:00:30.123Z", &[("antes del 2026-07-14T15:00:30.123Z", Before, Lt)]),
        ("antes de 2026-07-14T15:00+02:00", &[("antes de 2026-07-14T15:00+02:00", Before, Lt)]),
        ("antes de 2026-07-14T15:00:30-0500", &[("antes de 2026-07-14T15:00:30-0500", Before, Lt)]),
        ("3 días antes de 2026-07-14T15:00:30", &[("3 días antes de 2026-07-14T15:00:30", Plain, Range)]),
        ("2 horas antes de 2026-07-14T15:00:30Z", &[("2 horas antes de 2026-07-14T15:00:30Z", Plain, Range)]),
    ];
    check("es", rows);
    // A moved instant has no end in a document and one second in a query.
    bounds("es", &rows[..5].iter().map(|&(text, _)| text).collect::<Vec<_>>());
}

/// A count split by a slash or a dash (`1/2 days`, `2-3 days`) moves no
/// timestamp: the timestamp keeps the relation's bound on both paths,
/// while a dash with no digit before it leaves the count whole.
#[test]
fn a_split_count_before_a_timestamp_keeps_the_relation_bound() {
    use QueryComparisonOp::{Eq, Lt, Range};
    use Relation::{Before, None as Plain};
    const BOUND: Want = ("before 2026-07-14T15:00", Before, Lt);
    check(
        "en",
        &[
            ("2-3 days before 2026-07-14T15:00", &[BOUND]),
            ("2\u{2013}3 days before 2026-07-14T15:00", &[("3 days", Plain, Eq), BOUND]),
            ("1/2 days before 2026-07-14T15:00", &[("1/2 days", Plain, Eq), BOUND]),
            ("-3 days before 2026-07-14T15:00", &[("3 days before 2026-07-14T15:00", Plain, Range)]),
            // A span spelled with spaces is a span too; a dash with no count before it is not.
            ("2 to 3 days before 2026-07-14T15:00", &[("3 days", Plain, Eq), BOUND]),
            ("2 or 3 days before 2026-07-14T15:00", &[("3 days", Plain, Eq), BOUND]),
            ("2 - 3 days before 2026-07-14T15:00", &[("3 days", Plain, Eq), BOUND]),
            ("2\u{2014}3 days before 2026-07-14T15:00", &[("3 days", Plain, Eq), BOUND]),
            ("backup - 3 days before 2026-07-14T15:00", &[("3 days before 2026-07-14T15:00", Plain, Range)]),
        ],
    );
    const ANTES: Want = ("antes de 2026-07-14T15:00", Before, Lt);
    check(
        "es",
        &[
            ("2-3 días antes de 2026-07-14T15:00", &[ANTES]),
            ("2 a 3 días antes de 2026-07-14T15:00", &[("3 días", Plain, Eq), ANTES]),
            ("7 u 8 días antes de 2026-07-14T15:00", &[("8 días", Plain, Eq), ANTES]),
        ],
    );
}

/// An age after a Dutch sign stays the one age quantity it is after `<=`,
/// whatever the sign's spelling: the signed length gives way to `3 dagen
/// oud` after `\u{2264}`, `\u{2265}` and a spaced `> =` too.
#[test]
fn a_dutch_sign_keeps_an_age() {
    use QueryComparisonOp::{Gte, Lte};
    let query = query("nl");
    let mut misses = Vec::new();
    for (text, op) in [
        ("<= 3 dagen oud", Lte),
        ("\u{2264} 3 dagen oud", Lte),
        ("\u{2265} 3 dagen oud", Gte),
        ("\u{2264} 30 dagen oud", Lte),
        ("> = 3 dagen oud", Gte),
        ("kinderen \u{2264} 5 jaar oud", Lte),
        ("documenten \u{2264} 3 dagen oud", Lte),
        ("bestanden \u{2265} 2 weken oud", Gte),
    ] {
        let plan = query.analyze(text).unwrap();
        let temporal = plan.filters.iter().any(|f| matches!(f.payload, StructuredFilterPayload::Temporal(_)));
        if temporal || plan.filters.len() != 1 || plan.filters[0].comparison != op || plan.free_text.contains("oud") {
            misses.push(format!("{text:?}: {:?}, free text {:?}", plan.filters, plan.free_text));
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// A Dutch slanted sign before a length reads the length, as `\u{2264}`
/// and `<=` do, and not a clock bound; before an age it reads the age.
#[test]
fn dutch_slanted_sign_reads_a_length() {
    let query = query("nl");
    let mut misses = Vec::new();
    for (slanted, twin) in [
        ("rit \u{2a7d} 5 uur", "rit \u{2264} 5 uur"),
        ("rit \u{2a7e} 5 uur", "rit \u{2265} 5 uur"),
        ("rit \u{2a7d}2 uur", "rit \u{2264}2 uur"),
        ("\u{2a7e} 2 uur per dag", "\u{2265} 2 uur per dag"),
        ("\u{2a7e} 24 uur 7 dagen", "\u{2265} 24 uur 7 dagen"),
        ("rit \u{2a7d} 90 min", "rit \u{2264} 90 min"),
        ("\u{2a7d} 3 dagen oud", "\u{2264} 3 dagen oud"),
        ("\u{2a7e} 17:00", "\u{2265} 17:00"),
    ] {
        let (got, want) = (query.analyze(slanted).unwrap(), query.analyze(twin).unwrap());
        let (a, b) = (got.filters.iter(), want.filters.iter());
        let same = a.len() == b.len() && a.zip(b).all(|(x, y)| x.comparison == y.comparison && x.payload == y.payload);
        if !same || got.free_text != want.free_text {
            misses.push(format!("{slanted:?}: {:?}, want {:?}", got.filters, want.filters));
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// A sum of lengths before a timestamp is one length: its last term alone
/// moves no instant (`1 day and 12 hours before 2026-12-25T15:00` is not
/// 03:00 that day), so the sum keeps its own reading and the timestamp the
/// relation's bound on both paths. One counted length still moves it.
#[test]
fn a_sum_of_lengths_before_a_timestamp_moves_no_instant_by_its_last_term() {
    use QueryComparisonOp::{Eq, Gt, Lt, Range};
    use Relation::{After, Before, None as Plain};
    const BOUND: Want = ("before 2026-12-25T15:00", Before, Lt);
    const AFTER: Want = ("after 2026-07-20T10:00", After, Gt);
    check(
        "en",
        &[
            ("1 day and 12 hours before 2026-12-25T15:00", &[("1 day and 12 hours", Plain, Eq), BOUND]),
            ("2 days and 3 hours after 2026-07-20T10:00", &[("2 days and 3 hours", Plain, Eq), AFTER]),
            ("2 days 3 hours after 2026-07-20T10:00", &[("2 days 3 hours", Plain, Eq), AFTER]),
            ("2 days, 3 hours after 2026-07-20T10:00", &[("2 days, 3 hours", Plain, Eq), AFTER]),
            ("1 hour and 30 minutes before 2026-12-25T15:00", &[("1 hour and 30 minutes", Plain, Eq), BOUND]),
            // Any unit word of the time lexicon closes a term, whatever its case.
            ("1 month and 2 days before 2026-12-25T15:00", &[("1 month and 2 days", Plain, Eq), BOUND]),
            ("2 months 3 days before 2026-12-25T15:00", &[("2 months 3 days", Plain, Eq), BOUND]),
            ("one month and 2 days before 2026-12-25T15:00", &[("one month and 2 days", Plain, Eq), BOUND]),
            ("1 hr and 30 minutes before 2026-12-25T15:00", &[("1 hr and 30 minutes", Plain, Eq), BOUND]),
            ("1 wk and 2 days before 2026-12-25T15:00", &[("1 wk and 2 days", Plain, Eq), BOUND]),
            ("1 fortnight and 2 days before 2026-12-25T15:00", &[("1 fortnight and 2 days", Plain, Eq), BOUND]),
            ("1 Year and 3 days after 2026-07-20T10:00", &[("1 Year and 3 days", Plain, Eq), AFTER]),
            // A one letter unit after its count closes a term too.
            ("1h 30 minutes before 2026-12-25T15:00", &[("1h 30 minutes", Plain, Eq), BOUND]),
            ("1h and 30 minutes before 2026-12-25T15:00", &[("1h and 30 minutes", Plain, Eq), BOUND]),
            ("2d 3 hours before 2026-12-25T15:00", &[("2d 3 hours", Plain, Eq), BOUND]),
            ("1w 2 days before 2026-12-25T15:00", &[("1w 2 days", Plain, Eq), BOUND]),
            ("1y 2 days before 2026-12-25T15:00", &[("1y 2 days", Plain, Eq), BOUND]),
            // Controls: one length moves the instant, also after a word that is no unit.
            ("12 hours before 2026-12-25T15:00", &[("12 hours before 2026-12-25T15:00", Plain, Range)]),
            ("backup and 12 hours before 2026-12-25T15:00", &[("12 hours before 2026-12-25T15:00", Plain, Range)]),
            ("plan h and 12 hours before 2026-12-25T15:00", &[("12 hours before 2026-12-25T15:00", Plain, Range)]),
            ("page 2 of 3 days before 2026-12-25T15:00", &[("3 days before 2026-12-25T15:00", Plain, Range)]),
            ("v2 to 3 days before 2026-12-25T15:00", &[("3 days before 2026-12-25T15:00", Plain, Range)]),
        ],
    );
    check(
        "es",
        &[
            (
                "1 día y 12 horas antes de 2026-12-25T15:00",
                &[("1 día y 12 horas", Plain, Eq), ("antes de 2026-12-25T15:00", Before, Lt)],
            ),
            (
                "1 dia y 12 horas antes de 2026-12-25T15:00",
                &[("1 dia y 12 horas", Plain, Eq), ("antes de 2026-12-25T15:00", Before, Lt)],
            ),
            (
                "2 DÍAS Y 3 HORAS ANTES DE 2026-12-25T15:00",
                &[("2 DÍAS Y 3 HORAS", Plain, Eq), ("ANTES DE 2026-12-25T15:00", Before, Lt)],
            ),
            (
                "1 mes y 2 días antes de 2026-12-25T15:00",
                &[("1 mes y 2 días", Plain, Eq), ("antes de 2026-12-25T15:00", Before, Lt)],
            ),
            (
                "1 h y 30 minutos antes de 2026-12-25T15:00",
                &[("1 h y 30 minutos", Plain, Eq), ("antes de 2026-12-25T15:00", Before, Lt)],
            ),
            (
                "1 h 30 minutos antes de 2026-12-25T15:00",
                &[("1 h 30 minutos", Plain, Eq), ("antes de 2026-12-25T15:00", Before, Lt)],
            ),
        ],
    );
}
