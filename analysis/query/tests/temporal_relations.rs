//! Relational phrases around a temporal filter. Each keeps its
//! relation as the filter's comparison, and a `no` or `not` right before
//! one keeps its bound and flips the comparison, so the named time itself
//! is in: `not before 3pm` is from 3pm on, `no later than 3pm` up to and
//! at 3pm. A clock time is an instant, as for `after 3pm` and `before 3pm`.

use turbo_analysis_layers::Relation;
use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

/// The surface, comparison, bounds and relation of a temporal filter.
type Row = (String, QueryComparisonOp, Option<i64>, Option<i64>, Relation);

fn local(s: &str) -> Option<i64> {
    Some(DateTime::parse(s).unwrap().local_seconds())
}

fn on_2026_07_14() -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 14).unwrap()).build().unwrap()
}

/// The query's one temporal filter.
fn row(analyzer: &OnePassQueryAnalyzer, query: &str) -> Row {
    let plan = analyzer.analyze(query).unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
    let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{query}: {filter:?}") };
    assert_eq!(&query[filter.span.range()], filter.surface, "{query:?}");
    (filter.surface.clone(), filter.comparison, t.start_epoch_seconds, t.end_epoch_seconds, t.modifier.relation)
}

type Case = (&'static str, QueryComparisonOp, Option<i64>, Option<i64>, Relation);

/// Each query must be one filter over the whole query; every miss is
/// listed.
fn check(cases: &[Case]) {
    let analyzer = on_2026_07_14();
    let misses: Vec<String> = cases
        .iter()
        .filter_map(|&(query, comparison, start, end, relation)| {
            let got = row(&analyzer, query);
            let want = (query.to_owned(), comparison, start, end, relation);
            (got != want).then(|| format!("{query}: got {got:?}, want {want:?}"))
        })
        .collect();
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

#[test]
fn negation_accepts_whitespace_between_adjacent_tokens() {
    check(&[
        ("no     later than 3pm", QueryComparisonOp::Lte, None, THREE_PM, Relation::Until),
        ("no\u{2003}\u{2003}later than 3pm", QueryComparisonOp::Lte, None, THREE_PM, Relation::Until),
        ("not     before 3pm", QueryComparisonOp::Gte, THREE_PM, None, Relation::Since),
    ]);
}

const THREE_PM: Option<i64> = Some(54_000);

#[test]
fn english_relations_at_a_clock_time() {
    use QueryComparisonOp::{Gt, Gte, Lt, Lte};
    use Relation::{After, Before, Since, Until};
    check(&[
        // As before: the plain relations.
        ("after 3pm", Gt, THREE_PM, None, After),
        ("before 3pm", Lt, None, THREE_PM, Before),
        ("since 3pm", Gte, THREE_PM, None, Since),
        // `later than` is `after`, `earlier than` is `before`.
        ("later than 3pm", Gt, THREE_PM, None, After),
        ("earlier than 3pm", Lt, None, THREE_PM, Before),
        // At or before 3pm: 3pm itself is in.
        ("no later than 3pm", Lte, None, THREE_PM, Until),
        ("not later than 3pm", Lte, None, THREE_PM, Until),
        ("not after 3pm", Lte, None, THREE_PM, Until),
        // At or after 3pm.
        ("no earlier than 3pm", Gte, THREE_PM, None, Since),
        ("not earlier than 3pm", Gte, THREE_PM, None, Since),
        ("not before 3pm", Gte, THREE_PM, None, Since),
        ("not until 3pm", Gte, THREE_PM, None, Since),
        ("3pm or later", Gte, THREE_PM, None, Since),
    ]);
}

#[test]
fn spanish_relations() {
    use QueryComparisonOp::{Gt, Gte, Lt};
    use Relation::{After, Before, Since};
    check(&[
        ("antes de las 3 de la tarde", Lt, None, THREE_PM, Before),
        ("después de las 3 de la tarde", Gt, THREE_PM, None, After),
        ("antes del lunes", Lt, None, local("2026-07-20T00:00"), Before),
        // `después de` a year is after its end, as `after 2016` is.
        ("después de 2016", Gte, local("2017-01-01T00:00"), None, After),
        ("despues de 2016", Gte, local("2017-01-01T00:00"), None, After),
        ("desde 2016", Gte, local("2016-01-01T00:00"), None, Since),
        ("hasta 2016", Lt, None, local("2016-01-01T00:00"), Before),
        ("no antes de las 3 de la tarde", Gte, THREE_PM, None, Since),
    ]);
}

/// `as late as`, `as early as`, `<=` and `>=` reach the grammar, which
/// reads them as `Until` and `Since`. The tokenizer drops `<=` and
/// `>=`, so the window takes them in from the text.
#[test]
fn as_late_as_and_signed_bounds() {
    use QueryComparisonOp::{Gte, Lte};
    use Relation::{Since, Until};
    let end_of_2016 = local("2017-01-01T00:00");
    use QueryComparisonOp::Lt;
    check(&[
        ("as late as 3pm", Lte, None, THREE_PM, Until),
        ("<= 3pm", Lte, None, THREE_PM, Until),
        ("<=3pm", Lte, None, THREE_PM, Until),
        ("as early as 3pm", Gte, THREE_PM, None, Since),
        (">= 3pm", Gte, THREE_PM, None, Since),
        // A calendar year ends at the first instant of the next year.
        ("as late as 2016", Lt, None, end_of_2016, Until),
        ("<= 2016", Lt, None, end_of_2016, Until),
        (">= 2016", Gte, local("2016-01-01T00:00"), None, Since),
        ("as early as tomorrow", Gte, local("2026-07-15T00:00"), None, Since),
        (">= tomorrow", Gte, local("2026-07-15T00:00"), None, Since),
    ]);
    let analyzer = on_2026_07_14();
    for (query, surface, op, start, end, relation) in [
        ("as late as tomorrow", "as late as tomorrow", Lt, None, local("2026-07-16T00:00"), Until),
        ("<= tomorrow", "<= tomorrow", Lt, None, local("2026-07-16T00:00"), Until),
        ("<= monday", "<= monday", Lt, None, local("2026-07-21T00:00"), Until),
        ("flights at <= tomorrow", "<= tomorrow", Lt, None, local("2026-07-16T00:00"), Until),
        ("flights at >= tomorrow", ">= tomorrow", Gte, local("2026-07-15T00:00"), None, Since),
        ("not as late as tomorrow", "not as late as tomorrow", Gte, local("2026-07-16T00:00"), None, Since),
        ("not <= 3 weeks from tomorrow", "not <= 3 weeks from tomorrow", Gte, local("2026-08-06T00:00"), None, Since),
    ] {
        assert_eq!(row(&analyzer, query), (surface.to_owned(), op, start, end, relation), "{query}");
    }
}

#[test]
fn strict_signed_bounds_exclude_the_named_time() {
    use QueryComparisonOp::{Gt, Gte, Lt};
    use Relation::{After, Before};
    check(&[
        ("< 2016", Lt, None, local("2016-01-01T00:00"), Before),
        ("> 2016", Gte, local("2017-01-01T00:00"), None, After),
        ("<3pm", Lt, None, THREE_PM, Before),
        ("> 3pm", Gt, THREE_PM, None, After),
        ("< tomorrow", Lt, None, local("2026-07-15T00:00"), Before),
    ]);
    assert_eq!(
        row(&on_2026_07_14(), "café on > tomorrow"),
        ("> tomorrow".to_owned(), Gte, local("2026-07-16T00:00"), None, After)
    );
}

/// `> =` and `< =` reach the window as `>=` and `<=` do. A spaced `>` at
/// the start of a quoted line, and a sign with an address before its time,
/// leave the time a plain range; a glued `>=` there still compares.
#[test]
fn spaced_inclusive_signs_reach_the_window() {
    use QueryComparisonOp::{Gte, Lt, Range};
    use Relation::{None as Plain, Since, Until};
    let (y2016, y2017) = (local("2016-01-01T00:00"), local("2017-01-01T00:00"));
    check(&[
        ("> = 2016", Gte, y2016, None, Since),
        ("< =2016", Lt, None, y2017, Until),
        (">\t= tomorrow", Gte, local("2026-07-15T00:00"), None, Since),
    ]);
    let analyzer = on_2026_07_14();
    for (query, surface, op, start, end, relation) in [
        ("flights > = 2016", "> = 2016", Gte, y2016, None, Since),
        ("mail\n> = 2016", "2016", Range, y2016, y2017, Plain),
        ("mail\n>=2016", ">=2016", Gte, y2016, None, Since),
        ("status > http://x.example/y 2016", "2016", Range, y2016, y2017, Plain),
    ] {
        assert_eq!(row(&analyzer, query), (surface.to_owned(), op, start, end, relation), "{query:?}");
    }
}

/// A window that reaches through a glued closing bracket keeps only the
/// mentions that end within its own tokens: in `<tomorrow/release/2016>`
/// the year belongs to its own window, once.
#[test]
fn a_bracket_extended_window_keeps_its_own_mentions() {
    use QueryComparisonOp::Range;
    let plan = on_2026_07_14().analyze("<tomorrow/release/2016>").unwrap();
    let got: Vec<_> = plan.filters.iter().map(|f| (f.surface.as_str(), f.comparison)).collect();
    assert_eq!(got, [("tomorrow", Range), ("2016", Range)]);
}

/// A `<` or `>` that ends another operator (`->`, `=>`, `<>`, `!>`,
/// `!>=`, `<<=`) compares nothing: the time stays a plain range, at the
/// start of the window as inside it.
#[test]
fn a_sign_inside_another_operator_is_no_bound() {
    use QueryComparisonOp::Range;
    let analyzer = on_2026_07_14();
    let (y2015, y2016, y2017) = (local("2015-01-01T00:00"), local("2016-01-01T00:00"), local("2017-01-01T00:00"));
    let tomorrow = ("tomorrow".to_owned(), Range, local("2026-07-15T00:00"), local("2026-07-16T00:00"));
    let year = ("2016".to_owned(), Range, y2016, y2017);
    let monday = ("lunes".to_owned(), Range, local("2026-07-20T00:00"), local("2026-07-21T00:00"));
    let ranges = |query: &str| -> Vec<_> {
        let plan = analyzer.analyze(query).unwrap();
        let ranges = plan.filters.iter().map(|f| match &f.payload {
            StructuredFilterPayload::Temporal(t) => {
                (f.surface.clone(), f.comparison, t.start_epoch_seconds, t.end_epoch_seconds)
            }
            other => panic!("{query}: {other:?}"),
        });
        ranges.collect()
    };
    for (query, want) in [
        ("-> tomorrow", vec![tomorrow.clone()]),
        ("=> 2016", vec![year.clone()]),
        ("<> 2016", vec![year.clone()]),
        ("!> 2016", vec![year.clone()]),
        ("=< 2016", vec![year.clone()]),
        ("!>= 2016", vec![year.clone()]),
        ("<<= 2016", vec![year.clone()]),
        ("!<= el lunes", vec![monday.clone()]),
        ("2015 -> 2016", vec![("2015".to_owned(), Range, y2015, y2016), year.clone()]),
    ] {
        assert_eq!(ranges(query), want, "{query}");
    }
}

/// `a partir de` is `desde` (from the named time on) and `posterior a` is
/// `después de` (after it ends), on a year as on a clock time or a day.
#[test]
fn spanish_a_partir_de_and_posterior_a() {
    use QueryComparisonOp::{Gt, Gte};
    use Relation::{After, Since};
    check(&[
        ("a partir de 2016", Gte, local("2016-01-01T00:00"), None, Since),
        ("posterior a 2016", Gte, local("2017-01-01T00:00"), None, After),
        ("a partir de las 3 de la tarde", Gte, THREE_PM, None, Since),
        ("posterior a las 3 de la tarde", Gt, THREE_PM, None, After),
        ("a partir de mañana", Gte, local("2026-07-15T00:00"), None, Since),
        ("a partir del lunes", Gte, local("2026-07-20T00:00"), None, Since),
        ("posterior al lunes", Gte, local("2026-07-21T00:00"), None, After),
        ("posterior al 15 de julio", Gte, local("2026-07-16T00:00"), None, After),
        ("anterior al lunes", QueryComparisonOp::Lt, None, local("2026-07-20T00:00"), Relation::Before),
        ("2016 o posterior", Gte, local("2016-01-01T00:00"), None, Since),
    ]);
    let analyzer = on_2026_07_14();
    let plan = analyzer.analyze("vuelos a partir de 2016").unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{:?}", plan.filters) };
    assert_eq!((filter.surface.as_str(), filter.comparison), ("a partir de 2016", Gte));
    // Either word with no time after it is no filter.
    for query in ["la parte posterior del coche", "partir el pan"] {
        let plan = analyzer.analyze(query).unwrap();
        assert!(!plan.filters.iter().any(|f| matches!(f.payload, StructuredFilterPayload::Temporal(_))), "{plan:?}");
    }
}

/// A day or a year: the negated phrase has the plain phrase's bound with
/// the other comparison, so the two split the time line between them.
#[test]
fn a_negated_bound_keeps_the_plain_bound() {
    use QueryComparisonOp::{Gt, Gte, Lt, Lte};
    let analyzer = on_2026_07_14();
    for (plain, negated) in [
        ("later than tomorrow", "no later than tomorrow"),
        ("after tomorrow", "not after tomorrow"),
        ("earlier than tomorrow", "no earlier than tomorrow"),
        ("before tomorrow", "not before tomorrow"),
        ("later than 2016", "no later than 2016"),
        ("before Monday", "not before Monday"),
        ("después de 2016", "no después de 2016"),
        ("posterior al lunes", "no posterior al lunes"),
    ] {
        let (surface, op, start, end, _) = row(&analyzer, plain);
        assert_eq!(surface, plain);
        let flipped = match op {
            Gt => Lte,
            Gte => Lt,
            Lt => Gte,
            Lte => Gt,
            other => panic!("{plain}: {other:?}"),
        };
        let (surface, op, start_n, end_n, _) = row(&analyzer, negated);
        assert_eq!((surface.as_str(), op, start_n, end_n), (negated, flipped, end, start), "{negated}");
    }
    // The bounds that do not depend on where an `after` day ends.
    check(&[
        ("no earlier than tomorrow", Gte, local("2026-07-15T00:00"), None, Relation::Since),
        ("no later than 2016", Lt, None, local("2017-01-01T00:00"), Relation::Before),
    ]);
}

/// `earlier` reaches the grammar now, so `earlier today` is the first
/// part of today, as `later today` is its second, and not all of today.
#[test]
fn earlier_today_is_the_first_part_of_today() {
    use QueryComparisonOp::Range;
    check(&[
        ("earlier today", Range, local("2026-07-14T00:00"), local("2026-07-14T12:00"), Relation::None),
        ("later today", Range, local("2026-07-14T12:00"), local("2026-07-15T00:00"), Relation::None),
        // This week up to the reference.
        ("earlier this week", Range, local("2026-07-13T00:00"), local("2026-07-14T00:00"), Relation::None),
    ]);
}

#[test]
fn a_no_that_is_not_next_to_the_relation_changes_nothing() {
    let analyzer = on_2026_07_14();
    let plan = analyzer.analyze("no meetings before 3pm").unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{:?}", plan.filters) };
    assert_eq!((filter.surface.as_str(), filter.comparison), ("before 3pm", QueryComparisonOp::Lt));
    // A Spanish relation word with no time after it is no filter.
    let plan = analyzer.analyze("vuelos desde Madrid").unwrap();
    assert!(!plan.filters.iter().any(|f| matches!(f.payload, StructuredFilterPayload::Temporal(_))), "{plan:?}");
}

#[test]
fn spanish_signed_bounds_include_the_article_in_the_span() {
    use QueryComparisonOp::Lt;
    use Relation::{Before, Until};
    check(&[
        ("< el lunes", Lt, None, local("2026-07-20T00:00"), Before),
        ("< las 3 de la tarde", Lt, None, THREE_PM, Before),
        ("<= el lunes", Lt, None, local("2026-07-21T00:00"), Until),
    ]);
}

#[test]
fn inclusive_upper_bounds_respect_period_ends_and_instants() {
    let analyzer = on_2026_07_14();
    for (query, expected_op, boundary, inclusive) in [
        ("<= 2016", QueryComparisonOp::Lt, local("2017-01-01T00:00"), false),
        ("<= the first 10 days of 2026", QueryComparisonOp::Lt, local("2026-01-11T00:00"), false),
        ("<= tomorrow", QueryComparisonOp::Lt, local("2026-07-16T00:00"), false),
        // A date moved by weeks or months is one whole day, as `tomorrow` is.
        ("<= 3 weeks from tomorrow", QueryComparisonOp::Lt, local("2026-08-06T00:00"), false),
        ("as late as 2 months from today", QueryComparisonOp::Lt, local("2026-09-15T00:00"), false),
        ("<= 3pm", QueryComparisonOp::Lte, THREE_PM, true),
    ] {
        let plan = analyzer.analyze(query).unwrap();
        let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{query}: {filter:?}") };
        assert_eq!(filter.surface, query);
        assert_eq!(t.start_epoch_seconds, None, "{query}");
        assert_eq!(
            (filter.comparison, t.end_epoch_seconds, t.end_inclusive),
            (expected_op, boundary, inclusive),
            "{query}"
        );
        let end = t.end_epoch_seconds.unwrap();
        let includes = |second| second < end || (t.end_inclusive && second == end);
        assert!(includes(end - 1), "{query}");
        assert_eq!(includes(end), inclusive, "{query}");
        assert!(!includes(end + 1), "{query}");
    }
}

/// After any sign, an article and a bare number stay a quantity, and the
/// weekday before the sign stays a plain day.
#[test]
fn spanish_comparison_punctuation_does_not_turn_quantities_into_clocks() {
    let analyzer = on_2026_07_14();
    for (query, quantity) in [
        ("ventas del lunes > el 3% del total", Some("3%")),
        ("ventas el lunes > el 5 por ciento", None),
        ("avance del lunes > los 3 km", Some("3 km")),
        ("ventas del lunes < el 3% del total", Some("3%")),
        ("ventas del lunes >= el 3% del total", Some("3%")),
        ("avance del lunes <= los 3 km", Some("3 km")),
        ("-> el lunes", None),
    ] {
        let plan = analyzer.analyze(query).unwrap();
        let temporal: Vec<_> =
            plan.filters.iter().filter(|f| matches!(f.payload, StructuredFilterPayload::Temporal(_))).collect();
        let [filter] = temporal.as_slice() else { panic!("{query}: {temporal:?}") };
        let StructuredFilterPayload::Temporal(t) = &filter.payload else { unreachable!() };
        assert_eq!(t.modifier.relation, Relation::None, "{query}: {filter:?}");
        assert_eq!(filter.surface, "lunes", "{query}");
        assert_eq!(filter.comparison, QueryComparisonOp::Range, "{query}");
        assert_eq!(t.start_epoch_seconds, local("2026-07-20T00:00"), "{query}");
        assert_eq!(t.end_epoch_seconds, local("2026-07-21T00:00"), "{query}");
        let quantities: Vec<_> = plan
            .filters
            .iter()
            .filter(|f| matches!(f.payload, StructuredFilterPayload::Quantity { .. }))
            .map(|f| f.surface.as_str())
            .collect();
        assert_eq!(quantities, quantity.as_slice(), "{query}");
    }
}

/// `<=` takes its own instant in only at a clock. A part of the day, or the
/// start, middle or end of a day, is bound at its exclusive end, as `no later
/// than` the same time is.
#[test]
fn an_upper_bound_on_a_part_of_the_day_excludes_its_end() {
    use QueryComparisonOp::{Gte, Lt, Lte};
    use Relation::{Before, Since, Until};
    check(&[
        ("as late as tonight", Lt, None, local("2026-07-15T00:00"), Until),
        ("<= this evening", Lt, None, local("2026-07-14T20:00"), Until),
        ("as late as tomorrow morning", Lt, None, local("2026-07-15T12:00"), Until),
        ("<= early monday", Lt, None, local("2026-07-20T12:00"), Until),
        ("as late as late tomorrow", Lt, None, local("2026-07-16T00:00"), Until),
        ("<= mid tomorrow", Lt, None, local("2026-07-15T14:00"), Until),
        ("<= the end of tomorrow", Lt, None, local("2026-07-16T00:00"), Until),
        ("<= esta noche", Lt, None, local("2026-07-15T00:00"), Until),
        ("not as late as tonight", Gte, local("2026-07-15T00:00"), None, Since),
        ("no later than tonight", Lt, None, local("2026-07-15T00:00"), Before),
        ("not after the end of tomorrow", Lt, None, local("2026-07-16T00:00"), Before),
        // A clock is an instant, and `<=` takes it in.
        ("as late as tomorrow at 5pm", Lte, None, local("2026-07-15T17:00"), Until),
        ("<= 2026-07-14 15:00", Lte, None, local("2026-07-14T15:00"), Until),
        ("<= 3 hours from now", Lte, None, local("2026-07-14T03:00"), Until),
        ("<= now", Lte, None, local("2026-07-14T00:00"), Until),
    ]);
}

#[test]
fn comparison_preserves_an_iso_timestamp_as_an_instant() {
    use QueryComparisonOp::{Gt, Gte, Lt, Lte, Range};
    use Relation::{After, Before, None as Unmodified, Since, Until};
    let analyzer = on_2026_07_14();
    let timestamp = "2026-07-14T15:00";
    let at = local(timestamp);
    for (sign, op, relation, start, end) in [
        ("> ", Gt, After, at, None),
        (">=", Gte, Since, at, None),
        ("< ", Lt, Before, None, at),
        ("<=", Lte, Until, None, at),
        ("", Range, Unmodified, at, local("2026-07-14T15:01")),
    ] {
        let query = format!("{sign}{timestamp}");
        assert_eq!(row(&analyzer, &query), (query, op, start, end, relation));
    }
}

#[test]
fn comparison_preserves_a_zoned_iso_timestamp_as_an_instant() {
    use QueryComparisonOp::{Gt, Gte, Lt, Lte};
    use Relation::{After, Before, Since, Until};
    let analyzer = on_2026_07_14();
    let timestamp = "2026-07-14T15:00Z";
    let at = local("2026-07-14T15:00");
    for (sign, op, relation, start, end) in [
        ("> ", Gt, After, at, None),
        (">=", Gte, Since, at, None),
        ("< ", Lt, Before, None, at),
        ("<=", Lte, Until, None, at),
    ] {
        let query = format!("{sign}{timestamp}");
        assert_eq!(row(&analyzer, &query), (query, op, start, end, relation));
    }
}

/// A fraction of a second (or of a minute) keeps the sign and the
/// instant at second grain: it never widens to the whole day.
#[test]
fn fractional_timestamps_keep_their_sign_at_the_whole_second() {
    use QueryComparisonOp::{Gt, Gte, Lt, Lte, Range};
    use Relation::{After, Before, None as Plain, Since, Until};
    let at = local("2026-07-14T15:00:00");
    check(&[
        ("> 2026-07-14T15:00:00.123Z", Gt, at, None, After),
        ("< 2026-07-14T15:00:00.123Z", Lt, None, at, Before),
        (">=2026-07-14T15:00:00,5", Gte, at, None, Since),
        ("<= 2026-07-14T15:00:00.123+02:00", Lte, None, at, Until),
        ("2026-07-14T15:00:00.123Z", Range, at, local("2026-07-14T15:00:01"), Plain),
        ("> 2026-07-14T09:30,5Z", Gt, local("2026-07-14T09:30:30"), None, After),
    ]);
}

#[test]
fn compound_punctuation_leaves_the_timestamp_minute_range() {
    let analyzer = on_2026_07_14();
    let timestamp = "2026-07-14T15:00";
    for punctuation in ["->", "<>", "=>", ">>="] {
        let query = format!("log {punctuation} {timestamp}");
        assert_eq!(
            row(&analyzer, &query),
            (
                timestamp.to_owned(),
                QueryComparisonOp::Range,
                local(timestamp),
                local("2026-07-14T15:01"),
                Relation::None
            ),
            "{query}"
        );
    }
}

/// Whether a sign compares does not depend on the words before its
/// operator: `|> 2016` and `2015 |> 2016` both leave 2016 a plain year.
#[test]
fn an_operator_sign_compares_nothing_after_another_time() {
    let analyzer = on_2026_07_14();
    for (query, want) in [
        ("|> 2016", &["2016"][..]),
        ("2015 |> 2016", &["2015", "2016"]),
        ("2015 ~> 2016", &["2015", "2016"]),
        ("2015 /> 2016", &["2015", "2016"]),
    ] {
        let plan = analyzer.analyze(query).unwrap();
        let got: Vec<_> = plan
            .filters
            .iter()
            .filter_map(|f| match &f.payload {
                StructuredFilterPayload::Temporal(t) => Some((f.surface.as_str(), f.comparison, t.modifier.relation)),
                _ => None,
            })
            .collect();
        let want: Vec<_> = want.iter().map(|&s| (s, QueryComparisonOp::Range, Relation::None)).collect();
        assert_eq!(got, want, "{query}");
    }
}

/// The `>` that closes a markup tag stays out of the window: a time
/// between tags is the plain time, and a spaced sign after a tag still
/// bounds it.
#[test]
fn a_tag_closing_bracket_is_no_bound() {
    use QueryComparisonOp::{Gte, Range};
    use Relation::{After, None as Plain};
    let analyzer = on_2026_07_14();
    let (y2016, y2017) = (local("2016-01-01T00:00"), local("2017-01-01T00:00"));
    for (query, want) in [
        (
            "<updated>2026-07-14T15:00</updated>",
            ("2026-07-14T15:00", Range, local("2026-07-14T15:00"), local("2026-07-14T15:01"), Plain),
        ),
        ("<td>2016</td>", ("2016", Range, y2016, y2017, Plain)),
        ("<td>tomorrow</td>", ("tomorrow", Range, local("2026-07-15T00:00"), local("2026-07-16T00:00"), Plain)),
        ("<td> > 2016", ("> 2016", Gte, y2017, None, After)),
    ] {
        let (surface, comparison, start, end, relation) = want;
        assert_eq!(row(&analyzer, query), (surface.to_owned(), comparison, start, end, relation), "{query}");
    }
}

/// The temporal filters of a query: surface, comparison and bounds.
fn filters(analyzer: &OnePassQueryAnalyzer, query: &str) -> Vec<(String, QueryComparisonOp, Option<i64>, Option<i64>)> {
    let plan = analyzer.analyze(query).unwrap();
    plan.filters
        .iter()
        .filter_map(|f| match &f.payload {
            StructuredFilterPayload::Temporal(t) => {
                Some((f.surface.clone(), f.comparison, t.start_epoch_seconds, t.end_epoch_seconds))
            }
            _ => None,
        })
        .collect()
}

/// A cue after a day range bounds the clock on its own, as `no later than`
/// does: `monday to friday as late as 3pm` keeps Monday through Friday.
/// The grammar's `friday as late as 3pm` would take the range's last day
/// and leave `from monday` alone, two filters no instant satisfies.
#[test]
fn a_cue_after_a_day_range_keeps_the_range() {
    let analyzer = on_2026_07_14();
    let week = (local("2026-07-13T00:00"), local("2026-07-18T00:00"));
    for (query, range, cue_op) in [
        ("from monday to friday no later than 3pm", "from monday to friday", QueryComparisonOp::Lte),
        ("from monday to friday as late as 3pm", "from monday to friday", QueryComparisonOp::Lte),
        ("monday to friday as late as 3pm", "monday to friday", QueryComparisonOp::Lte),
        ("meetings monday to friday as late as 3pm", "monday to friday", QueryComparisonOp::Lte),
        ("from monday to friday as early as 3pm", "from monday to friday", QueryComparisonOp::Gte),
    ] {
        let rows = filters(&analyzer, query);
        assert!(
            rows.iter().any(|r| r.0 == range && r.1 == QueryComparisonOp::Range && (r.2, r.3) == week),
            "{query}: {rows:?}"
        );
        assert!(rows.iter().any(|r| r.1 == cue_op && r.0.ends_with("3pm")), "{query}: {rows:?}");
    }
    let rows = filters(&analyzer, "from jul 21 to jul 23 as late as 3pm");
    let july = (local("2026-07-21T00:00"), local("2026-07-24T00:00"));
    assert!(rows.iter().any(|r| r.1 == QueryComparisonOp::Range && (r.2, r.3) == july), "{rows:?}");
    // Without a range the cue still binds the day before it.
    let rows = filters(&analyzer, "friday as late as 3pm");
    assert_eq!(rows.len(), 1, "{rows:?}");
    assert_eq!((rows[0].1, rows[0].3), (QueryComparisonOp::Lte, local("2026-07-17T15:00")), "{rows:?}");
    let spanish = OnePassQueryAnalyzer::builder()
        .with_default_language("es")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap();
    for query in ["del lunes al viernes a partir de las 3", "del lunes al viernes posterior a las 3"] {
        let rows = filters(&spanish, query);
        assert!(
            rows.iter().any(|r| r.0.ends_with("lunes al viernes") && r.1 == QueryComparisonOp::Range),
            "{query}: {rows:?}"
        );
    }
}

#[test]
fn a_fractional_literal_never_leaves_a_date_prefix_filter() {
    let analyzer = on_2026_07_14();
    for (query, expected) in [
        ("> 2024-01-01T12:00:00.1Z.2; meet at 3pm", &["3pm"][..]),
        ("2024-01-01T12:00:00.1Z,2", &[]),
        ("2024-01-01T12:00:00.1Z,2:35pm", &["2024-01-01T12:00:00.1Z", "2:35pm"]),
        ("2024-01-01T12:00:00.1Z,2pm", &["2024-01-01T12:00:00.1Z", "2pm"]),
        ("2024-01-01T12:00:00.1Z,2pmx", &[]),
        ("2024-01-01T12:00:00.1Z,2p.m.", &["2024-01-01T12:00:00.1Z", "2p.m"]),
        ("2024-01-01T12:00:00.1Z,2p.m", &["2024-01-01T12:00:00.1Z", "2p.m"]),
        ("2024-01-01T12:00:00.1Z,2a.m.", &["2024-01-01T12:00:00.1Z", "2a.m"]),
        ("2024-01-01T12:00:00.1Z,2a.m", &["2024-01-01T12:00:00.1Z", "2a.m"]),
        ("2024-01-01T12:00:00.1Z,2 p. m.", &["2024-01-01T12:00:00.1Z", "2 p. m"]),
        ("2024-01-01T12:00:00.1Z,2:35 p.m.", &["2024-01-01T12:00:00.1Z", "2:35 p.m"]),
        ("2024-01-01T12:00:00.1Z,2\u{a0}pm", &["2024-01-01T12:00:00.1Z", "2\u{a0}pm"]),
        ("2024-01-01; meet at 3pm", &["2024-01-01", "3pm"]),
    ] {
        let plan = analyzer.analyze(query).unwrap();
        let got: Vec<_> = plan
            .filters
            .iter()
            .filter(|f| matches!(f.payload, StructuredFilterPayload::Temporal(_)))
            .map(|f| &query[f.span.range()])
            .collect();
        assert_eq!(got, expected, "{query}");
    }
}
