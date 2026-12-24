//! A range must not start at the anchor day of a move (#4558):
//! `36 hours after today to tomorrow` once read `36 hours` as a bare
//! duration and `after today to tomorrow` as a wrong open bound. The
//! moved point and the end bound now read on their own, as they do
//! in `between Monday and 36 hours after today`, in English, Spanish
//! and Dutch, for clock lengths and for fractions of a day.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn at(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

fn analyzer(language: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

type Row = (String, QueryComparisonOp, Option<i64>, Option<i64>);

fn rows(analyzer: &OnePassQueryAnalyzer, query: &str) -> Vec<Row> {
    analyzer
        .analyze(query)
        .unwrap()
        .filters
        .iter()
        .map(|filter| {
            let StructuredFilterPayload::Temporal(t) = &filter.payload else {
                return (format!("{} (not temporal)", filter.surface), filter.comparison, None, None);
            };
            (filter.surface.clone(), filter.comparison, t.start_epoch_seconds, t.end_epoch_seconds)
        })
        .collect()
}

fn range(surface: &str, start: &str, end: &str) -> Row {
    (surface.to_owned(), QueryComparisonOp::Range, Some(at(start)), Some(at(end)))
}

#[test]
fn english_moves_read_on_their_own() {
    let analyzer = analyzer("en");
    let moved36 = range("36 hours after today", "2026-07-15T12:00:00", "2026-07-15T13:00:00");
    let moved_frac = range("1.5 days after today", "2026-07-15T12:00:00", "2026-07-15T13:00:00");
    let tomorrow = range("tomorrow", "2026-07-15T00:00:00", "2026-07-16T00:00:00");
    for (query, want) in [
        ("36 hours after today to tomorrow", vec![moved36.clone(), tomorrow.clone()]),
        (
            "36 hours after today to Monday",
            vec![moved36.clone(), range("Monday", "2026-07-20T00:00:00", "2026-07-21T00:00:00")],
        ),
        (
            "2 hours after today through tomorrow",
            vec![
                range("2 hours after today", "2026-07-14T02:00:00", "2026-07-14T03:00:00"),
                // The end bound stands on its own as a bound, as it
                // does after any other phrase.
                ("through tomorrow".to_owned(), QueryComparisonOp::Lt, None, Some(at("2026-07-16T00:00:00"))),
            ],
        ),
        (
            "1.5 days after today through tomorrow",
            // A move by a fraction of a day bounds the range itself, as
            // a whole-day move does.
            vec![range("1.5 days after today through tomorrow", "2026-07-15T12:00:00", "2026-07-16T00:00:00")],
        ),
        (
            "1.5 days after today to 2 days after today",
            vec![moved_frac.clone(), range("2 days after today", "2026-07-16T00:00:00", "2026-07-17T00:00:00")],
        ),
        // A whole-day move can itself bound the range, and does.
        (
            "3 days before today to tomorrow",
            vec![range("3 days before today to tomorrow", "2026-07-11T00:00:00", "2026-07-16T00:00:00")],
        ),
    ] {
        assert_eq!(rows(&analyzer, query), want, "{query}");
    }
}

/// The Spanish and Dutch twins hold the moved point too, and no
/// filter is the composite range from the anchor day or an open
/// bound built on it.
#[test]
fn spanish_and_dutch_moves_read_on_their_own() {
    for (language, query, moved, composites) in [
        (
            "es",
            "36 horas después de hoy a mañana",
            range("36 horas después de hoy", "2026-07-15T12:00:00", "2026-07-15T13:00:00"),
            &["después de hoy a mañana", "hoy a mañana"][..],
        ),
        (
            "es",
            "36 horas después de hoy hasta mañana",
            range("36 horas después de hoy", "2026-07-15T12:00:00", "2026-07-15T13:00:00"),
            &["después de hoy hasta mañana"][..],
        ),
        (
            "es",
            "1,5 días después de hoy a mañana",
            range("1,5 días después de hoy a mañana", "2026-07-15T12:00:00", "2026-07-16T00:00:00"),
            &["después de hoy a mañana", "hoy a mañana"][..],
        ),
        (
            "nl",
            "36 uur na vandaag tot morgen",
            range("36 uur na vandaag", "2026-07-15T12:00:00", "2026-07-15T13:00:00"),
            &["vandaag tot morgen"][..],
        ),
        (
            "nl",
            "2 uur na vandaag tot morgen",
            range("2 uur na vandaag", "2026-07-14T02:00:00", "2026-07-14T03:00:00"),
            &["vandaag tot morgen"][..],
        ),
        (
            "nl",
            "1,5 dagen na vandaag tot morgen",
            range("1,5 dagen na vandaag tot morgen", "2026-07-15T12:00:00", "2026-07-16T00:00:00"),
            &["vandaag tot morgen"][..],
        ),
    ] {
        let got = rows(&analyzer(language), query);
        assert!(got.contains(&moved), "{language} {query}: moved point lost in {got:?}");
        for composite in composites {
            assert!(
                !got.iter().any(|(surface, ..)| surface == composite),
                "{language} {query}: composite range in {got:?}"
            );
        }
        assert!(
            !got.iter().any(|(_, op, _, _)| matches!(op, QueryComparisonOp::Gt | QueryComparisonOp::Gte)),
            "{language} {query}: open bound in {got:?}"
        );
    }
}

/// Ranges that do not start at a move's anchor keep reading whole.
#[test]
fn plain_ranges_keep_their_readings() {
    for (language, query, start, end) in [
        ("en", "today to tomorrow", "2026-07-14T00:00:00", "2026-07-16T00:00:00"),
        ("en", "from today to tomorrow", "2026-07-14T00:00:00", "2026-07-16T00:00:00"),
        ("en", "the day after today to Friday", "2026-07-15T00:00:00", "2026-07-18T00:00:00"),
        ("en", "between Monday and Friday", "2026-07-13T00:00:00", "2026-07-18T00:00:00"),
        ("es", "hoy a mañana", "2026-07-14T00:00:00", "2026-07-16T00:00:00"),
        ("nl", "vandaag tot morgen", "2026-07-14T00:00:00", "2026-07-16T00:00:00"),
    ] {
        assert_eq!(rows(&analyzer(language), query), vec![range(query, start, end)], "{language} {query}");
    }
    // The moved point alone and beside `between` are unchanged.
    let analyzer = analyzer("en");
    assert_eq!(
        rows(&analyzer, "36 hours after today"),
        vec![range("36 hours after today", "2026-07-15T12:00:00", "2026-07-15T13:00:00")]
    );
    assert_eq!(
        rows(&analyzer, "between Monday and 36 hours after today"),
        vec![
            range("Monday", "2026-07-20T00:00:00", "2026-07-21T00:00:00"),
            range("36 hours after today", "2026-07-15T12:00:00", "2026-07-15T13:00:00"),
        ]
    );
}

fn both(language: &str, query: &str) -> Vec<Row> {
    let got = rows(&analyzer(language), query);
    let profile = turbo_query::QueryAnalysisProfile::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap();
    let result = profile.analyze(query).unwrap();
    let prof: Vec<_> = result
        .temporal_filters()
        .map(|(f, t)| (f.surface.clone(), t.start_epoch_seconds, t.end_epoch_seconds))
        .collect();
    let want: Vec<_> = got.iter().map(|(s, _, a, b)| (s.clone(), *a, *b)).collect();
    assert_eq!(prof, want, "{language} {query:?} profile disagrees with one pass");
    got
}

/// The relation inside a prefixed range, word amounts past ten,
/// abbreviated units and vague amounts guard the anchor too.
#[test]
fn prefixed_word_and_abbreviated_moves_read_on_their_own() {
    let tomorrow = range("tomorrow", "2026-07-15T00:00:00", "2026-07-16T00:00:00");
    let moved36 = |surface: &str| range(surface, "2026-07-15T12:00:00", "2026-07-15T13:00:00");
    for (language, query, want) in [
        ("en", "36 hours from today to tomorrow", vec![moved36("36 hours from today"), tomorrow.clone()]),
        (
            "en",
            "1.5 days from today to tomorrow",
            vec![range("1.5 days from today to tomorrow", "2026-07-15T12:00:00", "2026-07-16T00:00:00")],
        ),
        ("en", "36h after today to tomorrow", vec![moved36("36h after today"), tomorrow.clone()]),
        ("en", "36 hrs after today to tomorrow", vec![moved36("36 hrs after today"), tomorrow.clone()]),
        (
            "en",
            "a couple of hours after today to tomorrow",
            vec![
                range("a couple of hours after today", "2026-07-14T02:00:00", "2026-07-14T03:00:00"),
                tomorrow.clone(),
            ],
        ),
        // The vague amounts (`few`, `several`) guard the anchor as a
        // couple does; the document twins sit in
        // analysis/grammar/tests/range_at_move_anchor.rs (#4768).
        (
            "en",
            "few hours after today to tomorrow",
            vec![range("few hours after today", "2026-07-14T03:00:00", "2026-07-14T04:00:00"), tomorrow.clone()],
        ),
        (
            "en",
            "several hours after today to tomorrow",
            vec![range("several hours after today", "2026-07-14T03:00:00", "2026-07-14T04:00:00"), tomorrow.clone()],
        ),
        (
            "nl",
            "twaalf uur na vandaag tot morgen",
            vec![
                range("twaalf uur na vandaag", "2026-07-14T12:00:00", "2026-07-14T13:00:00"),
                ("tot morgen".to_owned(), QueryComparisonOp::Lt, None, Some(at("2026-07-16T00:00:00"))),
            ],
        ),
    ] {
        assert_eq!(both(language, query), want, "{language} {query}");
    }
    for (language, query, moved) in [
        (
            "es",
            "doce horas después de hoy hasta mañana",
            range("doce horas después de hoy", "2026-07-14T12:00:00", "2026-07-14T13:00:00"),
        ),
        (
            "es",
            "36 horas a partir de hoy hasta mañana",
            range("36 horas a partir de hoy", "2026-07-15T12:00:00", "2026-07-15T13:00:00"),
        ),
    ] {
        let got = both(language, query);
        assert!(got.contains(&moved), "{language} {query}: moved point lost in {got:?}");
        assert!(
            !got.iter().any(|(_, op, _, _)| matches!(
                op,
                QueryComparisonOp::Gt | QueryComparisonOp::Gte | QueryComparisonOp::Eq
            )),
            "{language} {query}: bare or open bound in {got:?}"
        );
    }
    // A Spanish `desde` move gives way to the range after its point
    // by design, so the length and the `desde` range stand together.
    assert_eq!(
        both("es", "36 horas desde hoy hasta mañana"),
        vec![
            ("36 horas".to_owned(), QueryComparisonOp::Eq, None, None),
            range("desde hoy hasta mañana", "2026-07-14T00:00:00", "2026-07-16T00:00:00"),
        ]
    );
    // Controls on both APIs: the plain prefixed range and a clock range.
    assert_eq!(
        both("en", "from today to tomorrow"),
        vec![range("from today to tomorrow", "2026-07-14T00:00:00", "2026-07-16T00:00:00")]
    );
    let (got, _) = (rows(&analyzer("en"), "3pm to 5pm"), ());
    assert_eq!(got.len(), 1, "3pm to 5pm: {got:?}");
}

/// The vague amounts head a clock length in the window (#4768), not a
/// day length: anchored day windows take whole counts, so a
/// vague-headed day length must not swallow an independent date, and
/// an ambiguous mixed range must not gain a partial filter from one.
/// The counted and couple controls keep their whole-count readings.
#[test]
fn vague_day_lengths_stay_outside_the_window() {
    let tomorrow = range("tomorrow", "2026-07-15T00:00:00", "2026-07-16T00:00:00");
    assert_eq!(
        both("en", "few minutes after today to tomorrow"),
        vec![range("few minutes after today", "2026-07-14T00:03:00", "2026-07-14T00:04:00"), tomorrow]
    );
    let profile = turbo_query::QueryAnalysisProfile::with_reference_date(Date::new(2026, 7, 14).unwrap());
    let from_today: Row = ("from today".to_owned(), QueryComparisonOp::Gte, Some(at("2026-07-14T00:00:00")), None);
    for query in ["between 1.5 and a few business days from today", "between 1.5 and several business days from today"]
    {
        assert_eq!(rows(&analyzer("en"), query), vec![from_today.clone()], "{query}");
        let surfaces: Vec<_> =
            profile.analyze(query).unwrap().temporal_filters().map(|(f, _)| f.surface.clone()).collect();
        assert_eq!(surfaces, vec!["today".to_owned()], "{query} profile");
    }
    let mixed = "from 5.12 until a few days ago";
    let plan = analyzer("en").analyze(mixed).unwrap();
    let other = profile.analyze(mixed).unwrap();
    assert!(plan.filters.is_empty() && other.filters.is_empty(), "{mixed}: partial filter");
    assert_eq!((&*plan.free_text, &*other.free_text), ("5.12 days ago", "5.12 days ago"), "{mixed}");
    assert_eq!(
        both("en", "3 business days from today"),
        vec![range("3 business days from today", "2026-07-17T00:00:00", "2026-07-18T00:00:00")]
    );
    assert_eq!(
        both("en", "a couple of business days from today"),
        vec![range("a couple of business days from today", "2026-07-16T00:00:00", "2026-07-17T00:00:00")]
    );
}

/// `from`, `a partir de` and `vanaf` open a range as well as a move.
/// From a named day the range is the reading, so the hours of a
/// schedule keep their days (`open 24 hours from Monday to Friday`),
/// on both APIs. From `today` the move stands, as pinned above, and
/// `after` opens no range, so its move stands from a named day too.
#[test]
fn a_from_range_keeps_a_named_day() {
    let length = |surface: &str| (surface.to_owned(), QueryComparisonOp::Eq, None, None);
    let week = |surface: &str| range(surface, "2026-07-13T00:00:00", "2026-07-18T00:00:00");
    for (language, query, want) in [
        ("en", "open 24 hours from Monday to Friday", vec![length("24 hours"), week("from Monday to Friday")]),
        ("en", "works 8 hours from Monday through Friday", vec![length("8 hours"), week("from Monday through Friday")]),
        ("en", "1.5 hours from Monday until Friday", vec![length("1.5 hours"), week("from Monday until Friday")]),
        (
            "en",
            "1.5 days from Monday to Wednesday",
            vec![length("1.5 days"), range("from Monday to Wednesday", "2026-07-13T00:00:00", "2026-07-16T00:00:00")],
        ),
        (
            "en",
            "45 minutes from July 20 to July 25",
            vec![length("45 minutes"), range("from July 20 to July 25", "2026-07-20T00:00:00", "2026-07-26T00:00:00")],
        ),
        (
            "en",
            "24 hours from July 20 to 25",
            vec![length("24 hours"), range("from July 20 to 25", "2026-07-20T00:00:00", "2026-07-26T00:00:00")],
        ),
        (
            "es",
            "8 horas a partir del lunes hasta el viernes",
            vec![length("8 horas"), week("a partir del lunes hasta el viernes")],
        ),
        ("nl", "8 uur vanaf maandag tot vrijdag", vec![length("8 uur"), week("vanaf maandag tot vrijdag")]),
        // No range opens with `after`: the move stands and the end
        // day reads on its own.
        (
            "en",
            "2 hours after Monday to Friday",
            vec![
                range("2 hours after Monday", "2026-07-20T02:00:00", "2026-07-20T03:00:00"),
                range("Friday", "2026-07-17T00:00:00", "2026-07-18T00:00:00"),
            ],
        ),
        // From a day counted from today the `from` move still stands.
        (
            "en",
            "one hour from tomorrow to Friday",
            vec![
                range("one hour from tomorrow", "2026-07-15T01:00:00", "2026-07-15T02:00:00"),
                range("Friday", "2026-07-17T00:00:00", "2026-07-18T00:00:00"),
            ],
        ),
    ] {
        assert_eq!(both(language, query), want, "{language} {query}");
    }
    // A head on the length changes nothing (one pass; the profile
    // names the length without its head).
    assert_eq!(
        rows(&analyzer("en"), "at least 2 hours from Monday to Friday"),
        vec![("at least 2 hours".to_owned(), QueryComparisonOp::Gte, None, None), week("from Monday to Friday")]
    );
}

/// A length that is no move heads no refusal: a repeat (`every`,
/// `each`, `cada`, `elke`), a window or cap (`within`, `up to`,
/// `max`, `binnen`), a relative span (`next`) and a Dutch clock
/// after `om` keep their own reading and the range after them stays
/// whole, as on main. Genuine moves still split as shipped.
#[test]
fn a_length_that_is_no_move_keeps_its_range() {
    use QueryComparisonOp::{Eq, Lte, Range};
    type Full = (Vec<Row>, String);
    let plan_rows = |language: &str, query: &str| -> (Full, Full) {
        let plan = analyzer(language).analyze(query).unwrap();
        let one = (rows(&analyzer(language), query), plan.free_text.clone());
        let profile = turbo_query::QueryAnalysisProfile::builder()
            .with_default_language(language)
            .with_reference_date(Date::new(2026, 7, 14).unwrap())
            .build()
            .unwrap();
        let result = profile.analyze(query).unwrap();
        let prof: Vec<Row> = result
            .temporal_filters()
            .map(|(f, t)| (f.surface.clone(), QueryComparisonOp::Range, t.start_epoch_seconds, t.end_epoch_seconds))
            .collect();
        (one, (prof, result.free_text.clone()))
    };
    let week = |surface: &str| range(surface, "2026-07-14T00:00:00", "2026-07-18T00:00:00");
    let mut failures = Vec::new();
    let mut check = |language: &str,
                     query: &str,
                     want_one: Full,
                     want_prof_surfaces: Vec<&str>,
                     want_prof_free: &str| {
        let (one, (prof, prof_free)) = plan_rows(language, query);
        if one != want_one {
            failures.push(format!("{language} {query:?} one pass:\n   got {one:?}\n  want {want_one:?}"));
        }
        let surfaces: Vec<&str> = prof.iter().map(|(s, ..)| s.as_str()).collect();
        if surfaces != want_prof_surfaces || prof_free != want_prof_free {
            failures.push(format!(
                "{language} {query:?} profile:\n   got {surfaces:?} free {prof_free:?}\n  want {want_prof_surfaces:?} free {want_prof_free:?}"
            ));
        }
    };
    let eq = |surface: &str| (surface.to_owned(), Eq, None, None);
    check(
        "en",
        "take one pill every 8 hours from tomorrow to Friday",
        (
            vec![eq("every 8 hours"), range("from tomorrow to Friday", "2026-07-15T00:00:00", "2026-07-18T00:00:00")],
            "take one pill".into(),
        ),
        vec!["every 8 hours", "from tomorrow to Friday"],
        "take one pill",
    );
    check(
        "en",
        "every 8 hours from today to Friday",
        (vec![eq("every 8 hours"), week("from today to Friday")], "".into()),
        vec!["every 8 hours", "from today to Friday"],
        "",
    );
    check(
        "es",
        "cada 8 horas a partir de hoy hasta el viernes",
        (vec![eq("cada 8 horas"), week("a partir de hoy hasta el viernes")], "".into()),
        vec!["cada 8 horas", "a partir de hoy hasta el viernes"],
        "",
    );
    check(
        "nl",
        "elke 8 uur vanaf vandaag tot vrijdag",
        (vec![eq("elke 8 uur"), week("vanaf vandaag tot vrijdag")], "".into()),
        vec!["elke 8 uur", "vanaf vandaag tot vrijdag"],
        "",
    );
    check(
        "en",
        "each 30 minutes from today to Friday",
        (vec![eq("each 30 minutes"), week("from today to Friday")], "".into()),
        vec!["each 30 minutes", "from today to Friday"],
        "",
    );
    check(
        "en",
        "delivery within 24 hours from today to Friday",
        (
            vec![range("within 24 hours", "2026-07-14T00:00:00", "2026-07-15T00:00:00"), week("from today to Friday")],
            "delivery".into(),
        ),
        vec!["within 24 hours", "from today to Friday"],
        "delivery",
    );
    check(
        "en",
        "up to 8 hours from today to Friday",
        (vec![("up to 8 hours".to_owned(), Lte, None, None), week("from today to Friday")], "".into()),
        vec!["up to 8 hours", "from today to Friday"],
        "",
    );
    check(
        "en",
        "max 8 hours from today to Friday",
        (vec![("max 8 hours".to_owned(), Lte, None, None), week("from today to Friday")], "".into()),
        vec!["8 hours", "from today to Friday"],
        "max",
    );
    check(
        "nl",
        "binnen 24 uur vanaf vandaag tot vrijdag",
        (
            vec![
                range("binnen 24 uur", "2026-07-14T00:00:00", "2026-07-15T00:00:00"),
                week("vanaf vandaag tot vrijdag"),
            ],
            "".into(),
        ),
        vec!["binnen 24 uur", "vanaf vandaag tot vrijdag"],
        "",
    );
    check(
        "nl",
        "winkel open om 9 uur vanaf morgen tot vrijdag",
        (
            vec![
                ("9 uur".to_owned(), Range, Some(32_400), Some(36_000)),
                range("vanaf morgen tot vrijdag", "2026-07-15T00:00:00", "2026-07-18T00:00:00"),
            ],
            "winkel open".into(),
        ),
        vec!["9 uur", "vanaf morgen tot vrijdag"],
        "winkel open",
    );
    check(
        "nl",
        "om 20 uur vanaf vandaag tot vrijdag",
        (vec![("20 uur".to_owned(), Range, Some(72_000), Some(75_600)), week("vanaf vandaag tot vrijdag")], "".into()),
        vec!["20 uur", "vanaf vandaag tot vrijdag"],
        "",
    );
    check(
        "nl",
        "om 14:30 uur vanaf vandaag tot vrijdag",
        (
            vec![("14:30 uur".to_owned(), Range, Some(52_200), Some(52_260)), week("vanaf vandaag tot vrijdag")],
            "".into(),
        ),
        vec!["14:30 uur", "vanaf vandaag tot vrijdag"],
        "",
    );
    check(
        "en",
        "next 48 hours from today to Friday",
        (
            vec![range("next 48 hours", "2026-07-14T00:00:00", "2026-07-16T00:00:00"), week("from today to Friday")],
            "".into(),
        ),
        vec!["next 48 hours", "from today to Friday"],
        "",
    );
    // `few` and `several` take a plural: before the adjective
    // `second` or `minute` they stay free text, as on main.
    check(
        "en",
        "several second homes in Spain",
        (vec![], "several second homes Spain".into()),
        vec![],
        "several second homes Spain",
    );
    check("en", "few second hand cars", (vec![], "second hand cars".into()), vec![], "second hand cars");
    check("en", "several minute details", (vec![], "several minute details".into()), vec![], "several minute details");
    // Controls: genuine move-anchor ranges still split as shipped.
    check(
        "en",
        "36 hours from today to tomorrow",
        (
            vec![
                range("36 hours from today", "2026-07-15T12:00:00", "2026-07-15T13:00:00"),
                range("tomorrow", "2026-07-15T00:00:00", "2026-07-16T00:00:00"),
            ],
            "".into(),
        ),
        vec!["36 hours from today", "tomorrow"],
        "",
    );
    check(
        "en",
        "few hours after today to tomorrow",
        (
            vec![
                range("few hours after today", "2026-07-14T03:00:00", "2026-07-14T04:00:00"),
                range("tomorrow", "2026-07-15T00:00:00", "2026-07-16T00:00:00"),
            ],
            "".into(),
        ),
        vec!["few hours after today", "tomorrow"],
        "",
    );
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
