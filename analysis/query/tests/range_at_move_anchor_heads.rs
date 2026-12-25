//! A length under any word, not only under a listed head, builds no
//! move on the anchor day (#4558): a clock before `vanaf` or
//! `a partir de` without `om`, a period head in any of the three
//! languages (`komende 48 uur`, `próximas 48 horas`, `upcoming
//! 48 hours`), a cap spelled out (`maximum of`, `maximaal`), and a
//! length of two units each keep their own reading and the range
//! after them stays whole, as on main. A length that stands by
//! itself still moves, as shipped.

use turbo_query::{
    Date, DateTime, OnePassQueryAnalyzer, QueryAnalysisProfile, QueryComparisonOp, StructuredFilterPayload,
};

fn at(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

type Row = (String, QueryComparisonOp, Option<i64>, Option<i64>);

fn rows(language: &str, query: &str) -> (Vec<Row>, String) {
    let analyzer = OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap();
    let plan = analyzer.analyze(query).unwrap();
    let rows = plan
        .filters
        .iter()
        .map(|filter| {
            let StructuredFilterPayload::Temporal(t) = &filter.payload else {
                return (format!("{} (not temporal)", filter.surface), filter.comparison, None, None);
            };
            (filter.surface.clone(), filter.comparison, t.start_epoch_seconds, t.end_epoch_seconds)
        })
        .collect();
    (rows, plan.free_text)
}

fn range(surface: &str, start: &str, end: &str) -> Row {
    (surface.to_owned(), QueryComparisonOp::Range, Some(at(start)), Some(at(end)))
}

/// Checks the one-pass rows and free text, and the profile's surfaces
/// and free text, for one query.
fn check(
    failures: &mut Vec<String>,
    language: &str,
    query: &str,
    want: Vec<Row>,
    free: &str,
    prof: Vec<&str>,
    prof_free: &str,
) {
    let got = rows(language, query);
    if got != (want, free.to_string()) {
        failures.push(format!("{language} {query:?} one pass:\n   got {got:?}"));
    }
    let profile = QueryAnalysisProfile::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap();
    let result = profile.analyze(query).unwrap();
    let surfaces: Vec<&str> = result.temporal_filters().map(|(f, _)| f.surface.as_str()).collect();
    if (surfaces, result.free_text.as_str()) != (prof, prof_free) {
        failures.push(format!(
            "{language} {query:?} profile:\n   got {:?} free {:?}",
            result.temporal_filters().map(|(f, _)| f.surface.as_str()).collect::<Vec<_>>(),
            result.free_text
        ));
    }
}

const DAYS: (&str, &str, &str, &str) =
    ("2026-07-14T00:00:00", "2026-07-15T00:00:00", "2026-07-16T00:00:00", "2026-07-18T00:00:00");

/// A clock before `vanaf` or `a partir de` is a clock, with no `om`
/// before it: opening hours, a dashed clock range and a clock after
/// `rond` or `tot` keep the day range after them whole.
#[test]
fn a_clock_before_a_range_opener_stays_a_clock() {
    use QueryComparisonOp::{Lt, Range};
    let (_today, tomorrow, _next, friday_end) = DAYS;
    let days = |surface: &str| range(surface, tomorrow, friday_end);
    let clock = |surface: &str, start: i64, end: i64| (surface.to_owned(), Range, Some(start), Some(end));
    let mut failures = Vec::new();
    let v = "vanaf morgen tot vrijdag";
    check(
        &mut failures,
        "nl",
        "winkel open van 9 tot 17 uur vanaf morgen tot vrijdag",
        vec![clock("van 9 tot 17 uur", 32_400, 61_200), days(v)],
        "winkel open",
        vec!["van 9 tot 17 uur", v],
        "winkel open",
    );
    check(
        &mut failures,
        "nl",
        "tussen 9 en 17 uur vanaf morgen tot vrijdag",
        vec![clock("tussen 9 en 17 uur", 32_400, 61_200), days(v)],
        "",
        vec!["tussen 9 en 17 uur", v],
        "",
    );
    check(
        &mut failures,
        "nl",
        "9-17 uur vanaf morgen tot vrijdag",
        vec![clock("9-17 uur", 32_400, 61_200), days(v)],
        "",
        vec!["9-17 uur", v],
        "",
    );
    check(
        &mut failures,
        "nl",
        "rond 9 uur vanaf morgen tot vrijdag",
        vec![clock("rond 9 uur", 32_400, 36_000), days(v)],
        "",
        vec!["rond 9 uur", v],
        "",
    );
    check(
        &mut failures,
        "nl",
        "tot 20 uur vanaf morgen tot vrijdag",
        vec![("tot 20 uur".to_owned(), Lt, None, Some(72_000)), days(v)],
        "",
        vec!["tot 20 uur", v],
        "",
    );
    check(
        &mut failures,
        "es",
        "abre a las 9 horas a partir de mañana hasta el viernes",
        vec![clock("9 horas", 32_400, 36_000), days("a partir de mañana hasta el viernes")],
        "abre",
        vec!["9 horas", "a partir de mañana hasta el viernes"],
        "abre",
    );
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A period head in any spelling keeps its period: the Dutch and
/// Spanish words for the coming and the past 48 hours, and the
/// English ones beyond `next`, `last` and `past`.
#[test]
fn a_period_head_in_any_spelling_keeps_its_period() {
    let (today, _tomorrow, day_after, friday_end) = DAYS;
    let before = "2026-07-12T00:00:00";
    let mut failures = Vec::new();
    // (language, query, period surface, period start, period end, range surface)
    for (language, query, period, start, end, days) in [
        (
            "nl",
            "de komende 48 uur vanaf vandaag tot vrijdag",
            "komende 48 uur",
            today,
            day_after,
            "vanaf vandaag tot vrijdag",
        ),
        (
            "nl",
            "de volgende 48 uur vanaf vandaag tot vrijdag",
            "volgende 48 uur",
            today,
            day_after,
            "vanaf vandaag tot vrijdag",
        ),
        (
            "nl",
            "de afgelopen 48 uur vanaf vandaag tot vrijdag",
            "afgelopen 48 uur",
            before,
            today,
            "vanaf vandaag tot vrijdag",
        ),
        (
            "nl",
            "de vorige 48 uur vanaf vandaag tot vrijdag",
            "vorige 48 uur",
            before,
            today,
            "vanaf vandaag tot vrijdag",
        ),
        (
            "es",
            "próximas 48 horas a partir de hoy hasta el viernes",
            "próximas 48 horas",
            today,
            day_after,
            "a partir de hoy hasta el viernes",
        ),
        (
            "es",
            "siguientes 48 horas a partir de hoy hasta el viernes",
            "siguientes 48 horas",
            today,
            day_after,
            "a partir de hoy hasta el viernes",
        ),
        (
            "es",
            "últimas 48 horas a partir de hoy hasta el viernes",
            "últimas 48 horas",
            before,
            today,
            "a partir de hoy hasta el viernes",
        ),
        ("en", "upcoming 48 hours from today to Friday", "upcoming 48 hours", today, day_after, "from today to Friday"),
        ("en", "coming 48 hours from today to Friday", "coming 48 hours", today, day_after, "from today to Friday"),
        (
            "en",
            "following 48 hours from today to Friday",
            "following 48 hours",
            today,
            day_after,
            "from today to Friday",
        ),
        ("en", "previous 48 hours from today to Friday", "previous 48 hours", before, today, "from today to Friday"),
    ] {
        check(
            &mut failures,
            language,
            query,
            vec![range(period, start, end), range(days, today, friday_end)],
            "",
            vec![period, days],
            "",
        );
    }
    for (language, query, period, days) in [
        ("en", "upcoming 48 hours after today to Friday", "upcoming 48 hours", "after today to Friday"),
        ("en", "following 48 hours after today to Friday", "following 48 hours", "after today to Friday"),
        (
            "es",
            "próximas 48 horas después de hoy hasta el viernes",
            "próximas 48 horas",
            "después de hoy hasta el viernes",
        ),
        ("nl", "komende 48 uur na vandaag tot vrijdag", "komende 48 uur", "vandaag tot vrijdag"),
    ] {
        let after = if language == "en" {
            (days.to_owned(), QueryComparisonOp::Gte, Some(at(friday_end)), None)
        } else {
            range(days, today, friday_end)
        };
        let profile_days = if language == "en" { "today to Friday" } else { days };
        check(
            &mut failures,
            language,
            query,
            vec![range(period, today, day_after), after],
            "",
            vec![period, profile_days],
            "",
        );
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A cap spelled out and a length of two units build no move, so
/// the range is not refused after them either. A length by itself
/// still moves, and the listed heads keep their shipped readings.
#[test]
fn a_spelled_cap_and_a_two_unit_length_keep_their_range() {
    use QueryComparisonOp::{Eq, Lte};
    let (today, _tomorrow, day_after, friday_end) = DAYS;
    let week = |surface: &str| range(surface, today, friday_end);
    let cap = |surface: &str| (surface.to_owned(), Lte, None, None);
    let mut failures = Vec::new();
    check(
        &mut failures,
        "en",
        "maximum of 8 hours from today to Friday",
        vec![cap("maximum of 8 hours"), week("from today to Friday")],
        "",
        vec!["maximum of 8 hours", "from today to Friday"],
        "",
    );
    check(
        &mut failures,
        "en",
        "within 2 hours and 30 minutes from today to Friday",
        vec![range("within 2 hours and 30 minutes", today, "2026-07-14T02:30:00"), week("from today to Friday")],
        "",
        vec!["within 2 hours and 30 minutes", "from today to Friday"],
        "",
    );
    check(
        &mut failures,
        "en",
        "up to 2 hours and 30 minutes from today to Friday",
        vec![cap("up to 2 hours and 30 minutes"), week("from today to Friday")],
        "",
        vec!["up to 2 hours and 30 minutes", "from today to Friday"],
        "",
    );
    for (query, length) in [
        ("every 2 hours 30 minutes from today to Friday", "2 hours 30 minutes"),
        ("every 2 hours and 30 minutes from today to Friday", "2 hours and 30 minutes"),
    ] {
        check(
            &mut failures,
            "en",
            query,
            vec![(length.to_owned(), Eq, None, None), week("from today to Friday")],
            "every",
            vec![length, "from today to Friday"],
            "every",
        );
    }
    // The Dutch cap heads keep the range whole here. Whether the
    // head itself binds as a cap (`Lte`, head in the surface) or
    // stays in the free text beside a plain `8 uur` length depends
    // on main commit d1269234c75e441b3dd6ff283b9b67341db23b3f
    // ("keep a Dutch upper head on every joined length"), which is
    // not in this branch's base: at this head the length reads
    // `("8 uur", Eq)` with the head in the free text, and on a tree
    // merged with main it reads as the cap. Pin the range, which
    // this fix owns, and accept either cap reading.
    for head in ["maximaal", "hooguit", "hoogstens"] {
        let query = format!("{head} 8 uur vanaf vandaag tot vrijdag");
        let (got, _free) = rows("nl", &query);
        let ok = got.len() == 2
            && got[0].0.contains("8 uur")
            && matches!(got[0].1, Eq | Lte)
            && got[0].2.is_none()
            && got[0].3.is_none()
            && got[1] == week("vanaf vandaag tot vrijdag");
        if !ok {
            failures.push(format!("nl {query:?} one pass:\n   got {got:?}"));
        }
        let profile = QueryAnalysisProfile::builder()
            .with_default_language("nl")
            .with_reference_date(Date::new(2026, 7, 14).unwrap())
            .build()
            .unwrap();
        let result = profile.analyze(&query).unwrap();
        let surfaces: Vec<&str> = result.temporal_filters().map(|(f, _)| f.surface.as_str()).collect();
        if !surfaces.contains(&"vanaf vandaag tot vrijdag") || !surfaces.iter().any(|s| s.contains("8 uur")) {
            failures.push(format!("nl {query:?} profile:\n   got {surfaces:?} free {:?}", result.free_text));
        }
    }
    // Controls: the bare length still moves and splits the range,
    // and a listed head keeps its shipped reading.
    check(
        &mut failures,
        "en",
        "36 hours from today to tomorrow",
        vec![
            range("36 hours from today", "2026-07-15T12:00:00", "2026-07-15T13:00:00"),
            range("tomorrow", "2026-07-15T00:00:00", day_after),
        ],
        "",
        vec!["36 hours from today", "tomorrow"],
        "",
    );
    check(
        &mut failures,
        "en",
        "next 48 hours from today to Friday",
        vec![range("next 48 hours", today, day_after), week("from today to Friday")],
        "",
        vec!["next 48 hours", "from today to Friday"],
        "",
    );
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A cap or a window head before a length that `after` would move
/// keeps the length and the range from the anchor day, in a query as
/// in a document: the Dutch caps, as `at most` and `como máximo` do,
/// and `within` over a vague amount.
#[test]
fn a_cap_or_a_window_head_before_an_after_move_keeps_its_range() {
    use QueryComparisonOp::{Gte, Lte};
    let (today, _tomorrow, day_after, friday_end) = DAYS;
    let cap = |surface: &str| (surface.to_owned(), Lte, None, None);
    let mut failures = Vec::new();
    for head in ["maximaal", "hooguit", "hoogstens"] {
        let length = format!("{head} 3 uur");
        check(
            &mut failures,
            "nl",
            &format!("{length} na vandaag tot morgen"),
            vec![cap(&length), range("vandaag tot morgen", today, day_after)],
            "",
            vec![&length, "vandaag tot morgen"],
            "",
        );
    }
    check(
        &mut failures,
        "nl",
        "hooguit een paar uur na vandaag tot vrijdag",
        vec![cap("hooguit een paar uur"), range("vandaag tot vrijdag", today, friday_end)],
        "",
        vec!["hooguit een paar uur", "vandaag tot vrijdag"],
        "",
    );
    check(
        &mut failures,
        "en",
        "within a couple of hours after today to Friday",
        vec![
            range("within a couple of hours", today, "2026-07-14T02:00:00"),
            ("after today to Friday".to_owned(), Gte, Some(at(friday_end)), None),
        ],
        "",
        vec!["within a couple of hours", "today to Friday"],
        "",
    );
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Opening hours whose first clock carries minutes keep the clock
/// range and the day range after it, as on main: the minutes of
/// `9:00` and the Spanish `a` before `17` are no parts of a length,
/// so `17 horas` builds no move on the anchor day.
#[test]
fn a_clock_with_minutes_before_a_range_opener_stays_a_clock() {
    use QueryComparisonOp::Range;
    let clock = |surface: &str, start: i64, end: i64| (surface.to_owned(), Range, Some(start), Some(end));
    let mut failures = Vec::new();
    check(
        &mut failures,
        "es",
        "de 9:00 a 17 horas a partir de mañana hasta el viernes",
        vec![
            clock("9:00 a 17", 32_400, 61_200),
            range("a partir de mañana hasta el viernes", "2026-07-15T00:00:00", "2026-07-18T00:00:00"),
        ],
        "horas",
        vec!["9:00 a 17", "a partir de mañana hasta el viernes"],
        "horas",
    );
    check(
        &mut failures,
        "es",
        "de 9:30 a 14 horas a partir de hoy hasta el domingo",
        vec![
            clock("9:30 a 14", 34_200, 50_400),
            range("a partir de hoy hasta el domingo", "2026-07-14T00:00:00", "2026-07-20T00:00:00"),
        ],
        "horas",
        vec!["9:30 a 14", "a partir de hoy hasta el domingo"],
        "horas",
    );
    check(
        &mut failures,
        "es",
        "de 10:00 a 20h a partir de hoy hasta el domingo",
        vec![
            clock("de 10:00 a 20h", 36_000, 72_000),
            range("a partir de hoy hasta el domingo", "2026-07-14T00:00:00", "2026-07-20T00:00:00"),
        ],
        "",
        vec!["de 10:00 a 20h", "a partir de hoy hasta el domingo"],
        "",
    );
    check(
        &mut failures,
        "nl",
        "tussen 10:00 en 20 uur vanaf vandaag tot zondag",
        vec![
            clock("tussen 10:00 en 20 uur", 36_000, 72_000),
            range("vanaf vandaag tot zondag", "2026-07-14T00:00:00", "2026-07-20T00:00:00"),
        ],
        "",
        vec!["tussen 10:00 en 20 uur", "vanaf vandaag tot zondag"],
        "",
    );
    check(
        &mut failures,
        "nl",
        "tussen 9:30 en 17 uur vanaf morgen tot vrijdag",
        vec![
            clock("tussen 9:30 en 17 uur", 34_200, 61_200),
            range("vanaf morgen tot vrijdag", "2026-07-15T00:00:00", "2026-07-18T00:00:00"),
        ],
        "",
        vec!["tussen 9:30 en 17 uur", "vanaf morgen tot vrijdag"],
        "",
    );
    // Controls: the English spellings already read this way.
    check(
        &mut failures,
        "en",
        "from 9:00 to 17 hours from tomorrow to Friday",
        vec![
            clock("from 9:00 to 17", 32_400, 61_200),
            range("from tomorrow to Friday", "2026-07-15T00:00:00", "2026-07-18T00:00:00"),
        ],
        "hours",
        vec!["from 9:00 to 17", "from tomorrow to Friday"],
        "hours",
    );
    check(
        &mut failures,
        "en",
        "open 9:00 to 17:00 from tomorrow to Friday",
        vec![
            clock("9:00 to 17:00", 32_400, 61_200),
            range("from tomorrow to Friday", "2026-07-15T00:00:00", "2026-07-18T00:00:00"),
        ],
        "open",
        vec!["9:00 to 17:00", "from tomorrow to Friday"],
        "open",
    );
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// `few` and `several` take a plural, so before a singular
/// abbreviation (`SEC`, `HR`, `min`) they head no length and the
/// words stay in the free text, as on main. The plural spellings
/// (`hrs`, `secs`) still head the clock length this branch ships.
#[test]
fn few_and_several_before_a_singular_abbreviation_stay_words() {
    use QueryComparisonOp::Gte;
    let last_week = range("last week", "2026-07-06T00:00:00", "2026-07-13T00:00:00");
    let tomorrow = range("tomorrow", "2026-07-15T00:00:00", "2026-07-16T00:00:00");
    let mut failures = Vec::new();
    for (query, want, free, prof) in [
        ("several SEC filings last week", vec![last_week.clone()], "several SEC filings", vec!["last week"]),
        ("the last few SEC filings", vec![], "last SEC filings", vec![]),
        ("few HR managers hired last week", vec![last_week.clone()], "HR managers hired", vec!["last week"]),
        (
            "several min wage jobs since january",
            vec![("since january".to_owned(), Gte, Some(at("2027-01-01T00:00:00")), None)],
            "several min wage jobs",
            vec!["since january"],
        ),
        // Controls: plural abbreviations still head a clock length.
        (
            "few hrs after today to tomorrow",
            vec![range("few hrs after today", "2026-07-14T03:00:00", "2026-07-14T04:00:00"), tomorrow.clone()],
            "",
            vec!["few hrs after today", "tomorrow"],
        ),
        (
            "several secs after today to tomorrow",
            vec![range("several secs after today", "2026-07-14T00:00:03", "2026-07-14T00:00:04"), tomorrow.clone()],
            "",
            vec!["several secs after today", "tomorrow"],
        ),
    ] {
        check(&mut failures, "en", query, want, free, prof, free);
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
