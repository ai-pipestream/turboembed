//! A season with an explicit or reference-resolved year is a bounded
//! filter (#3931): meteorological Northern-hemisphere bounds documented in
//! docs/grammar.md (spring March to June, summer June to September, fall
//! September to December, winter December to March of the next year). A
//! bare season with no year stays free text, and `FY2026` stays free text
//! too: the grammar has no fiscal-year convention. Reference: 2026-07-14.

use turbo_query::{
    Date, DateTime, OnePassQueryAnalyzer, QueryAnalysisProfile, QueryComparisonOp, StructuredFilterPayload,
};

const JULY: (i32, u8, u8) = (2026, 7, 14);

fn one_pass(lang: &str, (y, m, d): (i32, u8, u8)) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(lang)
        .with_reference_date(Date::new(y, m, d).unwrap())
        .build()
        .unwrap()
}

fn profile(lang: &str, (y, m, d): (i32, u8, u8)) -> QueryAnalysisProfile {
    turbo_query::QueryProfileBuilder::new()
        .with_default_language(lang)
        .with_reference_date(Date::new(y, m, d).unwrap())
        .build()
        .unwrap()
}

/// (language, query, filter surface, timex value, start, end); an open
/// side is empty.
type Row<'a> = (&'a str, &'a str, &'a str, &'a str, &'a str, &'a str);

const BOUNDED: &[Row<'static>] = &[
    ("en", "summer 2026", "summer 2026", "2026-SU", "2026-06-01T00:00", "2026-09-01T00:00"),
    ("en", "this summer", "this summer", "2026-SU", "2026-06-01T00:00", "2026-09-01T00:00"),
    ("en", "next summer", "next summer", "2027-SU", "2027-06-01T00:00", "2027-09-01T00:00"),
    ("en", "fall 2025", "fall 2025", "2025-FA", "2025-09-01T00:00", "2025-12-01T00:00"),
    ("en", "autumn 2025", "autumn 2025", "2025-FA", "2025-09-01T00:00", "2025-12-01T00:00"),
    ("en", "spring 2026", "spring 2026", "2026-SP", "2026-03-01T00:00", "2026-06-01T00:00"),
    ("en", "winter 2026", "winter 2026", "2026-WI", "2026-12-01T00:00", "2027-03-01T00:00"),
    ("en", "summer of 2026", "summer of 2026", "2026-SU", "2026-06-01T00:00", "2026-09-01T00:00"),
    ("es", "verano de 2026", "verano de 2026", "2026-SU", "2026-06-01T00:00", "2026-09-01T00:00"),
    ("es", "oto\u{f1}o de 2025", "oto\u{f1}o de 2025", "2025-FA", "2025-09-01T00:00", "2025-12-01T00:00"),
    ("es", "este verano", "este verano", "2026-SU", "2026-06-01T00:00", "2026-09-01T00:00"),
    ("es", "el verano del 2026", "verano del 2026", "2026-SU", "2026-06-01T00:00", "2026-09-01T00:00"),
    ("nl", "zomer van 2026", "zomer van 2026", "2026-SU", "2026-06-01T00:00", "2026-09-01T00:00"),
    ("nl", "voorjaar 2026", "voorjaar 2026", "2026-SP", "2026-03-01T00:00", "2026-06-01T00:00"),
];

/// Each query is one filter with the row's bounds and no free text, in both
/// query APIs. Range rows leave the timex empty: it holds the bounds the
/// document grammar gives.
fn check(rows: &[Row], today: (i32, u8, u8)) {
    let bound = |s: &str| (!s.is_empty()).then(|| DateTime::parse(s).unwrap().local_seconds());
    let mut misses = Vec::new();
    for &(lang, query, surface, timex, start, end) in rows {
        let want = (bound(start), bound(end));
        let plan = one_pass(lang, today).analyze(query).unwrap();
        match plan.filters.as_slice() {
            [f] if plan.free_text.is_empty() => {
                let StructuredFilterPayload::Temporal(t) = &f.payload else {
                    misses.push(format!("{lang} {query:?}: not temporal"));
                    continue;
                };
                if f.surface != surface
                    || !timex.is_empty() && t.value_text != timex
                    || (t.start_epoch_seconds, t.end_epoch_seconds) != want
                {
                    misses.push(format!(
                        "{lang} {query:?}: {:?}",
                        (&f.surface, &t.value_text, t.start_epoch_seconds, t.end_epoch_seconds)
                    ));
                }
            }
            _ => misses.push(format!("{lang} {query:?}: filters {:?} free {:?}", plan.filters, plan.free_text)),
        }
        let analysis = profile(lang, today).analyze(query).unwrap();
        let mut filters = analysis.temporal_filters();
        match (filters.next(), filters.next()) {
            (Some((f, t)), None)
                if analysis.filters.len() == 1
                    && analysis.free_text.is_empty()
                    && f.surface == surface
                    && (timex.is_empty() || t.value_text == timex) =>
            {
                if (t.start_epoch_seconds, t.end_epoch_seconds) != want {
                    misses
                        .push(format!("{lang} {query:?} profile: {:?}", (t.start_epoch_seconds, t.end_epoch_seconds)));
                }
            }
            _ => misses.push(format!("{lang} {query:?} profile: {:?}", analysis.filters)),
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

#[test]
fn a_season_with_a_year_is_a_bounded_filter_in_both_query_apis() {
    check(BOUNDED, JULY);
}

/// A length never starts on a season, so a lower bound before it is on the
/// length, as an upper bound is, and the season is a bound of its own.
#[test]
fn a_bound_on_a_length_stays_apart_from_its_season_start() {
    use QueryComparisonOp::{Gt, Gte, Lt};
    let mut misses = Vec::new();
    for (length, op, season, start) in [
        ("less than 2 weeks", Lt, "starting summer 2027", "2027-06-01T00:00"),
        ("more than 2 weeks", Gt, "starting summer 2027", "2027-06-01T00:00"),
        ("over 2 weeks", Gt, "starting summer 2027", "2027-06-01T00:00"),
        ("at least 2 weeks", Gte, "starting summer 2027", "2027-06-01T00:00"),
        ("more than 2 weeks", Gt, "beginning summer 2027", "2027-06-01T00:00"),
        ("at least 2 weeks", Gte, "beginning the summer of 2027", "2027-06-01T00:00"),
        ("more than 2 hours", Gt, "starting next summer", "2027-06-01T00:00"),
    ] {
        let query = format!("{length} {season}");
        let start = Some(DateTime::parse(start).unwrap().local_seconds());
        let plan = one_pass("en", JULY).analyze(&query).unwrap();
        let read = match plan.filters.as_slice() {
            [a, b] if plan.free_text.is_empty() => {
                let bounds = match &b.payload {
                    StructuredFilterPayload::Temporal(t) => (t.start_epoch_seconds, t.end_epoch_seconds),
                    _ => (None, None),
                };
                (&*a.surface, a.comparison, &*b.surface, b.comparison, bounds)
                    == (length, op, season, Gte, (start, None))
            }
            _ => false,
        };
        if !read {
            misses.push(format!("{query:?}: {:?} free {:?}", plan.filters, plan.free_text));
        }
        let analysis = profile("en", JULY).analyze(&query).unwrap();
        let bound = analysis.temporal_filters().find(|(f, _)| f.surface == season);
        let bounds = bound.map(|(_, t)| (t.start_epoch_seconds, t.end_epoch_seconds));
        let lengths = analysis.filters.iter().filter(|f| length.ends_with(&f.surface)).count();
        if (analysis.filters.len(), lengths, bounds) != (2, 1, Some((start, None))) {
            misses.push(format!("{query:?} profile: {:?} free {:?}", analysis.filters, analysis.free_text));
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// A range whose ends are seasons with years is one bounded range over the
/// whole phrase and takes in the last season it names, as `from 2015 to
/// 2018` takes in 2018.
#[test]
fn a_range_between_seasons_with_years_is_one_bounded_range() {
    let rows: &[(&str, &str, &str, &str)] = &[
        ("en", "from summer 2025 to fall 2025", "2025-06-01T00:00", "2025-12-01T00:00"),
        ("en", "summer 2025 through fall 2025", "2025-06-01T00:00", "2025-12-01T00:00"),
        ("en", "between spring 2025 and fall 2025", "2025-03-01T00:00", "2025-12-01T00:00"),
        ("en", "from june 2025 to fall 2025", "2025-06-01T00:00", "2025-12-01T00:00"),
        ("en", "from winter 2025 to spring 2026", "2025-12-01T00:00", "2026-06-01T00:00"),
        ("en", "from 2025 to summer 2026", "2025-01-01T00:00", "2026-09-01T00:00"),
        ("en", "from summer 2025 to 2026", "2025-06-01T00:00", "2027-01-01T00:00"),
        ("en", "from the summer of 2025 to the fall of 2025", "2025-06-01T00:00", "2025-12-01T00:00"),
        ("en", "between the summer of 2025 and the winter of 2025", "2025-06-01T00:00", "2026-03-01T00:00"),
        ("en", "from winter 2023-2024 to winter 2025/26", "2023-12-01T00:00", "2026-03-01T00:00"),
        ("es", "desde el verano de 2025 hasta el oto\u{f1}o de 2025", "2025-06-01T00:00", "2025-12-01T00:00"),
        ("es", "entre la primavera de 2025 y el oto\u{f1}o de 2025", "2025-03-01T00:00", "2025-12-01T00:00"),
        ("nl", "van zomer 2025 tot herfst 2025", "2025-06-01T00:00", "2025-12-01T00:00"),
        ("nl", "van zomer 2025 t/m winter 2025", "2025-06-01T00:00", "2026-03-01T00:00"),
        ("nl", "tussen de zomer van 2025 en het najaar van 2025", "2025-06-01T00:00", "2025-12-01T00:00"),
    ];
    let rows: Vec<Row> = rows.iter().map(|&(lang, q, start, end)| (lang, q, q, "", start, end)).collect();
    check(&rows, JULY);
}

/// A winter written with the two years it falls in is that one winter,
/// alone, after an article and after a relation. Two years that do not
/// follow each other, and `to`, still make a range.
#[test]
fn a_winter_with_its_two_years_is_one_winter() {
    let rows: &[(&str, &str, &str)] = &[
        ("en", "winter 2025-2026", "winter 2025-2026"),
        ("en", "winter 2025/2026", "winter 2025/2026"),
        ("en", "winter 2025\u{2013}26", "winter 2025\u{2013}26"),
        ("en", "the winter of 2025-2026", "winter of 2025-2026"),
        ("es", "invierno de 2025-2026", "invierno de 2025-2026"),
        ("es", "el invierno 2025/26", "invierno 2025/26"),
        ("nl", "winter 2025-2026", "winter 2025-2026"),
        ("nl", "de winter van 2025\u{2013}2026", "winter van 2025\u{2013}2026"),
    ];
    let mut rows: Vec<Row> = rows
        .iter()
        .map(|&(lang, q, surface)| (lang, q, surface, "2025-WI", "2025-12-01T00:00", "2026-03-01T00:00"))
        .collect();
    rows.extend([
        ("en", "since winter 2025-2026", "since winter 2025-2026", "2025-WI", "2025-12-01T00:00", ""),
        ("nl", "na de winter van 2025/26", "na de winter van 2025/26", "2025-WI", "2026-03-01T00:00", ""),
        ("en", "winter 2011-12", "winter 2011-12", "2011-WI", "2011-12-01T00:00", "2012-03-01T00:00"),
        ("en", "winter 2025-2027", "winter 2025-2027", "", "2025-12-01T00:00", "2028-01-01T00:00"),
        ("en", "winter 2025 to 2026", "winter 2025 to 2026", "", "2025-12-01T00:00", "2027-01-01T00:00"),
    ]);
    check(&rows, JULY);
}

/// The day after a season is the first day that follows it, as the day
/// after a quarter is, and the day before it the last day before it.
#[test]
fn the_day_beside_a_season_is_one_day() {
    let rows: &[(&str, &str, &str)] = &[
        ("the day after summer 2025", "2025-09-01", "2025-09-02"),
        ("the day after the summer of 2025", "2025-09-01", "2025-09-02"),
        ("the day after winter 2025-2026", "2026-03-01", "2026-03-02"),
        ("the day after next winter", "2028-03-01", "2028-03-02"),
        ("the day before summer 2025", "2025-05-31", "2025-06-01"),
        ("the day before next winter", "2027-11-30", "2027-12-01"),
    ];
    let bounds: Vec<_> = rows.iter().map(|&(_, a, b)| (format!("{a}T00:00"), format!("{b}T00:00"))).collect();
    let rows: Vec<Row> =
        std::iter::zip(rows, &bounds).map(|(&(q, day, _), (a, b))| ("en", q, q, day, &**a, &**b)).collect();
    check(&rows, JULY);
}

/// The winter that holds a January or February day began the December
/// before, so `this winter` is that one and `last` and `next` count from it.
#[test]
fn a_relative_winter_counts_from_the_december_it_began_in() {
    for (today, this) in [((2026, 1, 15), 2025), ((2026, 2, 28), 2025), ((2026, 3, 1), 2026), ((2026, 12, 23), 2026)] {
        for (lang, query, winter) in [
            ("en", "this winter", this),
            ("en", "last winter", this - 1),
            ("en", "next winter", this + 1),
            ("es", "este invierno", this),
            ("nl", "deze winter", this),
            ("en", "winter 2026", 2026),
        ] {
            let plan = one_pass(lang, today).analyze(query).unwrap();
            let [f] = plan.filters.as_slice() else { panic!("{lang} {query} {today:?}: {:?}", plan.filters) };
            let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{lang} {query}") };
            assert_eq!(t.value_text, format!("{winter}-WI"), "{lang} {query} {today:?}");
            let day = |y, m| DateTime::midnight(Date::new(y, m, 1).unwrap()).local_seconds();
            let want = (Some(day(winter, 12)), Some(day(winter + 1, 3)));
            assert_eq!((t.start_epoch_seconds, t.end_epoch_seconds), want, "{lang} {query} {today:?}");
        }
    }
}

/// A relation before the article of a season with its year bounds the
/// season as it does without the article, whether its year is written or
/// relative; `voor de volgende zomer` is "for the next summer".
#[test]
fn a_relation_takes_a_season_after_its_article() {
    let rows: &[(&str, &str, &str, &str)] = &[
        ("nl", "na de zomer van 2025", "2025-09-01T00:00", ""),
        ("nl", "voor de zomer van 2025", "", "2025-06-01T00:00"),
        ("nl", "tot de zomer van 2026", "", "2026-09-01T00:00"),
        ("nl", "tot en met de zomer van 2026", "", "2026-09-01T00:00"),
        ("nl", "sinds de zomer van 2025", "2025-06-01T00:00", ""),
        ("nl", "vanaf het najaar 2025", "2025-09-01T00:00", ""),
        ("nl", "later dan de zomer van 2025", "2025-09-01T00:00", ""),
        ("nl", "tegen het voorjaar van 2025", "", "2025-03-01T00:00"),
        ("nl", "tot en met de volgende zomer", "", "2027-09-01T00:00"),
        ("nl", "tot en met het volgende najaar", "", "2027-12-01T00:00"),
        ("nl", "tegen de volgende zomer", "", "2027-06-01T00:00"),
        ("nl", "uiterlijk de volgende zomer", "", "2027-06-01T00:00"),
        ("nl", "later dan de vorige zomer", "2025-09-01T00:00", ""),
        ("nl", "rond de volgende zomer", "2027-06-01T00:00", "2027-09-01T00:00"),
        ("nl", "zo laat als de volgende zomer", "", "2027-09-01T00:00"),
        ("nl", "zo vroeg als de volgende zomer", "2027-06-01T00:00", ""),
        ("en", "through the next summer", "", "2027-09-01T00:00"),
        ("en", "from the last summer to the next summer", "2025-06-01T00:00", "2027-09-01T00:00"),
        ("en", "after the summer of 2025", "2025-09-01T00:00", ""),
        ("en", "around the summer of 2025", "2025-06-01T00:00", "2025-09-01T00:00"),
        ("es", "antes del verano del 2025", "", "2025-06-01T00:00"),
    ];
    let mut rows: Vec<Row> = rows.iter().map(|&(lang, q, start, end)| (lang, q, q, "", start, end)).collect();
    rows.push(("nl", "voor de volgende zomer", "volgende zomer", "2027-SU", "2027-06-01T00:00", "2027-09-01T00:00"));
    check(&rows, JULY);
}

/// A bare season names no year, so it has no bounds and stays free text;
/// `FY2026` names a fiscal year, which the grammar bounds for no one, so
/// it stays free text as well (#3931). `coming` and `past` name the nearest
/// season, which no year offset gives. A part of a season has no documented
/// dates and stays free text too.
#[test]
fn a_bare_season_and_a_fiscal_year_stay_free_text() {
    check_free(&[
        ("en", "summer", 1),
        ("en", "from summer to fall", 2),
        ("es", "verano", 1),
        ("es", "desde el verano hasta el oto\u{303}o", 2),
        ("nl", "zomer", 1),
        ("en", "coming fall", 2),
        ("en", "upcoming winter", 2),
        ("en", "past spring", 2),
        ("nl", "komende winter", 2),
        ("nl", "aankomende winter", 2),
        ("nl", "afgelopen voorjaar", 2),
        ("en", "FY2026", 1),
        ("en", "in FY2026", 1),
        ("en", "early summer 2026", 3),
        ("nl", "na de zomer", 1),
    ]);
}

/// A part of a season has no documented dates, so a range that starts or
/// ends on one has none either and stays free text, whatever its other end.
#[test]
fn a_range_with_a_part_of_a_season_stays_free_text() {
    check_free(&[
        ("en", "from late summer 2025 to early fall 2025", 6),
        ("en", "from summer 2025 to early fall 2025", 5),
        ("en", "from late summer 2025 to fall 2025", 5),
        ("en", "from mid summer 2025 to mid fall 2025", 6),
        ("en", "between late summer 2025 and early fall 2025", 6),
        ("en", "from the end of summer 2025 to the start of fall 2025", 6),
        ("en", "from 2024 to late summer 2025", 4),
        ("es", "desde finales del verano de 2025 hasta principios del oto\u{f1}o de 2025", 6),
        ("es", "desde el verano de 2025 hasta principios del oto\u{f1}o de 2025", 5),
        ("nl", "van eind zomer 2025 tot begin herfst 2025", 6),
        ("nl", "tussen zomer 2025 en begin herfst 2025", 5),
        ("nl", "van zomer 2025 tot begin winter 2025", 5),
        ("nl", "van eind winter 2025 tot begin zomer 2026", 6),
        ("nl", "tot eind winter 2025", 3),
    ]);
}

/// Each query gives no filter and keeps at least `words` words of free
/// text, in both query APIs.
fn check_free(rows: &[(&str, &str, usize)]) {
    let mut misses = Vec::new();
    for &(lang, query, words) in rows {
        let plan = one_pass(lang, JULY).analyze(query).unwrap();
        if !plan.filters.is_empty() || plan.free_text.split_whitespace().count() < words {
            misses.push(format!("{lang} {query:?}: {:?} free {:?}", plan.filters, plan.free_text));
        }
        let analysis = profile(lang, JULY).analyze(query).unwrap();
        if !analysis.filters.is_empty() || analysis.free_text.split_whitespace().count() < words {
            misses.push(format!("{lang} {query:?} profile: {:?} free {:?}", analysis.filters, analysis.free_text));
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}
