//! A cue before a bare unit the next words go on naming binds nothing:
//! the longer point reads with the cue where it reads, and alone with no
//! cue where it does not. The bare unit is never read as the current
//! period either. Reference: Tuesday 2026-07-14, ISO weeks from Monday.

use turbo_analysis_layers::Relation;
use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

use QueryComparisonOp::{Gte, Lt, Range};
use Relation::{After, Before, None as Whole, Since, Until};

type Want = (&'static str, &'static str, QueryComparisonOp, Option<&'static str>, Option<&'static str>, Relation);

fn local(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

fn analyzer(lang: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(lang)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

/// Every row that differs from its one temporal filter.
fn misses(lang: &str, rows: &[Want]) -> Vec<String> {
    let analyzer = analyzer(lang);
    let mut misses = Vec::new();
    for &(query, surface, op, start, end, relation) in rows {
        let plan = analyzer.analyze(query).unwrap();
        let [filter] = plan.filters.as_slice() else {
            misses.push(format!("{lang} {query}: {:?}", plan.filters));
            continue;
        };
        let StructuredFilterPayload::Temporal(t) = &filter.payload else {
            misses.push(format!("{lang} {query}: {filter:?}"));
            continue;
        };
        let got = (
            filter.surface.as_str(),
            filter.comparison,
            t.start_epoch_seconds,
            t.end_epoch_seconds,
            t.modifier.relation,
        );
        let want = (surface, op, start.map(local), end.map(local), relation);
        if got != want {
            misses.push(format!("{lang} {query}: got {got:?}, want {want:?}"));
        }
    }
    misses
}

fn assert_none(lang: &str, queries: &[&str]) {
    let analyzer = analyzer(lang);
    for query in queries {
        let plan = analyzer.analyze(query).unwrap();
        assert!(plan.filters.is_empty(), "{lang} {query}: {:?}", plan.filters);
    }
}

const MON_13: Option<&str> = Some("2026-07-13T00:00");
const TUE_14: Option<&str> = Some("2026-07-14T00:00");
const WED_15: Option<&str> = Some("2026-07-15T00:00");
const MON_20: Option<&str> = Some("2026-07-20T00:00");
const TUE_21: Option<&str> = Some("2026-07-21T00:00");
const MON_27: Option<&str> = Some("2026-07-27T00:00");
const AUG_03: Option<&str> = Some("2026-08-03T00:00");
const AUG_01: Option<&str> = Some("2026-08-01T00:00");
const OCT_01: Option<&str> = Some("2026-10-01T00:00");
const NOV_01: Option<&str> = Some("2026-11-01T00:00");
const DEC_25: Option<&str> = Some("2026-12-25T00:00");
const DEC_26: Option<&str> = Some("2026-12-26T00:00");
const Y_2008: Option<&str> = Some("2008-01-01T00:00");
const Y_2009: Option<&str> = Some("2009-01-01T00:00");
const Y_2026: Option<&str> = Some("2026-01-01T00:00");
const Y_2027: Option<&str> = Some("2027-01-01T00:00");
const MAY_06: Option<&str> = Some("2027-05-06T00:00");
const JUN_01: Option<&str> = Some("2027-06-01T00:00");
const Y_2016: Option<&str> = Some("2016-01-01T00:00");

#[test]
fn english_until_before_a_named_unit_keeps_the_cue_on_the_longer_point() {
    let rows: &[Want] = &[
        ("until the month of october", "october", Range, OCT_01, NOV_01, Whole),
        ("till the month of october", "october", Range, OCT_01, NOV_01, Whole),
        ("until the week 31", "until the week 31", Lt, None, AUG_03, Until),
        ("until the year 2008", "until the year 2008", Lt, None, Y_2009, Until),
        ("until the end of the month of october", "october", Range, OCT_01, NOV_01, Whole),
        ("the month of october", "october", Range, OCT_01, NOV_01, Whole),
        ("until the week", "until the week", Lt, None, MON_20, Until),
        ("until the month", "until the month", Lt, None, AUG_01, Until),
    ];
    let misses = misses("en", rows);
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

#[test]
fn english_other_cues_before_a_named_unit() {
    let rows: &[Want] = &[
        ("before the month of october", "october", Range, OCT_01, NOV_01, Whole),
        ("since the month of october", "october", Range, OCT_01, NOV_01, Whole),
        ("until the week of christmas", "christmas", Range, DEC_25, DEC_26, Whole),
        ("the week of christmas", "christmas", Range, DEC_25, DEC_26, Whole),
        ("until the week after christmas", "christmas", Range, DEC_25, DEC_26, Whole),
        ("by the week after christmas", "christmas", Range, DEC_25, DEC_26, Whole),
        ("since the week before christmas", "christmas", Range, DEC_25, DEC_26, Whole),
        ("until the weekend of july 20", "july 20", Range, MON_20, TUE_21, Whole),
        ("from monday until the week after", "from monday", Gte, MON_20, None, Since),
    ];
    let misses = misses("en", rows);
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

#[test]
fn english_named_unit_boundaries_and_non_bare_units() {
    let rows: &[Want] = &[
        ("until next week after", "until next week", Lt, None, MON_27, Until),
        ("until monday after", "until monday", Lt, None, MON_20, Before),
    ];
    let misses = misses("en", rows);
    assert!(misses.is_empty(), "{}", misses.join("\n"));
    assert_none(
        "en",
        &[
            "until the week after",
            "till the week after",
            "the week after",
            "until the weekend after",
            "until the day of the meeting",
            "the day of the meeting",
            "until the week before",
            "until the week before last",
            "by the week after",
            "until the fortnight after",
            "the fortnight after",
        ],
    );
}

#[test]
fn dutch_tot_before_a_named_unit_keeps_the_cue_on_the_longer_point() {
    let rows: &[Want] = &[
        ("tot de week 31", "tot de week 31", Lt, None, AUG_03, Until),
        ("tot het jaar 2008", "tot het jaar 2008", Lt, None, Y_2009, Until),
        ("tot de maand van oktober", "oktober", Range, OCT_01, NOV_01, Whole),
        ("tot de dag van vandaag", "vandaag", Range, TUE_14, WED_15, Whole),
        ("de week 31", "week 31", Range, MON_27, AUG_03, Whole),
        ("het jaar 2008", "jaar 2008", Range, Y_2008, Y_2009, Whole),
        ("de maand van oktober", "oktober", Range, OCT_01, NOV_01, Whole),
        ("de dag van vandaag", "vandaag", Range, TUE_14, WED_15, Whole),
        ("tot de week", "tot de week", Lt, None, MON_20, Until),
        ("tot het jaar", "tot het jaar", Lt, None, Y_2027, Until),
        ("tot week 31", "tot week 31", Lt, None, AUG_03, Until),
        ("tot de volgende week", "tot de volgende week", Lt, None, MON_27, Until),
        ("tot de week na volgende", "tot de week na volgende", Lt, None, AUG_03, Until),
        ("voor de komende week", "komende week", Range, MON_20, MON_27, Whole),
    ];
    let misses = misses("nl", rows);
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

#[test]
fn dutch_other_cues_before_a_named_unit() {
    let rows: &[Want] = &[
        ("tot de week na kerst", "kerst", Range, DEC_25, DEC_26, Whole),
        ("tot de maand oktober", "oktober", Range, OCT_01, NOV_01, Whole),
        ("tot de maand okt", "okt", Range, OCT_01, NOV_01, Whole),
        ("voor de week 31", "voor de week 31", Lt, None, MON_27, Before),
        ("voor het jaar 2008", "voor het jaar 2008", Lt, None, Y_2008, Before),
        ("sinds de week 31", "sinds de week 31", Gte, MON_27, None, Since),
        ("sinds het jaar 2008", "sinds het jaar 2008", Gte, Y_2008, None, Since),
        ("vanaf de week 31", "vanaf de week 31", Gte, MON_27, None, Since),
        ("van maandag tot de week 31", "van maandag tot de week 31", Range, MON_20, AUG_03, Whole),
        ("tot het kwartaal van 2026", "2026", Range, Y_2026, Y_2027, Whole),
    ];
    let misses = misses("nl", rows);
    assert!(misses.is_empty(), "{}", misses.join("\n"));
    for (query, surface) in [("tot het jaar 5 mei", "tot het jaar"), ("tot het kwartaal 3", "tot het kwartaal")] {
        let plan = analyzer("nl").analyze(query).unwrap();
        assert!(plan.filters.iter().any(|filter| filter.surface == surface), "{query}: {:?}", plan.filters);
    }
    assert_none(
        "nl",
        &[
            "tot de week erna",
            "tot de week daarna",
            "de week erna",
            "tot het jaar van de draak",
            "het jaar van de draak",
            "het kwartaal 3",
            "tot de week 2 keer",
            "tussen de 5 en de 10",
        ],
    );
}

#[test]
fn spanish_hasta_before_a_named_unit_keeps_the_cue_on_the_longer_point() {
    let rows: &[Want] = &[
        ("hasta el mes de octubre", "hasta el mes de octubre", Lt, None, NOV_01, Until),
        ("el mes de octubre", "octubre", Range, OCT_01, NOV_01, Whole),
        ("hasta la semana 31", "hasta la semana 31", Lt, None, AUG_03, Until),
        ("hasta la quincena 15", "hasta la quincena", Lt, None, MON_27, Until),
        ("la quincena 15", "quincena", Range, MON_13, MON_27, Whole),
        ("hasta el año 2008", "hasta el año 2008", Lt, None, Y_2009, Until),
        ("hasta el día de hoy", "hasta el día de hoy", Lt, None, WED_15, Until),
        ("hasta la semana", "hasta la semana", Lt, None, MON_20, Until),
        ("hasta el mes", "hasta el mes", Lt, None, AUG_01, Until),
        ("hasta la semana después de navidad", "navidad", Range, DEC_25, DEC_26, Whole),
        ("hasta la semana despues de navidad", "navidad", Range, DEC_25, DEC_26, Whole),
        ("hasta la semana despue\u{301}s de navidad", "navidad", Range, DEC_25, DEC_26, Whole),
        ("hasta el fin de semana del 20 de julio", "20 de julio", Range, MON_20, TUE_21, Whole),
    ];
    let misses = misses("es", rows);
    assert!(misses.is_empty(), "{}", misses.join("\n"));
    assert_none("es", &["hasta la semana después", "la semana después"]);
}

/// A number that names no unit after its article (no rule numbers a
/// month, and no year has week 60) does not go on naming it, so `tot`
/// keeps its bound, as `tot en met` does.
#[test]
fn dutch_tot_before_a_number_that_names_no_unit_keeps_the_bound() {
    let rows: &[Want] = &[
        ("tot de maand 10", "tot de maand", Lt, None, AUG_01, Until),
        ("tot de maand 1", "tot de maand", Lt, None, AUG_01, Until),
        ("tot de week 60", "tot de week", Lt, None, MON_20, Until),
        ("tot de week 031", "tot de week", Lt, None, MON_20, Until),
        ("tot het jaar 200", "tot het jaar", Lt, None, Y_2027, Until),
        ("tot het jaar 3000", "tot het jaar", Lt, None, Y_2027, Until),
        ("tot het jaar 0999", "tot het jaar", Lt, None, Y_2027, Until),
        ("het jaar 200", "het jaar", Range, Y_2026, Y_2027, Whole),
        ("het jr 200", "het jr", Range, Y_2026, Y_2027, Whole),
        ("tot het jr 2020", "tot het jr 2020", Lt, None, Some("2021-01-01T00:00"), Until),
    ];
    let misses = misses("nl", rows);
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// The Spanish twin: a number no rule numbers the unit with (a month
/// takes none, no year has week 60, and a year takes four figures) does
/// not go on naming the unit, so `hasta` and the bare unit keep the
/// current period, as the Dutch rows do.
#[test]
fn spanish_hasta_before_a_number_that_names_no_unit_keeps_the_bound() {
    let rows: &[Want] = &[
        ("hasta la semana 60", "hasta la semana", Lt, None, MON_20, Until),
        ("hasta el mes 10", "hasta el mes", Lt, None, AUG_01, Until),
        ("hasta el año 200", "hasta el año", Lt, None, Y_2027, Until),
        ("hasta el año 3000", "hasta el año", Lt, None, Y_2027, Until),
        ("hasta el año 0999", "hasta el año", Lt, None, Y_2027, Until),
        ("hasta la semana 031", "hasta la semana", Lt, None, MON_20, Until),
        ("la semana 60", "semana", Range, MON_13, MON_20, Whole),
        ("el mes 10", "mes", Range, Some("2026-07-01T00:00"), AUG_01, Whole),
        ("el año 200", "año", Range, Y_2026, Y_2027, Whole),
    ];
    let misses = misses("es", rows);
    assert!(misses.is_empty(), "{}", misses.join("\n"));
    let plan = analyzer("es").analyze("hasta la semana 60 días").unwrap();
    assert!(
        plan.filters.iter().any(|filter| filter.surface == "hasta la semana"),
        "hasta la semana 60 días: {:?}",
        plan.filters
    );
}

/// `before` or `after` right after `the <unit>` keeps its bound unless a
/// cue that points the other way stands before the article: the days
/// before Christmas are not Christmas day.
#[test]
fn a_bound_after_a_unit_stands_with_no_cue_that_points_the_other_way() {
    let en: &[Want] = &[
        ("the week after christmas", "after christmas", Gte, DEC_26, None, After),
        ("the week before christmas", "before christmas", Lt, None, DEC_25, Before),
        ("the days before christmas", "before christmas", Lt, None, DEC_25, Before),
        ("in the weeks after May 5", "after May 5", Gte, MAY_06, None, After),
        ("in the months before June", "before June", Lt, None, JUN_01, Before),
        ("the years after 2015", "after 2015", Gte, Y_2016, None, After),
        ("flights the week after christmas", "after christmas", Gte, DEC_26, None, After),
        ("until the week before christmas", "before christmas", Lt, None, DEC_25, Before),
        ("by the week before christmas", "before christmas", Lt, None, DEC_25, Before),
        ("since the week after christmas", "after christmas", Gte, DEC_26, None, After),
        ("photos from the week before christmas", "before christmas", Lt, None, DEC_25, Before),
        ("news from the days after christmas", "after christmas", Gte, DEC_26, None, After),
    ];
    let nl: &[Want] = &[
        ("de week na kerst", "na kerst", Gte, DEC_26, None, After),
        ("de dagen na kerst", "na kerst", Gte, DEC_26, None, After),
        ("het jaar na 2015", "na 2015", Gte, Y_2016, None, After),
        ("de dagen na 5 mei", "na 5 mei", Gte, MAY_06, None, After),
    ];
    let es: &[Want] = &[
        ("la semana después de navidad", "después de navidad", Gte, DEC_26, None, After),
        ("el año después de 2015", "después de 2015", Gte, Y_2016, None, After),
        ("la semana después del 5 de mayo", "después del 5 de mayo", Gte, MAY_06, None, After),
    ];
    let misses = [misses("en", en), misses("nl", nl), misses("es", es)].concat();
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

#[test]
fn the_year_before_a_named_year_keeps_both_readings() {
    let plan = analyzer("en").analyze("the year before 2015").unwrap();
    let surfaces: Vec<&str> = plan.filters.iter().map(|filter| filter.surface.as_str()).collect();
    assert_eq!(surfaces, ["the year", "before 2015"]);
}

#[test]
fn centuries_use_the_same_named_unit_boundaries_as_years() {
    for (lang, query, surface) in
        [("en", "until the century after 1900", "1900"), ("es", "hasta el siglo después de 1900", "1900")]
    {
        let plan = analyzer(lang).analyze(query).unwrap();
        let surfaces: Vec<&str> = plan.filters.iter().map(|filter| filter.surface.as_str()).collect();
        assert_eq!(surfaces, [surface], "{lang} {query}");
    }
}

#[test]
fn unit_continuations_require_one_real_phrase() {
    for (lang, query, surfaces) in [
        ("en", "until the week\n\nafter christmas", &["until the week", "after christmas"][..]),
        (
            "en",
            "until the week https://example.com after christmas",
            &["until the week", "https://example.com", "after christmas"],
        ),
        ("nl", "week 2keer", &[][..]),
        ("nl", "week 2\n\nkeer", &["week 2"]),
        ("nl", "week 2 https://example.com keer", &["week 2", "https://example.com"]),
    ] {
        let plan = analyzer(lang).analyze(query).unwrap();
        let got: Vec<&str> = plan.filters.iter().map(|filter| filter.surface.as_str()).collect();
        assert_eq!(got, surfaces, "{lang} {query:?}");
    }
    for query in ["tot de week\n\n31", "tot de week https://example.com 31"] {
        let plan = analyzer("nl").analyze(query).unwrap();
        assert!(!plan.filters.is_empty(), "{query:?}");
        assert!(plan.filters.iter().all(|filter| !filter.surface.contains("31")), "{query:?}: {:?}", plan.filters);
    }
}

#[test]
fn spanish_cues_and_weekends_do_not_cross_phrase_boundaries() {
    for query in ["hasta\n\nel mes después de navidad", "hasta https://example.com el mes después de navidad"] {
        let plan = analyzer("es").analyze(query).unwrap();
        assert!(
            plan.filters.iter().any(|filter| filter.surface == "después de navidad"),
            "{query:?}: {:?}",
            plan.filters
        );
    }
    let plan = analyzer("es").analyze("el fin de semana https://example.com del 20 de julio").unwrap();
    assert!(plan.filters.iter().any(|filter| filter.surface == "el fin de semana"), "{:?}", plan.filters);
}

#[test]
fn english_units_do_not_cross_phrase_boundaries() {
    for query in ["until the weekend\n\nafter", "until the weekend https://example.com after"] {
        let plan = analyzer("en").analyze(query).unwrap();
        assert!(
            plan.filters.iter().any(|filter| filter.surface == "until the weekend"),
            "{query:?}: {:?}",
            plan.filters
        );
    }
}

#[test]
fn bare_units_with_cues_keep_their_reading_across_a_phrase_boundary() {
    for (query, surface) in [
        ("until the week\n\nnotes", "until the week"),
        ("until the day\n\nnotes", "until the day"),
        ("until the weekend\n\nnotes", "until the weekend"),
        ("until the week https://example.com notes", "until the week"),
        ("until the day https://example.com notes", "until the day"),
        ("until the weekend https://example.com notes", "until the weekend"),
    ] {
        let plan = analyzer("en").analyze(query).unwrap();
        assert!(plan.filters.iter().any(|filter| filter.surface == surface), "{query:?}: {:?}", plan.filters);
    }
}

#[test]
fn dutch_decade_before_a_count_unit_keeps_the_decade_and_count() {
    let plan = analyzer("nl").analyze("het decennium 90 jaar").unwrap();
    let surfaces: Vec<_> = plan.filters.iter().map(|filter| filter.surface.as_str()).collect();
    assert_eq!(surfaces, ["het decennium", "90 jaar"], "{:?}", plan.filters);
}
