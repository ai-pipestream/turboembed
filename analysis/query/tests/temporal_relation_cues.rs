//! Relation words in `is_time_ctx` and `is_time_modifier` (`starting`,
//! `greater`, `around`, `circa`, Spanish `tan ... como`, `y mas tarde`,
//! `comenzando`/`empezando`, and `no mas tarde que`) keep their relation in
//! query temporal filters.

use turbo_analysis_layers::{Date, DateTime, Relation};
use turbo_query::{OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

type Row = (String, QueryComparisonOp, Option<i64>, Option<i64>, Relation);
type Case = (&'static str, QueryComparisonOp, Option<i64>, Option<i64>, Relation);

const THREE_PM: Option<i64> = Some(54_000);
const FOUR_PM: Option<i64> = Some(57_600);

fn local(s: &str) -> Option<i64> {
    Some(DateTime::parse(s).unwrap().local_seconds())
}

fn on_2026_07_14() -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 14).unwrap()).build().unwrap()
}

fn row(analyzer: &OnePassQueryAnalyzer, query: &str) -> Row {
    let plan = analyzer.analyze(query).unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{query:?}: {:?}", plan.filters) };
    let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{query:?}: {filter:?}") };
    assert_eq!(&query[filter.span.range()], filter.surface, "{query:?}");
    (filter.surface.clone(), filter.comparison, t.start_epoch_seconds, t.end_epoch_seconds, t.modifier.relation)
}

fn check(cases: &[Case]) {
    let analyzer = on_2026_07_14();
    let misses: Vec<String> = cases
        .iter()
        .filter_map(|&(query, comparison, start, end, relation)| {
            let got = row(&analyzer, query);
            let want = (query.to_owned(), comparison, start, end, relation);
            (got != want).then(|| format!("{query:?}: got {got:?}, want {want:?}"))
        })
        .collect();
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

#[test]
fn english_relation_and_approx_cues_reach_temporal_filters() {
    use QueryComparisonOp::{Gte, Range};
    use Relation::{After, Approx, Since};

    check(&[
        ("starting 3pm", Gte, THREE_PM, None, Since),
        ("greater than 2016", Gte, local("2017-01-01T00:00"), None, After),
        ("2016 and greater", Gte, local("2016-01-01T00:00"), None, Since),
        ("around 3pm", Range, THREE_PM, FOUR_PM, Approx),
        ("circa 2016", Range, local("2016-01-01T00:00"), local("2017-01-01T00:00"), Approx),
    ]);
}

#[test]
fn spanish_relation_cues_reach_temporal_filters() {
    use QueryComparisonOp::{Gte, Lt, Lte};
    use Relation::{After, Before, Since, Until};

    check(&[
        ("tan tarde como las 3 de la tarde", Lte, None, THREE_PM, Until),
        ("tan pronto como mañana", Gte, local("2026-07-15T00:00"), None, Since),
        ("tan temprano como el lunes", Gte, local("2026-07-20T00:00"), None, Since),
        ("2016 y mas tarde", Gte, local("2016-01-01T00:00"), None, Since),
        ("2016 y más tarde", Gte, local("2016-01-01T00:00"), None, Since),
        ("mas tarde que mañana", Gte, local("2026-07-16T00:00"), None, After),
        ("no mas tarde que mañana", Lt, None, local("2026-07-16T00:00"), Before),
        ("no más tarde que las 3 de la tarde", Lte, None, THREE_PM, Until),
    ]);
}

#[test]
fn spanish_starting_includes_the_start_of_the_named_time() {
    use QueryComparisonOp::Gte;
    use Relation::Since;

    check(&[
        ("comenzando el lunes", Gte, local("2026-07-20T00:00"), None, Since),
        ("Empezando el lunes", Gte, local("2026-07-20T00:00"), None, Since),
        ("comenzando mañana", Gte, local("2026-07-15T00:00"), None, Since),
        ("empezando mañana", Gte, local("2026-07-15T00:00"), None, Since),
        ("comenzando el 7-ene", Gte, local("2027-01-07T00:00"), None, Since),
        ("empezando el próximo mes", Gte, local("2026-08-01T00:00"), None, Since),
        ("comenzando las 3 de la tarde", Gte, THREE_PM, None, Since),
    ]);
}

#[test]
fn approx_and_non_adjacent_negation_keep_expected_bounds() {
    let analyzer = on_2026_07_14();
    // `around` stays a Range, never flipped into a one-sided bound by `not`.
    assert_eq!(
        row(&analyzer, "not around 3pm"),
        ("around 3pm".into(), QueryComparisonOp::Range, THREE_PM, FOUR_PM, Relation::Approx)
    );
}

/// `around` and `circa` keep a named grain. `about` is not a grammar cue.
/// A cached phrase stays cached until a cue precedes it. A cue separated by
/// an ordinary word, and a following clause, stay outside the filter span.
#[test]
fn around_circa_and_about_agree_on_each_grain() {
    use QueryComparisonOp::Range;
    use Relation::{Approx, None as NoRel};

    let july = (local("2026-07-01T00:00"), local("2026-08-01T00:00"));
    let feb = (local("2016-02-01T00:00"), local("2016-03-01T00:00"));
    let monday = (local("2026-07-20T00:00"), local("2026-07-21T00:00"));
    let july14 = (local("2026-07-14T00:00"), local("2026-07-15T00:00"));
    let year = (local("2016-01-01T00:00"), local("2017-01-01T00:00"));
    let week = (local("2026-07-06T00:00"), local("2026-07-13T00:00"));
    let last_year = (local("2025-01-01T00:00"), local("2026-01-01T00:00"));
    let day_clock = (local("2026-07-14T15:00"), local("2026-07-14T16:00"));
    check(&[
        ("around July", Range, july.0, july.1, Approx),
        ("circa July", Range, july.0, july.1, Approx),
        ("around February 2016", Range, feb.0, feb.1, Approx),
        ("around Monday", Range, monday.0, monday.1, Approx),
        ("circa Monday", Range, monday.0, monday.1, Approx),
        ("around July 14", Range, july14.0, july14.1, Approx),
        ("around 2016", Range, year.0, year.1, Approx),
        ("circa 2016", Range, year.0, year.1, Approx),
        ("around 3pm", Range, THREE_PM, FOUR_PM, Approx),
        ("circa 3pm", Range, THREE_PM, FOUR_PM, Approx),
        ("around 3:30pm", Range, Some(55_800), Some(55_860), Approx),
        ("circa 15:00", Range, Some(54_000), Some(54_060), Approx),
        ("last week", Range, week.0, week.1, NoRel),
        ("around last week", Range, week.0, week.1, Approx),
        ("last year", Range, last_year.0, last_year.1, NoRel),
        ("circa last year", Range, last_year.0, last_year.1, Approx),
        ("July 14 around 3pm", Range, day_clock.0, day_clock.1, Approx),
        ("July 14 circa 3pm", Range, day_clock.0, day_clock.1, Approx),
        ("tonight around 8", Range, local("2026-07-14T20:00"), local("2026-07-14T21:00"), Approx),
        ("tonight around 8pm", Range, local("2026-07-14T20:00"), local("2026-07-14T21:00"), Approx),
        ("tonight around 8:30pm", Range, local("2026-07-14T20:30"), local("2026-07-14T20:31"), Approx),
        ("July 14, around 3pm", Range, day_clock.0, day_clock.1, Approx),
    ]);

    let analyzer = on_2026_07_14();
    // No cue: the cached phrase is the filter, even with words around it.
    for query in ["meetings last week", "about last week"] {
        let got = row(&analyzer, query);
        assert_eq!(got.0, "last week", "{query}");
        assert_eq!((got.1, got.2, got.3, got.4), (Range, week.0, week.1, NoRel), "{query}");
    }
    // `about` is not a relation, so the date and the clock stay apart.
    let about = analyzer.analyze("July 14 about 3pm").unwrap();
    let surfaces: Vec<&str> = about.filters.iter().map(|f| f.surface.as_str()).collect();
    assert_eq!(surfaces, ["July 14", "3pm"]);
    // A non-adjacent cue does not attach. The following clause stays out.
    let campus = row(&analyzer, "around the campus on Monday");
    assert_eq!(campus.0, "on Monday");
    assert_eq!(campus.4, NoRel);
    let clause = "around 3pm send the notes";
    let sent = row(&analyzer, clause);
    assert_eq!(sent.0, "around 3pm");
    assert_eq!(&clause[analyzer.analyze(clause).unwrap().filters[0].span.range()], "around 3pm");
    let year_clause = "circa 2016 and then stop";
    let stopped = row(&analyzer, year_clause);
    assert_eq!(stopped.0, "circa 2016");
    assert_eq!((stopped.2, stopped.3, stopped.4), (year.0, year.1, Approx));
}

#[test]
fn greater_than_is_not_more_than_and_spanish_cues_keep_their_span() {
    use QueryComparisonOp::{Gt, Gte, Range};
    use Relation::{After, None as NoRel, Since};

    check(&[
        ("greater than 2016", Gte, local("2017-01-01T00:00"), None, After),
        ("greater than 3pm", Gt, THREE_PM, None, After),
        ("más tarde que mañana", Gte, local("2026-07-16T00:00"), None, After),
    ]);
    let analyzer = on_2026_07_14();
    // `more than` is a duration cue, not the year or clock relation.
    let more_year = row(&analyzer, "more than 2016");
    assert_eq!(more_year.0, "2016");
    assert_eq!(
        (more_year.1, more_year.2, more_year.3, more_year.4),
        (Range, local("2016-01-01T00:00"), local("2017-01-01T00:00"), NoRel)
    );
    let more_clock = row(&analyzer, "more than 3pm");
    assert_eq!(more_clock.0, "3pm");
    assert_eq!((more_clock.1, more_clock.2, more_clock.3, more_clock.4), (Range, THREE_PM, FOUR_PM, NoRel));
    // The accented cue is inside the span. The following clause is not.
    let query = "2016 y más tarde envía el archivo";
    let got = row(&analyzer, query);
    assert_eq!(got.0, "2016 y más tarde");
    assert_eq!((got.1, got.4), (Gte, Since));
    let plan = analyzer.analyze(query).unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{query:?}: {:?}", plan.filters) };
    assert_eq!(&query.as_bytes()[filter.span.range()], "2016 y más tarde".as_bytes());
    // `tan pronto como` that is not adjacent to the day does not attach.
    // `como` can also be the city, so only the temporal filter is the claim.
    let loose = analyzer.analyze("tan pronto sea como mañana").unwrap();
    let temporal: Vec<_> = loose
        .filters
        .iter()
        .filter_map(|f| match &f.payload {
            StructuredFilterPayload::Temporal(t) => Some((f.surface.as_str(), t.modifier.relation)),
            _ => None,
        })
        .collect();
    assert_eq!(temporal, [("mañana", NoRel)]);
    let followed = "tan pronto como mañana envía el informe";
    let soon = row(&analyzer, followed);
    assert_eq!(soon.0, "tan pronto como mañana");
    assert_eq!(&followed[..soon.0.len()], soon.0);
}
