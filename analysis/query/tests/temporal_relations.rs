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

#[test]
fn negation_joins_a_temporal_relation_across_word_separators() {
    check(&[
        ("no\u{200b}later than 3pm", QueryComparisonOp::Lte, None, THREE_PM, Relation::Until),
        ("no \u{2060} later than 3pm", QueryComparisonOp::Lte, None, THREE_PM, Relation::Until),
        ("no \u{feff} later than 3pm", QueryComparisonOp::Lte, None, THREE_PM, Relation::Until),
        ("not \u{2060} before 3pm", QueryComparisonOp::Gte, THREE_PM, None, Relation::Since),
        ("not \u{feff} before 3pm", QueryComparisonOp::Gte, THREE_PM, None, Relation::Since),
        ("not-before 3pm", QueryComparisonOp::Gte, THREE_PM, None, Relation::Since),
        ("no-later than 3pm", QueryComparisonOp::Lte, None, THREE_PM, Relation::Until),
        // The word tokenizer keeps a WORD JOINER or BOM right after the cue
        // in the cue's token.
        ("no\u{2060} later than 3pm", QueryComparisonOp::Lte, None, THREE_PM, Relation::Until),
        ("not\u{feff} before 3pm", QueryComparisonOp::Gte, THREE_PM, None, Relation::Since),
    ]);
}

#[test]
fn joined_no_later_than_keeps_the_upper_bound() {
    check(&[
        ("no\u{2060}later than 3pm", QueryComparisonOp::Lte, None, THREE_PM, Relation::Until),
        ("no later-than 3pm", QueryComparisonOp::Lte, None, THREE_PM, Relation::Until),
        ("no-later-than 3pm", QueryComparisonOp::Lte, None, THREE_PM, Relation::Until),
        ("NO-LATER-THAN 3PM", QueryComparisonOp::Lte, None, THREE_PM, Relation::Until),
        ("no-later-than 2016", QueryComparisonOp::Lt, None, local("2017-01-01T00:00"), Relation::Before),
        ("no\u{2060}later than 2016", QueryComparisonOp::Lt, None, local("2017-01-01T00:00"), Relation::Before),
        // Any ASCII case, and a day the window would otherwise take whole
        // from its phrase cache.
        ("No\u{2060}Later than 3pm", QueryComparisonOp::Lte, None, THREE_PM, Relation::Until),
        ("no\u{2060}later than tomorrow", QueryComparisonOp::Lt, None, local("2026-07-16T00:00"), Relation::Before),
    ]);
    // Only the exact cue joins: another two-letter word glued the same way
    // leaves the clock unflipped.
    let analyzer = on_2026_07_14();
    assert_eq!(
        row(&analyzer, "xx\u{2060}later than 3pm"),
        ("3pm".into(), QueryComparisonOp::Range, THREE_PM, Some(57_600), Relation::None)
    );
    // The hyphen and `than` are glued to `later`: a space on either side of
    // the hyphen leaves the clock alone.
    for query in ["no-later -than 3pm", "no-later- than 3pm"] {
        let (surface, op, ..) = row(&analyzer, query);
        assert_eq!((surface.as_str(), op), ("3pm", QueryComparisonOp::Range), "{query:?}");
    }
}

#[test]
fn punctuation_still_separates_a_negation_from_the_clock_relation() {
    let analyzer = on_2026_07_14();
    for gap in [", ", "; ", ": ", ". ", " - ", "- ", " -", "--", "\u{2014}", ",\u{200b}", "\u{2060}, "] {
        let query = format!("café: not{gap}before 3pm");
        assert_eq!(
            row(&analyzer, &query),
            ("before 3pm".into(), QueryComparisonOp::Lt, None, THREE_PM, Relation::Before),
            "{query:?}"
        );
    }
    assert_eq!(
        row(&analyzer, "café: no, later-than 3pm"),
        ("later-than 3pm".into(), QueryComparisonOp::Gt, THREE_PM, None, Relation::After)
    );
    assert_eq!(
        row(&analyzer, "café: no\u{2060}later than 3pm"),
        ("no\u{2060}later than 3pm".into(), QueryComparisonOp::Lte, None, THREE_PM, Relation::Until)
    );
    // A hyphen before a digit does not join the cue to a trailing relation.
    assert_eq!(
        row(&analyzer, "not-3pm or later"),
        ("3pm or later".into(), QueryComparisonOp::Gte, THREE_PM, None, Relation::Since)
    );
}

#[test]
fn hyphen_does_not_attach_negation_to_a_temporal_operand() {
    let analyzer = on_2026_07_14();
    for (query, surface, bound) in [
        ("not-Monday or later", "Monday or later", local("2026-07-20T00:00")),
        ("not-noon or later", "noon or later", Some(43_200)),
    ] {
        assert_eq!(
            row(&analyzer, query),
            (surface.into(), QueryComparisonOp::Gte, bound, None, Relation::Since),
            "{query:?}"
        );
    }
}

/// A hyphen joins the cue to each leading relation word as a space does,
/// in any letter case.
#[test]
fn a_hyphen_joins_the_cue_to_each_leading_relation_word() {
    let analyzer = on_2026_07_14();
    for spaced in [
        "not after 3pm",
        "not before 3pm",
        "not by 3pm",
        "no earlier than 3pm",
        "not from 3pm",
        "no later than 3pm",
        "not prior to 3pm",
        "not since 3pm",
        "not till 3pm",
        "not until 3pm",
        "NOT BEFORE 3PM",
        "No Later than 3pm",
        "no antes de las 3 de la tarde",
        "no anterior a 2016",
        "no desde 2016",
        "no después de 2016",
        "no DESPUÉS de 2016",
        "no despues de 2016",
        "no hasta 2016",
    ] {
        let (surface, op, start, end, relation) = row(&analyzer, spaced);
        assert_eq!(surface, spaced);
        let hyphenated = spaced.replacen(' ', "-", 1);
        assert_eq!(row(&analyzer, &hyphenated), (hyphenated.clone(), op, start, end, relation), "{hyphenated:?}");
    }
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
fn incremental_query_times_stamp_the_recomputed_layer() {
    use turbo_analysis::{Analyzer, Annotator, Document, Error, Key, Refs};
    use turbo_analysis_layers::Times;
    use turbo_query::QueryTimeAnnotator;
    use turbo_tokenize::UntypedWordTokenizer;

    struct StaleTimes(u64);

    impl Annotator for StaleTimes {
        const ID: &'static str = QueryTimeAnnotator::ID;
        const VERSION: &'static str = "0";
        type Reads = <QueryTimeAnnotator as Annotator>::Reads;
        type Writes = (Times,);

        fn annotate(&self, (view, ..): Refs<'_, Self>) -> Result<(Times,), Error> {
            Ok((Times::new(view.id()),))
        }

        fn config_hash(&self) -> u64 {
            self.0
        }
    }

    let query_times = QueryTimeAnnotator::english(None);
    let seed = Analyzer::builder()
        .add(UntypedWordTokenizer::default())
        .add(StaleTimes(query_times.config_hash()))
        .build()
        .unwrap();
    let current = Analyzer::builder().add(UntypedWordTokenizer::default()).add(query_times).build().unwrap();
    let query = "no-later-than 3pm";
    let mut doc = Document::new(query);
    seed.analyze_incremental(&mut doc).unwrap();
    assert!(doc.get::<Times>().unwrap().spans.is_empty());

    let times_key = Key::<Times>::DEFAULT.id();
    let seed_digest = doc.provenance_digest(times_key).unwrap();

    let updated = current.analyze_incremental(&mut doc).unwrap();
    assert!(updated.was_skipped(UntypedWordTokenizer::ID));
    assert!(updated.was_executed(QueryTimeAnnotator::ID));
    let times = doc.get::<Times>().unwrap();
    let (ix, span) = times.spans.iter().next().unwrap();
    assert_eq!((&query[span.range()], times.get(ix).modifier.relation), ("later-than 3pm", Relation::After));
    assert_ne!(doc.provenance_digest(times_key).unwrap(), seed_digest);
}
