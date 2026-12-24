//! The end of a day alone is its last second, a half-open range of one
//! second (#3323).

use turbo_analysis::{Analyzer, Annotator, Document, Key};
use turbo_analysis_layers::{TimeGrain, Times};
use turbo_query::{
    Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, QueryTimeAnnotator, StructuredFilterPayload,
};
use turbo_tokenize::SimpleTokenizer;

fn local(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

fn analyzer() -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 14).unwrap()).build().unwrap()
}

/// The surfaces of the query's temporal filters.
fn surfaces(query: &str) -> Vec<String> {
    analyzer().analyze(query).unwrap().filters.iter().map(|f| f.surface.clone()).collect()
}

/// The comparisons of the query's filters, in surface order.
fn comparisons(query: &str) -> Vec<QueryComparisonOp> {
    analyzer().analyze(query).unwrap().filters.iter().map(|f| f.comparison).collect()
}

/// The comparison, bounds and duration of the query's one temporal filter.
fn row(query: &str) -> (QueryComparisonOp, Option<i64>, Option<i64>, Option<i64>) {
    let plan = analyzer().analyze(query).unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
    let StructuredFilterPayload::Temporal(temporal) = &filter.payload else { panic!("{filter:?}") };
    (filter.comparison, temporal.start_epoch_seconds, temporal.end_epoch_seconds, temporal.duration_ms)
}

#[test]
fn end_of_tomorrow_covers_its_final_second() {
    for (query, last_second, next_midnight) in [
        ("end of tomorrow", "2026-07-15T23:59:59", "2026-07-16T00:00"),
        ("end of the day", "2026-07-14T23:59:59", "2026-07-15T00:00"),
        // The last day of a year and a leap day end at the next midnight.
        ("end of dec 31 2026", "2026-12-31T23:59:59", "2027-01-01T00:00"),
        ("the end of feb 29 2028", "2028-02-29T23:59:59", "2028-03-01T00:00"),
    ] {
        assert_eq!(
            row(query),
            (QueryComparisonOp::Range, Some(local(last_second)), Some(local(next_midnight)), Some(1_000)),
            "{query}"
        );
    }
}

/// The end of a day reached by a move is the same one second as the
/// end of that day named directly, in one filter that covers the text.
#[test]
fn end_of_a_moved_day_covers_its_final_second() {
    for (query, last_second, next_midnight) in [
        ("end of friday", "2026-07-17T23:59:59", "2026-07-18T00:00"),
        ("end of 3 days from today", "2026-07-17T23:59:59", "2026-07-18T00:00"),
        ("end of the day 3 days from today", "2026-07-17T23:59:59", "2026-07-18T00:00"),
        ("3 days from the end of the day", "2026-07-17T23:59:59", "2026-07-18T00:00"),
        ("end of 2 weeks from today", "2026-07-28T23:59:59", "2026-07-29T00:00"),
    ] {
        assert_eq!(
            row(query),
            (QueryComparisonOp::Range, Some(local(last_second)), Some(local(next_midnight)), Some(1_000)),
            "{query}"
        );
        assert_eq!(surfaces(query), [query.to_string()], "{query}");
    }
    // A bound on that end takes the exclusive midnight after the day.
    assert_eq!(
        row("by the end of 2 weeks from now"),
        (QueryComparisonOp::Lt, None, Some(local("2026-07-29T00:00")), None)
    );
    assert_eq!(
        row("after the end of 3 days from today"),
        (QueryComparisonOp::Gte, Some(local("2026-07-18T00:00")), None, None)
    );
}

/// The later part of a day stays its second half in a query, and a
/// comparator on a duration before a day end stays on its own filter
/// instead of becoming a plain moved end.
#[test]
fn late_and_compared_rows_keep_their_reading_in_a_query() {
    assert_eq!(
        row("late tomorrow"),
        (QueryComparisonOp::Range, Some(local("2026-07-15T12:00")), Some(local("2026-07-16T00:00")), Some(43_200_000))
    );
    assert_eq!(
        row("later today"),
        (QueryComparisonOp::Range, Some(local("2026-07-14T12:00")), Some(local("2026-07-15T00:00")), Some(43_200_000))
    );
    assert_eq!(surfaces("3 days after late tomorrow"), ["3 days".to_string(), "after late tomorrow".to_string()]);
    assert_eq!(
        surfaces("more than 3 days after the end of the day"),
        ["more than 3 days".to_string(), "after the end of the day".to_string()]
    );
    assert_eq!(
        surfaces("less than 3 days after the end of the day"),
        ["less than 3 days".to_string(), "after the end of the day".to_string()]
    );
    assert_eq!(surfaces("within 3 days from the end of the day")[0], "within 3 days");
    assert_eq!(surfaces("within the next 3 days from the end of the day")[0], "within the next 3 days");
    assert_eq!(surfaces("within next 3 days from the end of the day")[0], "within next 3 days");
    // Every other head the shared cue table accepts stays on its own
    // duration filter with its inequality, and the day end stays on
    // its own filter. The `than` and `de` heads the duration rules
    // accept are here too.
    use QueryComparisonOp::{Gt, Gte, Lt, Lte};
    for (head, op) in [
        ("over", Gt),
        ("above", Gt),
        ("exceeding", Gt),
        ("under", Lt),
        ("below", Lt),
        ("min", Gte),
        ("minimum", Gte),
        ("max", Lte),
        ("maximum", Lte),
        ("at least", Gte),
        ("at most", Lte),
        ("up to", Lte),
        ("no less", Gte),
        ("no more", Lte),
        ("greater than", Gt),
        ("higher than", Gt),
        ("fewer than", Lt),
        ("lower than", Lt),
        ("longer than", Gt),
        ("shorter than", Lt),
        ("earlier than", Lt),
        ("later than", Gt),
        ("no more than", Lte),
        ("not more than", Lte),
        ("no less than", Gte),
        ("not less than", Gte),
        ("no fewer than", Gte),
        ("not fewer than", Gte),
        ("no greater than", Lte),
        ("not greater than", Lte),
        ("no higher than", Lte),
        ("not higher than", Lte),
        ("no lower than", Gte),
        ("not lower than", Gte),
        ("not over", Lte),
        ("no over", Lte),
        ("not above", Lte),
        ("no above", Lte),
        ("not exceeding", Lte),
        ("no exceeding", Lte),
        ("not under", Gte),
        ("no under", Gte),
        ("not below", Gte),
        ("no below", Gte),
        ("no-less", Gte),
        ("no-more", Lte),
        ("not-over", Lte),
        ("not\u{200b}over", Lte),
        ("al menos", Gte),
        ("por lo menos", Gte),
        ("más de", Gt),
        ("mas de", Gt),
        ("menos de", Lt),
        ("a maximum of", Lte),
        ("a minimum of", Gte),
        ("maximum of", Lte),
        ("minimum of", Gte),
        ("a max of", Lte),
        ("un máximo de", Lte),
        ("un mínimo de", Gte),
    ] {
        let query = format!("{head} 3 days after the end of the day");
        assert_eq!(surfaces(&query), [format!("{head} 3 days"), "after the end of the day".to_string()], "{query}");
        assert_eq!(comparisons(&query)[0], op, "{query}");
    }
    for head in ["over", "at least", "at most", "a maximum of", "a minimum of"] {
        let query = format!("{head} 3 days from the end of the day");
        assert_eq!(surfaces(&query), [format!("{head} 3 days"), "from the end of the day".to_string()], "{query}");
    }
    assert_eq!(
        surfaces("3 days or more after the end of the day"),
        ["3 days or more".to_string(), "after the end of the day".to_string()]
    );
    assert_eq!(comparisons("3 days or more after the end of the day")[0], Gte);
    assert_eq!(
        surfaces("3 days or less after the end of the day"),
        ["3 days or less".to_string(), "after the end of the day".to_string()]
    );
    assert_eq!(comparisons("3 days or less after the end of the day")[0], Lte);
}

/// A negated head joined inside one token, or with its `than` joined
/// to it, keeps the split reading of its spaced form: the comparator
/// stays on the duration and the day end stays on its own filter. The
/// joins are a word joiner, a BOM, a zero width space and a hyphen, at
/// either gap of a three word head and at both.
#[test]
fn joined_negated_heads_keep_their_reading_in_a_query() {
    use QueryComparisonOp::{Eq, Gte, Lte};
    let analyzer = analyzer();
    let check = |query: &str, want: &[String], op: QueryComparisonOp| {
        let plan = analyzer.analyze(query).unwrap();
        let got: Vec<String> = plan.filters.iter().map(|f| f.surface.clone()).collect();
        assert_eq!(got, want, "{query:?}");
        assert_eq!(plan.filters[0].comparison, op, "{query:?}");
    };
    let mut heads: Vec<(String, QueryComparisonOp)> = Vec::new();
    for sep in ["\u{2060}", "\u{feff}", "\u{200b}", "-"] {
        heads.push((format!("no{sep}less"), Gte));
        heads.push((format!("no{sep}more"), Lte));
        for neg in ["no", "not"] {
            for (rel, op) in [("over", Lte), ("above", Lte), ("exceeding", Lte), ("under", Gte), ("below", Gte)] {
                heads.push((format!("{neg}{sep}{rel}"), op));
            }
            for (rel, op) in
                [("less", Gte), ("fewer", Gte), ("lower", Gte), ("more", Lte), ("greater", Lte), ("higher", Lte)]
            {
                heads.push((format!("{neg}{sep}{rel} than"), op));
                heads.push((format!("{neg} {rel}{sep}than"), op));
                heads.push((format!("{neg}{sep}{rel}{sep}than"), op));
            }
        }
    }
    // A doubled separator joins in the same way.
    heads.push(("no\u{2060}\u{2060}less".to_string(), Gte));
    heads.push(("no\u{feff}\u{feff}more".to_string(), Lte));
    // The other duration relations a negation can head, joined at the
    // negation, flip their spaced reading.
    for neg in ["no", "not"] {
        for (rel, op) in [("longer", Lte), ("shorter", Gte), ("earlier", Gte), ("later", Lte)] {
            heads.push((format!("{neg}\u{2060}{rel} than"), op));
        }
    }
    for (head, op) in &heads {
        for dir in ["after", "from"] {
            let query = format!("{head} 3 days {dir} the end of the day");
            check(&query, &[format!("{head} 3 days"), format!("{dir} the end of the day")], *op);
        }
    }
    // With the join at `than` alone, those relations were a plain
    // duration beside the day end, and they stay one.
    for rel in ["longer", "shorter", "earlier", "later"] {
        let query = format!("no {rel}\u{2060}than 3 days after the end of the day");
        check(&query, &["3 days".to_string(), "after the end of the day".to_string()], Eq);
    }
    // Plain text with the same words is no time reading of its own:
    // admitting a joined token does not pull it into one.
    for query in [
        "no meetings tomorrow",
        "no more meetings tomorrow",
        "no\u{2060}more meetings tomorrow",
        "not\u{2060}above meetings tomorrow",
    ] {
        assert_eq!(surfaces(query), ["tomorrow".to_string()], "{query:?}");
    }
}

/// A negated comparative head the shared cue table does not know, without
/// its `than` link, keeps the reading its siblings have: the query sees one
/// moved-day-end filter, exactly as `no fewer` reads. `lower` is a
/// cue-table sibling of `less` and `fewer`, so its unrecognized head
/// stays with the duration the same way, spaced or joined.
#[test]
fn unrecognized_negated_heads_stay_beside_a_moved_day_end_in_a_query() {
    let want =
        (QueryComparisonOp::Range, Some(local("2026-07-17T23:59:59")), Some(local("2026-07-18T00:00")), Some(1_000));
    for head in ["no fewer", "no lower", "no\u{2060}lower", "no\u{feff}lower", "no\u{200b}lower", "no-lower"] {
        let query = format!("{head} 3 days after the end of the day");
        assert_eq!(surfaces(&query), ["3 days after the end of the day".to_string()], "{query:?}");
        assert_eq!(row(&query), want, "{query:?}");
    }
}

/// Words joined in one token that form no comparator cue keep the
/// reading they have without the joined admission: the joined token
/// does not pull its neighbours into one window. A word joiner and a
/// BOM keep one token, so those rows read as they did before any
/// joined token was admitted. A zero width space and a hyphen split
/// the token instead, so their rows read as the spaced words do.
#[test]
fn joined_words_that_are_no_cue_keep_their_reading_in_a_query() {
    let today =
        (QueryComparisonOp::Range, Some(local("2026-07-14T00:00")), Some(local("2026-07-15T00:00")), Some(86_400_000));
    let last_second =
        (QueryComparisonOp::Range, Some(local("2026-07-14T23:59:59")), Some(local("2026-07-15T00:00")), Some(1_000));
    for sep in ["\u{2060}", "\u{feff}"] {
        for query in [format!("of{sep}the day"), format!("end of{sep}the day")] {
            assert_eq!(surfaces(&query), Vec::<String>::new(), "{query:?}");
        }
        for query in [format!("the{sep}end of the day"), format!("after the{sep}end of the day")] {
            assert_eq!(surfaces(&query), ["the day".to_string()], "{query:?}");
            assert_eq!(row(&query), today, "{query:?}");
        }
        let query = format!("after the{sep}start of tomorrow");
        assert_eq!(surfaces(&query), ["tomorrow".to_string()], "{query:?}");
        assert_eq!(
            row(&query),
            (
                QueryComparisonOp::Range,
                Some(local("2026-07-15T00:00")),
                Some(local("2026-07-16T00:00")),
                Some(86_400_000)
            ),
            "{query:?}"
        );
        let query = format!("after{sep}the end of the day");
        assert_eq!(surfaces(&query), ["end of the day".to_string()], "{query:?}");
        assert_eq!(row(&query), last_second, "{query:?}");
    }
    for sep in ["\u{200b}", "-"] {
        let query = format!("of{sep}the day");
        assert_eq!(surfaces(&query), ["the day".to_string()], "{query:?}");
        assert_eq!(row(&query), today, "{query:?}");
        let query = format!("the{sep}end of the day");
        assert_eq!(surfaces(&query), ["end of the day".to_string()], "{query:?}");
        assert_eq!(row(&query), last_second, "{query:?}");
        let query = format!("after the{sep}start of tomorrow");
        assert_eq!(surfaces(&query), ["start of tomorrow".to_string()], "{query:?}");
        assert_eq!(
            row(&query),
            (
                QueryComparisonOp::Range,
                Some(local("2026-07-15T00:00")),
                Some(local("2026-07-15T12:00")),
                Some(43_200_000)
            ),
            "{query:?}"
        );
    }
}

#[test]
fn after_the_end_of_a_day_includes_the_next_midnight() {
    for (query, midnight) in [
        ("after the end of the day", "2026-07-15T00:00"),
        ("after end of day", "2026-07-15T00:00"),
        ("after the END of the   day", "2026-07-15T00:00"),
        ("after end of today", "2026-07-15T00:00"),
        ("after the end of tomorrow", "2026-07-16T00:00"),
        ("after the end of dec 31 2026", "2027-01-01T00:00"),
        ("after the end of the day after tomorrow", "2026-07-17T00:00"),
    ] {
        assert_eq!(row(query), (QueryComparisonOp::Gte, Some(local(midnight)), None, None), "{query}");
    }
    assert_eq!(row("after 3:00pm"), (QueryComparisonOp::Gt, Some(15 * 3600), None, None));
    // The grammar keeps the start of a day as an instant, which `after`
    // leaves out.
    let start = Some(local("2026-07-15T00:00"));
    assert_eq!(row("after the start of tomorrow"), (QueryComparisonOp::Gt, start, None, None));
}

/// The end of a week, month or year compares the same whether the grammar
/// names it (`this week`) or the word before it does (`the week`). An
/// explicit clock stays strict.
#[test]
fn after_the_end_of_a_period_compares_the_same_in_either_wording() {
    for (by_word, by_grammar, bound) in [
        ("after the end of the week", "after the end of this week", "2026-07-20T00:00"),
        ("after the end of the month", "after the end of july", "2026-08-01T00:00"),
        ("after the end of the year", "after the end of 2026", "2027-01-01T00:00"),
    ] {
        let (comparison, start, end, duration) = row(by_word);
        assert_eq!((start, end, duration), (Some(local(bound)), None, None), "{by_word}");
        assert_eq!(row(by_grammar), (comparison, start, end, duration), "{by_grammar}");
    }
    let clock = Some(local("2026-07-15T23:59:59"));
    assert_eq!(row("after tomorrow at 23:59:59"), (QueryComparisonOp::Gt, clock, None, None));
}

/// Time rows an earlier build stored, with day grain and the version the
/// query wrapper had before it took the grammar's ("0"), are replaced.
/// `Times` has no content digest yet, so `analyze_incremental` runs the
/// step on every pass whatever the version says. The tokenizer here is
/// cacheable, so once `Times` has a digest, the version on these rows is
/// what makes the step run.
#[test]
fn incremental_analysis_replaces_time_rows_an_earlier_build_stored() {
    let reference = DateTime::midnight(Date::new(2026, 7, 14).unwrap());
    let times_step = QueryTimeAnnotator::english(Some(reference));
    let analyzer = Analyzer::builder().add(SimpleTokenizer::default()).add(times_step).build().unwrap();
    let mut doc = Document::new("end of tomorrow");
    analyzer.analyze_incremental(&mut doc).unwrap();
    let key = Key::<Times>::DEFAULT;
    assert_eq!(doc.content_digest(key.id()), None);

    let mut provenance = doc.provenance(key.id()).unwrap().clone();
    provenance.version = "0";
    let times = doc.get_key(&key).unwrap();
    let mut cached = Times::new(times.spans.view());
    for (ix, _) in times.spans.iter() {
        let mut mention = times.get(ix);
        mention.grain = TimeGrain::Day;
        cached.push(mention);
    }
    assert_eq!(cached.grain, [TimeGrain::Day]);
    assert!(doc.remove(key.id()));
    doc.add(&key, cached, provenance).unwrap();

    assert!(analyzer.analyze_incremental(&mut doc).unwrap().was_executed(QueryTimeAnnotator::ID));
    assert_eq!(doc.get_key(&key).unwrap().grain, [TimeGrain::Second]);
    assert_eq!(doc.provenance(key.id()).unwrap().version, QueryTimeAnnotator::VERSION);
}
