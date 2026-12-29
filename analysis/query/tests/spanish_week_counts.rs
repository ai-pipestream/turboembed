//! A number after "las" can count weeks even when it could be an hour (#4970).

use turbo_analysis::ViewId;
use turbo_analysis_layers::{DAY_SECONDS, Relation, TimeKind};
use turbo_grammar::TimeAnnotator;
use turbo_query::{
    Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, QueryProfileBuilder, StructuredFilterPayload,
};

#[test]
fn a_week_count_keeps_its_unit_and_comparison() {
    use QueryComparisonOp::{Gt, Gte, Lt};
    let date = Date::new(2026, 7, 14).unwrap();
    let grammars = [TimeAnnotator::spanish(), TimeAnnotator::spanish_for_queries()];
    let analyzer =
        OnePassQueryAnalyzer::builder().with_default_language("es").with_reference_date(date).build().unwrap();
    let profile = QueryProfileBuilder::new().with_default_language("es").with_reference_date(date).build().unwrap();
    for (text, surface, value, weeks, op, free) in [
        ("hasta las 14 semanas de embarazo", "hasta las 14 semanas", "14 semanas", 14, Lt, "embarazo"),
        ("hasta las doce semanas de embarazo", "hasta las doce semanas", "doce semanas", 12, Lt, "embarazo"),
        ("antes de las 20 semanas", "antes de las 20 semanas", "20 semanas", 20, Lt, ""),
        ("a partir de las 20 semanas de gestación", "a partir de las 20 semanas", "20 semanas", 20, Gte, "gestación"),
        ("después de las 12 semanas", "después de las 12 semanas", "12 semanas", 12, Gt, ""),
        ("desde las 8 semanas de vida", "desde las 8 semanas", "8 semanas", 8, Gte, "vida"),
        ("antes de las 3 primeras semanas", "antes de las 3 primeras semanas", "3 primeras semanas", 3, Lt, ""),
        ("hasta las catorce semanas", "hasta las catorce semanas", "catorce semanas", 14, Lt, ""),
        ("hasta las 72 semanas", "hasta las 72 semanas", "72 semanas", 72, Lt, ""),
    ] {
        let timex = format!("P{weeks}W");
        for grammar in &grammars {
            let times = grammar.find(text, ViewId::SOURCE, Some(DateTime::midnight(date)));
            let found: Vec<_> = times
                .spans
                .iter()
                .map(|(ix, span)| {
                    let t = times.get(ix);
                    (&text[span.range()], t.kind, t.timex)
                })
                .collect();
            assert_eq!(found, [(value, TimeKind::Duration, timex.as_str())], "{text}");
        }
        let plan = analyzer.analyze(text).unwrap();
        let [f] = plan.filters.as_slice() else { panic!("{text}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{text}: {f:?}") };
        assert_eq!((&text[f.span.range()], &text[f.value_span.range()], f.comparison), (surface, value, op), "{text}");
        assert_eq!(
            (t.kind, t.duration_ms, &t.value_text),
            (TimeKind::Duration, Some(weeks * 7 * DAY_SECONDS * 1000), &timex),
            "{text}"
        );
        assert_eq!(plan.free_text, free, "{text}");
        let analysis = profile.analyze(text).unwrap();
        let [filter] = analysis.filters.as_slice() else { panic!("{text}: {:?}", analysis.filters) };
        let turbo_query::FilterKind::Temporal(time) = &filter.kind else { panic!("{text}") };
        assert_eq!(
            (&text[filter.span.range()], time.kind, time.duration_ms, &time.value_text),
            (surface, t.kind, t.duration_ms, &timex),
            "{text}"
        );
        let relation = match op {
            Gt => Relation::More,
            Gte => Relation::Since,
            Lt => Relation::Less,
            _ => unreachable!(),
        };
        assert_eq!(time.modifier.relation, relation, "{text}");
        assert_eq!((time.start_inclusive, time.end_inclusive), (op != Gt, false), "{text}");
        assert_eq!(analysis.free_text, free, "{text}");
    }
}

#[test]
fn other_counts_and_real_hours_stay_apart() {
    let date = Date::new(2026, 7, 14).unwrap();
    let grammars = [TimeAnnotator::spanish(), TimeAnnotator::spanish_for_queries()];
    let analyzer =
        OnePassQueryAnalyzer::builder().with_default_language("es").with_reference_date(date).build().unwrap();
    let profile = QueryProfileBuilder::new().with_default_language("es").with_reference_date(date).build().unwrap();
    for text in [
        "antes de las 15 primeras jornadas",
        "antes de las doce primeras jornadas",
        "a las 15 mejores canciones",
        "a las doce mejores canciones",
        "hasta las 15 tardes",
        "a las 15 principales empresas",
        "hasta las 15 páginas",
        "después de las 15 jornadas",
        "después de las doce jornadas",
        "después de las quince jornadas",
        "a las 13 colonias",
        "a las trece colonias",
        "pasó de las 15 a las 20 victorias",
        "pasó de las quince a las veinte victorias",
    ] {
        for grammar in &grammars {
            let times = grammar.find(text, ViewId::SOURCE, Some(DateTime::midnight(date)));
            assert!(times.spans.is_empty(), "{text}");
        }
        let plan = analyzer.analyze(text).unwrap();
        assert!(plan.filters.is_empty(), "{text}: {:?}", plan.filters);
        let analysis = profile.analyze(text).unwrap();
        assert!(analysis.filters.is_empty(), "{text}: {:?}", analysis.filters);
    }
    for (text, value, timex) in [
        ("hasta las 14 horas", "hasta las 14 horas", "T14"),
        ("hasta las 14:30", "hasta las 14:30", "T14:30"),
        ("hasta las dos de la tarde", "hasta las dos de la tarde", "T14"),
        ("entre las 15 y las 20 semanas", "20 semanas", "P20W"),
        ("de las ocho a las 20 semanas", "20 semanas", "P20W"),
        ("a las 20 semanas de embarazo", "20 semanas", "P20W"),
        ("a las cinco y veinte minutos", "cinco y veinte", "T05:20"),
        ("hasta las 14\nsemanas", "hasta las 14", "T14"),
    ] {
        // The query window includes a trailing hour unit in the clock span.
        let mention = value.strip_suffix(" horas").unwrap_or(value);
        for grammar in &grammars {
            let times = grammar.find(text, ViewId::SOURCE, Some(DateTime::midnight(date)));
            let marks: Vec<_> =
                times.spans.iter().map(|(ix, span)| (&text[span.range()], times.get(ix).timex)).collect();
            assert_eq!(marks, [(mention, timex)], "{text}");
        }
        let plan = analyzer.analyze(text).unwrap();
        let [f] = plan.filters.as_slice() else { panic!("{text}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{text}: {f:?}") };
        assert_eq!((&text[f.span.range()], t.value_text.as_str()), (value, timex), "{text}");
        let analysis = profile.analyze(text).unwrap();
        let rows: Vec<_> =
            analysis.temporal_filters().map(|(f, t)| (&text[f.span.range()], t.value_text.as_str())).collect();
        assert_eq!(rows, [(value, timex)], "{text}");
    }
}
