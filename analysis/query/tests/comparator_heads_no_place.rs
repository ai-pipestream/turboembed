//! A word a comparison cue heads is no place: `como minimo 3 days` and
//! `como maximo 3 days` read the cue the time layer owns, so the Italian
//! city of the same spelling does not also surface. Genuine references
//! to Como keep their place filter, as does a Como after the phrase.

use turbo_analysis_layers::{Date, TimeKind};
use turbo_query::{OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn analyzer() -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 14).unwrap()).build().unwrap()
}

fn temporal(text: &str) -> Vec<(String, QueryComparisonOp, TimeKind, String)> {
    let plan = analyzer().analyze(text).unwrap();
    plan.filters
        .iter()
        .filter_map(|f| match &f.payload {
            StructuredFilterPayload::Temporal(t) => {
                Some((f.surface.clone(), f.comparison, t.kind, t.value_text.clone()))
            }
            _ => None,
        })
        .collect()
}

fn places(text: &str) -> Vec<String> {
    let plan = analyzer().analyze(text).unwrap();
    plan.filters
        .iter()
        .filter_map(|f| match &f.payload {
            StructuredFilterPayload::Place { .. } => Some(f.surface.clone()),
            _ => None,
        })
        .collect()
}

#[test]
fn a_comparator_head_is_no_place() {
    use QueryComparisonOp::{Gte, Lte};
    for (text, surface, comparison) in [
        ("como minimo 3 days after the end of the day", "como minimo 3 days", Gte),
        ("como maximo 3 days after the end of the day", "como maximo 3 days", Lte),
        ("como mínimo 3 días", "como mínimo 3 días", Gte),
        ("como máximo 3 días", "como máximo 3 días", Lte),
        ("Como minimo 3 days", "Como minimo 3 days", Gte),
    ] {
        let rows = temporal(text);
        assert!(!rows.is_empty(), "{text}: {rows:?}");
        assert_eq!(rows[0].0, surface, "{text}");
        assert_eq!(rows[0].1, comparison, "{text}");
        assert_eq!(rows[0].2, TimeKind::Duration, "{text}");
        assert_eq!(rows[0].3, "P3D", "{text}");
        assert_eq!(places(text), Vec::<String>::new(), "{text}");
    }
}

#[test]
fn genuine_como_references_keep_their_place() {
    for (text, place) in
        [("travel to Como", "Como"), ("voy a Como mañana", "Como"), ("como minimo 3 days in Como", "in Como")]
    {
        assert_eq!(places(text), vec![place.to_owned()], "{text}");
    }
    // The city beside an ordinary sentence keeps its pre-existing reading.
    assert_eq!(places("Como estas hoy"), vec!["Como".to_owned()]);
}
