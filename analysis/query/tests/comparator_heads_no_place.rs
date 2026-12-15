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
    use QueryComparisonOp::{Gte, Lt, Lte};
    for (text, surface, comparison, kind, value) in [
        ("como minimo 3 days after the end of the day", "como minimo 3 days", Gte, TimeKind::Duration, "P3D"),
        ("como maximo 3 days after the end of the day", "como maximo 3 days", Lte, TimeKind::Duration, "P3D"),
        ("como mínimo 3 días", "como mínimo 3 días", Gte, TimeKind::Duration, "P3D"),
        ("como máximo 3 días", "como máximo 3 días", Lte, TimeKind::Duration, "P3D"),
        ("Como minimo 3 days", "Como minimo 3 days", Gte, TimeKind::Duration, "P3D"),
        ("Como MÁXIMO 3 días", "Como MÁXIMO 3 días", Lte, TimeKind::Duration, "P3D"),
        // The move word `en` joins the mention the comparator stack reads:
        // an inclusive head after `en` bounds the moved point, as `en al
        // menos 3 días` bounds it since the day the move lands on.
        ("entrega en como mínimo 3 días", "en como mínimo 3 días", Gte, TimeKind::DateRange, "2026-07-17"),
        ("llega en como máximo 3 días", "en como máximo 3 días", Lt, TimeKind::DateRange, "2026-07-17"),
    ] {
        let rows = temporal(text);
        assert!(!rows.is_empty(), "{text}: {rows:?}");
        assert_eq!(rows[0].0, surface, "{text}");
        assert_eq!(rows[0].1, comparison, "{text}");
        assert_eq!(rows[0].2, kind, "{text}");
        assert_eq!(rows[0].3, value, "{text}");
        assert_eq!(places(text), Vec::<String>::new(), "{text}");
    }
}

#[test]
fn a_place_before_a_one_word_cue_keeps_its_filter() {
    use QueryComparisonOp::{Gt, Gte, Lt, Lte};
    // The cue must start at the place's first word: comparison_cue
    // matches the end of its slice, so a one-word cue after the city
    // must not drop it (merge-mager BLOCK rows).
    for (text, city, cue, comparison, value) in [
        ("London over 3 days", "London", "over 3 days", Gt, "P3D"),
        ("Paris under 2 hours", "Paris", "under 2 hours", Lt, "PT2H"),
        ("Madrid max 3 days", "Madrid", "max 3 days", Lte, "P3D"),
        ("Lima minimum 2 weeks", "Lima", "minimum 2 weeks", Gte, "P2W"),
    ] {
        assert_eq!(places(text), vec![city.to_owned()], "{text}");
        let rows = temporal(text);
        assert_eq!(rows.len(), 1, "{text}: {rows:?}");
        assert_eq!(rows[0].0, cue, "{text}");
        assert_eq!(rows[0].1, comparison, "{text}");
        assert_eq!(rows[0].3, value, "{text}");
    }
}

#[test]
fn a_place_keeps_its_filter_beyond_the_slice_end() {
    // Mid-sentence, sign, and two-word cues never started at the place.
    for text in [
        "flights to Berlin over 3 days",
        "Rome < 3 days",
        "Tokyo above 5 days",
        "London more than 3 days",
        "Berlin no less than 2 days",
    ] {
        assert_eq!(places(text).len(), 1, "{text}");
    }
    assert_eq!(places("flights to Berlin over 3 days"), vec!["Berlin".to_owned()]);
}

#[test]
fn genuine_como_references_keep_their_place() {
    for (text, place) in
        [("travel to Como", "Como"), ("voy a Como mañana", "Como"), ("como minimo 3 days in Como", "in Como")]
    {
        assert_eq!(places(text), vec![place.to_owned()], "{text}");
    }
    let rows = temporal("como minimo 3 days in Como");
    assert_eq!(rows[0].0, "como minimo 3 days");
    assert_eq!(rows[0].1, QueryComparisonOp::Gte);
    // The city beside an ordinary sentence keeps its pre-existing reading.
    assert_eq!(places("Como estas hoy"), vec!["Como".to_owned()]);
}

#[test]
fn a_separate_clause_or_missing_operand_keeps_the_city() {
    for text in [
        "hotel in Como. Minimo 3 days",
        "travel to Como, minimo 3 days",
        "travel to Como\nminimo 3 days",
        "travel to Como, minimo",
        "travel to Como minimo",
    ] {
        let found = places(text);
        assert_eq!(found.len(), 1, "{text}: {found:?}");
        assert!(found[0].ends_with("Como"), "{text}: {found:?}");
    }
}

#[test]
fn a_comparator_head_is_no_place_after_an_earlier_mention() {
    // The cue floor sits at the end of the nearest earlier
    // mention. A place is no such mention, so the cue that heads Como
    // still reaches its duration, also when a real mention comes first.
    use QueryComparisonOp::{Gte, Lte};
    for (text, surface, comparison) in [
        ("Como minimo 3 days after the end of the day", "Como minimo 3 days", Gte),
        ("Como maximo 3 days after the end of the day", "Como maximo 3 days", Lte),
        ("hoy, como mínimo 3 días", "como mínimo 3 días", Gte),
        ("today como maximo 3 days", "como maximo 3 days", Lte),
    ] {
        let rows = temporal(text);
        let row = rows.iter().find(|row| row.3 == "P3D").unwrap_or_else(|| panic!("{text}: {rows:?}"));
        assert_eq!(row.0, surface, "{text}: {rows:?}");
        assert_eq!(row.1, comparison, "{text}: {rows:?}");
        assert_eq!(row.2, TimeKind::Duration, "{text}: {rows:?}");
        assert_eq!(places(text), Vec::<String>::new(), "{text}");
    }
}

#[test]
fn a_place_before_a_mention_ending_in_despues_keeps_its_filter() {
    // Leaving places out of the floor must not let a later point reach
    // back across the mention that owns the despues.
    for (text, city) in [("Madrid 3 horas después de hoy", "Madrid")] {
        assert_eq!(places(text), vec![city.to_owned()], "{text}");
        let rows = temporal(text);
        assert_eq!(rows.len(), 2, "{text}: {rows:?}");
        assert_eq!(rows[1].0, "hoy", "{text}: {rows:?}");
        assert!(!rows[0].0.contains(city), "{text}: {rows:?}");
    }
    // Main reads `más de 3 días después de hoy` as one moved point, so the
    // city keeps its filter and the mention after it is that one row.
    let text = "Lima más de 3 días después de hoy";
    assert_eq!(places(text), vec!["Lima".to_owned()], "{text}");
    let rows = temporal(text);
    assert_eq!(rows.len(), 1, "{text}: {rows:?}");
    assert_eq!(rows[0].0, "más de 3 días después de hoy", "{text}: {rows:?}");
    assert!(!rows[0].0.contains("Lima"), "{text}: {rows:?}");
}

#[test]
fn a_location_phrase_protects_the_city_next_to_a_duration() {
    for text in ["hotel near Como minimo 3 days", "hoteles cerca de Como mínimo 3 días", "hotel in Como minimo 3 days"]
    {
        let city = places(text);
        assert_eq!(city.len(), 1, "{text}: {city:?}");
        assert!(city[0].ends_with("Como"), "{text}: {city:?}");
        let times = temporal(text);
        assert_eq!(times.len(), 1, "{text}: {times:?}");
        assert!(!times[0].0.contains("Como"), "{text}: {times:?}");
    }
}
