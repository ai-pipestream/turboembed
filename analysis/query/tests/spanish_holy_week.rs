//! Spanish `semana santa` is Holy Week, the eight days from Palm Sunday to
//! Easter Sunday, not the reference's week with `santa` as free text.
//! Reference date Tuesday 2026-07-14, so the next Holy Week runs from
//! 2027-03-21 to Easter, 2027-03-28.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, StructuredFilterPayload};

fn analyzer(lang: &str) -> OnePassQueryAnalyzer {
    analyzer_at(lang, Date::new(2026, 7, 14).unwrap())
}

fn analyzer_at(lang: &str, reference: Date) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder().with_default_language(lang).with_reference_date(reference).build().unwrap()
}

fn day(s: &str) -> Option<i64> {
    Some(DateTime::parse(&format!("{s}T00:00")).unwrap().local_seconds())
}

/// The temporal filters of `query` as (surface, start, end), after checking
/// that no two filters overlap and that each surface is its span's text.
fn temporal(analyzer: &OnePassQueryAnalyzer, query: &str) -> Vec<(String, Option<i64>, Option<i64>)> {
    let plan = analyzer.analyze(query).unwrap_or_else(|e| panic!("{query}: {e:?}"));
    for pair in plan.filters.windows(2) {
        assert!(pair[0].span.end <= pair[1].span.start, "{query}: overlapping filters {:?}", plan.filters);
    }
    plan.filters
        .iter()
        .filter_map(|f| {
            assert_eq!(&query[f.span.range()], f.surface, "{query}");
            let StructuredFilterPayload::Temporal(t) = &f.payload else { return None };
            Some((f.surface.clone(), t.start_epoch_seconds, t.end_epoch_seconds))
        })
        .collect()
}

#[test]
fn semana_santa_is_holy_week() {
    let mut misses = Vec::new();
    for lang in ["en", "es"] {
        let analyzer = analyzer(lang);
        for (query, surface, start, end) in [
            ("la semana santa", "semana santa", "2027-03-21", "2027-03-29"),
            ("semana santa", "semana santa", "2027-03-21", "2027-03-29"),
            ("La Semana Santa", "Semana Santa", "2027-03-21", "2027-03-29"),
            ("vacaciones de semana santa", "semana santa", "2027-03-21", "2027-03-29"),
            ("viajes en la semana\nsanta", "semana\nsanta", "2027-03-21", "2027-03-29"),
            ("semana santa 2026", "semana santa 2026", "2026-03-29", "2026-04-06"),
            ("la semana santa de 2028", "semana santa de 2028", "2028-04-09", "2028-04-17"),
            ("esta semana santa", "semana santa", "2027-03-21", "2027-03-29"),
            ("la próxima semana santa", "próxima semana santa", "2027-03-21", "2027-03-29"),
            // Neighbours keep their reading.
            ("viernes santo", "viernes santo", "2027-03-26", "2027-03-27"),
            ("la semana", "semana", "2026-07-13", "2026-07-20"),
            ("la semana pasada", "la semana pasada", "2026-07-06", "2026-07-13"),
        ] {
            let want = vec![(surface.to_owned(), day(start), day(end))];
            let got = temporal(&analyzer, query);
            if got != want {
                misses.push(format!("{lang} {query:?}: got {got:?}, want {want:?}"));
            }
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// While Holy Week lasts it is the one meant; once it is over, the next.
#[test]
fn semana_santa_under_way_is_this_one() {
    let mut misses = Vec::new();
    for lang in ["en", "es"] {
        for (reference, start, end) in [
            (Date::new(2027, 3, 21).unwrap(), "2027-03-21", "2027-03-29"),
            (Date::new(2027, 3, 28).unwrap(), "2027-03-21", "2027-03-29"),
            (Date::new(2027, 3, 29).unwrap(), "2028-04-09", "2028-04-17"),
        ] {
            let want = vec![("semana santa".to_owned(), day(start), day(end))];
            let got = temporal(&analyzer_at(lang, reference), "semana santa");
            if got != want {
                misses.push(format!("{lang} at {reference:?}: got {got:?}, want {want:?}"));
            }
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// The `semana` of `fin de semana` and `fines de semana` is the weekend's,
/// so `santa` after it starts no Holy Week: the weekend stays as it reads
/// alone, and a place such as `santa cruz` keeps its name. With the
/// article, `fin de la semana santa` is the end of Holy Week.
#[test]
fn a_weekend_before_santa_stays_the_weekend() {
    let row = |surface: &str, start: &str, end: &str| (surface.to_owned(), day(start), day(end));
    let weekend = |surface: &str| row(surface, "2026-07-18", "2026-07-20");
    let mut misses = Vec::new();
    for lang in ["en", "es"] {
        let analyzer = analyzer(lang);
        for (query, want) in [
            ("fin de semana santa", vec![weekend("fin de semana")]),
            ("el fin de semana santa", vec![weekend("el fin de semana")]),
            ("este fin de semana santa", vec![weekend("este fin de semana")]),
            ("Fin De Semana Santa", vec![weekend("Fin De Semana")]),
            ("fin de semana-santa", vec![weekend("fin de semana")]),
            ("vuelos fin de semana santa baratos", vec![weekend("fin de semana")]),
            ("fin de semana santa cruz", vec![weekend("fin de semana")]),
            ("fin de semana santa fe", vec![weekend("fin de semana")]),
            ("hoteles fin de semana santa marta", vec![weekend("fin de semana")]),
            ("el próximo fin de semana santa cruz", vec![row("el próximo fin de semana", "2026-07-25", "2026-07-27")]),
            ("fin de semana santa 2026", vec![weekend("fin de semana"), row("2026", "2026-01-01", "2027-01-01")]),
            ("fin de semana santa de 2028", vec![weekend("fin de semana"), row("2028", "2028-01-01", "2029-01-01")]),
            (
                "fin de semana santa y navidad",
                vec![weekend("fin de semana"), row("navidad", "2026-12-25", "2026-12-26")],
            ),
            ("fines de semana santa", vec![]),
            ("fines de semana santa cruz", vec![]),
            ("fin de la semana santa", vec![row("fin de la semana santa", "2027-03-24", "2027-03-29")]),
            ("finales de semana santa", vec![row("finales de semana santa", "2027-03-24", "2027-03-29")]),
        ] {
            let got = temporal(&analyzer, query);
            if got != want {
                misses.push(format!("{lang} {query:?}: got {got:?}, want {want:?}"));
            }
        }
        for place in ["santa cruz", "santa fe", "santa marta"] {
            let query = format!("fin de semana {place}");
            let plan = analyzer.analyze(&query).unwrap();
            if !plan.filters.iter().any(|f| f.surface == place) {
                misses.push(format!("{lang} {query:?}: no filter on {place:?} in {:?}", plan.filters));
            }
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// A counted or quantified `semana` (`1 semana`, `una semana`, `cada
/// semana`, `por semana`) is a week of its own, so `santa` after it starts
/// no Holy Week and a place such as `santa fe` keeps its name, as after
/// `fin de`.
#[test]
fn a_counted_week_before_santa_stays_the_week() {
    let analyzer = analyzer("es");
    let mut misses = Vec::new();
    for (query, week, place) in [
        ("1 semana santa fe", Some("1 semana"), Some("santa fe")),
        ("una semana santa cruz", Some("una semana"), Some("santa cruz")),
        ("cada semana santa clara", Some("cada semana"), Some("santa clara")),
        ("alquiler por semana santa monica", None, None),
        ("una semana santa maria", Some("una semana"), Some("santa maria")),
        ("alquiler una semana santa cruz, barato", Some("una semana"), Some("santa cruz")),
    ] {
        let plan = analyzer.analyze(query).unwrap();
        let surfaces: Vec<_> = plan.filters.iter().map(|f| f.surface.as_str()).collect();
        let temporals: Vec<_> = temporal(&analyzer, query).into_iter().map(|(s, _, _)| s).collect();
        let want: Vec<_> = week.into_iter().map(str::to_owned).collect();
        if temporals != want || place.is_some_and(|p| !surfaces.contains(&p)) {
            misses.push(format!("es {query:?}: got {surfaces:?}, want week {week:?} and place {place:?}"));
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// A count, `una`, `cada` or `por` before `semana santa` holds the week
/// only when a saint's name goes on from `santa` and ends the phrase. A
/// year, a stop, a conjunction, an adjective or a verb after `santa`, or a
/// word after the name that can make it a person, leaves Holy Week.
#[test]
fn a_counted_holy_week_with_no_place_stays_holy_week() {
    let analyzer = analyzer("es");
    let mut misses = Vec::new();
    for query in [
        "una semana santa",
        "1 semana santa",
        "cada semana santa",
        "por semana santa",
        "alquiler por semana santa",
        "una semana santa, santa fe",
        "1 semana santa y pascua",
        "una semana santa en sevilla",
        "una semana santa tranquila",
        "una semana santa muy tranquila",
        "una semana santa inolvidable en roma",
        "cada semana santa viajamos a la playa",
        "por semana santa viajamos a madrid",
        "cada semana santa isabel cocina torrijas",
        "cada semana santa paula y su familia viajan",
        "una semana santa cristina se fue",
        "por semana santa teresa vuelve a casa",
        "cada semana santa maria viaja a sevilla",
        "cada semana santa clara viaja a roma",
        "toda una semana santa maria estuvo enferma",
        "una semana santa ana y pedro",
    ] {
        let got = temporal(&analyzer, query);
        let first = got.first().map(|(s, a, b)| (s.to_lowercase(), *a, *b));
        if first != Some(("semana santa".to_string(), day("2027-03-21"), day("2027-03-29"))) {
            misses.push(format!("es {query:?}: got {got:?}"));
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}
