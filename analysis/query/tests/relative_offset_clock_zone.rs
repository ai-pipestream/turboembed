//! A clock before an offset is read on the day the offset lands on, and
//! words that belong to the clock do not part the two: a time zone (`at
//! 5pm EST a week ago`), `local time` or a region before `time`, or
//! `sharp`. Another word in between leaves the offset its period. Read
//! on Tuesday 2026-07-14.

use turbo_query::{
    Date, DateTime, OnePassQueryAnalyzer, QueryProfileBuilder, StructuredFilterPayload, TimeGrain, TimeKind,
};

fn local(day: &str) -> Option<i64> {
    Some(DateTime::parse(&format!("{day}T00:00")).unwrap().local_seconds())
}

fn reference() -> Date {
    Date::new(2026, 7, 14).unwrap()
}

/// The kind, bounds and grain of the filter with this surface, through
/// the one-pass analyzer and, for English, the query profile.
fn offset(language: &str, query: &str, surface: &str) -> (TimeKind, Option<i64>, Option<i64>, TimeGrain) {
    let analyzer = OnePassQueryAnalyzer::builder()
        .with_reference_date(reference())
        .with_default_language(language)
        .build()
        .unwrap();
    let plan = analyzer.analyze(query).unwrap();
    let found = plan
        .filters
        .iter()
        .find_map(|f| match &f.payload {
            StructuredFilterPayload::Temporal(t) if f.surface == surface => {
                Some((t.kind, t.start_epoch_seconds, t.end_epoch_seconds, t.grain))
            }
            _ => None,
        })
        .unwrap_or_else(|| panic!("{language} {query}: no {surface}"));
    if language == "en" {
        let profile = QueryProfileBuilder::new().with_reference_date(reference()).build().unwrap();
        let analysis = profile.analyze(query).unwrap();
        let listed = analysis
            .temporal_filters()
            .find(|(f, _)| f.surface == surface)
            .map(|(_, t)| (t.start_epoch_seconds, t.end_epoch_seconds, t.grain))
            .unwrap_or_else(|| panic!("profile {query}: no {surface}"));
        assert_eq!(listed, (found.1, found.2, found.3), "profile {query}");
    }
    found
}

#[test]
fn a_zone_after_the_clock_keeps_the_day_of_the_offset() {
    for (language, query, surface, day) in [
        ("en", "at 5pm EST a week ago", "a week ago", "2026-07-07"),
        ("en", "5pm UTC a month ago", "a month ago", "2026-06-14"),
        ("en", "at 17:00 GMT a month ago", "a month ago", "2026-06-14"),
        ("en", "at 9am Pacific time a week ago", "a week ago", "2026-07-07"),
        ("en", "at 5pm local time a week ago", "a week ago", "2026-07-07"),
        ("en", "at 5pm sharp a week ago", "a week ago", "2026-07-07"),
        ("en", "at 5pm EST 3 weeks ago", "3 weeks ago", "2026-06-23"),
        ("en", "5pm UTC 3 months ago", "3 months ago", "2026-04-14"),
        ("en", "at 5pm local time 3 weeks ago", "3 weeks ago", "2026-06-23"),
        ("es", "a las 17:00 UTC hace un mes", "hace un mes", "2026-06-14"),
        ("es", "a las 5 CET hace un mes", "hace un mes", "2026-06-14"),
        ("es", "a las 17:00 UTC hace 3 meses", "hace 3 meses", "2026-04-14"),
        ("nl", "om 17:00 UTC een maand geleden", "een maand geleden", "2026-06-14"),
        ("nl", "om 5 uur CET een maand geleden", "een maand geleden", "2026-06-14"),
        ("nl", "om 17:00 UTC 3 maanden geleden", "3 maanden geleden", "2026-04-14"),
    ] {
        let end = local(day).map(|s| s + 86_400);
        let found = offset(language, query, surface);
        assert_eq!(found, (TimeKind::Date, local(day), end, TimeGrain::Day), "{language} {query}");
    }
}

/// Every spelling of a zone, and a word on how exact the clock is.
#[test]
fn a_zone_in_any_spelling_or_an_exactness_word_keeps_the_day() {
    let week = [
        "at 5pm utc a week ago",
        "at 5pm ET a week ago",
        "at 5pm CT a week ago",
        "at 5pm MT a week ago",
        "at 5pm JST a week ago",
        "at 5pm AEST a week ago",
        "at 5pm SGT a week ago",
        "at 5pm HKT a week ago",
        "at 5pm BST a week ago",
        "at 5pm NASA a week ago",
        "at 5pm est a week ago",
        "5pm UTC+2 a week ago",
        "at 5pm GMT-5 a week ago",
        "at 5pm Central European time a week ago",
        "at 5pm EST/EDT a week ago",
        "at 5pm EST, a week ago",
        "at 5pm, EST, a week ago",
        "at 5pm (EST) a week ago",
        "at 5pm [UTC] a week ago",
        "at 5pm British Summer Time a week ago",
        "at 5pm Z a week ago",
        "at 5 o'clock a week ago",
        "at 5pm exactly a week ago",
        "at 5pm approx a week ago",
        "at 5pm or so a week ago",
        "at 5pm-ish a week ago",
        "at 5pm on the dot a week ago",
        "at 17:00 hrs a week ago",
    ];
    for query in week {
        let end = local("2026-07-07").map(|s| s + 86_400);
        let found = offset("en", query, "a week ago");
        assert_eq!(found, (TimeKind::Date, local("2026-07-07"), end, TimeGrain::Day), "{query}");
    }
    for (language, query, surface, day) in [
        ("en", "at 5pm utc 3 weeks ago", "3 weeks ago", "2026-06-23"),
        ("en", "at 9am ET 3 weeks ago", "3 weeks ago", "2026-06-23"),
        ("es", "a las 17:00 hora peninsular hace un mes", "hace un mes", "2026-06-14"),
        ("en", "at 5pm (EST) 3 weeks ago", "3 weeks ago", "2026-06-23"),
        ("en", "at 5pm exactly 3 months ago", "3 months ago", "2026-04-14"),
        ("es", "a las 17:00 (UTC) hace un mes", "hace un mes", "2026-06-14"),
        ("es", "a las 17:00 hora local hace un mes", "hace un mes", "2026-06-14"),
        ("es", "a las 17:00 hora local hace 3 meses", "hace 3 meses", "2026-04-14"),
        ("nl", "om 17:00 (CET) een maand geleden", "een maand geleden", "2026-06-14"),
        ("nl", "om 17:00 lokale tijd een maand geleden", "een maand geleden", "2026-06-14"),
        ("nl", "om 5 uur precies een maand geleden", "een maand geleden", "2026-06-14"),
        ("nl", "om 17:00 (CET) 3 maanden geleden", "3 maanden geleden", "2026-04-14"),
    ] {
        let end = local(day).map(|s| s + 86_400);
        let found = offset(language, query, surface);
        assert_eq!(found, (TimeKind::Date, local(day), end, TimeGrain::Day), "{language} {query}");
    }
}

#[test]
fn another_word_after_the_clock_leaves_the_period() {
    for (query, surface, start, end) in [
        ("at 5pm meeting 3 weeks ago", "3 weeks ago", "2026-06-22", "2026-06-29"),
        ("at 5pm response time 3 weeks ago", "3 weeks ago", "2026-06-22", "2026-06-29"),
        ("at 5pm EST meeting 3 weeks ago", "3 weeks ago", "2026-06-22", "2026-06-29"),
        ("at 5pm est. sales 3 months ago", "3 months ago", "2026-04-01", "2026-05-01"),
        ("5pm or EST 3 weeks ago", "3 weeks ago", "2026-06-22", "2026-06-29"),
        ("at 5pm (meeting) 3 weeks ago", "3 weeks ago", "2026-06-22", "2026-06-29"),
        ("at 5pm CEO meeting 3 weeks ago", "3 weeks ago", "2026-06-22", "2026-06-29"),
        ("at 5pm art class 3 weeks ago", "3 weeks ago", "2026-06-22", "2026-06-29"),
        ("at 5pm exactly one meeting 3 weeks ago", "3 weeks ago", "2026-06-22", "2026-06-29"),
        ("at 5pm on the agenda 3 weeks ago", "3 weeks ago", "2026-06-22", "2026-06-29"),
    ] {
        let found = offset("en", query, surface);
        assert_eq!((found.0, found.1, found.2), (TimeKind::DateRange, local(start), local(end)), "{query}");
    }
}

/// A Spanish clock with no minutes takes `hora` in and leaves the word
/// after it, and a zone may be named by a country or its side.
#[test]
fn a_zone_named_in_spanish_or_dutch_keeps_the_day() {
    for (language, query, surface, day) in [
        ("es", "a las 5 hora local hace 3 meses", "hace 3 meses", "2026-04-14"),
        ("es", "a las 5 hora local, hace 3 meses", "hace 3 meses", "2026-04-14"),
        ("es", "a las 5 (hora local) hace 3 meses", "hace 3 meses", "2026-04-14"),
        ("es", "a las 5 hora peninsular hace un mes", "hace un mes", "2026-06-14"),
        ("es", "a las 5 hora canaria hace un mes", "hace un mes", "2026-06-14"),
        ("es", "a las 5 de la tarde hora local hace un mes", "hace un mes", "2026-06-14"),
        ("es", "a las 17:00 hora española hace un mes", "hace un mes", "2026-06-14"),
        ("es", "a las 17:00 hora de España hace un mes", "hace un mes", "2026-06-14"),
        ("es", "a las 17:00 hora de Madrid hace un mes", "hace un mes", "2026-06-14"),
        ("es", "a las 17:00 hora del este hace un mes", "hace un mes", "2026-06-14"),
        ("es", "a las 17:00 hora del pacífico hace un mes", "hace un mes", "2026-06-14"),
        ("es", "a las 17:00 hora de verano hace un mes", "hace un mes", "2026-06-14"),
        ("nl", "om 17:00 Nederlandse tijd 3 maanden geleden", "3 maanden geleden", "2026-04-14"),
        ("nl", "om 17:00 plaatselijke tijd een maand geleden", "een maand geleden", "2026-06-14"),
        ("en", "at 5pm local 3 months ago", "3 months ago", "2026-04-14"),
    ] {
        let end = local(day).map(|s| s + 86_400);
        let found = offset(language, query, surface);
        assert_eq!(found, (TimeKind::Date, local(day), end, TimeGrain::Day), "{language} {query}");
    }
}

/// `5 hora de` reads as a length of time in the grammar, so an hour
/// with its zone is found in the words beside the offset, on either
/// side, whatever the zone is called.
#[test]
fn a_bare_spanish_hour_with_any_zone_keeps_the_day() {
    for clock in [
        "a las 5 hora de Madrid",
        "a las 5 hora de España",
        "a las 5 hora de españa",
        "a las 5 hora del este",
        "a las 5 hora de verano",
        "a las 5 hora de Canarias",
        "a las 5 hora de Buenos Aires",
        "a las 5 hora del Pacífico",
        "a las 5 hora del centro",
        "a las 5 hora de la Ciudad de México",
        "a las 5 hora de la costa este",
        "a las 17:00 hora de la costa este",
        "a las 17.00 hora de Madrid",
        "a las 17.30 hora del este",
        "a las 5 hora central europea",
        "a las 5 hora central de México",
        "a las 5 hora estándar del este",
        "a las 5 hora Madrid",
        "a las 5 hora de la India",
        "a las 5 hora de Nueva York",
        "a las 5 hora de nueva york",
        "a las 5 hora de Ciudad de México",
        "a las 5 hora de cierre",
        "a las 5 horas de Madrid",
        "a las 5 hora local",
        "a la 1 hora de Madrid",
        "a las 17 hora de Madrid",
        "a las cinco hora de Madrid",
        "a las quince hora de Madrid",
        "a las 5 y media hora de Madrid",
        "a las 5 de la tarde hora de Madrid",
        "a las 17:00 hora de Nueva York",
        "a las 17:00 hora de cierre",
        "A LAS 5 HORA DE MADRID",
    ] {
        for (query, surface, day) in [
            (format!("{clock} hace un mes"), "hace un mes", "2026-06-14"),
            (format!("{clock} hace 2 semanas"), "hace 2 semanas", "2026-06-30"),
            (format!("{clock} hace 3 años"), "hace 3 años", "2023-07-14"),
            (format!("{clock}, hace 3 meses"), "hace 3 meses", "2026-04-14"),
            (format!("hace un mes {clock}"), "hace un mes", "2026-06-14"),
            (format!("hace 3 meses, {clock}"), "hace 3 meses", "2026-04-14"),
        ] {
            let end = local(day).map(|s| s + 86_400);
            let found = offset("es", &query, surface);
            assert_eq!(found, (TimeKind::Date, local(day), end, TimeGrain::Day), "{query}");
        }
    }
    for query in [
        "5 horas de trabajo hace un mes",
        "llamadas de 5 horas hace un mes",
        "a las 5 horas de vuelo hace un mes",
        "hace un mes a las 5 horas de vuelo",
        "hora de cierre hace un mes",
    ] {
        let found = offset("es", query, "hace un mes");
        assert_eq!(
            (found.0, found.1, found.2),
            (TimeKind::DateRange, local("2026-06-01"), local("2026-07-01")),
            "{query}"
        );
    }
}

/// A clock is read on the day the offset lands on, whatever words stand
/// between the two, in every query language and in either order.
#[test]
fn a_clock_keeps_the_day_whatever_stands_between() {
    type Offsets = [(&'static str, &'static str); 3];
    let grid: [(&str, &[&str], &[&str], Offsets); 3] = [
        (
            "es",
            &[
                "a las 5",
                "a las 17",
                "a las 17:00",
                "a las 17.00",
                "a las cinco",
                "a las 5 y media",
                "a la una",
                "a las 17h",
                "a las 5 de la tarde",
                "al mediodía",
                "de 9 a 17",
                "la reunión de las 5",
                "el tren de las 5",
                "la cita de las 10",
                "las noticias de las 9",
                "la misa de las 12",
                "la misa de la una",
                "el turno de las 6",
                "el tren de las cinco y media",
            ],
            &[
                "",
                " horas",
                " horas, hora local,",
                " horas (hora local)",
                " horas local",
                " peninsular",
                " argentina",
                " oficial",
                " de",
                " de Madrid",
                " hora de la costa este",
                " hora punta",
                " más o menos",
                " reunión",
                " hora local tienda",
            ],
            [("hace un mes", "2026-06-14"), ("hace 3 semanas", "2026-06-23"), ("en una semana", "2026-07-21")],
        ),
        (
            "nl",
            &[
                "om 5 uur",
                "om 17:00",
                "om 17.00 uur",
                "om vijf uur",
                "om kwart voor zes",
                "om 5",
                "van 9 tot 17 uur",
                "het journaal van acht uur",
                "de vergadering van 10 uur",
                "de trein van 8 uur",
                "de trein van 5 uur",
                "het achtuurjournaal",
            ],
            &["", " lokale tijd", " Belgische tijd", " zomertijd", " exact", " stipt", " of zo", " vergadering"],
            [("een maand geleden", "2026-06-14"), ("3 weken geleden", "2026-06-23"), ("over een week", "2026-07-21")],
        ),
        (
            "en",
            &[
                "5pm",
                "at 5pm",
                "at 17:00",
                "at 1700",
                "at 5",
                "at 5 o'clock",
                "noon",
                "from 2pm to 5pm",
                "after 5pm",
                "the ten o'clock news",
                "the 5 o'clock train",
                "the 5-o'clock train",
                "five o'clock",
                "the quarter to six bus",
            ],
            &[
                "",
                " hours",
                " hours EST",
                " EST",
                " Peninsular",
                " Pacific",
                " New York time",
                " or thereabouts",
                " meeting",
                " team meeting notes",
                ", meeting",
            ],
            [("a month ago", "2026-06-14"), ("three weeks ago", "2026-06-23"), ("in a week", "2026-07-21")],
        ),
    ];
    for (language, clocks, tails, offsets) in grid {
        // Each clock meets each tail, with the three offsets in turn.
        let pairs = clocks.iter().flat_map(|clock| tails.iter().map(move |tail| (clock, tail)));
        for ((clock, tail), (surface, day)) in pairs.zip(offsets.iter().cycle()) {
            for query in [format!("{clock}{tail} {surface}"), format!("{surface}, {clock}{tail}")] {
                let end = local(day).map(|s| s + 86_400);
                let found = offset(language, &query, surface);
                assert_eq!(found, (TimeKind::Date, local(day), end, TimeGrain::Day), "{language} {query}");
            }
        }
    }
}

/// An offset in a query with no clock is its period: a count, a length,
/// a frequency and a noun are none, and a clock joined by `and` or `or`
/// is listed beside it.
#[test]
fn a_query_without_a_clock_leaves_the_period() {
    for (language, query, surface) in [
        ("en", "calls over 30 minutes a month ago", "a month ago"),
        ("en", "every day at 5pm a month ago", "a month ago"),
        ("en", "sales in 5 stores a month ago", "a month ago"),
        ("en", "sales at 5 stores a month ago", "a month ago"),
        ("en", "from 5 to 10 employees a month ago", "a month ago"),
        ("es", "vendido a las 5 empresas hace un mes", "hace un mes"),
        ("en", "growth at 5% a month ago", "a month ago"),
        ("es", "las 5 empresas hace un mes", "hace un mes"),
        ("es", "de 5 empresas hace un mes", "hace un mes"),
        ("es", "tienda local hace un mes", "hace un mes"),
        ("nl", "van 5 winkels een maand geleden", "een maand geleden"),
        ("nl", "nederlandse tijd een maand geleden", "een maand geleden"),
        ("en", "5pm or a month ago", "a month ago"),
        ("en", "5pm, or a month ago", "a month ago"),
        ("en", "a month ago or at 5pm", "a month ago"),
        ("es", "a las 5 y hace un mes", "hace un mes"),
        ("es", "a las 17:00 o hace un mes", "hace un mes"),
        ("es", "hace un mes o a las 17:00", "hace un mes"),
        ("nl", "om 17:00 of een maand geleden", "een maand geleden"),
        ("nl", "om 17:00 en een maand geleden", "een maand geleden"),
        ("nl", "een maand geleden of om 17:00", "een maand geleden"),
        ("es", "todos los días a las 5 hace un mes", "hace un mes"),
        ("es", "todos los días a las 17:00 hace un mes", "hace un mes"),
        ("es", "hace un mes todos los días a las 5", "hace un mes"),
        ("es", "a diario a las 17:00 hace un mes", "hace un mes"),
        ("nl", "elke dag om 17:00 een maand geleden", "een maand geleden"),
        ("nl", "elke dag om 5 uur een maand geleden", "een maand geleden"),
        ("nl", "een maand geleden elke dag om 17:00", "een maand geleden"),
    ] {
        let found = offset(language, query, surface);
        let june = (TimeKind::DateRange, local("2026-06-01"), local("2026-07-01"), TimeGrain::Month);
        assert_eq!(found, june, "{language} {query}");
    }
}

/// An amount beside an offset is no clock, so the offset keeps its
/// period: what the money and quantity readers hold, a number that goes
/// on, a price for each, and what `las` counts or `la` numbers. Nor is
/// an article an hour.
#[test]
fn an_amount_beside_an_offset_is_no_clock() {
    for (language, query, surface) in [
        ("en", "sold at a discount a month ago", "a month ago"),
        ("en", "a month ago at a conference", "a month ago"),
        ("en", "arrested at an event a month ago", "a month ago"),
        ("en", "at a quarter of the price a month ago", "a month ago"),
        ("en", "at 100 dollars a share a month ago", "a month ago"),
        ("nl", "om een reden een maand geleden", "een maand geleden"),
        ("nl", "een maand geleden vragen om een offerte", "een maand geleden"),
        ("en", "rates at 3 percent a month ago", "a month ago"),
        ("en", "a month ago rates at 3 percent", "a month ago"),
        ("en", "sales at 15 euro a month ago", "a month ago"),
        ("en", "a month ago at 15 euro", "a month ago"),
        ("en", "sales at 5 km a month ago", "a month ago"),
        ("en", "sales at 5 mph a month ago", "a month ago"),
        ("en", "sales at 13 feet a month ago", "a month ago"),
        ("en", "sales at 3 per unit a month ago", "a month ago"),
        ("en", "a month ago valued at 5 million", "a month ago"),
        ("es", "una de las 3 más vendidas hace un mes", "hace un mes"),
        ("es", "de las 2 mil ventas hace un mes", "hace un mes"),
        ("es", "para la 3 edad hace un mes", "hace un mes"),
        ("es", "hace un mes el documental de la 2", "hace un mes"),
        ("es", "sobre las 10 mil toneladas hace un mes", "hace un mes"),
        ("nl", "om 10 procent een maand geleden", "een maand geleden"),
        ("nl", "verkoop om 20 euro een maand geleden", "een maand geleden"),
        // The amount before the offset and after it.
        ("en", "at 5 million a month ago", "a month ago"),
        ("en", "valued at 5 million a month ago", "a month ago"),
        ("en", "a month ago at 5 million", "a month ago"),
        ("en", "a month ago at 3 per unit", "a month ago"),
        ("es", "el documental de la 2 hace un mes", "hace un mes"),
        ("en", "at 5 per share a month ago", "a month ago"),
        ("en", "at 5 per hour a month ago", "a month ago"),
        ("nl", "om 5 per stuk een maand geleden", "een maand geleden"),
        ("es", "hace un mes para la 3 edad", "hace un mes"),
        ("es", "a las 3 mil hace un mes", "hace un mes"),
        ("es", "a las tres mil hace un mes", "hace un mes"),
        ("es", "hace un mes a las 3 mil", "hace un mes"),
        ("es", "hace un mes sobre las 10 mil toneladas", "hace un mes"),
        ("es", "hace un mes una de las 3 más vendidas", "hace un mes"),
        ("nl", "om 5 miljoen een maand geleden", "een maand geleden"),
        ("nl", "een maand geleden om 5 miljoen", "een maand geleden"),
        ("nl", "een maand geleden om 10 procent", "een maand geleden"),
        // A figure after `per` is what a rate is for.
        ("en", "at 5 per 100 a month ago", "a month ago"),
        ("en", "a month ago at 5 per 1,000", "a month ago"),
        ("es", "un premio a las 3 más vendidas hace un mes", "hace un mes"),
    ] {
        let found = offset(language, query, surface);
        let june = (TimeKind::DateRange, local("2026-06-01"), local("2026-07-01"), TimeGrain::Month);
        assert_eq!(found, june, "{language} {query}");
    }
    // The words of a clock after its hour still keep the day.
    for (language, query, surface) in [
        ("es", "la reunión de las 5 más o menos hace un mes", "hace un mes"),
        ("es", "la reunión de las 5 por la tarde hace un mes", "hace un mes"),
        ("es", "la misa de la una hace un mes", "hace un mes"),
        ("es", "de 9 a 17 hace un mes", "hace un mes"),
        ("en", "at 17:00 hours a month ago", "a month ago"),
        ("en", "the meeting at 5 a month ago", "a month ago"),
        ("en", "at a quarter past five a month ago", "a month ago"),
        ("en", "table at 8 for 2 a month ago", "a month ago"),
        ("en", "at 5 a meeting was held a month ago", "a month ago"),
        ("es", "el tren de las 5 que sale de Madrid hace un mes", "hace un mes"),
        ("es", "la reunión de las 5 por videollamada hace un mes", "hace un mes"),
        ("es", "a las 5 por 20 euros hace un mes", "hace un mes"),
        ("en", "at twelve hundred hours a month ago", "a month ago"),
        ("en", "at eighteen hundred a month ago", "a month ago"),
        ("en", "at twenty-two hundred a month ago", "a month ago"),
        ("en", "at 9 per the schedule a month ago", "a month ago"),
        ("en", "a month ago at 9 per the schedule", "a month ago"),
        ("en", "we met at 9 per the agenda a month ago", "a month ago"),
        ("en", "at 9 per our agreement a month ago", "a month ago"),
        ("en", "at 10 per your request a month ago", "a month ago"),
        ("en", "at 9 per the invitation a month ago", "a month ago"),
        ("en", "at 9 per schedule a month ago", "a month ago"),
        ("nl", "om 9 per afspraak een maand geleden", "een maand geleden"),
        ("nl", "een maand geleden om 9 per afspraak", "een maand geleden"),
        ("es", "a la 2 hace un mes", "hace un mes"),
        ("en", "sales of 5 million at 5pm a month ago", "a month ago"),
        ("es", "a la 1 hace un mes", "hace un mes"),
        ("es", "a la 2 de la tarde hace un mes", "hace un mes"),
        ("es", "2 mil ventas a las 5 hace un mes", "hace un mes"),
        ("es", "a las 5 más tarde hace un mes", "hace un mes"),
        // What `más` adds to a clock opens with a number or a word for some.
        ("es", "a las 5 más unos minutos hace un mes", "hace un mes"),
        ("es", "llegó a las 5 más tres minutos hace un mes", "hace un mes"),
        ("es", "a las cinco mas algunos minutos hace un mes", "hace un mes"),
        ("es", "hace un mes a las 5 más unos minutos", "hace un mes"),
        ("nl", "de vergadering om een uur een maand geleden", "een maand geleden"),
    ] {
        let end = local("2026-06-15");
        let found = offset(language, query, surface);
        assert_eq!(found, (TimeKind::Date, local("2026-06-14"), end, TimeGrain::Day), "{language} {query}");
    }
}
