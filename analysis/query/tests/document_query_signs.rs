//! A sign, and in English a relation word, bounds the same time in a
//! document as in a query. Dutch has the English sign rules (#3734),
//! Spanish reads `=2016` as the year as English and Dutch do (#3735), an
//! English sign or relation word takes the article before a time, as a
//! query does (#3736), a negated relation word bounds the other side
//! of the time, as the query negates it (#4760), an English or
//! Spanish relation word bounds an extended timestamp (#4730), and a
//! counted length before it moves the timestamp to one instant
//! (#4759). Each row is held on both paths: the document annotator's
//! surface and relation, and the query filter's surface and
//! comparison. Reference: 2026-07-14.

use turbo_analysis::ViewId;
use turbo_analysis_layers::Relation;
use turbo_grammar::TimeAnnotator;
use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

/// A mention's surface, the document's relation and the query's comparison.
type Want = (&'static str, Relation, QueryComparisonOp);

fn document(lang: &str) -> TimeAnnotator {
    match lang {
        "es" => TimeAnnotator::spanish(),
        "nl" => TimeAnnotator::dutch(),
        _ => TimeAnnotator::english(),
    }
}

fn query(lang: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(lang)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

/// Every row must read `want` on both paths; every miss is listed.
fn check(lang: &str, rows: &[(&str, &[Want])]) {
    let reference = DateTime::parse("2026-07-14T00:00").unwrap();
    let (document, query) = (document(lang), query(lang));
    let mut misses = Vec::new();
    for &(text, want) in rows {
        let times = document.find(text, ViewId::SOURCE, Some(reference));
        let doc: Vec<(&str, Relation)> =
            times.spans.iter().map(|(i, span)| (&text[span.range()], times.get(i).modifier.relation)).collect();
        let plan = query.analyze(text).unwrap();
        let filters: Vec<(&str, QueryComparisonOp)> = plan
            .filters
            .iter()
            .filter(|f| matches!(f.payload, StructuredFilterPayload::Temporal(_)))
            .map(|f| (f.surface.as_str(), f.comparison))
            .collect();
        let want_doc: Vec<_> = want.iter().map(|&(s, r, _)| (s, r)).collect();
        let want_query: Vec<_> = want.iter().map(|&(s, _, op)| (s, op)).collect();
        if doc != want_doc || filters != want_query {
            misses.push(format!("{lang} {text:?}: document {doc:?}, query {filters:?}, want {want:?}"));
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

#[test]
fn dutch_signs_bound_a_document_as_a_query() {
    use QueryComparisonOp::{Gt, Gte, Lt, Range};
    use Relation::{After, Before, None as Plain, Since, Until};
    check(
        "nl",
        &[
            (">= 2016", &[(">= 2016", Since, Gte)]),
            ("> 2016", &[("> 2016", After, Gte)]),
            ("\u{2265} 2016", &[("\u{2265} 2016", Since, Gte)]),
            ("<= maandag", &[("<= maandag", Until, Lt)]),
            ("< morgen", &[("< morgen", Before, Lt)]),
            ("\u{2a7d} volgende week", &[("\u{2a7d} volgende week", Until, Lt)]),
            ("rapport >= 2016 morgen", &[(">= 2016", Since, Gte), ("morgen", Plain, Range)]),
            ("> het weekend", &[("> het weekend", After, Gte)]),
            ("> 15:00", &[("> 15:00", After, Gt)]),
            ("<= = 2016", &[("<= = 2016", Until, Lt)]),
            (">= =2016", &[(">= =2016", Since, Gte)]),
            // The rows that agreed before the sign rules still agree.
            (">= 2026-07-14T15:00", &[(">= 2026-07-14T15:00", Since, Gte)]),
            ("sinds 2016", &[("sinds 2016", Since, Gte)]),
            ("voor 2016", &[("voor 2016", Before, Lt)]),
            // A quote marker, a line break, another operator and a
            // bracket leave the time unsigned on both paths.
            ("mail\n> 2016", &[("2016", Plain, Range)]),
            ("x >\n2016", &[("2016", Plain, Range)]),
            ("x -> 2016", &[("2016", Plain, Range)]),
            ("!>= 2016", &[("2016", Plain, Range)]),
            ("<2016> morgen", &[("2016", Plain, Range), ("morgen", Plain, Range)]),
        ],
    );
}

#[test]
fn spanish_reads_an_equals_year_as_english_does() {
    use QueryComparisonOp::{Gte, Range};
    use Relation::{None as Plain, Since};
    check(
        "es",
        &[
            ("=2016", &[("=2016", Plain, Range)]),
            ("año =2016", &[("=2016", Plain, Range)]),
            ("año = 2016 mañana", &[("= 2016", Plain, Range), ("mañana", Plain, Range)]),
            ("año >= =2016 mañana", &[(">= =2016", Since, Gte), ("mañana", Plain, Range)]),
            ("año 2016", &[("año 2016", Plain, Range)]),
            // A sign glued after another operator owns no year's `=`.
            ("a !>= =2016", &[("=2016", Plain, Range)]),
            // A dashed date after the `=` stays the date alone.
            ("=2026-07-14", &[("2026-07-14", Plain, Range)]),
        ],
    );
}

#[test]
fn english_signs_and_relation_words_take_the_article() {
    use QueryComparisonOp::{Gt, Gte, Lt, Lte, Range};
    use Relation::{After, Before, None as Plain, Since, Until};
    check(
        "en",
        &[
            ("> the 3pm", &[("> the 3pm", After, Gt)]),
            ("<= The 3pm", &[("<= The 3pm", Until, Lte)]),
            (">= the next week", &[(">= the next week", Since, Gte)]),
            ("before the next week", &[("before the next week", Before, Lt)]),
            ("after the monday", &[("after the monday", After, Gte)]),
            ("since the 2016 release", &[("since the 2016", Since, Gte)]),
            ("as late as the next year", &[("as late as the next year", Until, Lt)]),
            ("prior to the following week", &[("prior to the following week", Before, Lt)]),
            ("starting from the 3pm", &[("starting from the 3pm", Since, Gte)]),
            ("starting the next week", &[("starting the next week", Since, Gte)]),
            ("starting on the monday", &[("starting on the monday", Since, Gte)]),
            ("beginning on the monday", &[("beginning on the monday", Since, Gte)]),
            ("beginning the monday", &[("beginning the monday", Since, Gte)]),
            ("beginning the next week", &[("beginning the next week", Since, Gte)]),
            // `the year to date` after a relation word or sign is the year
            // to date itself, on both paths.
            ("since the year to date", &[("since the year to date", Plain, Range)]),
            (">= the year to date", &[(">= the year to date", Plain, Range)]),
            ("as early as the year to date", &[("as early as the year to date", Plain, Range)]),
            // A period that takes its own article agreed already.
            (">= the 1990s", &[(">= the 1990s", Since, Gte)]),
            ("> the 1990s", &[("> the 1990s", After, Gte)]),
            ("status <= the 1990s", &[("<= the 1990s", Until, Lt)]),
            ("before the 1990s", &[("before the 1990s", Before, Lt)]),
            // A line break after the article, a quote marker, another
            // operator, a markup tag and a doubled article leave the time
            // unsigned on both paths.
            ("> the\n3pm", &[("3pm", Plain, Range)]),
            ("> the\n1990s", &[("1990s", Plain, Range)]),
            ("mail\n> the 3pm", &[("3pm", Plain, Range)]),
            ("a -> the 3pm", &[("3pm", Plain, Range)]),
            ("<td> the 3pm", &[("3pm", Plain, Range)]),
            ("> the the 3pm", &[("3pm", Plain, Range)]),
        ],
    );
}

/// A timestamp is read outside the grammar's chart; its sign reaches
/// across one article on the same line as a sign rule's does.
#[test]
fn a_timestamp_takes_its_sign_across_an_article() {
    use QueryComparisonOp::{Gt, Gte, Range};
    use Relation::{After, None as Plain, Since};
    check(
        "en",
        &[
            ("> the 2026-07-14T15:00", &[("> the 2026-07-14T15:00", After, Gt)]),
            (">the 2026-07-14T15:00", &[(">the 2026-07-14T15:00", After, Gt)]),
            ("> the\n2026-07-14T15:00", &[("2026-07-14T15:00", Plain, Range)]),
            ("a -> the 2026-07-14T15:00", &[("2026-07-14T15:00", Plain, Range)]),
        ],
    );
    check(
        "es",
        &[
            ("> el 2026-07-14T15:00", &[("> el 2026-07-14T15:00", After, Gt)]),
            (">= las 2026-07-14T15:00", &[(">= las 2026-07-14T15:00", Since, Gte)]),
            ("> el\n2026-07-14T15:00", &[("2026-07-14T15:00", Plain, Range)]),
        ],
    );
}

/// An English or Spanish relation word before an extended timestamp
/// bounds it in a document, as in a query (#4730). `until`, `till` and
/// `by` bound an instant as `before`, as the chart's point rules read
/// them; `as late as` is the `until` bound an instant takes. The phrase
/// takes the article, as a sign does. A hyphenated phrase and a doubled
/// article bind nothing on either path, and an impossible date binds
/// nothing on either path.
#[test]
fn relation_words_bound_a_timestamp_as_a_query_does() {
    use QueryComparisonOp::{Gt, Gte, Lt, Lte, Range};
    use Relation::{After, Before, None as Plain, Since, Until};
    check(
        "en",
        &[
            ("before 2026-07-14T15:00", &[("before 2026-07-14T15:00", Before, Lt)]),
            ("before the 2026-07-14T15:00", &[("before the 2026-07-14T15:00", Before, Lt)]),
            ("after 2026-07-14T15:00", &[("after 2026-07-14T15:00", After, Gt)]),
            ("after the 2026-07-14T15:00", &[("after the 2026-07-14T15:00", After, Gt)]),
            ("since 2026-07-14T15:00", &[("since 2026-07-14T15:00", Since, Gte)]),
            ("since the 2026-07-14T15:00", &[("since the 2026-07-14T15:00", Since, Gte)]),
            ("until 2026-07-14T15:00", &[("until 2026-07-14T15:00", Before, Lt)]),
            ("until the 2026-07-14T15:00", &[("until the 2026-07-14T15:00", Before, Lt)]),
            ("till 2026-07-14T15:00", &[("till 2026-07-14T15:00", Before, Lt)]),
            ("by 2026-07-14T15:00", &[("by 2026-07-14T15:00", Before, Lt)]),
            ("by the 2026-07-14T15:00", &[("by the 2026-07-14T15:00", Before, Lt)]),
            ("prior to 2026-07-14T15:00", &[("prior to 2026-07-14T15:00", Before, Lt)]),
            ("prior to the 2026-07-14T15:00", &[("prior to the 2026-07-14T15:00", Before, Lt)]),
            ("earlier than 2026-07-14T15:00", &[("earlier than 2026-07-14T15:00", Before, Lt)]),
            ("earlier than the 2026-07-14T15:00", &[("earlier than the 2026-07-14T15:00", Before, Lt)]),
            ("later than 2026-07-14T15:00", &[("later than 2026-07-14T15:00", After, Gt)]),
            ("later than the 2026-07-14T15:00", &[("later than the 2026-07-14T15:00", After, Gt)]),
            ("no later than 2026-07-14T15:00", &[("no later than 2026-07-14T15:00", Before, Lte)]),
            ("no later than the 2026-07-14T15:00", &[("no later than the 2026-07-14T15:00", Before, Lte)]),
            ("as early as 2026-07-14T15:00", &[("as early as 2026-07-14T15:00", Since, Gte)]),
            ("as early as the 2026-07-14T15:00", &[("as early as the 2026-07-14T15:00", Since, Gte)]),
            ("as late as 2026-07-14T15:00", &[("as late as 2026-07-14T15:00", Until, Lte)]),
            ("as late as the 2026-07-14T15:00", &[("as late as the 2026-07-14T15:00", Until, Lte)]),
            // In prose the bound keeps its words on both paths.
            ("meet before 2026-07-14T15:00", &[("before 2026-07-14T15:00", Before, Lt)]),
            ("reminded after the 2026-07-14T15:00", &[("after the 2026-07-14T15:00", After, Gt)]),
            // A negation on its own line leaves the plain bound, as
            // before a point on both paths.
            ("not\nbefore 2026-07-14T15:00", &[("before 2026-07-14T15:00", Before, Lt)]),
            // A hyphenated phrase, a doubled article and an impossible
            // date bind nothing on either path.
            ("earlier-than 2026-07-14T15:00", &[("2026-07-14T15:00", Plain, Range)]),
            ("no-later-than 2026-07-14T15:00", &[("2026-07-14T15:00", Plain, Range)]),
            ("xbefore 2026-07-14T15:00", &[("2026-07-14T15:00", Plain, Range)]),
            ("prior to the the 2026-07-14T15:00", &[("2026-07-14T15:00", Plain, Range)]),
            ("before 2026-13-99T99:99", &[]),
            ("before the 2026-13-99T99:99", &[]),
        ],
    );
    check(
        "es",
        &[
            ("antes de 2026-07-14T15:00", &[("antes de 2026-07-14T15:00", Before, Lt)]),
            ("antes del 2026-07-14T15:00", &[("antes del 2026-07-14T15:00", Before, Lt)]),
            ("antes de 2026-13-99T99:99", &[]),
        ],
    );
}

/// A counted length before a relation word moves an extended timestamp
/// to one instant, as before a date (#4759): `3 days before
/// 2026-07-14T15:00` is 2026-07-11T15:00, `2 hours after` is 17:00 and
/// Spanish `3 días antes de` matches. A comparison head, a fraction or
/// a calendar unit keeps the length and the bound apart, an impossible
/// date binds nothing, and Dutch keeps its timestamp unsigned.
#[test]
fn counted_moves_before_a_timestamp_read_as_one_instant() {
    use QueryComparisonOp::{Eq, Gt, Lt, Range};
    use Relation::{After, Before, Less, More, None as Plain};
    check(
        "en",
        &[
            ("3 days before 2026-07-14T15:00", &[("3 days before 2026-07-14T15:00", Plain, Range)]),
            ("3 days after 2026-07-14T15:00", &[("3 days after 2026-07-14T15:00", Plain, Range)]),
            ("2 hours after 2026-07-14T15:00", &[("2 hours after 2026-07-14T15:00", Plain, Range)]),
            ("45 minutes before 2026-07-14T15:00", &[("45 minutes before 2026-07-14T15:00", Plain, Range)]),
            ("2 weeks before 2026-07-14T15:00", &[("2 weeks before 2026-07-14T15:00", Plain, Range)]),
            ("3 days before 2026-07-14T15:00Z", &[("3 days before 2026-07-14T15:00Z", Plain, Range)]),
            ("3 days before 2026-13-99T99:99", &[("3 days", Plain, Eq)]),
            ("3 days before 2026-07-14", &[("3 days before 2026-07-14", Plain, Range)]),
            (
                "more than 3 days before 2026-07-14T15:00",
                &[("more than 3 days", More, Gt), ("before 2026-07-14T15:00", Before, Lt)],
            ),
            (
                "less than 2 hours after 2026-07-14T15:00",
                &[("less than 2 hours", Less, Lt), ("after 2026-07-14T15:00", After, Gt)],
            ),
            ("1.5 days before 2026-07-14T15:00", &[("1.5 days", Plain, Eq), ("before 2026-07-14T15:00", Before, Lt)]),
            ("1 month before 2026-07-14T15:00", &[("1 month", Plain, Eq), ("before 2026-07-14T15:00", Before, Lt)]),
        ],
    );
    check(
        "es",
        &[
            ("3 días antes de 2026-07-14T15:00", &[("3 días antes de 2026-07-14T15:00", Plain, Range)]),
            ("2 horas antes de 2026-07-14T15:00", &[("2 horas antes de 2026-07-14T15:00", Plain, Range)]),
            ("3 días antes de 2026-07-14", &[("3 días antes de 2026-07-14", Plain, Range)]),
            (
                "más de 3 días antes de 2026-07-14T15:00",
                &[("más de 3 días", More, Gt), ("antes de 2026-07-14T15:00", Before, Lt)],
            ),
        ],
    );
    check(
        "nl",
        &[
            ("3 dagen voor 2026-07-14T15:00", &[("3 dagen", Plain, Eq), ("2026-07-14T15:00", Plain, Range)]),
            ("3 dagen na 2026-07-14T15:00", &[("3 dagen", Plain, Eq), ("2026-07-14T15:00", Plain, Range)]),
        ],
    );
    // The document TIMEX and the query's exact bounds name the moved instant.
    let at = |s: &str| DateTime::parse(s).unwrap().local_seconds();
    let reference = DateTime::parse("2026-07-14T00:00").unwrap();
    for (lang, text, instant) in [
        ("en", "3 days before 2026-07-14T15:00", "2026-07-11T15:00"),
        ("en", "3 days after 2026-07-14T15:00", "2026-07-17T15:00"),
        ("en", "2 hours after 2026-07-14T15:00", "2026-07-14T17:00"),
        ("en", "45 minutes before 2026-07-14T15:00", "2026-07-14T14:15"),
        ("en", "2 weeks before 2026-07-14T15:00", "2026-06-30T15:00"),
        ("es", "3 días antes de 2026-07-14T15:00", "2026-07-11T15:00"),
        ("es", "2 horas antes de 2026-07-14T15:00", "2026-07-14T13:00"),
    ] {
        let times = document(lang).find(text, ViewId::SOURCE, Some(reference));
        assert_eq!(times.spans.len(), 1, "{lang} {text}");
        let mention = times.get(times.spans.iter().next().unwrap().0);
        assert_eq!((mention.timex, mention.start), (instant, Some(at(instant))), "{lang} {text} document");
        let plan = query(lang).analyze(text).unwrap();
        let [filter] = &plan.filters[..] else { panic!("{lang} {text}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{lang} {text}") };
        assert_eq!(
            (t.start_epoch_seconds, t.end_epoch_seconds),
            (Some(at(instant)), Some(at(instant) + 60)),
            "{lang} {text} query"
        );
    }
}

/// Dutch keeps a timestamp unsigned on both paths, with `voor`, with
/// its article and negated, as the issue holds (#4730).
#[test]
fn dutch_keeps_a_timestamp_unsigned() {
    use QueryComparisonOp::Range;
    use Relation::None as Plain;
    check(
        "nl",
        &[
            ("voor 2026-07-14T15:00", &[("2026-07-14T15:00", Plain, Range)]),
            ("voor de 2026-07-14T15:00", &[("2026-07-14T15:00", Plain, Range)]),
            ("niet voor 2026-07-14T15:00", &[("2026-07-14T15:00", Plain, Range)]),
            ("na 2026-07-14T15:00", &[("2026-07-14T15:00", Plain, Range)]),
        ],
    );
}

/// A negated relation word, a line-broken phrase and the Spanish
/// article-split forms before a timestamp stay as each path reads them:
/// the query negates the joined phrase, binds across the line break and
/// splits its surface at the article, while the document keeps a joined
/// negation unsigned, as the chart's negated builders reach points only.
#[test]
fn negated_and_broken_phrases_before_a_timestamp_stay_apart() {
    use QueryComparisonOp::{Gt, Gte, Lt, Lte};
    use Relation::{Before, None as Plain};
    apart(
        "en",
        &[
            ("not before 2026-07-14T15:00", &[("2026-07-14T15:00", Plain)], &[("not before 2026-07-14T15:00", Gte)]),
            ("not-before 2026-07-14T15:00", &[("2026-07-14T15:00", Plain)], &[("not-before 2026-07-14T15:00", Gte)]),
            ("not after 2026-07-14T15:00", &[("2026-07-14T15:00", Plain)], &[("not after 2026-07-14T15:00", Lte)]),
            (
                "no earlier than 2026-07-14T15:00",
                &[("2026-07-14T15:00", Plain)],
                &[("no earlier than 2026-07-14T15:00", Gte)],
            ),
            (
                "not later than 2026-07-14T15:00",
                &[("2026-07-14T15:00", Plain)],
                &[("not later than 2026-07-14T15:00", Lte)],
            ),
            // The query binds across the line break; the document keeps
            // the phrase on the timestamp's line, as a sign stays.
            ("before\n2026-07-14T15:00", &[("2026-07-14T15:00", Plain)], &[("before\n2026-07-14T15:00", Lt)]),
            ("before\n\n2026-07-14T15:00", &[("2026-07-14T15:00", Plain)], &[("before\n\n2026-07-14T15:00", Lt)]),
        ],
    );
    apart(
        "es",
        &[
            ("no antes de 2026-07-14T15:00", &[("2026-07-14T15:00", Plain)], &[("no antes de 2026-07-14T15:00", Gte)]),
            // The document spans the whole phrase; the query reads it the
            // same (#4869): the article stays inside the bound.
            (
                "antes de el 2026-07-14T15:00",
                &[("antes de el 2026-07-14T15:00", Before)],
                &[("antes de el 2026-07-14T15:00", Lt)],
            ),
            (
                "antes de las 2026-07-14T15:00",
                &[("antes de las 2026-07-14T15:00", Before)],
                &[("antes de las 2026-07-14T15:00", Lt)],
            ),
            // Spanish relation words outside the issue's inventory.
            ("despues de 2026-07-14T15:00", &[("2026-07-14T15:00", Plain)], &[("despues de 2026-07-14T15:00", Gt)]),
        ],
    );
}

/// `any time from` is one lower bound on both paths, its surface whole
/// in a query as in a document (#4749), also across the article.
#[test]
fn any_time_from_is_one_lower_bound() {
    use QueryComparisonOp::Gte;
    use Relation::Since;
    check(
        "en",
        &[
            ("any time from 3pm", &[("any time from 3pm", Since, Gte)]),
            ("any time from the 3pm", &[("any time from the 3pm", Since, Gte)]),
            ("any time from next week", &[("any time from next week", Since, Gte)]),
            ("any time from the next week", &[("any time from the next week", Since, Gte)]),
            ("any time from the monday", &[("any time from the monday", Since, Gte)]),
            ("meet any time from 7:00 am", &[("any time from 7:00 am", Since, Gte)]),
            ("any time from 3 days ago", &[("any time from 3 days ago", Since, Gte)]),
        ],
    );
}

/// `any time from X to Y` reads as the range from X to Y in a document,
/// as in a query (#4764); `any time from X` without a range end stays
/// one lower bound, its surface whole on both paths (#4749).
#[test]
fn any_time_from_a_range_reads_as_the_range() {
    use QueryComparisonOp::Range;
    use Relation::None as Plain;
    check(
        "en",
        &[
            ("from 3pm to 5pm", &[("from 3pm to 5pm", Plain, Range)]),
            ("any time from 3pm to 5pm", &[("from 3pm to 5pm", Plain, Range)]),
            ("meet any time from 7:00 am to 9:00 am", &[("from 7:00 am to 9:00 am", Plain, Range)]),
        ],
    );
}

/// A text, its document readings and its query filters, which differ.
type Apart = (&'static str, &'static [(&'static str, Relation)], &'static [(&'static str, QueryComparisonOp)]);

/// Each row reads its document readings in a document and its query
/// filters in a query; every miss is listed.
fn apart(lang: &str, rows: &[Apart]) {
    let reference = DateTime::parse("2026-07-14T00:00").unwrap();
    let (document, query) = (document(lang), query(lang));
    let mut misses = Vec::new();
    for &(text, want_doc, want_query) in rows {
        let times = document.find(text, ViewId::SOURCE, Some(reference));
        let doc: Vec<(&str, Relation)> =
            times.spans.iter().map(|(i, span)| (&text[span.range()], times.get(i).modifier.relation)).collect();
        let plan = query.analyze(text).unwrap();
        let filters: Vec<(&str, QueryComparisonOp)> = plan
            .filters
            .iter()
            .filter(|f| matches!(f.payload, StructuredFilterPayload::Temporal(_)))
            .map(|f| (f.surface.as_str(), f.comparison))
            .collect();
        if doc != want_doc || filters != want_query {
            misses.push(format!("{lang} {text:?}: document {doc:?}, query {filters:?}"));
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// A negated relation word bounds the other side of the time in a
/// document, as in a query (#4760): `not before 3pm` is `since` 3pm,
/// `not after` is `until` it, through its end. The cue joins the relation word on its line; a line break, a
/// paragraph break and an unresolved mention stay unnegated, as do the
/// plain readings.
#[test]
fn negated_relation_words_read_as_the_query_negates_them() {
    use QueryComparisonOp::{Gt, Gte, Lt, Lte};
    use Relation::{After, Before, Since, Until};
    check(
        "en",
        &[
            ("not before 3pm", &[("not before 3pm", Since, Gte)]),
            ("not after 2026-07-14", &[("not after 2026-07-14", Until, Lt)]),
            ("not after 3pm", &[("not after 3pm", Until, Lte)]),
            ("not later than 3pm", &[("not later than 3pm", Until, Lte)]),
            ("no earlier than july 14", &[("no earlier than july 14", Since, Gte)]),
            ("not earlier than july 14", &[("not earlier than july 14", Since, Gte)]),
            // The plain readings are unchanged.
            ("before 3pm", &[("before 3pm", Before, Lt)]),
            ("after 2026-07-14", &[("after 2026-07-14", After, Gte)]),
            ("after 3pm", &[("after 3pm", After, Gt)]),
            ("earlier than july 14", &[("earlier than july 14", Before, Lt)]),
            // A line break or a paragraph break before the relation word
            // leaves the bound unnegated on both paths.
            ("not\nbefore 3pm", &[("before 3pm", Before, Lt)]),
            ("not\n\nbefore 3pm", &[("before 3pm", Before, Lt)]),
            // An unresolved mention binds nothing on either path.
            ("not before the meeting", &[]),
        ],
    );
    check(
        "es",
        &[
            ("no antes de las 3", &[("no antes de las 3", Since, Gte)]),
            ("no despues de las 3", &[("no despues de las 3", Until, Lte)]),
            ("no despues de 2016", &[("no despues de 2016", Until, Lt)]),
            // The plain readings are unchanged.
            ("antes de las 3", &[("antes de las 3", Before, Lt)]),
            ("despues de las 3", &[("despues de las 3", After, Gt)]),
            ("despues de 2016", &[("despues de 2016", After, Gte)]),
        ],
    );
    check(
        "nl",
        &[
            ("niet voor 3 uur", &[("niet voor 3 uur", Since, Gte)]),
            ("niet na 3 uur", &[("niet na 3 uur", Until, Lte)]),
            ("niet na maandag", &[("niet na maandag", Until, Lt)]),
            // The plain readings are unchanged.
            ("voor 3 uur", &[("voor 3 uur", Before, Lt)]),
            ("na 3 uur", &[("na 3 uur", After, Gt)]),
            ("na maandag", &[("na maandag", After, Gte)]),
        ],
    );
}

/// `not after` a period longer than a day takes the period in on both
/// paths: `not after 2016` ends where 2017 starts, as the query's negated
/// `after 2016` does, in English, Spanish and Dutch.
#[test]
fn not_after_a_period_takes_the_period_in() {
    let reference = DateTime::parse("2026-07-14T00:00").unwrap();
    let (y2017, aug, week31) = (Some(1_483_228_800), Some(1_785_542_400), Some(1_785_110_400));
    let rows = [
        ("en", "not after 2016", y2017),
        ("en", "not after july", aug),
        ("en", "not after the next week", week31),
        ("es", "no despues de 2016", y2017),
        ("nl", "niet na 2016", y2017),
    ];
    let mut misses = Vec::new();
    for (lang, text, end) in rows {
        let times = document(lang).find(text, ViewId::SOURCE, Some(reference));
        let doc: Vec<_> = times.spans.iter().map(|(i, _)| (times.get(i).start, times.get(i).end)).collect();
        let plan = query(lang).analyze(text).unwrap();
        let filters: Vec<_> = plan
            .filters
            .iter()
            .filter_map(|f| match &f.payload {
                StructuredFilterPayload::Temporal(t) => Some((t.start_epoch_seconds, t.end_epoch_seconds)),
                _ => None,
            })
            .collect();
        if doc != [(None, end)] || filters != [(None, end)] {
            misses.push(format!("{lang} {text:?}: document {doc:?}, query {filters:?}"));
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// `the year to date` after a relation word or sign. `since`,
/// `starting`, `as early as` and `>=` read the year to date on both
/// paths. After `any time from`, `by`, `before`, `until`, `prior to` and
/// `<=` the two paths read it apart (#4786), as they did before the
/// article rules: each path's reading is held, so a change to either
/// shows.
#[test]
fn the_year_to_date_after_a_relation_word() {
    use QueryComparisonOp::{Lt, Range};
    use Relation::{Before, None as Plain};
    check(
        "en",
        &[
            ("since the year to date", &[("since the year to date", Plain, Range)]),
            ("starting the year to date", &[("starting the year to date", Plain, Range)]),
            ("as early as the year to date", &[("as early as the year to date", Plain, Range)]),
            (">= the year to date", &[(">= the year to date", Plain, Range)]),
        ],
    );
    apart(
        "en",
        &[
            (
                "any time from the year to date",
                &[("any time from the year to date", Plain)],
                &[("from the year to date", Range)],
            ),
            ("by the year to date", &[("year to date", Plain)], &[("by the year to date", Lt)]),
            (
                "before the year to date",
                &[("before the year", Before), ("to date", Before)],
                &[("before the year", Lt)],
            ),
            (
                "until the year to date",
                &[("until the year", Before), ("to date", Before)],
                &[("until the year to date", Lt)],
            ),
            (
                "prior to the year to date",
                &[("prior to the year", Before), ("to date", Before)],
                &[("prior to the year", Lt)],
            ),
            ("<= the year to date", &[("year to date", Plain)], &[("<= the year to date", Lt)]),
        ],
    );
}
