//! Spanish symbolic bare-hour clock bounds and markup-tag guards.

use turbo_analysis::ViewId;
use turbo_analysis_layers::DateTime;
use turbo_grammar::TimeAnnotator;

/// After a sign, `la` or `las` and a bare hour are a clock only where the
/// clause ends; before a noun the number is a count and nothing is a time.
#[test]
fn spanish_signs_read_a_bare_hour_only_at_the_end_of_a_clause() {
    use turbo_analysis_layers::Relation::{After, Before, Since, Until};

    let reference = DateTime::parse("2026-07-14T00:00").unwrap();
    let annotator = TimeAnnotator::spanish();
    for (text, len, relation, lower, upper) in [
        ("> las 3", 7, After, Some(10_800), None),
        (">= las 3.", 8, Since, Some(10_800), None),
        ("< la 1; ok", 6, Before, None, Some(3_600)),
        ("<= la una", 9, Until, None, Some(3_600)),
        ("> las 3 y < las 5", 7, After, Some(10_800), None),
    ] {
        let times = annotator.find(text, ViewId::SOURCE, Some(reference));
        let (ix, span) = times.spans.iter().next().unwrap();
        let mention = times.get(ix);
        assert_eq!(
            (span.start, span.end, mention.modifier.relation, mention.start, mention.end),
            (0, len, relation, lower, upper),
            "{text}"
        );
    }
    for text in ["> las 3 en stock", "> las 3 personas", "< las tres millas", "> las 3,5 millas", "> los 3", "> el 3%"]
    {
        let times = annotator.find(text, ViewId::SOURCE, Some(reference));
        let spans: Vec<_> = times.spans.iter().map(|(_, span)| (span.start, span.end)).collect();
        assert!(spans.is_empty(), "{text}: {spans:?}");
    }
}

/// The `>` that closes a markup tag is no sign: a bare hour between tags
/// or after a line-break tag stays the plain clock it is with no tag, and
/// a spaced sign after a tag still bounds it.
#[test]
fn a_bare_spanish_hour_inside_markup_stays_a_plain_clock() {
    use turbo_analysis_layers::Relation::{After, None as Plain, Since};

    let reference = Some(DateTime::parse("2026-07-14T00:00").unwrap());
    let annotator = TimeAnnotator::spanish();
    let mut misses = Vec::new();
    for (text, surface, relation) in [
        ("<td>las 3</td>", "3", Plain),
        ("<b>las 3</b>", "3", Plain),
        ("<hora>las 3</hora>", "3", Plain),
        ("<span>las tres</span>", "tres", Plain),
        ("<td>la 1</td><td>ok</td>", "1", Plain),
        ("<td>las 3.</td>", "3", Plain),
        ("<br>las 3", "3", Plain),
        ("<br/>las 3", "3", Plain),
        ("<td class=\"hora\">las 3</td>", "3", Plain),
        ("</p>las 3", "3", Plain),
        ("<td>=las 3</td>", "3", Plain),
        ("<td>>= las 3.</td>", "3", Plain),
        ("<b>x</b> > las 3", "> las 3", After),
        ("<td> >= las 3.</td>", ">= las 3", Since),
    ] {
        let times = annotator.find(text, ViewId::SOURCE, reference);
        let got: Vec<_> =
            times.spans.iter().map(|(ix, span)| (&text[span.range()], times.get(ix).modifier.relation)).collect();
        if got != [(surface, relation)] {
            misses.push(format!("{text:?}: {got:?}"));
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}
