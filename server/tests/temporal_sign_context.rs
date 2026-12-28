//! Document annotation and AnalyzeQuery retain the same original punctuation context.

#![cfg(feature = "full")]

use turbo_analysis::{Layer, ViewId};
use turbo_analysis_layers::{DateTime, Relation};
use turbo_grammar::TimeAnnotator;
use turbo_kserve::config::DEFAULT_MAX_MESSAGE_BYTES;
use turbo_kserve::proto::result::analysis_service_client::AnalysisServiceClient;
use turbo_kserve::proto::result::query_structured_filter_proto::Payload;
use turbo_kserve::proto::result::{AnalyzeQueryRequest, OffsetMode};
use turbo_kserve::{Serve, Server};

#[tokio::test]
async fn temporal_signs_in_original_source() {
    use Relation::{After, Before, None as Plain, Since, Until};

    let server = Server::start(
        "127.0.0.1:0".parse().unwrap(),
        vec![],
        DEFAULT_MAX_MESSAGE_BYTES,
        Serve { admin: true, ..Serve::default() },
    )
    .await
    .unwrap();
    let mut client = AnalysisServiceClient::connect(format!("http://{}", server.local_addr())).await.unwrap();
    let reference = DateTime::parse("2026-07-14T00:00").unwrap();
    let stamp = "2026-07-14T15:00";
    let mut failures = Vec::new();
    for (language, text, expected) in [
        ("en", "<tomorrow/release>", &[("tomorrow", Plain, "range")][..]),
        ("en", "<tomorrow/release/2016>", &[("tomorrow", Plain, "range"), ("2016", Plain, "range")]),
        ("en", "mail\n> =tomorrow", &[("tomorrow", Plain, "range")]),
        ("en", "mail\n> tomorrow we deploy", &[("tomorrow", Plain, "range")][..]),
        ("en", "mail\r\n  > > 2026-07-14T15:00 deploy", &[(stamp, Plain, "range")]),
        ("en", "status >\n2026-07-14T15:00 deploy", &[(stamp, Plain, "range")]),
        ("en", "status <=\r\n2016", &[("2016", Plain, "range")]),
        ("en", "status >\u{2028}2026-07-14T15:00", &[(stamp, Plain, "range")]),
        ("en", "<2026-07-14T15:00/2026-07-14T16:00>", &[(stamp, Plain, "range"), ("2026-07-14T16:00", Plain, "range")]),
        ("en", "café: <2016> and > 2017", &[("2016", Plain, "range"), ("> 2017", After, "gte")]),
        ("es", "mensaje\r\n> el lunes", &[("lunes", Plain, "range")]),
        ("es", "fecha <\nmañana", &[("mañana", Plain, "range")]),
        ("es", "fecha <mañana>", &[("mañana", Plain, "range")]),
        ("es", "el lunes", &[("lunes", Plain, "range")]),
        ("es", "fecha <el lunes>", &[("lunes", Plain, "range")]),
        ("es", "<el lunes> mañana", &[("lunes", Plain, "range"), ("mañana", Plain, "range")]),
        ("es", "<el lunes> 2026-07-14T15:00", &[("lunes", Plain, "range"), (stamp, Plain, "range")]),
        ("en", "<2016> 2017", &[("2016", Plain, "range"), ("2017", Plain, "range")]),
        ("en", "mail\nlimit <2016 and count> 2017", &[("<2016", Before, "lt"), ("> 2017", After, "gte")]),
        ("en", "<2016>=2017", &[("<2016", Before, "lt"), (">=2017", Since, "gte")]),
        ("en", "> > tomorrow", &[("tomorrow", Plain, "range")]),
        ("en", "limit >\t2016", &[(">\t2016", After, "gte")]),
        ("en", "> 2016", &[("> 2016", After, "gte")]),
        ("en", ">= 2016", &[(">= 2016", Since, "gte")]),
        ("en", "<= 2016", &[("<= 2016", Until, "lt")]),
        ("en", "> = 2019", &[("> = 2019", Since, "gte")]),
        ("en", "< =2019", &[("< =2019", Until, "lt")]),
        ("en", "mail\n>=2016", &[(">=2016", Since, "gte")]),
        // A glued `>=` that starts a later line is one rule for a year, a
        // day and a timestamp, in both paths (#3430).
        ("en", "mail\n>= 2016", &[(">= 2016", Since, "gte")]),
        ("es", "mensaje\n>=el lunes", &[(">=el lunes", Since, "gte")]),
        ("en", "mail\n>=2026-07-14T15:00", &[(">=2026-07-14T15:00", Since, "gte")]),
        ("en", "> = 2026-07-14T15:00", &[("> = 2026-07-14T15:00", Since, "gte")]),
        ("en", "<2016> =2017", &[("<2016", Before, "lt"), ("> =2017", Since, "gte")]),
        ("en", "<2016/x> = 2019", &[("<2016", Before, "lt"), ("> = 2019", Since, "gte")]),
        ("en", "<tomorrow> = 2019", &[("<tomorrow", Before, "lt"), ("2019", Plain, "range")]),
        ("en", "<tomorrow/x> = 2019", &[("<tomorrow", Before, "lt"), ("2019", Plain, "range")]),
        ("en", "<2016/x>=2017", &[("<2016", Before, "lt"), (">=2017", Since, "gte")]),
        ("en", "> 2026-07-14T15:00", &[("> 2026-07-14T15:00", After, "gt")]),
        ("en", "mail\nlimit > 2016", &[("> 2016", After, "gte")]),
        ("en", "mail\nlimit >=2026-07-14T15:00", &[(">=2026-07-14T15:00", Since, "gte")]),
        ("en", "<2026-07-14T15:00", &[("<2026-07-14T15:00", Before, "lt")]),
        ("en", "<=2026-07-14T15:00Z", &[("<=2026-07-14T15:00Z", Until, "lte")]),
        ("es", "< el lunes", &[("< el lunes", Before, "lt")]),
        ("en", "log -> 2026-07-14T15:00", &[(stamp, Plain, "range")]),
        ("es", "x > = el lunes", &[("> = el lunes", Since, "gte")]),
        ("en", "mail\n> = 2019", &[("2019", Plain, "range")]),
        ("en", "!>= 2016", &[("2016", Plain, "range")]),
        ("en", "<<= 2016", &[("2016", Plain, "range")]),
        // English reads `=2016` as a year, so a second `=` after a whole
        // sign is the year's own. The bound holds whichever word starts
        // the query's time window (#3432).
        ("en", ">= =2016", &[(">= =2016", Since, "gte")]),
        ("en", "a >= =2016", &[(">= =2016", Since, "gte")]),
        ("en", "a <= = 2016", &[("<= = 2016", Until, "lt")]),
        ("en", "2015 > = =2016", &[("2015", Plain, "range"), ("> = =2016", Since, "gte")]),
        ("en", "a !>= =2016", &[("=2016", Plain, "range")]),
        ("en", "< =2016>", &[("< =2016", Until, "lt")]),
        ("en", "status > http://x.example/y 2016", &[("2016", Plain, "range")]),
        ("en", "status > https://x.example/a?b=2016 tomorrow", &[("tomorrow", Plain, "range")]),
        ("en", "a  https://x.example/a?b=2016 tomorrow", &[("tomorrow", Plain, "range")]),
        ("es", "fecha  https://x.example/a?b=2016 mañana", &[("mañana", Plain, "range")]),
        ("en", "a www.x.example/2016 tomorrow", &[("tomorrow", Plain, "range")]),
        ("en", "a https://x.example/a?t=2026-07-14T15:00 tomorrow", &[("tomorrow", Plain, "range")]),
        ("en", "a https://x.example/2016-07-14 x", &[][..]),
        ("en", "a https://x.example/a?b=2016 2017", &[("2017", Plain, "range")]),
        ("en", "a https://x.example/july 14 2026", &[("2026", Plain, "range")]),
        ("en", "a https://x.example/Q3 2024", &[("2024", Plain, "range")]),
        ("en", "Q3 2024://x", &[("Q3", Plain, "range")]),
        ("en", "july 2026://x", &[("july", Plain, "range")]),
        ("es", "fecha https://x.example/la mañana", &[("mañana", Plain, "range")]),
        ("en", "a https://x.example/from 2016 to 2017", &[("2016 to 2017", Plain, "range")]),
        ("en", "a https://x.example> 2016", &[("2016", Plain, "range")]),
        ("en", "a https://x.example/not >= monday", &[(">= monday", Since, "gte")]),
        ("es", "<td class=\"c 5\">el lunes</td>", &[("lunes", Plain, "range")]),
        ("es", "<td class=\"c 5\">el lunes y mañana</td>", &[("lunes", Plain, "range"), ("mañana", Plain, "range")]),
        ("es", "fecha > el http://x.example/y lunes", &[("lunes", Plain, "range")]),
        ("es", "fecha > el\nlunes", &[("lunes", Plain, "range")]),
        ("es", "> las\n15:00", &[("15:00", Plain, "range")]),
        ("es", "> el lunes", &[("> el lunes", After, "gte")]),
        ("en", "> the\n1990s", &[("1990s", Plain, "range")]),
        ("en", "status > the\n2016", &[("2016", Plain, "range")]),
        ("es", "fecha > http://x.example/y el lunes", &[("lunes", Plain, "range")]),
        ("en", "status \u{2265} http://x.example/y 2016", &[("2016", Plain, "range")]),
        // Nor does a sign after a weekday bind the clock past an address.
        ("en", "monday > http://x.example/y 3pm", &[("monday", Plain, "range"), ("3pm", Plain, "range")]),
        ("es", "lunes < las www.x.example 15:00", &[("lunes", Plain, "range"), ("15:00", Plain, "range")]),
        // A skipped address chunk does not bridge two times into one
        // mention; the controls without a skipped chunk keep their rows.
        (
            "en",
            "meet at 3pm https://x.example/a?b=2016 tomorrow",
            &[("3pm", Plain, "range"), ("tomorrow", Plain, "range")],
        ),
        (
            "en",
            "meet at 3pm x.example/a?b=2016 tomorrow",
            &[("3pm", Plain, "range"), ("=2016", Plain, "range"), ("tomorrow", Plain, "range")],
        ),
        (
            "en",
            "meet at 3pm gap 2016 tomorrow",
            &[("3pm", Plain, "range"), ("2016", Plain, "range"), ("tomorrow", Plain, "range")],
        ),
        // After a one-character sign too, an article and a quantity leave
        // the weekday plain, and a clock that ends the clause bounds it.
        ("es", "avance del lunes \u{2264} las 3 km", &[("lunes", Plain, "range")]),
        ("es", "ventas del lunes \u{2265} las 3%", &[("lunes", Plain, "range")]),
        ("es", "lunes \u{2265} las 3", &[("lunes \u{2265} las 3", Since, "gte")]),
        // A multiword bracketed time closes its bracket in both paths,
        // also where a query window starts inside the bracket.
        ("en", "<14 July 2026> 2017", &[("14 July 2026", Plain, "range"), ("2017", Plain, "range")]),
        ("en", "<2 days ago> 2017", &[("2 days ago", Plain, "range"), ("2017", Plain, "range")]),
        ("es", "<14 de julio> mañana", &[("14 de julio", Plain, "range"), ("mañana", Plain, "range")]),
        ("en", "<2016 and count>2 days ago", &[("<2016", Before, "lt"), (">2 days ago", After, "gte")]),
        // The `>` of a markup tag compares nothing in either path, and a
        // `<` glued before a word opens one (`x<y; updated > 2016`).
        ("en", "<td class=\"c date\">2016</td>", &[("2016", Plain, "range")]),
        (
            "en",
            "<time datetime=\"2026-07-14\">July 14, 2026</time> at 3pm",
            &[("2026-07-14", Plain, "range"), ("July 14, 2026", Plain, "range"), ("3pm", Plain, "range")],
        ),
        ("es", "<td class=\"c\">el lunes</td>", &[("lunes", Plain, "range")]),
        ("en", "x<y; updated > 2016", &[("2016", Plain, "range")]),
        ("en", "a<b > 2016", &[("2016", Plain, "range")]),
        ("en", "<td> > 2026-07-14T15:00", &[("> 2026-07-14T15:00", After, "gt")]),
    ] {
        let grammar = if language == "es" { TimeAnnotator::spanish() } else { TimeAnnotator::english() };
        let doc = grammar.find(text, ViewId::SOURCE, Some(reference));
        let actual_doc: Vec<_> =
            doc.spans.iter().map(|(i, span)| (span.range(), doc.get(i).modifier.relation)).collect();
        let out = client
            .analyze_query(AnalyzeQueryRequest {
                query: text.into(),
                reference_date_iso: "2026-07-14".into(),
                default_language: language.into(),
                offsets: OffsetMode::Utf8 as i32,
                ..Default::default()
            })
            .await
            .unwrap()
            .into_inner();
        let actual_rpc: Vec<_> = out
            .filters
            .iter()
            .filter(|f| matches!(f.payload, Some(Payload::Temporal(_))))
            .map(|f| {
                let span = f.span_start as usize..f.span_end as usize;
                assert_eq!(&text[span.clone()], f.surface);
                (span, f.comparison.as_str())
            })
            .collect();
        let expected_doc: Vec<_> = expected
            .iter()
            .map(|&(s, r, _)| {
                let i = text.find(s).unwrap();
                (i..i + s.len(), r)
            })
            .collect();
        let expected_rpc: Vec<_> = expected
            .iter()
            .map(|&(s, _, op)| {
                let i = text.find(s).unwrap();
                (i..i + s.len(), op)
            })
            .collect();
        if actual_doc != expected_doc || actual_rpc != expected_rpc {
            failures.push(format!(
                "{text:?}: document {actual_doc:?} vs {expected_doc:?}, RPC {actual_rpc:?} vs {expected_rpc:?}"
            ));
        }
    }
    server.stop().await;
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[tokio::test]
async fn relative_comparisons_keep_bounds_and_utf16_offsets() {
    let server = Server::start(
        "127.0.0.1:0".parse().unwrap(),
        vec![],
        DEFAULT_MAX_MESSAGE_BYTES,
        Serve { admin: true, ..Serve::default() },
    )
    .await
    .unwrap();
    let mut client = AnalysisServiceClient::connect(format!("http://{}", server.local_addr())).await.unwrap();
    let july_10 = 1_783_641_600;
    let july_11 = july_10 + 86_400;
    let july_14 = july_10 + 4 * 86_400;
    let july_18 = july_10 + 8 * 86_400;
    for (lang, phrase, value, op, start, end, ms) in [
        ("en", "more than 4 days ago", "4 days", "lt", None, Some(july_10), None),
        ("en", "less than 3 days ago", "3 days", "range", Some(july_11), Some(july_14), Some(259_200_000)),
        // A zero-length move bounds at the reference instant, which the
        // date-only reference makes midnight here.
        ("en", "no less than 0 days ago", "0 days", "lte", None, Some(july_14), None),
        ("en", "less than 4 days later", "4 days", "range", Some(july_14), Some(july_18), Some(345_600_000)),
        ("en", "in more than 3 days", "3 days", "gte", Some(july_18), None, None),
        ("es", "hace más de 4 días", "4 días", "lt", None, Some(july_10), None),
        ("en", "3 days or more", "3 days", "gte", None, None, Some(259_200_000)),
        ("en", "4 days or less", "4 days", "lte", None, None, Some(345_600_000)),
        ("es", "3 horas o menos", "3 horas", "lte", None, None, Some(10_800_000)),
    ] {
        let query = format!("📆 café: {phrase}!");
        let out = client
            .analyze_query(AnalyzeQueryRequest {
                query: query.clone(),
                reference_date_iso: "2026-07-14".into(),
                default_language: lang.into(),
                offsets: OffsetMode::Utf16 as i32,
                ..Default::default()
            })
            .await
            .unwrap()
            .into_inner();
        let [f] = out.filters.as_slice() else { panic!("{query}: {:?}", out.filters) };
        let Some(Payload::Temporal(t)) = &f.payload else { panic!("{query}: {f:?}") };
        assert_eq!(f.comparison, op, "{query}");
        assert_eq!((t.start_epoch_seconds, t.end_epoch_seconds, t.duration_ms), (start, end, ms), "{query}");
        let offsets = |text: &str| {
            let start = query[..query.find(text).unwrap()].encode_utf16().count() as u32;
            (start, start + text.encode_utf16().count() as u32)
        };
        assert_eq!((f.span_start, f.span_end), offsets(phrase), "{query}");
        assert_eq!((f.value_span_start, f.value_span_end), offsets(value), "{query}");
    }
    server.stop().await;
}

/// An inclusive past head on a zero-length calendar move bounds at the
/// reference instant, not at midnight of the reference day. AnalyzeQuery
/// takes a date-only reference, where midnight and now coincide, so this
/// pins the document annotation path, whose full datetime reference sets
/// a non-midnight now.
#[test]
fn zero_length_move_bounds_at_the_reference_instant() {
    let english = TimeAnnotator::english();
    let reference = DateTime::parse("2026-07-14T15:00").unwrap();
    let now = reference.local_seconds();
    let july_11 = DateTime::parse("2026-07-11T00:00").unwrap().local_seconds();
    for (text, end) in
        [("no less than 0 days ago", now), ("at least 0 days ago", now), ("no less than 3 days ago", july_11)]
    {
        let doc = english.find(text, ViewId::SOURCE, Some(reference));
        assert_eq!(doc.check(), Ok(()), "{text}");
        let [(ix, span)]: [_; 1] = doc.spans.iter().collect::<Vec<_>>().try_into().unwrap();
        assert_eq!(&text[span.range()], text);
        let mention = doc.get(ix);
        assert_eq!(mention.modifier.relation, Relation::Until, "{text}");
        assert_eq!((mention.start, mention.end), (None, Some(end)), "{text}");
    }
}
