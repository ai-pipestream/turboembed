use turbo_analysis_layers::DateTime;
use turbo_grammar::engine::Grammar;
use turbo_grammar::engine::Parser;
use turbo_grammar::time::resolve;
use turbo_grammar::{Output, SPANISH_TIMES};
fn found(text: &str, at: &str) -> Vec<String> {
    if text == "QUERY" {
        return Vec::new();
    }
    let now = DateTime::parse(at).unwrap();
    let mut p = Parser::new(&SPANISH_TIMES);
    p.parse(text);
    let mut ms = Vec::new();
    p.select(text, Output::Time, &mut ms);
    ms.iter()
        .map(|m| {
            let rule = SPANISH_TIMES.rules()[usize::from(p.chart().nodes[m.node as usize].rule)].name;
            let v = p.times().get(&m.value).unwrap();
            let r = resolve(&v, now).unwrap();
            let a = r.alternatives[r.preferred];
            format!(
                "{}|{}|{}|{} via {}",
                &text[m.start as usize..m.end as usize],
                r.kind.name(),
                a.timex,
                r.modifier,
                rule
            )
        })
        .collect()
}
#[test]
fn probe_3998() {
    let at = "2026-07-14T00:00:00";
    for text in [
        "QUERY",
        "cerca de 2026-13-01",
        "alrededor de 2026-13-01",
        "de 2026-13-01",
        "2026-13-01",
        "cerca de 2026-02-30",
        "principios de 2026-13-01",
    ] {
        println!("PROBE {text:?} => {:?}", found(text, at));
    }
}
