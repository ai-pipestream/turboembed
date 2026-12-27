//! The run block `checks` as a program: a text through the step of
//! `AnalyzeDocumentProgressive` that finds PII. For each number with the
//! form of a card number, an IBAN or a Spanish DNI it prints what the
//! server calls it and the sum behind its check character.

use std::ops::Range;

use turbo_client::proto::result::{AnalyzePipelineRequest, OffsetMode, TypedResultOptions};
use turbo_manual_examples::checkdigits::{Check, Kind, LETTERS, checks_in, meet};
use turbo_manual_examples::lines::text_of;
use turbo_manual_examples::pii::{FIND, Found, analyzed, found};
use turbo_manual_examples::{Answer, Settings, finish};

/// The block's settings, as `manual/blocks.md` lists them.
pub const SETTINGS: [&str; 1] = ["text+"];

#[tokio::main]
async fn main() {
    finish(run(&Settings::from_args()).await)
}

pub async fn run(settings: &Settings) -> Answer {
    settings.only(&SETTINGS)?;
    let text = text_of(settings)?;
    let request = AnalyzePipelineRequest {
        doc_id: "lesson".into(),
        text: text.clone(),
        steps: vec![FIND.into()],
        typed_result: Some(TypedResultOptions { offsets: OffsetMode::Utf8 as i32, ..Default::default() }),
        ..Default::default()
    };
    let answer = analyzed(&settings.server(), request).await?;
    let found = found(&answer)?;
    let reported: Vec<_> = found.iter().filter_map(|f| Some((Kind::named(&f.kind)?, f.place.clone()))).collect();
    let checks = checks_in(&text, &reported);
    if checks.is_empty() {
        return Ok("No number in the text looks like a card number, an IBAN or a Spanish DNI.\n".into());
    }
    Ok(printed(&text, &checks, &found))
}

/// What the server calls the number at `place`: `card`, or `phone for
/// 5698 7654 33` where it reports only a part of it.
fn called(text: &str, place: &Range<usize>, found: &[Found]) -> String {
    let mut its: Vec<&str> = found.iter().filter(|f| f.place == *place).map(|f| f.kind.as_str()).collect();
    if !its.is_empty() {
        // The kind that the check is about comes first, as in the block's table.
        its.sort_by_key(|kind| Kind::named(kind).is_none());
        return its.join(", ");
    }
    let near = found.iter().filter(|f| meet(&f.place, place));
    let near: Vec<String> = near.map(|f| format!("{} for {}", f.kind, &text[f.place.clone()])).collect();
    if near.is_empty() { "not found".into() } else { near.join(", ") }
}

/// The printout: two lines for each number, what the server calls it and
/// how its check character comes out.
pub fn printed(text: &str, checks: &[Check], found: &[Found]) -> String {
    let lines = checks.iter().map(|Check { kind, place, counted, result, passes }| {
        let known = called(text, place, found);
        let sum = match kind {
            Kind::Card if *passes => format!("{counted} = {result}, a multiple of 10"),
            Kind::Card => format!("{counted} = {result}, not a multiple of 10"),
            Kind::Iban => format!("{counted} divided by 97 leaves {result}, and it has to leave 1"),
            Kind::Dni => {
                let [stands, ends] = [LETTERS[*result as usize], text.as_bytes()[place.end - 1]].map(char::from);
                format!("{counted} divided by 23 leaves {result}, which stands for {stands}, and it ends in {ends}")
            }
        };
        format!("{}: {known}\n  {sum}\n", &text[place.clone()])
    });
    lines.collect()
}
