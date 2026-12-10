//! Optional English person/location checks. A second prompt can withdraw an
//! existing checkpoint vote. It cannot add a vote or change its primary score.
use crate::{
    Candidate, ExtractionSchema, Model,
    heads::Work,
    window::{Refusal, Window, pack_windows},
};
use std::collections::BTreeSet;
use turbo_analysis::View;
use turbo_analysis_layers::Tokens;

pub(super) fn predict(
    model: &Model,
    schema: &ExtractionSchema,
    windows: &[Window],
    work: &mut Work,
    selected: Option<&[bool]>,
) -> Result<Vec<Candidate>, String> {
    if model.window_policy != crate::hailo_projection::WindowPolicy::Direct && schema.token_windows && windows.len() > 1
    {
        return crate::centered::score(model, schema, windows, work, selected);
    }
    let mut out = Vec::new();
    for (i, w) in windows.iter().enumerate() {
        if selected.is_some_and(|s| !s[i]) {
            continue;
        }
        let scores = model.score_packed_with_work(&w.packed, schema, work)?;
        out.extend(crate::decode(scores, schema).into_iter().map(|mut c| {
            c.start += w.tokens.start;
            c.end += w.tokens.start;
            c
        }));
    }
    Ok(out)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Check {
    Pronoun,
    Calendar,
}

impl Check {
    fn classify(label: &str, first: &str, preceding: Option<(&str, &str)>) -> Option<Self> {
        if label == "person"
            && ["i", "we", "you", "he", "she", "it", "they", "me", "us", "him", "her", "them"]
                .iter()
                .any(|p| first.eq_ignore_ascii_case(p))
        {
            return Some(Self::Pronoun);
        }
        let (word, gap) = preceding?;
        if matches!(label, "person" | "location")
            && !gap.is_empty()
            && gap.chars().all(char::is_whitespace)
            && ["before", "after", "since", "during", "until"].iter().any(|p| word.eq_ignore_ascii_case(p))
        {
            return Some(Self::Calendar);
        }
        None
    }

    fn schema(self, primary: &ExtractionSchema) -> Result<ExtractionSchema, String> {
        let mut labels = primary.labels().to_vec();
        match self {
            Self::Pronoun => labels.reverse(),
            Self::Calendar => labels.push("date".into()),
        }
        Ok(ExtractionSchema::new(labels, primary.threshold(), primary.mode())?.with_token_windows(true))
    }
}

pub(super) fn verify(
    model: &Model,
    primary: &ExtractionSchema,
    view: &View,
    tokens: &Tokens,
    work: &mut Work,
    mentions: &mut Vec<Candidate>,
) -> Result<(), Refusal> {
    let (starts, ends) = tokens.spans.columns();
    let text = view.text();
    let word = |i: usize| &text[starts[i] as usize..ends[i] as usize];
    let checks: Vec<_> = mentions
        .iter()
        .map(|c| {
            let prior = c
                .start
                .checked_sub(1)
                .filter(|&i| tokens.sentence.as_ref().is_none_or(|s| s[i] == s[c.start]))
                .and_then(|i| Some((word(i), text.get(ends[i] as usize..starts[c.start] as usize)?)));
            Check::classify(&primary.labels()[c.label], word(c.start), prior)
        })
        .collect();
    let mut keep = vec![true; mentions.len()];
    for check in [Check::Pronoun, Check::Calendar] {
        if !checks.contains(&Some(check)) {
            continue;
        }
        let challenge = check.schema(primary)?;
        let windows = pack_windows(model, &challenge, view, tokens, None)?;
        let mut selected = vec![false; windows.len()];
        for (c, _) in mentions.iter().zip(&checks).filter(|(_, k)| **k == Some(check)) {
            let wi = windows.partition_point(|w| w.tokens.end <= c.start);
            if windows.get(wi).is_some_and(|w| c.end <= w.tokens.end) {
                selected[wi] = true;
            }
        }
        let confirmed: BTreeSet<_> = predict(model, &challenge, &windows, work, Some(&selected))?
            .into_iter()
            .map(|c| (c.start, c.end, challenge.labels()[c.label].as_str()))
            .collect();
        for (i, c) in mentions.iter().enumerate().filter(|(i, _)| checks[*i] == Some(check)) {
            keep[i] = confirmed.contains(&(c.start, c.end, primary.labels()[c.label].as_str()));
        }
    }
    let mut keep = keep.into_iter();
    mentions.retain(|_| keep.next() == Some(true));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn challenges_use_whole_tokens_and_preserve_ordinary_contexts() {
        assert_eq!(Check::classify("person", "I", None), Some(Check::Pronoun));
        assert_eq!(Check::classify("person", "Her", None), Some(Check::Pronoun));
        assert_eq!(Check::classify("location", "It", None), None);
        assert_eq!(Check::classify("person", "Iris", None), None);
        assert_eq!(Check::classify("location", "Easter", Some(("BEFORE", " "))), Some(Check::Calendar));
        assert_eq!(Check::classify("person", "Ada", Some(("before", ". "))), None);
        assert_eq!(Check::classify("location", "York", Some(("Before", ""))), None);
        assert_eq!(Check::classify("location", "London", Some(("by", " "))), None);
    }

    #[test]
    fn alternative_prompts_keep_the_requested_threshold_and_do_not_enable_verification() {
        let s = ExtractionSchema::new(vec!["person".into(), "location".into()], 0.52, crate::Decode::Flat).unwrap();
        assert!(s.clone().with_english_mention_verification(true).is_err());
        let s = s.with_token_windows(true).with_english_mention_verification(true).unwrap();
        assert!(!s.clone().with_token_windows(false).verify_english_mentions);
        for (check, labels) in
            [(Check::Pronoun, vec!["location", "person"]), (Check::Calendar, vec!["person", "location", "date"])]
        {
            let alternate = check.schema(&s).unwrap();
            assert_eq!(alternate.labels(), &labels);
            assert_eq!(alternate.threshold(), s.threshold());
            assert!(!alternate.verify_english_mentions);
        }
    }
}
