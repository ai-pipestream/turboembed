//! Optional English person/location checks. A second prompt can withdraw an
//! existing checkpoint vote. It cannot add a vote or change its primary score.
use crate::{
    Candidate, ExtractionSchema, GlinerAnnotator, Model,
    heads::Work,
    packing::Packer,
    window::{Refusal, Window, pack_windows},
};
use std::collections::BTreeSet;
use turbo_analysis::{Annotator, Error, View};
use turbo_analysis_layers::Tokens;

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
    primary_windows: &[Window],
    work: &mut Work,
    mentions: &mut Vec<Candidate>,
) -> Result<(), Error> {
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
        let challenge = check.schema(primary).map_err(|e| GlinerAnnotator::refused(Refusal::Other(e)))?;
        if check == Check::Calendar {
            let targets = mentions.iter().enumerate().filter(|(i, _)| checks[*i] == Some(check));
            verify_calendar(model, &challenge, primary_windows, targets, work, &mut keep)?;
            continue;
        }
        let windows = pack_windows(model, &challenge, view, tokens, None).map_err(GlinerAnnotator::refused)?;
        let mut selected = vec![false; windows.len()];
        for (c, _) in mentions.iter().zip(&checks).filter(|(_, k)| **k == Some(check)) {
            let wi = windows.partition_point(|w| w.tokens.end <= c.start);
            if windows.get(wi).is_some_and(|w| c.end <= w.tokens.end) {
                selected[wi] = true;
            }
        }
        let confirmed: BTreeSet<_> = crate::output::predict(model, &challenge, &windows, work, Some(&selected))
            .map_err(|f| f.into_error(GlinerAnnotator::ID))?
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

/// Adding "date" leaves less room for text. Reuse the primary token pieces,
/// keeping each challenged name whole and its cue when it fits. A token
/// elsewhere in the document need not fit the longer prompt.
fn verify_calendar<'a>(
    model: &Model,
    challenge: &ExtractionSchema,
    windows: &[Window],
    targets: impl Iterator<Item = (usize, &'a Candidate)>,
    work: &mut Work,
    keep: &mut [bool],
) -> Result<(), Error> {
    let max = model.encoder_config().max_sequence;
    let prefix =
        Packer::new(&model.tokenizer).prefix(model.config(), max, challenge).map_err(GlinerAnnotator::refused)?;
    let budget = max - prefix.ids.len() - 1;
    let mut pieces = Vec::new();
    for w in windows {
        let p = &w.packed;
        for (i, &start) in p.words.iter().enumerate() {
            let end = p.words.get(i + 1).copied().unwrap_or(p.ids.len() - 1);
            pieces.push(&p.ids[start..end]);
        }
    }
    let mut targets: Vec<_> = targets.collect();
    targets.sort_unstable_by_key(|(_, c)| (c.start, std::cmp::Reverse(c.end)));
    let mut current = 0..0;
    let mut confirmed = BTreeSet::new();
    for (i, c) in targets {
        let mut used: usize = pieces[c.start..c.end].iter().map(|p| p.len()).sum();
        // A shorter nested name may leave room for its cue even when
        // the longer name at this position used the entire budget.
        let missing_cue = c.start == current.start && used + pieces[c.start - 1].len() <= budget;
        if missing_cue || c.end > current.end {
            if used > budget {
                return Err(GlinerAnnotator::refused(Refusal::Sequence { max, got: prefix.ids.len() + used + 1 }));
            }
            current = c.start..c.end;
            // Take the immediately preceding cue first, then fill the window
            // with nearby context. Never step over a token that does not fit.
            while current.len() < crate::schema::MAX_TOKENS {
                let before = current.start.checked_sub(1).filter(|&j| used + pieces[j].len() <= budget);
                let after = pieces.get(current.end).filter(|p| used + p.len() <= budget);
                if let Some(j) = before.filter(|_| after.is_none() || c.start - current.start <= current.end - c.end) {
                    current.start = j;
                    used += pieces[j].len();
                } else if let Some(p) = after {
                    current.end += 1;
                    used += p.len();
                } else {
                    break;
                }
            }
            let mut packed = prefix.clone();
            for word in &pieces[current.clone()] {
                packed.words.push(packed.ids.len());
                packed.ids.extend_from_slice(word);
            }
            packed.ids.push(model.config().eos_token);
            let window = Window { tokens: current.clone(), packed };
            confirmed.clear();
            let votes = crate::output::predict(model, challenge, &[window], work, None)
                .map_err(|f| f.into_error(GlinerAnnotator::ID))?;
            confirmed.extend(votes.into_iter().map(|v| (v.start, v.end, v.label)));
        }
        // The calendar prompt appends one label, retaining the primary indices.
        keep[i] = confirmed.contains(&(c.start, c.end, c.label));
    }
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
