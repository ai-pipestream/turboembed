//! The dependency trees of a text, as the `parse` and `triples` examples
//! read them from one analysis: every word with its head and its
//! relation.

use std::error::Error;
use std::ops::Range;

use turbo_client::proto::result::analysis_service_client::AnalysisServiceClient;
use turbo_client::proto::result::analyze_progressive_event::Event;
use turbo_client::proto::result::typed_annotation::Value;
use turbo_client::proto::result::{
    AnalyzePipelineRequest, CapabilitiesRequest, OffsetMode, TypedAnnotation, TypedDocumentResult, TypedResultOptions,
};

use crate::Settings;
use crate::book::MAX_MESSAGE;
use crate::lines::text_of;

/// The steps, in the order they run. Only the last one needs the model.
pub const STEPS: [&str; 3] = ["turbo-sentdetect:rules", "turbo-tokenize:uax29-untyped", "turbo-tagger:dependencies"];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Word {
    /// Its bytes in the text.
    pub place: Range<usize>,
    /// Its head, by its number in the text from 0; none for the root of a sentence.
    pub head: Option<usize>,
    pub relation: String,
}

/// A text with its words, and the words of each sentence by their numbers.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Trees {
    pub text: String,
    pub words: Vec<Word>,
    pub sentences: Vec<Range<usize>>,
}

impl Trees {
    /// Word `i` as the text writes it.
    pub fn written(&self, i: usize) -> &str {
        &self.text[self.words[i].place.clone()]
    }

    /// The words from `i` up to the root: `i`, its head, the head of that, and so on.
    pub fn up(&self, i: usize) -> impl Iterator<Item = usize> {
        std::iter::successors(Some(i), |&at| self.words[at].head).take(self.words.len())
    }

    /// The phrase of word `top`: the text from the first to the last of
    /// the words that lead up to it, with `…` where a word does not. The
    /// preposition that it opens with is left out.
    pub fn phrase(&self, top: usize) -> String {
        let opens = |i: usize| i < top && self.words[i].head == Some(top) && self.words[i].relation == "case";
        let its = (0..self.words.len()).filter(|&i| self.up(i).any(|at| at == top) && !opens(i));
        let mut out = String::new();
        let mut last: Option<usize> = None;
        for i in its {
            let place = &self.words[i].place;
            match last {
                Some(last) if last + 1 == i => out.push_str(&self.text[self.words[last].place.end..place.end]),
                Some(_) => out.push_str(&format!(" … {}", self.written(i))),
                None => out.push_str(self.written(i)),
            }
            last = Some(i);
        }
        out.split_whitespace().collect::<Vec<_>>().join(" ")
    }
}

/// Sends the block's text to a model that parses: the one its settings
/// name, or the first that the server has.
pub async fn trees_of(settings: &Settings) -> Result<Trees, Box<dyn Error>> {
    let text = text_of(settings)?;
    let server = settings.server();
    let mut client = AnalysisServiceClient::connect(server.clone()).await?.max_decoding_message_size(MAX_MESSAGE);
    let model = match settings.one("model") {
        Some(model) => model.to_owned(),
        None => {
            let served = client.capabilities(CapabilitiesRequest::default()).await?.into_inner();
            let parses = |steps: &[String]| steps.iter().any(|step| step == STEPS[2]);
            let model = served.bundles.into_iter().find(|bundle| parses(&bundle.head_steps));
            model.ok_or_else(|| format!("no model of the server at {server} parses: load one that does"))?.name
        }
    };
    let request = AnalyzePipelineRequest {
        doc_id: "lesson".into(),
        text,
        steps: STEPS.map(String::from).to_vec(),
        model,
        typed_result: Some(TypedResultOptions { offsets: OffsetMode::Utf8 as i32, ..Default::default() }),
        ..Default::default()
    };
    let mut stream = client.analyze_document_progressive(request).await?.into_inner();
    let mut complete = None;
    while let Some(event) = stream.message().await? {
        if let Some(Event::Complete(answer)) = event.event {
            complete = Some(answer);
        }
    }
    let answer = complete.ok_or("the stream ended without its final answer")?;
    Ok(read(&answer.typed.ok_or("the answer has no typed result")?)?)
}

/// The trees of an answer. The words, the sentences and the
/// dependencies are a layer each.
pub fn read(typed: &TypedDocumentResult) -> Result<Trees, String> {
    let layer = |id: &str| {
        let layer = typed.layers.iter().find(|layer| layer.id == id);
        layer.map(|layer| &layer.annotations).ok_or_else(|| format!("the answer has no {id} layer"))
    };
    let place = |a: &TypedAnnotation| -> Result<Range<usize>, String> {
        let bytes = a.spans.first().zip(a.spans.last()).map(|(first, last)| first.start as usize..last.end as usize);
        let bytes = bytes.ok_or("an annotation has no place in the text")?;
        typed.raw_text.get(bytes.clone()).map(|_| bytes).ok_or_else(|| "an annotation is not in the text".into())
    };
    let mut words = Vec::new();
    for token in layer("turbo:tokens")? {
        words.push(Word { place: place(token)?, head: None, relation: String::new() });
    }
    let count = words.len();
    for annotation in layer("turbo:dependencies")? {
        let Some(Value::Dependency(arc)) = &annotation.value else { continue };
        let head = arc.head_index.map(|head| head as usize);
        let word = words.get_mut(arc.target_index as usize).filter(|_| head.is_none_or(|head| head < count));
        let word = word.ok_or("an arc joins words that the text does not have")?;
        (word.head, word.relation) = (head, arc.relation.clone());
    }
    if words.iter().any(|word| word.relation.is_empty()) {
        return Err("the answer has a word without a relation".into());
    }
    let mut sentences = Vec::new();
    for sentence in layer("turbo:sentences")? {
        let its = place(sentence)?;
        let from = words.partition_point(|word| word.place.start < its.start);
        let to = words.partition_point(|word| word.place.start < its.end);
        if from < to {
            sentences.push(from..to);
        }
    }
    Ok(Trees { text: typed.raw_text.clone(), words, sentences })
}
