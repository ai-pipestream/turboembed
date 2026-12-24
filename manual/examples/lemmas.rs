//! The run block `lemmas` as a program: an English text through six
//! steps of `AnalyzeDocumentProgressive`, which find its words, mark the
//! stopwords, cut each word to its stem and have a model say its part of
//! speech and its lemma. It prints a line for each word that is not a
//! stopword, then the stems that several lemmas share and the lemmas
//! that have several stems.

use turbo_client::proto::result::analysis_service_client::AnalysisServiceClient;
use turbo_client::proto::result::analyze_progressive_event::Event;
use turbo_client::proto::result::typed_annotation::Value;
use turbo_client::proto::result::{
    AnalyzePipelineRequest, CapabilitiesRequest, OffsetMode, TypedAnnotation, TypedDocumentResult, TypedResultOptions,
};
use turbo_manual_examples::book::MAX_MESSAGE;
use turbo_manual_examples::lines::{columns, count, text_of};
use turbo_manual_examples::{Answer, Settings, finish};

/// The block's settings, as `manual/blocks.md` lists them.
pub const SETTINGS: [&str; 2] = ["model", "text+"];

/// The steps, in the order they run. Only the last two need the model.
pub const STEPS: [&str; 6] = [
    "turbo-sentdetect:rules",
    "turbo-tokenize:uax29-untyped",
    "turbo-stopword:bundled",
    "turbo-stem:stemmer",
    "turbo-tagger:pos",
    "turbo-tagger:lemmas",
];

/// A word of the text with everything the steps say of it.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Word {
    pub written: String,
    pub stopword: bool,
    pub stem: String,
    /// Its part of speech, by its name in Universal Dependencies.
    pub tag: String,
    pub lemma: String,
}

#[tokio::main]
async fn main() {
    finish(run(&Settings::from_args()).await)
}

pub async fn run(settings: &Settings) -> Answer {
    settings.only(&SETTINGS)?;
    let text = text_of(settings)?;
    let server = settings.server();
    let model = match settings.one("model") {
        Some(model) => model.to_owned(),
        None => tagger(&server).await?,
    };
    Ok(printed(&words(&analyzed(&server, &model, &text).await?)?))
}

/// The first model of the server that gives both parts of speech and lemmas.
async fn tagger(server: &str) -> Result<String, Box<dyn std::error::Error>> {
    let mut client = AnalysisServiceClient::connect(server.to_owned()).await?;
    let served = client.capabilities(CapabilitiesRequest::default()).await?.into_inner();
    let has = |steps: &[String]| STEPS[4..].iter().all(|step| steps.iter().any(|s| s == step));
    let model = served.bundles.into_iter().find(|bundle| has(&bundle.head_steps));
    let none =
        || format!("no model of the server at {server} gives both parts of speech and lemmas: load one that does");
    Ok(model.ok_or_else(none)?.name)
}

/// The final answer for `text`: one request runs all six steps.
pub async fn analyzed(
    server: &str,
    model: &str,
    text: &str,
) -> Result<TypedDocumentResult, Box<dyn std::error::Error>> {
    let request = AnalyzePipelineRequest {
        doc_id: "lesson".into(),
        text: text.into(),
        steps: STEPS.map(String::from).to_vec(),
        model: model.into(),
        typed_result: Some(TypedResultOptions { offsets: OffsetMode::Utf8 as i32, ..Default::default() }),
        ..Default::default()
    };
    let mut client = AnalysisServiceClient::connect(server.to_owned()).await?.max_decoding_message_size(MAX_MESSAGE);
    let mut stream = client.analyze_document_progressive(request).await?.into_inner();
    let mut complete = None;
    while let Some(event) = stream.message().await? {
        if let Some(Event::Complete(answer)) = event.event {
            complete = Some(answer);
        }
    }
    let answer = complete.ok_or("the stream ended without its final answer")?;
    Ok(answer.typed.ok_or("the answer has no typed result")?)
}

/// The words of an answer: the words, stopwords, stems, tags and lemmas
/// are a layer each, and what a layer says of a word stands at the word's
/// own place in the text.
pub fn words(typed: &TypedDocumentResult) -> Result<Vec<Word>, String> {
    let layer = |id: &str| {
        let layer = typed.layers.iter().find(|layer| layer.id == id);
        layer.map(|layer| &layer.annotations).ok_or_else(|| format!("the answer has no {id} layer"))
    };
    let place = |a: &TypedAnnotation| Some((a.spans.first()?.start, a.spans.last()?.end));
    let [tokens, stopwords, stems, tags, lemmas] =
        ["turbo:tokens", "turbo:stopwords", "turbo:stems", "turbo:pos", "turbo:lemmas"].map(layer);
    let (stopwords, stems, tags, lemmas) = (stopwords?, stems?, tags?, lemmas?);
    let mut words = Vec::new();
    for token in tokens? {
        let (start, end) = place(token).ok_or("a word has no place in the text")?;
        let said = |all: &[TypedAnnotation]| all.iter().find(|a| place(a) == Some((start, end)))?.value.clone();
        let mut word = Word {
            written: typed.raw_text.get(start as usize..end as usize).ok_or("a word is not in the text")?.to_owned(),
            stopword: matches!(said(stopwords), Some(Value::StopwordFlag(flag)) if flag.is_stopword),
            ..Default::default()
        };
        for value in [stems, tags, lemmas].into_iter().filter_map(|layer| said(layer)) {
            match value {
                Value::Stem(stem) => word.stem = stem.stem,
                Value::PosTag(tag) => word.tag = tag.tag,
                Value::Lemma(lemma) => word.lemma = lemma.lemma,
                _ => {}
            }
        }
        words.push(word);
    }
    Ok(words)
}

/// The different values of `all`, whatever their capitals, in order.
fn different<'a>(all: impl Iterator<Item = &'a str>) -> Vec<&'a str> {
    let mut out: Vec<&str> = Vec::new();
    for value in all {
        if !out.iter().any(|seen| seen.to_lowercase() == value.to_lowercase()) {
            out.push(value);
        }
    }
    out
}

/// What a word has of one kind: its stem, or its lemma.
type Of = fn(&Word) -> &str;

/// The stems whose words have several lemmas, each with those lemmas. The
/// other way round it is the lemmas that have several stems.
pub fn shared<'a>(words: &[&'a Word], one: Of, other: Of) -> Vec<(&'a str, Vec<&'a str>)> {
    let theirs = |name: &str| {
        let same = words.iter().filter(|word| one(word).to_lowercase() == name.to_lowercase());
        different(same.map(|word| other(word)))
    };
    let names = different(words.iter().map(|word| one(word)));
    names.into_iter().map(|name| (name, theirs(name))).filter(|(_, theirs)| theirs.len() > 1).collect()
}

/// The printout: the counts, a line for each word that is not a
/// stopword, then the stems with several lemmas and the lemmas with
/// several stems.
pub fn printed(words: &[Word]) -> String {
    let (stem, lemma): (Of, Of) = (|word| &word.stem, |word| &word.lemma);
    let kept: Vec<&Word> = words.iter().filter(|word| !word.stopword).collect();
    let mut out = format!(
        "{}: {}, and {} with {} and {}\n\n",
        count(words.len(), "word"),
        count(words.len() - kept.len(), "stopword"),
        count(kept.len(), "other"),
        count(different(kept.iter().map(|word| stem(word))).len(), "stem"),
        count(different(kept.iter().map(|word| lemma(word))).len(), "lemma")
    );
    let mut rows = vec![["word", "tag", "stem", "lemma"].map(str::to_owned).to_vec()];
    rows.extend(kept.iter().map(|w| [&w.written, &w.tag, &w.stem, &w.lemma].map(String::clone).to_vec()));
    out.push_str(&columns(&rows));
    let (lemmas, stems) = (shared(&kept, stem, lemma), shared(&kept, lemma, stem));
    if !(lemmas.is_empty() && stems.is_empty()) {
        out.push('\n');
    }
    for (stem, lemmas) in lemmas {
        out.push_str(&format!("the stem {stem} has {} lemmas: {}\n", lemmas.len(), lemmas.join(", ")));
    }
    for (lemma, stems) in stems {
        out.push_str(&format!("the lemma {lemma} has {} stems: {}\n", stems.len(), stems.join(", ")));
    }
    out
}
