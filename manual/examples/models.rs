//! The run block `models` as a program: the models the block names, as
//! the server's catalog lists them and as the server serves them, what
//! the server finds in the sample with no model, and what each named
//! model that is served finds in it. It reads and changes nothing: it
//! records no agreement, installs nothing, loads nothing and unloads
//! nothing.

use std::collections::{BTreeSet, HashSet};

use turbo_analysis_layers::PLACE_SCORE;
use turbo_client::proto::grpc_inference_service_client::GrpcInferenceServiceClient;
use turbo_client::proto::model_infer_request::InferInputTensor;
use turbo_client::proto::result::analysis_service_client::AnalysisServiceClient;
use turbo_client::proto::result::analyze_progressive_event::Event;
use turbo_client::proto::result::typed_annotation::Value;
use turbo_client::proto::result::{
    AnalyzePipelineRequest, CapabilitiesRequest, DocumentGraphResponse, LayerWireStatus, OffsetMode, TypedAnnotation,
    TypedResultOptions,
};
use turbo_client::proto::training::turbo_catalog_service_client::TurboCatalogServiceClient;
use turbo_client::proto::training::{CatalogEntry, ListModelCatalogRequest};
use turbo_client::proto::{InferTensorContents, ModelInferRequest, ModelInferResponse};
use turbo_manual_examples::{Answer, Settings, finish};

/// The block's settings, sorted as the manual reads its row of blocks.
pub const SETTINGS: [&str; 3] = ["model+", "question", "text"];

/// The block's settings and `--user NAME`: the page's bridge names the
/// user itself, a program names it here or names none.
pub const TAKES: [&str; 4] = ["model+", "question", "text", "user"];

/// The steps that need no model, for what the server finds by itself.
pub const BUILT_IN: [&str; 5] = [
    "turbo-structure:blocks",
    "turbo-sentdetect:rules",
    "turbo-tokenize:uax29-untyped",
    "turbo-geo:names",
    "turbo-namefind:rule-entities",
];

/// gRPC's UNIMPLEMENTED, a server's answer when it has no catalog.
const UNIMPLEMENTED: i32 = 12;

/// What a server without a catalog leaves the program to say.
pub const NO_CATALOG: &str =
    "This server has no model catalog: start it with --catalog-dir, as the lesson \"Loading models\" shows.";

/// The embeddings result for a question whose vector is all zeros.
const NO_WORD_KNOWN: &str = "The model found no word that it knows in the question, so every score is 0.";

/// What a tree the program cannot draw is introduced with.
pub const NOT_A_TREE: &str = "The model's answer for this sentence is not a tree.";

/// The table's headings, in the order the columns are printed.
pub const HEADINGS: [&str; 7] =
    ["model", "size", "files", "its own licence", "asks you to agree to", "installed", "loaded"];

/// Which columns are right-aligned: the numbers, size and files.
pub const RIGHT: [bool; 7] = [false, true, true, false, false, false, false];

/// Reads a model's answer into its printed lines, under its served name.
type Reading = fn(&str, &DocumentGraphResponse) -> Result<String, String>;

/// Each kind of a `model` setting with its step and the reading of the
/// answer; embeddings have neither, `ModelInfer` answers them.
const KINDS: [(&str, Option<(&str, Reading)>); 4] = [
    ("embeddings", None),
    ("pos", Some(("turbo-tagger:pos", tagged))),
    ("dependencies", Some(("turbo-tagger:dependencies", tree))),
    ("lemmas", Some(("turbo-tagger:lemmas", lemmas))),
];

/// A `model` setting: catalog id, served name and kind. The sentence
/// after the kind is the card's; the program does not print it.
#[derive(Clone, Debug)]
pub struct Named {
    pub id: String,
    pub name: String,
    pub step: Option<(&'static str, Reading)>,
}

#[tokio::main]
async fn main() {
    finish(run(&Settings::from_args()).await)
}

pub async fn run(settings: &Settings) -> Answer {
    // Settings the program cannot read are refused before any call.
    settings.only(&TAKES)?;
    let Some(text) = settings.one("text") else {
        return Err("The block has no sample: give --text 'sentences'.".into());
    };
    let models = models_of(settings)?;
    let question = settings.one("question");
    if question.is_none() && models.iter().any(|m| m.step.is_none()) {
        return Err("The block has no question for its embeddings model: give --question 'sentence'.".into());
    }
    let user = settings.one("user").map(str::trim).unwrap_or_default();
    let server = settings.server();

    let mut catalog = TurboCatalogServiceClient::connect(server.clone()).await?;
    let request = ListModelCatalogRequest { user: user.to_owned(), ..Default::default() };
    let entries = match catalog.list_model_catalog(request).await {
        Ok(answer) => answer.into_inner().entries,
        Err(status) if i32::from(status.code()) == UNIMPLEMENTED => return Err(NO_CATALOG.into()),
        Err(status) => return Err(status.into()),
    };
    let mut analysis = AnalysisServiceClient::connect(server.clone()).await?;
    let capabilities = analysis.capabilities(CapabilitiesRequest::default()).await?.into_inner();
    let served: HashSet<String> = capabilities.bundles.into_iter().map(|b| b.name).collect();

    let found = analyzed(&server, request_of(text, "", &BUILT_IN)).await?;
    let mut out = printed(&models, &entries, &served, !user.is_empty());
    out.push_str("\nWith no model, the server finds in the sample:\n\n");
    out.push_str(&found_rows(&found)?);

    let tried = |m: &&Named| served.contains(&m.name) && entries.iter().any(|e| e.id == m.id);
    for model in models.iter().filter(tried) {
        let name = &model.name;
        let said = match model.step {
            None => {
                let question = question.unwrap_or_default();
                let sentences = sentences(&found)?;
                let answer = inferred(&server, name, question, &sentences).await;
                answer.and_then(|a| Ok(closest(name, question, &a, sentences.len())?))
            }
            Some((step, reading)) => {
                let steps = [BUILT_IN[0], BUILT_IN[1], BUILT_IN[2], step];
                let answer = analyzed(&server, request_of(text, name, &steps)).await;
                answer.and_then(|a| Ok(reading(name, &a)?))
            }
        };
        out.push('\n');
        out.push_str(&said.map_err(|why| format!("trying {name} on the sample: {why}"))?);
    }
    Ok(out)
}

/// A `model` value, `ID[=NAME] KIND [SENTENCE]`.
pub fn model_of(value: &str) -> Result<Named, String> {
    let mut words = value.split_whitespace();
    let first = words.next().unwrap_or_default();
    let (id, name) = first.split_once('=').unwrap_or((first, ""));
    if id.is_empty() {
        return Err(format!("--model {value} names no catalog id: it starts ID or ID=NAME."));
    }
    let Some(kind) = words.next() else {
        return Err(format!(
            "--model {value} has no kind: write embeddings, pos, dependencies or lemmas after the id."
        ));
    };
    let Some(&(_, step)) = KINDS.iter().find(|(k, _)| *k == kind) else {
        return Err(format!("--model {value} has the kind {kind}: a kind is embeddings, pos, dependencies or lemmas."));
    };
    let name = if name.is_empty() { id } else { name };
    Ok(Named { id: id.to_owned(), name: name.to_owned(), step })
}

/// The `model` settings, in order. None at all, one that cannot be read
/// and an id given twice are refused.
pub fn models_of(settings: &Settings) -> Result<Vec<Named>, String> {
    let values = settings.all("model");
    if values.is_empty() {
        return Err("The block names no model: give --model 'ID KIND' for each model.".into());
    }
    let mut models: Vec<Named> = Vec::new();
    for value in values {
        let model = model_of(value)?;
        if models.iter().any(|seen| seen.id == model.id) {
            return Err(format!("{} is named twice: name each model once.", model.id));
        }
        models.push(model);
    }
    Ok(models)
}

/// The request for `steps` on `text`, the model left empty when no step
/// needs one, with the typed answer in UTF-8 offsets on the text as sent.
pub fn request_of(text: &str, model: &str, steps: &[&str]) -> AnalyzePipelineRequest {
    AnalyzePipelineRequest {
        doc_id: "lesson".into(),
        text: text.to_owned(),
        model: model.to_owned(),
        steps: steps.iter().map(|s| (*s).to_owned()).collect(),
        typed_result: Some(TypedResultOptions { view: 0, offsets: OffsetMode::Utf8 as i32, ..Default::default() }),
        ..Default::default()
    }
}

/// The final answer of `AnalyzeDocumentProgressive` for `request`.
pub async fn analyzed(
    server: &str,
    request: AnalyzePipelineRequest,
) -> Result<DocumentGraphResponse, Box<dyn std::error::Error>> {
    let mut client = AnalysisServiceClient::connect(server.to_owned()).await?;
    let mut stream = client.analyze_document_progressive(request).await?.into_inner();
    let mut complete = None;
    while let Some(event) = stream.message().await? {
        if let Some(Event::Complete(answer)) = event.event {
            complete = Some(answer);
        }
    }
    Ok(complete.ok_or("the stream ended without its final answer")?)
}

/// `ModelInfer` with the question and then the sentences, in one call.
async fn inferred(
    server: &str,
    model: &str,
    question: &str,
    sentences: &[String],
) -> Result<ModelInferResponse, Box<dyn std::error::Error>> {
    let texts: Vec<Vec<u8>> =
        std::iter::once(question).chain(sentences.iter().map(String::as_str)).map(|t| t.as_bytes().to_vec()).collect();
    let request = ModelInferRequest {
        model_name: model.to_owned(),
        inputs: vec![InferInputTensor {
            name: "texts".into(),
            datatype: "BYTES".into(),
            shape: vec![texts.len() as i64],
            contents: Some(InferTensorContents { bytes_contents: texts, ..Default::default() }),
            ..Default::default()
        }],
        ..Default::default()
    };
    let mut client = GrpcInferenceServiceClient::connect(server.to_owned()).await?;
    Ok(client.model_infer(request).await?.into_inner())
}

/// The annotations of layer `id`, of every instance of it; nothing when a
/// step that found nothing sent no layer. A layer the server did not
/// finish is an error, not an empty one.
fn layer<'a>(answer: &'a DocumentGraphResponse, id: &str) -> Result<Vec<&'a TypedAnnotation>, String> {
    let typed = answer.typed.as_ref().ok_or("the answer has no typed projection")?;
    let found: Vec<_> = typed.layers.iter().filter(|l| l.id == id).collect();
    if found.iter().any(|l| l.status != LayerWireStatus::Ok as i32) {
        return Err(format!("the server did not finish the layer {id}"));
    }
    Ok(found.into_iter().flat_map(|l| &l.annotations).collect())
}

/// The bytes of the text sent that an annotation covers, from its first
/// span's start to its last span's end.
fn span(a: &TypedAnnotation) -> Result<(u32, u32), String> {
    match (a.spans.first(), a.spans.last()) {
        (Some(first), Some(last)) => Ok((first.start, last.end)),
        _ => Err("an annotation of the answer has no span".into()),
    }
}

fn written(answer: &DocumentGraphResponse, (start, end): (u32, u32)) -> Result<&str, String> {
    let text = answer.source_text.get(start as usize..end as usize);
    text.ok_or_else(|| format!("the answer marks bytes {start}..{end}, which are not in the text"))
}

/// The sample's sentences, the bytes of each `turbo:sentences` annotation.
pub fn sentences(answer: &DocumentGraphResponse) -> Result<Vec<String>, String> {
    layer(answer, "turbo:sentences")?.into_iter().map(|a| Ok(written(answer, span(a)?)?.to_owned())).collect()
}

/// The four rows of what the server finds with no model: the sentences,
/// the places its list of cities knows, the dates and the money.
pub fn found_rows(answer: &DocumentGraphResponse) -> Result<String, String> {
    let count = layer(answer, "turbo:sentences")?.len();

    // A place is in two layers, the list of cities' and the merged one.
    // The list's step reports names that it doubts too, with a lower score.
    let mut places = BTreeSet::new();
    for a in layer(answer, "turbo:entities")? {
        let sure = a.probability.is_none_or(|score| score >= PLACE_SCORE);
        if sure && matches!(&a.value, Some(Value::Entity(e)) if e.tagset == "turbo-geo:names" && e.kind == "location") {
            places.insert(span(a)?);
        }
    }
    let places = places.into_iter().map(|p| Ok(written(answer, p)?.to_owned())).collect::<Result<_, String>>()?;

    // A range of days is a date too; a length of time or a repeating
    // time is not.
    let mut dates = Vec::new();
    for a in layer(answer, "turbo:times")? {
        let Some(Value::Time(t)) = &a.value else { return Err("turbo:times holds something else".into()) };
        if ["date", "daterange", "datetime", "datetimerange"].contains(&t.kind.as_str()) {
            let day = if t.timex.is_empty() { "no day of the calendar" } else { &t.timex };
            dates.push(format!("{} ({day})", written(answer, span(a)?)?));
        }
    }

    let mut money = Vec::new();
    for a in layer(answer, "turbo:money")? {
        let Some(Value::Money(m)) = &a.value else { return Err("turbo:money holds something else".into()) };
        money.push(format!("{} ({} {})", written(answer, span(a)?)?, grouped(&m.plain_amount), m.currency));
    }

    let or_none = |items: Vec<String>| {
        if items.is_empty() { "none in this sample".to_owned() } else { items.join(", ") }
    };
    let count = if count == 0 { "none in this sample".to_owned() } else { grouped(&count.to_string()) };
    let rows =
        [("sentences", count), ("places", or_none(places)), ("dates", or_none(dates)), ("money", or_none(money))];
    Ok(rows.map(|(label, found)| format!("{label:<9}  {found}\n")).concat())
}

/// The embeddings result: the sentence whose vector is closest to the
/// question's, and the cosine of the question to each sentence. The
/// answer's first vector is the question's.
pub fn closest(name: &str, question: &str, answer: &ModelInferResponse, sentences: usize) -> Result<String, String> {
    let (width, numbers) = numbers(answer, sentences + 1)?;
    let vectors: Vec<&[f32]> = numbers.chunks(width).collect();
    let cosines: Vec<f64> = vectors[1..].iter().map(|v| cosine(vectors[0], v)).collect();
    let three = |c: f64| format!("{c:.3}").replace("-0.000", "0.000");
    let best = three(cosines.iter().copied().fold(f64::NEG_INFINITY, f64::max));
    let rows: Vec<Vec<String>> = (1..).zip(&cosines).map(|(i, &c)| vec![i.to_string(), three(c)]).collect();
    // Scores that print the same are a tie.
    let nearest: Vec<&str> = rows.iter().filter(|r| r[1] == best).map(|r| r[0].as_str()).collect();
    let said = match nearest.as_slice() {
        [] => return Err("the answer's vectors give no score".into()),
        _ if vectors[0].iter().all(|&x| x == 0.0) => NO_WORD_KNOWN.to_owned(),
        [one] => format!("\"{question}\" is closest to sentence {one}."),
        [rest @ .., last] => format!("\"{question}\" is closest to sentences {} and {last}.", rest.join(", ")),
    };
    let heading = ["sentence", "cosine similarity"].map(str::to_owned);
    Ok(format!("{name}: {said}\n\n{}", table(&heading, &rows, &[false, true])))
}

/// The cosine of two vectors, in f64; 0 when one of them is all zeros.
fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot = |x: &[f32], y: &[f32]| x.iter().zip(y).map(|(x, y)| f64::from(*x) * f64::from(*y)).sum::<f64>();
    let lengths = (dot(a, a) * dot(b, b)).sqrt();
    if lengths == 0.0 { 0.0 } else { dot(a, b) / lengths }
}

/// The width of the answer's vectors and their numbers in one row, from
/// its one output, `vectors`, of shape [texts, width] as FP32.
pub fn numbers(answer: &ModelInferResponse, texts: usize) -> Result<(usize, Vec<f32>), String> {
    let output = match answer.outputs.as_slice() {
        [output] if output.name == "vectors" && output.datatype == "FP32" => output,
        _ => return Err("the answer does not hold one output, `vectors`, of FP32".into()),
    };
    let width = match output.shape[..] {
        [rows, width] if usize::try_from(rows) == Ok(texts) => usize::try_from(width).unwrap_or(0),
        _ => return Err(format!("the answer does not hold one vector for each of {texts} texts")),
    };
    let numbers: Vec<f32> = match answer.raw_output_contents.first().filter(|raw| !raw.is_empty()) {
        Some(raw) if raw.len().is_multiple_of(4) => raw.as_chunks().0.iter().map(|b| f32::from_le_bytes(*b)).collect(),
        Some(_) => return Err("the answer's numbers end in the middle of one".into()),
        None => output.contents.as_ref().map(|c| c.fp32_contents.clone()).unwrap_or_default(),
    };
    if width == 0 || Some(numbers.len()) != texts.checked_mul(width) {
        return Err(format!("the answer holds {} numbers for {texts} vectors of {width}", numbers.len()));
    }
    Ok((width, numbers))
}

/// A word: its bytes in the text, and the word.
type Word<'a> = ((u32, u32), &'a str);

/// The words of the text, in order: a model's `targetIndex` and
/// `headIndex` count them from 0.
fn words(answer: &DocumentGraphResponse) -> Result<Vec<Word<'_>>, String> {
    let tokens = layer(answer, "turbo:tokens")?.into_iter();
    tokens.map(|a| span(a).and_then(|at| Ok((at, written(answer, at)?)))).collect()
}

/// How many of the words are the first sentence's.
fn first_sentence(answer: &DocumentGraphResponse, words: &[Word]) -> Result<usize, String> {
    let (_, end) = span(layer(answer, "turbo:sentences")?.first().ok_or("the sample has no sentence")?)?;
    Ok(words.iter().take_while(|((start, _), _)| *start < end).count())
}

/// A model step's layer: missing, it is an error.
fn model_layer<'a>(answer: &'a DocumentGraphResponse, id: &str) -> Result<Vec<&'a TypedAnnotation>, String> {
    let found = layer(answer, id)?;
    if found.is_empty() && !layer(answer, "turbo:tokens")?.is_empty() {
        return Err(format!("the answer has no layer {id}"));
    }
    Ok(found)
}

/// The part of speech result: each word of the first sentence with the
/// model's tag after it.
pub fn tagged(name: &str, answer: &DocumentGraphResponse) -> Result<String, String> {
    let words = words(answer)?;
    let mut tags = vec!["-"; words.len()];
    for a in model_layer(answer, "turbo:pos")? {
        let Some(Value::PosTag(p)) = &a.value else { return Err("turbo:pos holds something else".into()) };
        *tags.get_mut(p.target_index as usize).ok_or("turbo:pos names a word that is not there")? = &p.tag;
    }
    let first = first_sentence(answer, &words)?;
    let line: Vec<String> = words.iter().zip(&tags).take(first).map(|((_, w), tag)| format!("{w} {tag}")).collect();
    Ok(format!("{name}: the first sentence, with the model's tag after each word.\n\n{}\n", line.join(", ")))
}

/// The lemma result: the words of the whole sample that differ from
/// their lemma when both are in lower case.
pub fn lemmas(name: &str, answer: &DocumentGraphResponse) -> Result<String, String> {
    let words = words(answer)?;
    let mut of: Vec<Option<&str>> = vec![None; words.len()];
    for a in model_layer(answer, "turbo:lemmas")? {
        let Some(Value::Lemma(l)) = &a.value else { return Err("turbo:lemmas holds something else".into()) };
        *of.get_mut(l.target_index as usize).ok_or("turbo:lemmas names a word that is not there")? = Some(&l.lemma);
    }
    let rows: Vec<Vec<String>> = words
        .iter()
        .zip(of)
        .filter_map(|((_, word), lemma)| {
            let lemma = lemma?;
            (word.to_lowercase() != lemma.to_lowercase()).then(|| vec![(*word).to_owned(), lemma.to_owned()])
        })
        .collect();
    let all = grouped(&words.len().to_string());
    if rows.is_empty() {
        return Ok(format!("{name}: all {all} words are in their dictionary form.\n"));
    }
    let are = if rows.len() == 1 { "is not in its" } else { "are not in their" };
    let said = format!("{name}: {} of {all} words {are} dictionary form.\n\n", grouped(&rows.len().to_string()));
    Ok(said + &table(&["word", "lemma"].map(str::to_owned), &rows, &[false, false]))
}

/// The dependency result: the first sentence as a tree, each word under
/// the word it depends on; or, when the model's heads do not make one
/// tree, the words with their heads and labels.
pub fn tree(name: &str, answer: &DocumentGraphResponse) -> Result<String, String> {
    let words = words(answer)?;
    // For each word: its head and its label, when the model gave them.
    let mut of: Vec<Option<(Option<usize>, &str)>> = vec![None; words.len()];
    for a in model_layer(answer, "turbo:dependencies")? {
        let Some(Value::Dependency(d)) = &a.value else { return Err("turbo:dependencies holds something else".into()) };
        let slot = of.get_mut(d.target_index as usize).ok_or("turbo:dependencies names a word that is not there")?;
        *slot = Some((d.head_index.map(|h| h as usize), &d.relation));
    }
    let first = first_sentence(answer, &words)?;
    let said = format!("{name}: the first sentence as a tree, each word under the word it depends on.\n\n");
    if let Some(drawn) = drawn(&words[..first], &of[..first]) {
        return Ok(said + &drawn);
    }
    let rows: Vec<Vec<String>> = (0..first)
        .map(|i| {
            let (head, label) = of[i].unwrap_or((None, "-"));
            let head = head.and_then(|h| words.get(h)).map_or("-", |(_, w)| w);
            vec![words[i].1.to_owned(), head.to_owned(), label.to_owned()]
        })
        .collect();
    let table = table(&["word", "head", "label"].map(str::to_owned), &rows, &[false; 3]);
    Ok(format!("{said}{NOT_A_TREE}\n\n{table}"))
}

/// The tree's lines: the root first, under each word its dependents in
/// the order of the text, the labels in one column. `None` when a word
/// has no head in the sentence but the root, when there is no root or
/// more than one, or when some words only lead round in a circle.
fn drawn(words: &[Word], of: &[Option<(Option<usize>, &str)>]) -> Option<String> {
    let mut children = vec![Vec::new(); words.len()];
    let mut roots = Vec::new();
    for (i, dependency) in of.iter().enumerate() {
        match (*dependency)?.0 {
            None => roots.push(i),
            Some(head) => children.get_mut(head)?.push(i),
        }
    }
    let [root] = roots.as_slice() else { return None };
    // Depth first: (word, its branch, the indent of its dependents).
    let mut lines: Vec<(usize, String)> = Vec::new();
    let mut stack = vec![(*root, String::new(), String::new())];
    while let Some((i, branch, indent)) = stack.pop() {
        lines.push((i, format!("{branch}{}", words[i].1)));
        for (k, &child) in children[i].iter().enumerate().rev() {
            let last = k + 1 == children[i].len();
            let branch = format!("{indent}{}", if last { "└─ " } else { "├─ " });
            let under = format!("{indent}{}", if last { "   " } else { "│  " });
            stack.push((child, branch, under));
        }
    }
    if lines.len() != words.len() {
        return None;
    }
    let width = lines.iter().map(|(_, l)| l.chars().count()).max().unwrap_or(0) + 2;
    lines.into_iter().map(|(i, line)| Some(format!("{line:<width$}{}\n", of[i]?.1))).collect()
}

/// A size as the page prints it: bytes under 1,024, then KiB and MiB to
/// one decimal and GiB to two, a half rounded up.
pub fn size(bytes: u64) -> String {
    let (unit, shift, places) = match bytes {
        n if n < 1 << 10 => return format!("{n} B"),
        n if n < 1 << 20 => ("KiB", 10, 1),
        n if n < 1 << 30 => ("MiB", 20, 1),
        _ => ("GiB", 30, 2),
    };
    let scale: u128 = if places == 1 { 10 } else { 100 };
    // round(bytes * scale / 2^shift), a half up, in whole numbers.
    let scaled = (u128::from(bytes) * scale * 2 + (1u128 << shift)) >> (shift + 1);
    let (whole, part) = (scaled / scale, scaled % scale);
    format!("{whole}.{part:0width$} {unit}", width = places)
}

/// What an entry asks the reader to agree to: the licences of its
/// `terms`, or with a user of its `missing_terms`, each once in their
/// order (`A, B and C`); `nothing` when there are none.
pub fn asks(entry: &CatalogEntry, of_user: bool) -> String {
    let terms = if of_user { &entry.missing_terms } else { &entry.terms };
    let mut licences: Vec<String> = Vec::new();
    for t in terms {
        if !licences.contains(&t.licence) {
            licences.push(t.licence.clone());
        }
    }
    match licences.as_slice() {
        [] => "nothing".to_owned(),
        [one] => one.clone(),
        [rest @ .., last] => format!("{} and {last}", rest.join(", ")),
    }
}

/// A named model's row. An id the catalog lacks says so in the size
/// column, with dashes after it.
pub fn row(id: &str, entry: Option<&CatalogEntry>, of_user: bool, loaded: bool) -> Vec<String> {
    let Some(e) = entry else {
        let mut row = vec![id.to_owned(), "not in the catalog".to_owned()];
        row.extend(std::iter::repeat_n("-".to_owned(), 5));
        return row;
    };
    vec![
        id.to_owned(),
        size(e.total_bytes),
        e.files.len().to_string(),
        e.licence.clone(),
        asks(e, of_user),
        if e.installed { "yes" } else { "no" }.to_owned(),
        if loaded { "yes" } else { "no" }.to_owned(),
    ]
}

/// The summary line: the catalog's size, how many of the named ids it
/// has, their bytes, how many are installed, and how many it lacks.
pub fn summary(ids: &[String], entries: &[CatalogEntry]) -> String {
    let found: Vec<&CatalogEntry> = ids.iter().filter_map(|id| entries.iter().find(|e| &e.id == id)).collect();
    let mut out = format!("The catalog has {} entries.", grouped(&entries.len().to_string()));
    if found.is_empty() {
        out.push_str(" None of them is named here.");
    } else {
        let bytes: u64 = found.iter().map(|e| e.total_bytes).sum();
        let installed = found.iter().filter(|e| e.installed).count();
        let installed = match installed {
            0 => "none installed".to_owned(),
            k if k == found.len() => "all installed".to_owned(),
            k => format!("{k} installed"),
        };
        let named = if found.len() == 1 { "1 of them is".to_owned() } else { format!("{} of them are", found.len()) };
        out.push_str(&format!(" {named} named here: {}, {installed}.", size(bytes)));
    }
    let missing = ids.len() - found.len();
    if missing > 0 {
        let ids = if missing == 1 { "id named here is" } else { "ids named here are" };
        out.push_str(&format!(" {missing} {ids} not in the catalog."));
    }
    out.push('\n');
    out
}

/// The first part of the printout: the summary line and the table.
pub fn printed(models: &[Named], entries: &[CatalogEntry], served: &HashSet<String>, of_user: bool) -> String {
    let ids: Vec<String> = models.iter().map(|m| m.id.clone()).collect();
    let rows: Vec<Vec<String>> = models
        .iter()
        .map(|m| row(&m.id, entries.iter().find(|e| e.id == m.id), of_user, served.contains(&m.name)))
        .collect();
    format!("{}\n{}", summary(&ids, entries), table(&HEADINGS.map(str::to_owned), &rows, &RIGHT))
}

/// Rows under their headings, each column as wide as its widest cell in
/// characters, two spaces apart, right-aligned where `right` says so.
pub fn table(heading: &[String], rows: &[Vec<String>], right: &[bool]) -> String {
    let widths: Vec<usize> = (0..heading.len())
        .map(|c| rows.iter().map(|r| r[c].chars().count()).fold(heading[c].chars().count(), usize::max))
        .collect();
    let mut out = String::new();
    for row in std::iter::once(heading).chain(rows.iter().map(Vec::as_slice)) {
        let cells = row.iter().zip(&widths).zip(right);
        let cells: Vec<String> =
            cells.map(|((c, &w), &right)| if right { format!("{c:>w$}") } else { format!("{c:<w$}") }).collect();
        out.push_str(cells.join("  ").trim_end());
        out.push('\n');
    }
    out
}

/// A number with the digits before its point grouped by thousands, as
/// the page writes it: `20000` is `20,000`, `-1234.50` is `-1,234.50`.
pub fn grouped(number: &str) -> String {
    let (sign, number) = number.split_at(usize::from(number.starts_with('-')));
    let (whole, rest) = number.split_at(number.find('.').unwrap_or(number.len()));
    let mut out = sign.to_owned();
    for (i, digit) in whole.chars().enumerate() {
        if i > 0 && (whole.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(digit);
    }
    out + rest
}
