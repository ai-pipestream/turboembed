//! The run block `stems` as a program: a text and a search, each through
//! `AnalyzeQuery` in the same language. It prints what the search finds
//! in the text as it is written and by its stem, then the stems of the
//! text, each with the words that have it.

use turbo_client::proto::result::analysis_service_client::AnalysisServiceClient;
use turbo_client::proto::result::{
    AnalyzeQueryRequest, AnalyzeQueryResponse, QueryFieldProfileProto, QueryOrdinalTermProto, QueryTermFormProto,
};
use turbo_manual_examples::lines::{columns, count, text_of};
use turbo_manual_examples::{Answer, Settings, finish};

/// The block's settings, as `manual/blocks.md` lists them.
pub const SETTINGS: [&str; 3] = ["language", "query", "text+"];

/// The languages that the server has both a stemmer and a list of
/// stopwords for. With no list of its own, a language gets the English one.
pub const LANGUAGES: [&str; 10] = ["en", "da", "nl", "fi", "fr", "de", "it", "pt", "ru", "es"];

/// A word of a text, as the server reads it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Word {
    pub written: String,
    /// The word in lower case, for some languages without its accents.
    pub folded: String,
    pub stem: String,
    pub stopword: bool,
}

#[tokio::main]
async fn main() {
    finish(run(&Settings::from_args()).await)
}

pub async fn run(settings: &Settings) -> Answer {
    settings.only(&SETTINGS)?;
    let text = text_of(settings)?;
    let query = settings.one("query").ok_or("the block has no query: give --query 'word'")?;
    let language = settings.one("language").unwrap_or(LANGUAGES[0]);
    if !LANGUAGES.contains(&language) {
        return Err(format!("--language is {language}, and it must be one of {}", LANGUAGES.join(", ")).into());
    }
    let server = settings.server();
    let (text, search) = (words(&server, &text, language).await?, words(&server, query, language).await?);
    Ok(printed(query, &text, &search))
}

/// The words of `text`, each with its stem. The text and the search both
/// go through this function, so both get the rules of the same language.
pub async fn words(server: &str, text: &str, language: &str) -> Result<Vec<Word>, Box<dyn std::error::Error>> {
    let field = |field: &str, form: QueryTermFormProto| QueryFieldProfileProto {
        field: field.into(),
        language: language.into(),
        term_form: form as i32,
        ..Default::default()
    };
    let request = AnalyzeQueryRequest {
        query: text.into(),
        field_profiles: vec![
            field("folded", QueryTermFormProto::QueryTermFormFolded),
            field("stem", QueryTermFormProto::QueryTermFormStem),
        ],
        ..Default::default()
    };
    let mut client = AnalysisServiceClient::connect(server.to_owned()).await?;
    Ok(read(&client.analyze_query(request).await?.into_inner())?)
}

/// The words of an answer: its two fields have the same words, by their
/// number in the text.
pub fn read(answer: &AnalyzeQueryResponse) -> Result<Vec<Word>, String> {
    let field = |name: &str| {
        let field = answer.fields.iter().find(|field| field.field == name);
        field.map(|field| &field.bm25_terms).ok_or_else(|| format!("the answer has no field {name}"))
    };
    let folded = field("folded")?;
    let word = |term: &QueryOrdinalTermProto| {
        let same = folded.iter().find(|other| other.ordinal == term.ordinal);
        let same = same.ok_or_else(|| format!("word {} has a stem and no folded form", term.ordinal))?;
        let (written, folded) = (term.surface.clone(), same.term.clone());
        Ok(Word { written, folded, stem: term.term.clone(), stopword: term.is_stopword })
    };
    field("stem")?.iter().map(word).collect()
}

/// The stems of the words that are not stopwords, each with its words:
/// the stem with the most words first.
pub fn stems(words: &[Word]) -> Vec<(&str, Vec<&Word>)> {
    let mut stems: Vec<(&str, Vec<&Word>)> = Vec::new();
    for word in words.iter().filter(|word| !word.stopword) {
        match stems.iter_mut().find(|(stem, _)| *stem == word.stem) {
            Some((_, words)) => words.push(word),
            None => stems.push((&word.stem, vec![word])),
        }
    }
    stems.sort_by_key(|(_, words)| std::cmp::Reverse(words.len()));
    stems
}

/// `days ×2, day`: the different words, whatever their capitals, each
/// with how often it is there.
fn listed(words: &[&Word]) -> String {
    let mut counts: Vec<(String, &str, usize)> = Vec::new();
    for Word { written, .. } in words {
        let small = written.to_lowercase();
        match counts.iter_mut().find(|(same, ..)| *same == small) {
            Some((_, shown, n)) => {
                *n += 1;
                // Small letters stand for the word where the text has both.
                if *written == small {
                    *shown = written;
                }
            }
            None => counts.push((small, written, 1)),
        }
    }
    let one = |(_, word, n): &(String, &str, usize)| if *n > 1 { format!("{word} ×{n}") } else { (*word).to_owned() };
    counts.iter().map(one).collect::<Vec<_>>().join(", ")
}

/// The printout: the counts, what the search finds in the text, and a
/// line for each stem.
pub fn printed(query: &str, text: &[Word], search: &[Word]) -> String {
    let stems = stems(text);
    let stopwords = text.iter().filter(|word| word.stopword).count();
    let looked: Vec<&str> = search.iter().filter(|word| !word.stopword).map(|word| word.stem.as_str()).collect();
    let whole = |word: &&Word| search.iter().any(|other| other.folded == word.folded);
    let same = |word: &&Word| !word.stopword && looked.contains(&word.stem.as_str());
    let found = |words: Vec<&Word>| if words.is_empty() { "nothing".to_owned() } else { listed(&words) };
    let by_stem = match (search.is_empty(), looked.is_empty()) {
        (true, _) => "nothing, because the search has no words".to_owned(),
        (_, true) => "nothing, because every word of the search is a stopword".to_owned(),
        _ => found(text.iter().filter(same).collect()),
    };
    let others = count(text.len() - stopwords, "other");
    let sizes = [(text.len(), "word"), (stopwords, "stopword"), (stems.len(), "stem")].map(|(n, noun)| count(n, noun));
    let mut out = format!("{}: {}, and {others} with {}\n\n", sizes[0], sizes[1], sizes[2]);
    out.push_str(&format!("search for \"{query}\"\n"));
    out.push_str(&format!("  as it is written: {}\n", found(text.iter().filter(whole).collect())));
    out.push_str(&format!("  by its stem: {by_stem}\n\n"));
    let mut rows = vec![vec!["stem".to_owned(), "words".to_owned()]];
    rows.extend(stems.iter().map(|(stem, words)| vec![(*stem).to_owned(), listed(words)]));
    out.push_str(&columns(&rows));
    out
}
