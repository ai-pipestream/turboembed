//! Training the sentence detector: `SentenceDetectorFactory`, the events
//! of `SDEventStream`, and the model file `SentenceDetectorME.train`
//! returns as a `SentenceModel`.
//!
//! `SDEventStream` makes, for every sentence of a sample, one event per
//! end-of-sentence character the scanner finds in that sentence: the last
//! one is a split (`s`) and every earlier one is not (`n`), with the
//! features `DefaultSDContextGenerator` builds at that position of the
//! whole document. A sentence with no end character gives no event, so a
//! model never learns from a sentence that ends in a letter.

use turbo_formats::SentenceSample;
use turbo_maxent::Dictionary;
use turbo_sentdetect::context::{Limits, Lookup, SdContext, Walks};
use turbo_sentdetect::{EndOfSentence, Features, Position};
use turbo_train::{
    Event, GisModel, JavaString, ModelPackage, TrainingConfiguration, TrainingParameters, TrainingReport, gis,
    write_gis,
};

use crate::dictionary::{AbbreviationDictionary, abbreviations_then};
use crate::error::{Error, Result};
use crate::package::{DICTIONARY_SERIALIZER, FACTORY_KEY, Stamp, packaged, serializer_class_key};

/// `SentenceModel.COMPONENT_NAME`.
pub const COMPONENT_NAME: &str = "SentenceDetectorME";
/// `SentenceModel.MAXENT_MODEL_ENTRY_NAME`.
pub const MODEL_ENTRY: &str = "sent.model";
/// `SentenceModel.ABBREVIATIONS_ENTRY_NAME`.
pub use crate::dictionary::ABBREVIATIONS_ENTRY;
/// The factory class the manifest names.
pub const FACTORY: &str = "opennlp.tools.sentdetect.SentenceDetectorFactory";
/// `SentenceDetectorFactory.TOKEN_END_PROPERTY`.
pub const USE_TOKEN_END_KEY: &str = "useTokenEnd";
/// `SentenceDetectorFactory.EOS_CHARACTERS_PROPERTY`.
pub const EOS_CHARACTERS_KEY: &str = "eosCharacters";
/// `SentenceDetectorME.SPLIT`.
pub const SPLIT: &str = "s";
/// `SentenceDetectorME.NO_SPLIT`.
pub const NO_SPLIT: &str = "n";

pub use turbo_sentdetect::eos::default_eos_characters;

/// `SentenceDetectorFactory(languageCode, useTokenEnd, abbreviationDictionary,
/// eosCharacters)` as a training run uses it.
///
/// With no end characters (`null`) the factory asks the language factory
/// for the language's, and from then on holds them, so the manifest
/// always has `eosCharacters` and the context generator is
/// `DefaultSDContextGenerator` built from those characters. An empty
/// array is different: the JVM then uses the language's scanner and
/// context generator (for Thai the `SentenceContextGenerator`) but writes
/// `eosCharacters=` empty to the manifest, so the file does not say what
/// the model was trained with; this port refuses it ([`Error::EmptyEos`]).
#[derive(Debug, Clone)]
pub struct SentenceDetectorFactory {
    language: String,
    use_token_end: bool,
    abbreviations: Option<AbbreviationDictionary>,
    eos_characters: Vec<u16>,
    eos: EndOfSentence,
}

impl SentenceDetectorFactory {
    /// `eos_characters` are the `char[]`, as a string; `None` takes the
    /// language's. An empty string is refused ([`Error::EmptyEos`]), and
    /// so is a surrogate code unit: the scanner cannot match half a
    /// character ([`Error::SurrogateEos`]).
    pub fn new(
        language: &str,
        use_token_end: bool,
        abbreviations: Option<AbbreviationDictionary>,
        eos_characters: Option<&str>,
    ) -> Result<SentenceDetectorFactory> {
        if eos_characters == Some("") {
            return Err(Error::EmptyEos);
        }
        let eos_characters: Vec<u16> =
            eos_characters.unwrap_or_else(|| default_eos_characters(language)).encode_utf16().collect();
        let eos = EndOfSentence::new(&eos_characters).map_err(|e| Error::SurrogateEos(e.0))?;
        Ok(SentenceDetectorFactory { language: language.to_owned(), use_token_end, abbreviations, eos_characters, eos })
    }

    pub fn language(&self) -> &str {
        &self.language
    }

    /// `isUseTokenEnd`.
    pub fn use_token_end(&self) -> bool {
        self.use_token_end
    }

    /// `getAbbreviationDictionary`.
    pub fn abbreviations(&self) -> Option<&AbbreviationDictionary> {
        self.abbreviations.as_ref()
    }

    /// `getEOSCharacters`, as code units.
    pub fn eos_characters(&self) -> &[u16] {
        &self.eos_characters
    }

    /// `getEOSCharacters` as the manifest writes them: `String.valueOf(char[])`.
    pub fn eos_string(&self) -> String {
        String::from_utf16(&self.eos_characters).expect("no surrogate is accepted")
    }

    /// `getEndOfSentenceScanner`.
    pub fn end_of_sentence(&self) -> &EndOfSentence {
        &self.eos
    }

    /// `createManifestEntries`, with `factory` as `BaseModel` adds it and
    /// the serializer class `BaseModel.serialize` records for the
    /// dictionary, in the order they are set.
    pub fn manifest_entries(&self) -> Vec<(String, String)> {
        let mut entries = vec![
            (FACTORY_KEY.to_owned(), FACTORY.to_owned()),
            (USE_TOKEN_END_KEY.to_owned(), self.use_token_end.to_string()),
            (EOS_CHARACTERS_KEY.to_owned(), self.eos_string()),
        ];
        if self.abbreviations.is_some() {
            entries.push((serializer_class_key(ABBREVIATIONS_ENTRY), DICTIONARY_SERIALIZER.to_owned()));
        }
        entries
    }
}

/// `SDEventStream` for one factory: the end characters, the dictionary
/// and the buffers its events are built in.
pub struct SdEventStream<'f> {
    eos: &'f EndOfSentence,
    dictionary: Option<&'f Dictionary>,
    candidates: Vec<Position>,
    features: Features,
    lookup: Lookup,
}

impl<'f> SdEventStream<'f> {
    /// The stream of `factory.getSDContextGenerator()` and
    /// `factory.getEndOfSentenceScanner()`, with Unicode `White_Space`
    /// where the Java calls `StringUtil.isWhitespace`.
    pub fn new(factory: &'f SentenceDetectorFactory) -> SdEventStream<'f> {
        SdEventStream {
            eos: factory.end_of_sentence(),
            dictionary: factory.abbreviations().map(AbbreviationDictionary::lookup),
            candidates: Vec::new(),
            features: Features::new(),
            lookup: Lookup::default(),
        }
    }

    /// `createEvents(sample)`: appends the sample's events to `out`, in the
    /// order of its sentences and of the candidates within each.
    pub fn events(&mut self, sample: &SentenceSample<'_>, out: &mut Vec<Event>) {
        let document = sample.document();
        let scanned = self.eos.positions(document, &mut self.candidates);
        let context = SdContext::new(self.eos, self.dictionary, Limits::NONE);
        let mut walks = Walks::new();
        let mut last_unit = 0;
        for span in sample.sentences() {
            // The scanner runs over the sentence's text; its candidates are
            // the document's candidates inside the span, as the span is
            // on character boundaries.
            let from = self.candidates.partition_point(|p| p.byte < span.start);
            let to = self.candidates.partition_point(|p| p.byte < span.end);
            for (i, &at) in self.candidates[from..to].iter().enumerate() {
                // The context generator's memory of its whitespace
                // searches wants candidates in text order; sentences out
                // of order start it over. A candidate at the position of
                // the last one (overlapping spans) reuses the memory, whose
                // answers depend on the position alone.
                if at.unit < last_unit {
                    walks = Walks::new();
                }
                last_unit = at.unit;
                context.context(scanned, at, &mut walks, &mut self.features, &mut self.lookup);
                let outcome = if i + 1 == to - from { SPLIT } else { NO_SPLIT };
                out.push(Event::new(outcome, java_strings(&self.features)));
            }
        }
    }
}

/// The features as the predicates the JVM would hold.
fn java_strings(features: &Features) -> Vec<JavaString> {
    features.iter().map(|f| JavaString::from_modified_utf8(f).expect("a feature is modified UTF-8")).collect()
}

/// The events of `SDEventStream` over `samples`.
pub fn sd_events<'a, 's>(
    samples: impl IntoIterator<Item = &'s SentenceSample<'a>>,
    factory: &SentenceDetectorFactory,
) -> Vec<Event>
where
    'a: 's,
{
    let mut stream = SdEventStream::new(factory);
    let mut out = Vec::new();
    for sample in samples {
        stream.events(sample, &mut out);
    }
    out
}

/// A trained sentence detector model: the GIS model, what the trainer
/// reports, and the `.bin` file.
#[derive(Debug, Clone)]
pub struct TrainedSentenceModel {
    pub model: GisModel,
    pub report: TrainingReport,
    pub package: ModelPackage,
}

/// `new SentenceModel(languageCode, sentModel, manifestInfoEntries,
/// sdFactory)` serialized: the manifest with the trainer's and the
/// factory's entries, the `sent.model` entry holding `model_bytes` and,
/// with a dictionary, its `abbreviations.dictionary` entry, in the JVM's
/// zip order.
pub fn package_sentence_model(
    factory: &SentenceDetectorFactory,
    report: &TrainingReport,
    model_bytes: Vec<u8>,
    stamp: Stamp<'_>,
) -> Result<ModelPackage> {
    let manifest = stamp.trained_manifest(COMPONENT_NAME, factory.language(), report, factory.manifest_entries());
    packaged(manifest, abbreviations_then(factory.abbreviations(), (MODEL_ENTRY, model_bytes))?)
}

/// `SentenceDetectorME.train(languageCode, samples, sdFactory, mlParams)`:
/// the events of [`sd_events`], the event trainer `mlParams` names (the
/// GIS trainer, with the event checksum and `TrainerType` for the
/// manifest), and the model file stamped with `stamp`.
pub fn train_sentence_model<'a, 's>(
    samples: impl IntoIterator<Item = &'s SentenceSample<'a>>,
    factory: &SentenceDetectorFactory,
    params: &TrainingParameters,
    config: &mut TrainingConfiguration,
    stamp: Stamp<'_>,
) -> Result<TrainedSentenceModel>
where
    'a: 's,
{
    let events = sd_events(samples, factory);
    train_sentence_model_from_events(&events, factory, params, config, stamp)
}

/// [`train_sentence_model`] from events already made.
pub fn train_sentence_model_from_events(
    events: &[Event],
    factory: &SentenceDetectorFactory,
    params: &TrainingParameters,
    config: &mut TrainingConfiguration,
    stamp: Stamp<'_>,
) -> Result<TrainedSentenceModel> {
    let (model, report) = gis::train_events(events, params, config)?;
    let bytes = write_gis(&model)?;
    let package = package_sentence_model(factory, &report, bytes, stamp)?;
    Ok(TrainedSentenceModel { model, report, package })
}

#[cfg(test)]
mod tests {
    use super::*;
    use turbo_analysis::Span;
    use turbo_formats::native::SentenceReader;

    fn outcomes(events: &[Event]) -> String {
        events.iter().map(|e| e.outcome().to_string()).collect()
    }

    fn samples(text: &str) -> Vec<SentenceSample<'_>> {
        SentenceReader::new(text).unwrap().map(|s| s.unwrap()).collect()
    }

    #[test]
    fn the_last_candidate_of_a_sentence_splits_and_the_others_do_not() {
        let f = SentenceDetectorFactory::new("en", true, None, None).unwrap();
        let s = samples("Dr. Who left.\nNo end here\nTwo? Yes!\n");
        let events = sd_events(&s, &f);
        let outcomes: Vec<String> = events.iter().map(|e| e.outcome().to_string()).collect();
        // "Dr." and "left." in the first sentence; none in the second;
        // "Two?" and "Yes!" in the third.
        assert_eq!(outcomes, ["n", "s", "n", "s"]);
        // No space before "Dr.", so no `sp`: `sn`, `eos=.`, `x=Dr`, ...
        assert_eq!(events[0].context()[1].to_string_lossy(), "eos=.");
        assert_eq!(events[0].context()[2].to_string_lossy(), "x=Dr");
        assert_eq!(events[2].context()[1].to_string_lossy(), "eos=?");
        assert_eq!(events[3].context().last().unwrap().to_string_lossy(), "n=");
    }

    #[test]
    fn sentences_out_of_order_or_overlapping_get_the_events_of_each_on_its_own() {
        // A sample whose spans go backwards and overlap: each sentence's
        // events are those of the same sentence in a sample of its own,
        // where the walk memory starts fresh.
        let text = "Dr. Who left. Two? Yes! No end";
        let spans = [(14, 23), (0, 13), (4, 18), (14, 23)];
        let f = SentenceDetectorFactory::new("en", true, None, None).unwrap();
        let sample = |spans: &[(u32, u32)]| {
            let spans: Vec<Span> = spans.iter().map(|&(s, e)| Span::new(s, e)).collect();
            SentenceSample::new(std::borrow::Cow::Borrowed(text), spans.clone(), spans, Span::new(0, 30)).unwrap()
        };
        let together = sd_events([&sample(&spans)], &f);
        let mut apart = Vec::new();
        for span in spans {
            apart.extend(sd_events([&sample(&[span])], &f));
        }
        assert_eq!(outcomes(&together), "nsnsnsns");
        assert_eq!(together, apart);
    }

    #[test]
    fn unicode_end_defaults_are_shared_by_language_aliases() {
        for language in ["ar", "ara", "ar-EG", "und"] {
            assert!(default_eos_characters(language).contains('؟'), "{language}");
        }
        for language in ["ja", "jpn", "ja-JP", "und"] {
            assert!(default_eos_characters(language).contains('。'), "{language}");
        }
        assert!(!default_eos_characters("ja").contains('」'));
    }

    #[test]
    fn model_manifest_punctuation_wins_over_unicode_defaults() {
        use turbo_maxent::ModelFile;
        use turbo_sentdetect::SentenceModel;
        use turbo_train::Key;

        let mut params = TrainingParameters::new();
        params.put(Key::ITERATIONS, 2);
        params.put(Key::CUTOFF, 0);
        let stamp = Stamp::at(0);
        let factory = SentenceDetectorFactory::new("en", true, None, Some(".!?")).unwrap();
        let trained = train_sentence_model(
            &samples("Dr. Smith left.\nDid you see him? Yes!\n"),
            &factory,
            &params,
            &mut TrainingConfiguration::default(),
            stamp,
        )
        .unwrap();
        let original = ModelFile::from_trained_archive(trained.package.to_bytes()).unwrap();
        let weights = original.entry(MODEL_ENTRY).unwrap();
        for (lang, mark) in [("ar", '؟'), ("ja", '。'), ("und", '？')] {
            for spec in [None, Some(""), Some(".!?")] {
                let mut manifest = stamp.manifest(COMPONENT_NAME, lang);
                manifest.set(USE_TOKEN_END_KEY, "true");
                if let Some(spec) = spec {
                    manifest.set(EOS_CHARACTERS_KEY, spec);
                }
                let package = packaged(manifest, vec![(MODEL_ENTRY, weights.to_vec())]).unwrap();
                let model = SentenceModel::from_trained_archive(package.to_bytes()).unwrap();
                assert_eq!(model.eos().contains(mark as u16), spec != Some(".!?"), "{lang}: {spec:?}");
            }
        }
    }

    #[test]
    fn the_language_decides_the_end_characters_and_the_manifest_always_lists_them() {
        let pt = SentenceDetectorFactory::new("pt", true, None, None).unwrap();
        assert_eq!(pt.eos_string(), ".?!;:()\u{AB}\u{BB}'\"");
        let th = SentenceDetectorFactory::new("tha", false, None, None).unwrap();
        assert_eq!(th.eos_string(), " \n");
        let given = SentenceDetectorFactory::new("pt", true, None, Some(".!")).unwrap();
        assert_eq!(given.eos_string(), ".!");
        assert_eq!(
            given.manifest_entries(),
            [("factory", FACTORY), ("useTokenEnd", "true"), ("eosCharacters", ".!")]
                .map(|(k, v)| (k.to_owned(), v.to_owned()))
        );
        assert!(matches!(
            SentenceDetectorFactory::new("en", true, None, Some("\u{1F600}")),
            Err(Error::SurrogateEos(0xD83D))
        ));
        // An empty array would make the JVM train with the language's
        // context generator while the manifest says `eosCharacters=`.
        assert!(matches!(SentenceDetectorFactory::new("th", true, None, Some("")), Err(Error::EmptyEos)));
    }

    #[test]
    fn a_dictionary_adds_abbreviation_features_and_a_serializer_entry() {
        let d = AbbreviationDictionary::new(false, vec![vec!["Dr.".to_string()]]).unwrap();
        let f = SentenceDetectorFactory::new("en", true, Some(d), None).unwrap();
        assert_eq!(
            f.manifest_entries()[3],
            ("serializer-class-abbreviations.dictionary".to_owned(), DICTIONARY_SERIALIZER.to_owned())
        );
        let s = samples("See Dr. Who.\n");
        let events = sd_events(&s, &f);
        assert!(events[0].context().iter().any(|c| c.as_bytes() == b"xabbrev"));
    }
}

#[cfg(test)]
mod japanese_tests {
    use super::*;
    use std::sync::Arc;
    use turbo_formats::native::SentenceReader;
    use turbo_sentdetect::{SentenceDetector, SentenceModel};
    use turbo_train::Key;

    #[test]
    fn quoted_sentences_split_after_training_and_archive_loading() {
        let mut params = TrainingParameters::new();
        params.put(Key::ITERATIONS, 60);
        params.put(Key::CUTOFF, 0);
        let factory = SentenceDetectorFactory::new("ja", true, None, None).unwrap();
        let corpus = "「京都です。」\n「東京です。」\n「大阪です。」\n「奈良です。」\n「神戸です。」\n「札幌です。」\n「仙台です。」\n「広島です。」\n\
                      京都です。大阪です。\n東京です。大阪です。\n大阪です。\n奈良です。\n神戸です。\n札幌です。\n仙台です。\n広島です。\n";
        let samples: Vec<_> = SentenceReader::new(corpus).unwrap().map(|s| s.unwrap()).collect();
        let trained =
            train_sentence_model(&samples, &factory, &params, &mut TrainingConfiguration::default(), Stamp::at(0))
                .unwrap();
        let model = Arc::new(SentenceModel::from_trained_archive(trained.package.to_bytes()).unwrap());
        let detector = SentenceDetector::new(model);
        for (text, want) in [
            ("「京都です。」大阪です。", &["「京都です。」", "大阪です。"][..]),
            ("「京都です。」東京です。", &["「京都です。」", "東京です。"][..]),
            ("「京都です。」 大阪です。", &["「京都です。」", "大阪です。"][..]),
            ("京都です。大阪です。", &["京都です。", "大阪です。"][..]),
        ] {
            let mut found = Vec::new();
            detector.detect(text, &mut found);
            let got: Vec<_> = found.iter().map(|(span, _)| &text[span.start as usize..span.end as usize]).collect();
            assert_eq!(got, want, "{text}");
        }
    }
}
