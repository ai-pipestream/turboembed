# Document analysis

The analysis crates hold a document's text and what annotators find in
it: views of the text, sentences, tokens, the embedder's subwords, tags,
entities, vectors and chunks. Each kind of result is a layer, and each
layer is its own Rust type, so reading one gives that type with its own
fields. Annotators declare the layer types they read and write, and the
compiler holds them to it.

## Design direction

It is the base the chunker and the analysis pipeline are built on.
Learned components are heads on one shared encoder pass trained with our
own Rust trainers; rule components are ours; each component is judged
against spaCy, Stanza and other current stacks on held-out data, never
against Java output. Two standing assumptions govern this direction:
JVM goldens are no longer the test oracle (no new code may load
a classical `.bin` model, reproduce Java platform behaviour or use JVM
output as an oracle), and the audit of all 16 Universal
Dependencies `UD_English-*` repositories ([licences.md](licences.md))
confirms that no English UD treebank with included text carries a
permissive (`CC BY` or `CC0`) licence (ten are `CC BY-SA 3.0`/`4.0`,
five are `CC BY-NC-SA 3.0`/`4.0`, and `UD_English-GUMReddit` sets
`Includes text: no` over unhydrated Reddit text). Consequently, the
English dependency parser and learned lemmatizer are accept-first only
(`UD_English-EWT`), default English phrase chunks come from the
pattern chunker (`PatternChunker` in `analysis/phrase-chunker` over MASC
Penn POS), and the OEWN dictionary lemmatizer (`DictionaryLemmatizer` in
`analysis/lemmatizer` and `MorphyLemmatizer` in `analysis/wordnet`,
backed by Open English WordNet under CC BY 4.0) is the default English
lemma tier.
The crates are Rust only; the gRPC server serves analysis documents and
layers over them (`server/src/analysis.rs`, [grpc-analysis.md](grpc-analysis.md)).

## Crates

| Crate | Path | Contents |
|---|---|---|
| `turbo-analysis` | `analysis/core/` | `Document`, `View`, `ViewBuilder`, bidirectional UTF-8 `Alignment` tables, `Layer`, `Key`, `KeyId`, `Provenance`, `Annotator`, `Analyzer`, `Registry`, and binary `DocumentGraph` export/import |
| `turbo-analysis-layers` | `analysis/layers/` | Shared columnar layers: `Structure`, `Sentences`, `Tokens`, `Words`, `Subwords`, `Boundaries`, `Chunks`, `PosTags`, `WordPosTags`, `MorphPosTags`, `Lemmas`, `WordLemmas`, `MorphFeatures`, `Stems`, `Terms`, `Entities`, `ChunkTags`, `PhraseChunks`, `Phrases`, `Dependencies`, `WordDependencies`, `Numbers`, `Money`, `Quantities`, `Temporals`, `DocumentDate`, `MoneyRates`, `MoneySources`, `Regions`, `CountryEvidence`, `Containment`, `Times`, `Ordinals`, `Pii`, `Language`, `LanguageSpans`, `Categories`, `Calibrated`, `Opinions`, `Aspects`, `EmotionLayer`, `Incivility`, `Pragmatics`, `Modality`, `Edus`, `Discourse`, `ClaimLinks`, `Quotations`, `Events`, `DocumentEntities`, `EntitySalience`, `Tables`, `KeyValuePairs`, `ChunkTableHeaders`, `Abbreviations`, `Boilerplate`, `TextQuality`, `SpanQuality`, `WordNetSenses`, `LexicalExpansions`, `SparseTerms`, `Vectors<L>`, `VectorCodes<L>`, `TokenVectorWindows`, `Levels`, `Groups<L>`, `Edges<From, To>`, `Confidence<L>`, `Alternatives<L>`, `Utf16Spans<L>`, and `Matches` |
| `turbo-chunker` | `analysis/chunker/` | Boundary-aware retrieval chunking (`Chunker`), hierarchical `Levels`, and per-chunk, per-section, and per-document term statistics and BM25 scoring ([chunker-text-signals.md](chunker-text-signals.md)) |
| `turbo-group` | `analysis/group/` | MinHash/SimHash sketches of an item's words (`Sketcher<L>`) or of its delexicalized dependency treelets (`SyntaxSketcher<L, A>`), near-duplicate grouping, version links inside a document and across a batch, and structural boilerplate detection |
| `turbo-vector-index` | `analysis/vector-index/` | Exact in-memory vector index over rows of one embedding space: top-$k$ by dot product or cosine, TurboQuant 2-to-4-bit quantized storage (feature `turboquant`), and MaxSim late interaction over token vectors ([turboquant.md](turboquant.md)) |
| `turbo-markdown-parser` | `analysis/markdown-parser/` | Parses Markdown blocks, GFM tables and inline code with original UTF-8 byte offsets. |
| `turbo-structure` | `analysis/structure/` | Document structure (`turbo:structure`) from plain text and Markdown (`StructureAnnotator`), and projecting `turbo:structure` into a normalized view (`StructureProjector`, [structure-projection.md](structure-projection.md)) |
| `turbo-abbrev` | `analysis/abbrev/` | Schwartz-Hearst abbreviation and acronym definition extraction (`turbo:abbreviations`), short-to-long-form edges, and Ab3P MED1250 evaluation |
| `turbo-matcher` | `analysis/matcher/` | Automaton token-pattern matcher (`Matcher`), token-trie phrase matcher (`PhraseMatcher`), and `SpanRuler` writing named `turbo:matches` instances |
| `turbo-analysis-embed` | `analysis/embed/` | Shared transformer encoder pass as analysis steps: subword tokenization, pooled sentence, chunk, and level vectors with optional Matryoshka `VectorOptions::output_dim` truncation, `VectorCodesStep<L>` writing `VectorCodes<L>` (`turbo:vector-codes<L>`) as `int8` or packed `ubinary` codes, and multi-task sequence/token classification heads (`BundleSequenceScorer`) |
| `turbo-sat` | `analysis/sat/` | Sentence boundaries from a Segment Any Text (`SaT`) model (`SatAnnotator`, `SatOptions`, `SatProvider`, `Scored`, `Head`, `rule_detector_with_sat`, `rule_splitter_with_sat`) on the core's encoder: a score per token from the bundle's classifier over the encoder's final states, wtpsplit's windows and cuts, each cut moved to a grapheme cluster boundary, written as `Sentences` (`turbo:sentences`, [neural-annotators.md](neural-annotators.md)) |
| `turbo-sentdetect` | `analysis/sentdetect/` | `ParagraphDetector` (`paragraph_spans`, writing `Structure` / `turbo:structure`), `RuleSentenceDetector` (`RuleSplitter`, `UnpunctuatedSplitter`, `AbbreviationInventory`), `NewlineDetector` (`newline_spans`), and `SentenceDetector` (`SentenceModel`) ([segmentation.md](segmentation.md)) |
| `turbo-tokenize` | `analysis/tokenize/` | `WhitespaceTokenizer`, `SimpleTokenizer`, `WordTokenizer`, `UntypedWordTokenizer`, `TokenizerMe` (`TokenizerModel`), Chinese `UnigramSegmenter` (`UnigramLexicon`, [unigram-chinese.md](unigram-chinese.md)), Japanese `LatticeTokenizer` (`LatticeAnalyzer`, `MecabDictionary`), Southeast Asian `ComplexSegmenter` (`DictionaryWordTokenizer`, `UntypedDictionaryWordTokenizer`), `GlinerWordTokenizer` for GLiNER checkpoints ([gliner.md](gliner.md)), and `Detokenizer` (`DetokenizerDictionary`) ([segmentation.md](segmentation.md)) |
| `turbo-normalize` | `analysis/normalize/` | Rewriting view normalizers (`Normalizer`, `NormalizeStep`, `Chain`, `UnicodeForm`, `CaseFold`, `AccentFold`, `StrokeLetters`, `GermanUmlauts`, `Quotes`, `Dashes`, `Ellipsis`, `Bullets`, `Digits`, `ConfusableSkeleton`, `Invisible`, `Whitespace`, `Shrink`, `Urls`, `BoundedUrls`, `SocialMedia`, `BoundedSocialMedia`, `Numbers`, `EmojiRemove`, `HtmlEntityDecodeNormalizer`, `HtmlTagStripNormalizer`, `Dehyphenate`, `Mojibake`, `EnglishContractions`, `EnglishContractionsWithPos`, `SymbolJoiner`, `SymbolWords`, `SpellCorrect`, `ContextSpellCorrector`, `AssetFold`) and diagnostic annotators (`ContextSpellAnnotator`, `EmojiAnnotate`, `AssetDetector`, `ArtifactDetector`, `NoiseScorer`, `TextQualityAnnotator`) ([normalizers.md](normalizers.md)) |
| `turbo-normalize-layers` | `analysis/normalize-layers/` | Normalization and quality layers: `Placeholders` (`turbo:placeholders`), `Emoji` (`turbo:emoji`), `Artifacts` (`turbo:artifacts`), `Noise` (`turbo:noise`), `Corrections` (`turbo:corrections`), `Assets` (`turbo:assets`), `ProtectedSpans` (`turbo:protected_spans`), and `TextQualityAnnotator` writing `TextQuality` (`turbo:text_quality`) and `SpanQuality` (`turbo:span_quality`) ([text-quality.md](text-quality.md)) |
| `turbo-numeric` | `analysis/numeric/` | `NumberScanner` ([numbers.md](numbers.md)), `MoneyExtractor`, `EcbRates`, `MoneyConverter`, `DatedMoneyConverter`, `DocumentMoneyAnnotator`, `DocumentMoneyConverter` ([money.md](money.md)), `QuantityExtractor` ([quantities.md](quantities.md)), `TemporalExtractor`, `DocumentDateSelector` ([temporal.md](temporal.md)), and region-aware wrappers over `turbo:regions` |
| `turbo-grammar` | `analysis/grammar/` | Deterministic typed production grammar with chart parsing for numbers, ordinals, percentages, quantities, temperatures, money, regions, and temporal expressions across English, Spanish, and Dutch, plus clause-level grammar and style diagnostics ([grammar.md](grammar.md)) |
| `turbo-pii` | `analysis/pii/` | Structured PII detection across 20 built-in identifier kinds with checksum validation (Luhn, mod 97, mod 11, ISO 7064, base58check, bech32/bech32m, EIP-55 Keccak-256), caller `CustomExtractor` kinds, byte-preserving masking (`MaskedView`), pseudonymization, HMAC-SHA-256 tokenization, and redacted audit reports ([pii.md](pii.md)) |
| `turbo-postag` | `analysis/postag/` | Universal Dependencies and Penn Treebank part-of-speech tagging (`PosTagger`, `BilstmPosTagger`, and `FeedforwardPosTagger`) writing `PosTags` ([neural-annotators.md](neural-annotators.md)) |
| `turbo-lemmatizer` | `analysis/lemmatizer/` | Shortest-edit-script lemmatizer (`MaxentLemmatizer`, `LemmatizerModel`) and dictionary lookup lemmatizer (`DictionaryLemmatizer`) writing `Lemmas` ([lemma-case-evaluation.md](lemma-case-evaluation.md)) |
| `turbo-phrase-chunker` | `analysis/phrase-chunker/` | Zero-training rule-driven POS-tag pattern chunker (`TagPatternRule`, `PatternChunker`) and model-free composition (`PatternChunkComposer`, `ComposeMode`) writing `PhraseChunks` over `Tokens` and `PosTags`. It is not `turbo-chunker`, which cuts retrieval units |
| `turbo-morfologik` | `analysis/morfologik/` | Zero-copy `CFSA2` and `FSA5` finite-state morphological dictionary lookup and lemmatization |
| `turbo-depparse` | `analysis/depparse/` | Arc-standard and Chen-Manning neural projective transition dependency parser and trainer writing `Dependencies` ([dependency-parser.md](dependency-parser.md), [feedforward-dependency-parser.md](feedforward-dependency-parser.md)) |
| `turbo-namefind` | `analysis/namefind/` | Dictionary (`DictionaryNameFinder`), pattern (`RegexNameFinder`: built-in patterns kept at token boundaries, and `turbo-matcher` token patterns) and linear-chain CRF (`CrfNameAnnotator`, `CalibratedCrfNameAnnotator`, over `turbo-sequence`'s `CrfNameFinder`; [crf-namefinder.md](crf-namefinder.md), [namefinder-crf-evaluation.md](namefinder-crf-evaluation.md)) named entity recognizers, `FilterEntities`, and `ConsensusEntityMerger`, which merges entity layers by an `EntityMergePolicy`: `RawUnion`, `PriorityFallback`, or `Consensus` with a minimum vote count and an overlap rule |
| `turbo-namefind-dl` | `analysis/namefind-dl/` | Transformer token classification name finder (`NameFinderDl`, `NameFinderDlOptions`) on the library's encoder backends, writing `Entities` ([namefind-dl.md](namefind-dl.md)) |
| `turbo-relation` | `analysis/relation/` | Dependency-path and pattern relation extraction between entity heads writing `Edges<Entities, Entities>` ([relation.md](relation.md)) |
| `turbo-coref` | `analysis/coref/` | Deterministic rule sieve coreference resolution (`Sieve`, `CorefAnnotator`) and quotation attribution (`QuotationAnnotator`) writing `Mentions`, `Groups<Mentions>`, `Edges<Mentions, Mentions>`, and `Speakers` ([coref.md](coref.md)) |
| `turbo-doccat` | `analysis/doccat/` | Document and span categorization (`DocumentCategorizerME`, `SpanCategorizer`, `SvmCategorizer`, `DocumentCategorizerDL`, `DlSpanCategorizer`, `MultiLabelSpanCategorizer`, `ZeroShotCategorizer`, [doccat.md](doccat.md)), plus sentiment, emotion, incivility, and pragmatic analysis (`SentimentMe`, `SentenceSentiment`, `LexiconSentiment`, `VaderLexicon`, `PragmaticsAnnotator`, `PragmaticsVectorScorer`, `RuleAspectSentiment`, `AspectCategoryScorer`, `EmotionAnnotator`, `EmotionVectorScorer`, `IncivilityAnnotator`, `IncivilityVectorScorer`, [sentiment.md](sentiment.md)) |
| `turbo-keywords` | `analysis/keywords/` | Unsupervised YAKE, TextRank, and RAKE keyword and keyphrase extraction writing `Keywords` (`turbo:keywords`, [keywords.md](keywords.md)) |
| `turbo-langdetect` | `analysis/langdetect/` | Native hashed character $n$-gram language classifier with script priors (`NgramModel`), trained by `turbo_trainer::langid` ([langdetect.md](langdetect.md)) |
| `turbo-langspan` | `analysis/langspan/` | Language and script spans writing `LanguageSpans` (`turbo:language-spans`) and `Language`: `NgramDetector` over a trained `NgramModel`, or model-free Unicode script segmentation (`ScriptDetector`, `und`, confidence `0.0`) with exact source spans ([langdetect.md](langdetect.md)) |
| `turbo-geo` | `analysis/geo/` | Gazetteers (`BundledGazetteer`, `GeoNamesGazetteer`, `OvertureGazetteer`, `InMemoryGazetteer`, `UserGazetteer`, `OverlayGazetteer`), toponym matching (`NameFinder`, `NameAnnotator`), the names of countries, their regions and their people (`find_countries`, `CountryAnnotator`), the chain from a document's words to its country and its money (`document_region_steps`), and geocoding and spatial disambiguation (`GeocodeAnnotator`, `PopulationPriorGeocoder`, `SpatialCoherenceGeocoder`, `GeoEntityLinker`, `HierarchyAnnotator`, `DocumentRegionAnnotator`, `DocumentCountryAnnotator`) writing `Locations` (`turbo:locations`), `EntityLocationLinks`, `Containment` (`turbo:containment`), `Regions` (`turbo:regions`), and `CountryEvidence` (`turbo:country-evidence`) |
| `turbo-us-zip` | `analysis/us-zip/` | US ZIP Code Tabulation Areas from bundled public domain Census Bureau data, the 2020 Census ZCTAs as the 2024 Gazetteer lists them with the 2020 relationship files (`UsZipTable`): each ZIP Code's state, counties and places with their land shares, an internal point and a bounding box; `zip3_in_state` for three-digit prefixes; `ZipLocationAnnotator`, which reads `turbo:pii` and writes each detected ZIP Code's record into `turbo:locations`; and `UspsLocales`, a caller's own copy of the Postal Service locale list, never bundled ([licences.md](licences.md)) |
| `turbo-wordnet` | `analysis/wordnet/` | WNDB (`WndbReader`) and WN-LMF WordNet lexicon reader, `MorphyLemmatizer`, synset sense disambiguation (`WordNetAnnotator`), and lexical expansion (`LexicalExpander`) writing `WordNetSenses` (`turbo:wordnet-senses`) and `LexicalExpansions` (`turbo:lexical-expansions`) |
| `turbo-stem` | `analysis/stem/` | `PorterStemmer`, 21 `SnowballStemmer` languages, `LightStemmer`, and `StemAnnotator` / `TermAnnotator` writing `Stems` (`turbo:stems`) and `Terms` (`turbo:terms`) |
| `turbo-hunspell` | `analysis/hunspell/` | Hunspell `.aff`/`.dic` reader (`Dictionary`), prefix/suffix/compound `Stemmer`, and `HunspellAnnotator` writing `Stems` (`turbo:stems`) |
| `turbo-stopword` | `analysis/stopword/` | Multilingual stopword lists (`StopwordList`, `StopwordLanguage`) across 11 languages and `StopwordAnnotator` writing `Stopwords` (`turbo:stopwords`) |
| `turbo-glossary` | `analysis/glossary/` | CSV (`DelimitedReader`) and TBX 2/3 (`TbxReader`) glossary readers, Aho-Corasick `TextMatcher`, zero-copy double-array `MappedGlossaryMatcher`, and `TokenMatcher` (`GlossaryMatcher`, `GlossaryAnnotator`) writing `GlossaryTerms` (`turbo:glossary-terms`) |
| `turbo-bpe-trainer` | `analysis/bpe-trainer/` | Byte-level, SentencePiece, and word-bounded BPE vocabulary trainers ([bpe-trainer.md](bpe-trainer.md)) |
| `turbo-formats` | `analysis/formats/` | Corpus readers and evaluation scorers: Universal Dependencies CoNLL-U (`analysis/formats/src/conllu/` with byte-identical round trips), CoNLL-2003, GermEval 2014, WNUT-17, and MultiCoNER v2 NER (`analysis/formats/src/ner/`), LitBank brat entity and coreference standoff (`analysis/formats/src/ner/brat/`), MASC 3.0.0 standoff (`analysis/formats/src/masc/`), and precision/recall/$F_1$ evaluators (`analysis/formats/src/evaluate/`; true positives are a multiset intersection, so recall is at most 1) |
| `turbo-zoo` | `analysis/zoo/` | JSON model and lexicon catalog (`analysis/zoo/index/zoo.json`, `Index`, `Artifact`, `Zoo`) with artifact byte-length, `Sha256`, and `Sha512` content-digest verification, `LicenceClass` gating (`Permissive`, `Lgpl`, `ShareAlike`, `Gpl`, `LocalOnly`, `Refused`) with `Acceptances`, and atomic cache layout ([zoo.md](zoo.md)) |
| `turbo-entity-linker` | `analysis/entity-linker/` | Generic entity disambiguation and linking (`EntityLinker`, `LinkerConfig`, `LinkerWeights`) against pluggable `KbProvider` backends (`CatalogProvider` over `KnowledgeBase` CSV/TSV catalogs and binary snapshots with optional `VectorIndex` nearest-neighbor retrieval, `GazetteerProvider` over `turbo-geo` gazetteers, `WordNetProvider` over `turbo-wordnet` synsets, and `GlossaryProvider` over `turbo-glossary-layers` glossaries), scoring alias and popularity priors, NER entity-type compatibility, local and document context overlap, and document-level coherence with coreference cluster propagation (`Groups<Mentions>`, `Groups<Entities>`), writing `LinkedEntities` (`turbo:linked_entities`) aligned to `Entities` with explicit `NilReason` and `nil_cluster` assignments |
| `turbo-eval` | `analysis/eval/` | The evaluation harness: the evaluation sets with their fetch by checksum and typed readers, the pipeline, the baseline chunkers, measures, significance tests, records, the gate, the four-arm SPLATE retrieval cascade study ([splate.md](splate.md)) and the `turbo-eval` binary |
| `turbo-pins` | `analysis/pins/` | The SHA-256 pin of every model a test, evaluation or record loads (`models.txt`, keys `blobs/sha256/<hex>`), with the zoo index and the score-only reference lists counted as pins; `require` refuses a model given by path that is not pinned, and its tree test fails on an unpinned checked-in bundle, record bundle, recipe file or model-path variable |
| `turbo-unicode` | `analysis/unicode/` | Unicode 18.0 character data generated from the UCD: general category, the properties the normalizers test, scripts, case mapping and folding, the normalization forms, confusable prototypes and emoji sequences; and the word and mark classes of CPython 3.12 (Unicode 15.0) for the splitters that must match a Python reference |
| `turbo-unicode-gen` | `analysis/unicode-gen/` | Generator of the `turbo-unicode` tables from the Unicode Character Database; its output is byte-identical between runs and checked against the committed tables |
| `turbo-encoding` | `analysis/encoding/` | Decoding bytes to text with an alignment back to the bytes, detection of the encoding of unlabelled bytes, and the single-byte code pages mojibake repair re-encodes with |
| `turbo-encoding-layers` | `analysis/encoding-layers/` | The WHATWG Encoding Standard encodings as a type and the `turbo:encoding` layer, apart from the decoders |
| `turbo-encoding-gen` | `analysis/encoding-gen/` | Generator of the `turbo-encoding` decoding tables and the `turbo-encoding-layers` label table from the WHATWG index files |
| `turbo-tokenize-layers` | `analysis/tokenize-layers/` | The tokenizers' own layers: the UAX #29 word type of each token, and the readings, pronunciations and lemmas a MeCab dictionary tokenizer writes |
| `turbo-stem-layers` | `analysis/stem-layers/` | The stemmers' layer, so a consumer reads stems without depending on the stemmers |
| `turbo-stopword-layers` | `analysis/stopword-layers/` | The stopword step's layer and its list languages, so term vectors and BM25 read the flags without depending on the step |
| `turbo-maxent` | `analysis/maxent/` | Dictionaries, archive utilities and in-memory maxent classifiers used by the classical crates; reading classical model files is disabled and returns `Error::Disabled` |
| `turbo-sequence` | `analysis/sequence/` | Sequence tagging machinery for the POS tagger, phrase chunker and name finder: beam search (`BeamSearch`), BIO and BILOU codecs (`BioCodec`, `BilouCodec`), feature generators, and the linear-chain CRF name finder (`CrfNameFinder`) |
| `turbo-ngram` | `analysis/ngram/` | Token and character n-gram models (`NGramModel`, `NGramCharModel`), n-gram probabilities with Laplace, prior and interpolated smoothing (`NGramUtils`), and a Stupid Backoff language model (`NGramLanguageModel`) |
| `turbo-tagger` | `analysis/tagger/` | Token tagging with a bundle's own heads (docs/bundle.md, Heads) on one encoder pass and any backend: `PosTagger`, `EntityTagger`, `DependencyParser`, `Lemmatizer`, `CorefTagger`, `RelationTagger`, and `MultiTask` for several layers from one pass |
| `turbo-gliner` | `analysis/gliner/` | GLiNER zero-shot NER (`GlinerAnnotator`, `OpenSpanModel`) on the shared DeBERTa-v3 encoder, with precision evaluation and hybrid precision selection ([gliner.md](gliner.md)) |
| `turbo-schema-extract` | `analysis/schema-extract/` | GLiNER2 schema extraction: entity types, document classification tasks and structured records from one encoder pass ([schema-extract.md](schema-extract.md)) |
| `turbo-calibration` | `analysis/calibration/` | Probability calibration transforms and split conformal prediction with abstention (`Calibration`, `Predictor`, `Policy`), each artifact bound to an exact model, task and data identity; fitting is in `turbo-train` ([calibration.md](calibration.md)) |
| `turbo-glossary-layers` | `analysis/glossary-layers/` | The glossary step's layer (`GlossaryTerms`) and the `Glossary` it points into, so the chunker or an indexer reads matched terms without depending on the matchers |
| `turbo-sha256` | `analysis/sha256/` | SHA-256, SHA-512 and HMAC-SHA-256, the one implementation every crate hashes with (provenance, zoo verification, the S3 signer, PII tokens), and SHA-1 only to read the id git gives a file (the Hugging Face importer) |
| `turbo-random` | `analysis/random/` | `JavaRng`, the seeded 48-bit linear congruential generator (the `java.util.Random` algorithm) every crate draws from, so a significance test, a shuffle, a sampled corpus and a weight initialization can be made again from their seed; held to an independent mathematical model and literal sequence anchors |
| `turbo-query` | `analysis/query/` | Query analysis profile (`QueryAnalysisProfile`): a short query into a typed `QueryAnalysis` of normalized terms that match the document side's BM25 terms, language evidence, and structured filters (`TemporalFilter`, `MoneyFilter`, `QuantityFilter` and others) |
| `turbo-train` | `analysis/train/` | Maxent model training: event streams, GIS, quasi-Newton and perceptron trainers, naive Bayes, and the model files they write |
| `turbo-train-components` | `analysis/train-components/` | Training the classical components (sentence detector, tokenizer, POS tagger, lemmatizer, name finder, language detector, sentiment): their event streams, factories and model files |
| `turbo-train-recipes` | `analysis/train-recipes/` | Recipes that train models on permissive data such as MASC 3.0.0, with the accuracy gate each model passes before it ships |
| `turbo-fuzz` | `analysis/fuzz/` | Differential and property fuzzing of the analysis crates over a seeded corpus, compared against the golden files |
| `turbo-scratch` | `analysis/scratch/` | Test support: `Scratch`, a temporary directory a test owns and removes when dropped, even on panic, or keeps until the process ends for tests that share it |
| `turbo-goldens` | `analysis/goldens/` | Typed golden layer files, their comparison with layers on a `Document` (`matches_golden`, `assert_matches_golden`), and document invariant checks (`check_document`) |
| `turbo-goldens-tool` | `analysis/goldens-tool/` | The `turbo-goldens` command, which regenerates and checks the golden layer files in a pinned container |
| `turbo-zstd` | `analysis/zstd/` | A Zstandard decoder after RFC 8878: frames one after another, skippable frames, raw, RLE and compressed blocks, every kind of literals and sequences section, and the content checksum (XXH64); frames that need a dictionary or a window over 128 MiB are refused. The Parquet reader of `turbo-eval` uses it for ZSTD pages |

## Document, views, and alignments (`analysis/core/src/doc/mod.rs`)

A `Document` owns the source UTF-8 text (`ViewId::SOURCE`, key `Key::DEFAULT`)
and a typed map of named views and columnar layers.

### Derived views and `ViewBuilder`

When a normalizer or masker (`Whitespace`, `CaseFold`,
`HtmlTagStripNormalizer`, `MaskedView`, `Detokenizer`) rewrites a `View`, it
writes into a `ViewBuilder` (`analysis/core/src/doc/view.rs`), recording each
inserted, deleted, or replaced span as an edit run. The resulting `View`
carries an `Alignment` table that maps UTF-8 byte offsets and half-open spans
bidirectionally between the derived view and its parent view (and transitively
back to `ViewId::SOURCE`) in $O(\log E)$ time over $E$ edit runs.

Every character boundary in a derived view maps cleanly to the source character
span it came from, so downstream annotators can run on normalized or masked
text while callers project any resulting entity, chunk, or keyword span back
to exact byte offsets in the original document.

## Columnar layers, anchors, and provenance (`analysis/core/src/layer.rs`)

Every analysis output implements `Layer` (`analysis/core/src/layer.rs`):

- **Columnar layout (SoA)**: layers store parallel `Vec` columns (`start`,
  `end`, `tag`, `head`, `score`) rather than per-item heap objects, keeping
  cache locality tight and eliminating per-token string allocations via
  interned `TagSet` indices (`Tag(u16)`).
- **Typed anchors (`Anchor`)**: each layer declares how its items anchor to the
  document:
  - `Anchor::Text`: half-open UTF-8 byte spans `[start..end)` (or discontinuous
    fragment spans) into a specific `View`, validated against `Self::OVERLAP`
    (`Overlap::None`, `Overlap::Nested`, or `Overlap::Any`) and UTF-8 character
    boundaries when inserted into `Document`.
  - `Anchor::Layer(LayerName)`: one item per item of another layer (for
    example, `PosTags`, `Lemmas`, `Stems`, and `Stopwords` anchored 1:1 to
    `Tokens`, or `Vectors<Sentences>` anchored 1:1 to `Sentences`).
  - `Anchor::Document`: document-wide layers such as `Language`, `DocumentDate`,
    `Categories`, `Sentiment`, and `Regions`.
- **Cross-layer index validation (`Layer::indexes`)**: layers that reference
  other layers by item index (such as `Tokens` referencing `Sentences`,
  `Entities` referencing `Tokens`, or `Edges<From, To>` referencing endpoint
  layers) report their maximum index via `indexes()`; `Document::put` verifies
  that every referenced layer exists and that all indices are in bounds before
  accepting the layer.
- **Provenance (`Provenance`)**: every stored layer records the annotator step
  name, model identifier, configuration hash, anchor instance, and upstream
  layer keys that produced it.

## Annotators, pipelines, and registry (`analysis/core/src/annotate.rs`)

An annotator implements `Annotator` with typed `Reads` and `Writes` tuples:

```rust
use turbo_analysis::{Analyzer, Document};
use turbo_sentdetect::RuleSentenceDetector;
use turbo_tokenize::WordTokenizer;

let analyzer = Analyzer::builder()
    .add(RuleSentenceDetector::new("en"))
    .add(WordTokenizer::new())
    .build()?;

let mut docs = vec![Document::new("Dr. Smith arrived at 5 p.m. He brought two samples.")];
for res in analyzer.run(&mut docs) {
    res?;
}
```

When `Analyzer::builder().build()` constructs a pipeline, it verifies that
every required input key `(LayerName, instance_name)` is produced by an earlier
step (or is the initial `ViewId::SOURCE`), rejecting missing dependencies with
a typed error before any document is processed. It also settles each step's
effective `Locality` (see the incremental execution section), which
`Analyzer::run_spliced` uses to reuse a step's outputs across an edit. Named layer and view instances
(`Key::<Entities>::named("pii")`, `Key::<View>::named("normalized")`) allow
multiple recognizers or views of the same Rust type to coexist in one
`Document` without collision.

### Critical-path DAG scheduler and bounded `WorkerPool` (`analysis/core/src/analyzer/dag.rs`, `pool.rs`)

Alongside the deterministic stage inspection returned by `Analyzer::plan()`,
`Analyzer::builder().build()` constructs a per-step dependency graph (`DagStep`,
inspected via `Analyzer::dag_plan()`, `predecessors()`, `dependents()`, and
`critical_path_order()`):

- **Exact `predecessors` and `dependents` edges**: each step records the exact
  upstream step indices producing its `Reads` inputs and the downstream step
  indices unlocked upon its completion, ordered by descending critical-path
  priority (`critical_path_cost`, `transitive_dependents`, and `cost_hint`).
- **Linguistic dependency parsing on the critical path**: `DependencyAnnotator`
  (`turbo-depparse:parser`, writing `turbo:dependencies`) declares an elevated
  `Annotator::cost_hint` (`10`, overridable per step via `Bound::with_cost`),
  so whenever relation, sentiment-target, clause-chunker, or modality annotators
  depend on syntactic head-modifier arcs, `turbo-depparse` is scheduled ahead of
  leaf siblings on the CPU critical path.
- **Zero-barrier readiness on a bounded shared priority-ordered `WorkerPool`**:
  the pool is opt-in. `Analyzer::run` on a pipeline built with
  `Builder::worker_pool` or `Builder::workers`, `Analyzer::run_with_pool`
  (with a caller-owned pool or the process-wide `WorkerPool::shared()`), and
  `Analyzer::run_with_workers` dispatch ready steps onto persistent worker threads
  with shared priority-ordered lanes (request-level FIFO fairness across
  concurrent callers, critical-path priority within each request). Downstream
  steps trigger as soon as their specific `predecessors` reach zero
  (`remaining == 0`) without waiting at coarse stage barriers, while preserving
  bit-identical layer outputs, `DocumentGraph` wire bytes, and per-document
  failure/panic isolation across `1`, `2`, `4`, and `8` worker threads. Nested
  `Analyzer::run` calls from inside a pool worker fall back to `run_staged` so
  occupied workers never deadlock, and the threads a pipeline spawns for
  side-by-side steps while a pool worker waits on it (`run_staged`,
  `run_incremental`, `run_progressive`) count as that worker, so a pipeline
  nested any number of levels deep stays off the pool. `Analyzer::run` on a
  pipeline with no pool bound runs `Analyzer::run_staged`, the stage-barrier
  `std::thread::scope` schedule with threads of its own per run, so concurrent
  callers (a server's requests) are never limited to one pool's thread count.

### Content-addressed incremental DAG execution (`analysis/core/src/analyzer/incremental.rs`)

`Analyzer::analyze_incremental` and `Analyzer::run_incremental` execute a
pipeline DAG incrementally using 256-bit SHA-256 digests (`turbo-sha256`):

- **`ProvenanceDigest`**: chained 256-bit SHA-256 identity combining the step's
  `Annotator::ID`, `VERSION`, `config_hash()`, `ModelRef`, memoized source and
  read-view text digests (`ViewTextDigest`, `SourceBytesDigest`), and the
  sorted `ProvenanceDigest` values of all upstream `reads`.
- **`ContentDigest` and `InputSnapshotDigest`**: when a layer type opts into
  `Layer::content_hash(&self) -> Option<u64>` (including `TagSet::content_hash()`
  for tag-indexed layers and all payload columns), `Document::add` computes a
  256-bit `ContentDigest` covering its spans, cross-layer index bounds, schema,
  and payload hash, alongside an `InputSnapshotDigest` over its upstream inputs.
- **Batch coalescing and wire persistence**: `Analyzer::run_incremental`
  coalesces all uncached documents at each stage into a single batched
  `Annotator::annotate_batch_placed` call, and `DocumentGraph` persists
  `provenance_digest` and `input_snapshot` on `ProvenanceRecord` across binary
  wire export and import.

## Binary wire export and import (`analysis/core/src/export/`)

`DocumentGraph` (`analysis/core/src/export/mod.rs`) serializes a `Document`,
its derived `View`s and edit alignments, its columnar layers, and its
`Provenance` records into a deterministic, bounds-checked binary wire envelope
for zero-loss transport across gRPC (`server/src/analysis.rs`,
[grpc-analysis.md](grpc-analysis.md)) and persistent caching.

## Testing, accuracy, and speed

- **Core invariants (`analysis/core/src/`)**: unit and integration tests verify
  UTF-8 boundary enforcement, overlap rules (`Overlap::None`, `Overlap::Nested`,
  `Overlap::Any`), cross-layer index bounds, multi-hop `View` alignment
  projection, pipeline dependency validation, and `DocumentGraph` binary
  round-tripping.
- **Component accuracy and throughput**: each analysis crate documents its
  held-out evaluation benchmarks (UD English EWT and multilingual treebanks,
  CoNLL-2003 / GermEval 2014 / MultiCoNER v2 NER, LitBank brat entity and
  coreference, SIGHAN Bakeoff CWS, Ab3P MED1250 abbreviations,
  Recognizers-Text grammar suites, MASC and RFC/Wikipedia PII partitions) and
  CPU throughput measurements in its companion guide under `docs/` and crate
  `README.md`.

### Abbreviations and MED1250 (`turbo-abbrev`)

`AbbreviationAnnotator` (`detect`, `definitions_in`) finds short/long form
pairs in running text and scores against the 1,203 distinct gold pairs of
Ab3P's MED1250 corpus:

| Long form punctuation dropped | True positives | False positives | False negatives | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| yes (as shipped) | 956 | 45 | 247 | 0.9550 | 0.7947 | 0.8675 |
| no | 950 | 51 | 253 | 0.9491 | 0.7897 | 0.8621 |

### Rule matching (`turbo-matcher`)

A token pattern test reads one string attribute (`Attr`) or one lexical flag:

| `Attr` | Value | spaCy |
|---|---|---|
| `Text` | the token's text in its view | `ORTH`, `TEXT` |
| `Lower` | the text lowercased (`str::to_lowercase`) | `LOWER` |
| `Prefix`, `Suffix` | the first character, the last three | `PREFIX`, `SUFFIX` |
| `Shape` | `word_shape` ("Xxxxx", "dd.d") | `SHAPE` |
| `Norm` | a string column the caller aligns to the tokens | `NORM` |
| `Lemma`, `Stem` | `Lemmas`, `turbo:stems` | `LEMMA` |
| `Pos` | the tag in `PosTags` | `TAG`, `POS` |
| `Entity` | the kind of the first entity in `Entities` covering the token, or the empty string where none does | `ENT_TYPE` |

Measured on one million two- to four-word phrases (3.05 million phrase tokens,
17,023 distinct values) matched over `Attr::Lower`:

| Measure | Value |
|---|---|
| Build | 1.2 s |
| Trie states | 1.52 million |
| Heap the matcher holds (`heap_bytes`) | 64.9 MiB |
| Growth of the process's RSS over the build | 92.1 MiB |
| Dev file (24,788 tokens, 0.13 MB): 41,544 matches | 2.8 ms, 8.9 million tokens/s, 45 MB/s |
| Test file (24,740 tokens, 0.12 MB): 41,268 matches | 2.8 ms, 8.9 million tokens/s, 45 MB/s |

### Chunker boundary costs, sketches, and levels

Each inter-sentence gap in `turbo-chunker` takes its strongest structural break:

| Break at the gap | Reason | Default cost |
| --- | --- | --- |
| A section starts or ends | `Section` | 0 |
| A heading starts | `Heading` | 100 |
| A paragraph, list, table, code block, quote, caption, footnote or page header or footer starts or ends | `Paragraph` | 400 |
| A list item or table row starts or ends | `Item` | 600 |
| None of these | `Sentence` | 1000 |

Per item, `turbo-group`'s sketch layer holds:

| Column | What it is |
| --- | --- |
| `words` | The item's word count |
| `exact` | A 128-bit hash of the word sequence: equal for the same words in the same order, whatever lies between them |
| `shape` | A 64-bit hash of the sequence with every number word replaced by one placeholder |
| `simhash` | The 64-bit SimHash of the item's shingles, each occurrence counted |
| `minhash` | 64 MinHash values of the item's set of shingles by one-permutation hashing with optimal densification |

`SyntaxSketcher<L, A>` (`analysis/group/src/syntax.rs`) writes the same
layer, by convention as the instance `syntax`, from the item's dependency
treelets instead of its word n-grams, so clauses of one syntactic
template sketch alike whatever names, amounts and dates they carry.
`A` is `Tokens` or `Words`, as for the dependency parser. Every word is
a node named by its kind alone: the words of an entity are one node
named by the entity's kind (overlaps resolved longest first), a number
is a number, a content word (verb, noun, proper noun, adjective) is its
lemma and POS tag, and a function word is its POS tag. The shingles are
the one-hop arcs (head, relation, dependent, direction), at depth 2 the
two-hop chains, and the core-argument frame of every head with a core
argument (`nsubj`, `obj`, `iobj`, `ccomp`, `xcomp`, `obl`); an arc that
leaves the item keeps only the outside head's POS tag. Every hash is
seeded with the POS, relation and entity tag sets, so sketches made
under different schemas are in different hash namespaces and agree only
by chance. An item with no treelet (one word, or no arc inside it) keeps
its word count and has the empty MinHash signature (every lane
`u32::MAX`, `hash::is_empty_signature`), which `NearDuplicates`,
`cross_duplicates` and `hash::jaccard` treat as similar to nothing, an
empty row of another item included; an index over the band keys must
skip such rows the same way. `shingle` holds the treelet
depth, `exact` hashes the lowercased forms with their tags, and `shape`
the sequence of nodes. `NearDuplicates<L>` and `cross_duplicates` link
the instance as they link word sketches, and the search engine indexes
its band keys the same way (`analysis/group/tests/syntax.rs`).

Every chunker record under `analysis/eval/records/` splits sentences with
the rule detector (`turbo-sentdetect:rules`); the records the tables below
read were taken on CPU at one commit, each directory holding its run log.

Multi-level retrieval (`analysis/eval/records/turbo-chunker-254-200-level-*`,
`all-MiniLM-L6-v2`, `--max 254 --target 200`, plain structure) nDCG@10:

| Level, vectors | scifact | nfcorpus | arguana | qasper | gutenqa |
| --- | --- | --- | --- | --- | --- |
| chunk, text | 0.6502 (9134) | 0.3179 (6826) | 0.4944 (11166) | 0.2823 (10727) | 0.8464 (62843) |
| chunk, local | 0.6499 | 0.3176 | 0.4917 | 0.2827 | 0.8461 |
| chunk, contextual | 0.6600 | 0.3230 | 0.4925 | 0.2756 | 0.8438 |
| section, text | 0.6502 (9134) | 0.3179 (6826) | 0.4944 (11166) | 0.2842 (10339) | 0.8396 (61161) |
| section, local | 0.6499 | 0.3176 | 0.4917 | 0.2848 | 0.8392 |
| section, contextual | 0.6600 | 0.3230 | 0.4925 | 0.2774 | 0.8384 |
| document, text | 0.6402 (5183) | 0.3094 (3633) | 0.5015 (8674) | 0.2519 (416) | 0.3161 (100) |
| document, local | 0.6518 | 0.3167 | 0.4872 | 0.2328 | 0.6238 |

### Hybrid BM25 + dense retrieval, structure, and larger embedders

Hybrid fusion sweep across `scifact`, `nfcorpus`, `arguana`, and `qasper`:

| Chunker | Fusion | `scifact` | `nfcorpus` | `arguana` | `qasper` | Mean | Gate vs stage-0 (3 baselines) | Gate vs `bm25-document` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| `turbo-chunker-254-200` | `weighted` `w = 0.35` (default) | `69.07` | `34.22` | `51.49` | `37.64` | `48.10` | PASS (3/4, 4/4, 4/4) | PASS (3/4, `qasper` `-0.13`) |
| `turbo-chunker-254-200` | `weighted` `w = 0.38` | `68.97` | `34.19` | `51.05` | `38.08` | `48.07` | PASS (3/4, 3/4, 4/4) | PASS (3/4, `qasper` `+0.32`) |
| `turbo-chunker-254-200` | `weighted` `w = 0.40` | `68.86` | `34.04` | `50.91` | `38.25` | `48.02` | PASS (3/4, 3/4, 4/4) | PASS (3/4, `qasper` `+0.49`) |
| `turbo-chunker-254-200` | `weighted` `w = 0.45` | `68.61` | `33.86` | `50.66` | `38.92` | `48.01` | PASS (3/4, 3/4, 4/4) | PASS (3/4, `qasper` `+1.16`) |
| `turbo-chunker-254-200` | `weighted` `w = 0.50` (untuned 50/50) | `68.09` | `33.50` | `50.35` | `39.35` | `47.82` | PASS (2/4, 2/4, 4/4) | PASS (3/4, `qasper` `+1.58`) |
| `turbo-chunker-254-200` | `rrf` `k = 60, w = 0.50` (untuned RRF) | `67.84` | `34.09` | `49.78` | `36.59` | `47.08` | PASS (2/4, 2/4, 4/4) | FAIL (3/4, `qasper` `-1.17`) |

Held-out `bm25_weight` selection (`Hybrid::choose_bm25_weight_held_out`,
`analysis/eval/tests/heldout_hybrid.rs`,
`analysis/eval/records/heldout-hybrid-955/heldout-hybrid-955.json`):

| Set | Chosen `bm25_weight` | Selection queries | Selection nDCG@10 | Held-out queries | Held-out nDCG@10 | Held-out dense (`0.0`) | Held-out BM25 (`1.0`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `scifact` | 0.20 | 150 | 0.6860 | 150 | 0.7269 | 0.6667 | 0.6506 |
| `nfcorpus` | 0.30 | 162 | 0.3438 | 161 | 0.3472 | 0.3188 | 0.2868 |
| `arguana` | 0.30 | 703 | 0.5162 | 703 | 0.5179 | 0.4938 | 0.4474 |
| `qasper` | 0.60 | 726 | 0.4050 | 725 | 0.3854 | 0.2706 | 0.3678 |

### Chunker v1 and evidence gate

Chunker v1 is `turbo-chunker --max 254 --target 200 --clauses` with
`--retrieval hybrid`, all-MiniLM-L6-v2 (manifest `0f17adc4`). `--clauses`
splits a sentence over `--max` at clause punctuation and else by token
windows. Records at `8051f4d7`, six sets, under
`analysis/eval/records/v1-clauses-172/<backend>/<name>/`, with the gate
and cut reports in `reports/` (`analysis/eval/src/chunk_gate.rs`):

| Set | recall@10 vs sw-5 | contained@10 vs sw-5 | evidence cut through, v1 / sw-5 | nDCG@10 vs best baseline, mean (high end) |
| :--- | ---: | ---: | ---: | ---: |
| qasper | +5.68 (+4.44..+6.95) | +13.78 (+12.05..+15.56) | 7.7% / 51.0% | -1.31 (-0.01) CPU, -1.27 (+0.02) Level Zero, -1.29 (+0.01) CUDA, sandbox semantic |
| gutenqa | +10.80 (+9.11..+12.52) | +12.05 (+10.18..+13.92) | 5.8% / 9.0% | +0.01 (+0.44), fixed-tokens |
| conteb-squad | reported: 98% short | | 0.1% / 0.2% | -0.68 (+0.08), sandbox semantic |
| scifact | | | | -1.34 (-0.03), sentence windows |
| arguana | | | | -0.68 (-0.16), CUDA -0.57 (-0.02), fixed-tokens |
| nfcorpus | | | | +0.39 (+0.99), CUDA +0.34 (+0.93), sentence windows |

Structure ablation (`--structure none`, `plain`, and `markdown`) at `--max 254 --target 200`:

| Structure | scifact | nfcorpus | arguana | qasper | gutenqa |
| --- | --- | --- | --- | --- | --- |
| none | 0.6502 (9134) | 0.3179 (6826) | 0.4944 (11166) | 0.2763 (9378) | 0.8465 (62817) |
| plain | 0.6502 (9134) | 0.3179 (6826) | 0.4944 (11166) | 0.2823 (10727) | 0.8464 (62843) |
| markdown | 0.6502 (9134) | 0.3179 (6826) | 0.4944 (11166) | 0.2826 (10686) | 0.8466 (62842) |

Larger embedders with `turbo-chunker --max 254 --target 200`, nDCG@10:

| Embedder | Retrieval | `scifact` | `nfcorpus` | `arguana` | `qasper` | Mean |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| all-MiniLM-L6-v2 | dense | `65.02` | `31.79` | `49.44` | `28.23` | `43.62` |
| bge-small-en-v1.5 | dense | `70.55` | `35.14` | `62.63` | `30.15` | `49.62` |
| bge-base-en-v1.5 | dense | `73.75` | `36.57` | `64.17` | `30.19` | `51.17` |
| all-MiniLM-L6-v2 | hybrid, `w = 0.35` | `69.07` | `34.22` | `51.49` | `37.64` | `48.10` |
| bge-small-en-v1.5 | hybrid, `w = 0.35` | `70.56` | `34.85` | `58.40` | `38.78` | `50.65` |
| bge-base-en-v1.5 | hybrid, `w = 0.35` | `72.25` | `36.04` | `60.18` | `38.86` | `51.83` |

Query instruction ablation on `bge-small-en-v1.5` and `bge-base-en-v1.5`, nDCG@10:

| Embedder | Retrieval | Query | `scifact` | `nfcorpus` | `arguana` | `qasper` | Mean |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| bge-small-en-v1.5 | dense | none | `70.55` | `35.14` | `62.63` | `30.15` | `49.62` |
| bge-small-en-v1.5 | dense | instruction | `70.21` | `35.12` | `61.26` | `31.09` | `49.42` |
| bge-base-en-v1.5 | dense | none | `73.75` | `36.57` | `64.17` | `30.19` | `51.17` |
| bge-base-en-v1.5 | dense | instruction | `73.90` | `36.65` | `62.63` | `31.00` | `51.04` |
| bge-small-en-v1.5 | hybrid, `w = 0.35` | none | `70.56` | `34.85` | `58.40` | `38.78` | `50.65` |
| bge-small-en-v1.5 | hybrid, `w = 0.35` | instruction | `70.44` | `35.14` | `57.49` | `38.93` | `50.50` |
| bge-base-en-v1.5 | hybrid, `w = 0.35` | none | `72.25` | `36.04` | `60.18` | `38.86` | `51.83` |
| bge-base-en-v1.5 | hybrid, `w = 0.35` | instruction | `71.74` | `36.43` | `59.15` | `39.16` | `51.62` |

### Encoder audit and optional Granite download

The licence audit does not establish a permissive training lineage for
`all-MiniLM-L6-v2`, `BAAI/bge-base-en-v1.5`, or `minishlab/potion-base-8M`
([licences.md](licences.md)). `ibm-granite/granite-embedding-30m-english` is an
optional local encoder (`bundle/recipes/granite-embedding-30m-english.json`):
Apache-2.0 weights, CC BY-SA training inputs, and web-scraped and IBM-internal
text requiring explicit user acceptance ([zoo.md](zoo.md), "Granite requires an
explicit download decision"). Under the document-chunker dense retrieval gate on
CPU at `MODEL` precision (`analysis/eval/records/granite-embedding-30m-document`,
`all-minilm-l6-v2-document`, and `potion-base-8m-document`), Granite leads
`all-MiniLM-L6-v2` on all four BEIR sets:

| set | granite-embedding-30m-english | all-MiniLM-L6-v2 | potion-base-8M |
| --- | ---: | ---: | ---: |
| scifact | 0.7172 | 0.6402 | 0.4914 |
| nfcorpus | 0.3282 | 0.3094 | 0.2305 |
| arguana | 0.5562 | 0.5015 | 0.3625 |
| qasper | 0.2767 | 0.2519 | 0.1970 |
| mean | 0.4696 | 0.4258 | 0.3204 |

`ibm-granite/granite-embedding-small-english-r2` and
`ibm-granite/granite-embedding-97m-multilingual-r2`, IBM's second
generation, are optional local encoders under the same explicit download
decision (`bundle/recipes/granite-embedding-small-english-r2.json`,
`bundle/recipes/granite-embedding-97m-multilingual-r2.json`; [zoo.md](zoo.md)).
Both are 12-layer, 384-wide ModernBERT encoders; the 97M has a SiLU gate and
a 180,000-token multilingual vocabulary cut from GPT-OSS's tokenizer. Under
the same gate (`analysis/eval/records/granite-embedding-small-english-r2-document`,
`granite-embedding-97m-multilingual-r2-document`, and
`bge-small-en-v1.5-document`, whose recipe puts its query instruction in front
of each query), the small English R2 has the best mean of the small encoders
and leads on every set but `arguana`, where `bge-small-en-v1.5` leads. The
four sets are English only; no multilingual set is registered, so the 97M is
measured here on English alone:

| set | small-english-r2 | 97m-multilingual-r2 | bge-small-en-v1.5 | granite-30m-english | all-MiniLM-L6-v2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| scifact | 0.7477 | 0.6910 | 0.6968 | 0.7172 | 0.6402 |
| nfcorpus | 0.3623 | 0.2900 | 0.3478 | 0.3282 | 0.3094 |
| arguana | 0.5624 | 0.5329 | 0.6241 | 0.5562 | 0.5015 |
| qasper | 0.2831 | 0.2683 | 0.2399 | 0.2767 | 0.2519 |
| mean | 0.4889 | 0.4456 | 0.4771 | 0.4696 | 0.4258 |

`turbo-train-recipes static-embed` ships as experimental tooling for static
embedding table initialization and contrastive training (`0.3354` untrained on
`scifact`).

### Evaluation sets and static-to-contextual cascade records

Evaluation datasets registered under `analysis/eval/src/sets/`:

| Set | Source | Licence | Spans | Digests |
|---|---|---|---|---|
| `scifact`, `nfcorpus`, `arguana` | BEIR layout, from MTEB's plain copies at a recorded revision | CC BY-SA 4.0 (BEIR dataset cards) | none | recorded |
| `legalbench-rag-mini` | a shared folder, placed by hand (the recorded copy: the byte-exact Hugging Face mirror `awinml/legalbench-rag` at `2b9c248b`, its `SHA256SUMS` verified) | MIT for the benchmark; the documents under their sources' terms | code points, converted after Python's newline translation; the mini subset is chosen with a port of CPython's `random` | none in the set (no stable file URLs); the records pin the read files' manifest digest |
| `conteb-covid-qa` | Parquet | none for the article text, so refused | the judged chunk | not recorded yet |
| `conteb-squad` | Parquet, ConTEB's SQuAD set (`illuin-conteb/squad-conteb-eval`, revision 8f81cbd), validation split | CC BY-SA 4.0 (SQuAD over Wikipedia; downloaded at use, never bundled) | the judged chunk | recorded |
| `gutenqa` | Parquet | MIT (dataset card) | the quoted passage | recorded |
| `hicbench` | no copy that can be fetched | none stated, so refused | quoted sentences | none |
| `qasper` | gzip tar, test split | CC BY 4.0 | quoted evidence, located by paragraph or text | recorded |

Static-to-contextual cascade records across BEIR sets and GutenQA:

| Set | Arm | Recall@10 | nDCG@10 | Contextual scored/query |
|---|---|---|---|---|
| scifact | Static only | 0.3325 | 0.2564 | 0 |
| scifact | Contextual only | 0.4650 | 0.3726 | 12387 |
| scifact | Cascade C=5 | 0.4650 | 0.3726 | 8534 |
| scifact | Cascade C=64 | 0.4650 | 0.3726 | 12387 |
| nfcorpus | Static only | 0.0537 | 0.1255 | 0 |
| nfcorpus | Contextual only | 0.1254 | 0.2655 | 21088 |
| nfcorpus | Cascade C=5 | 0.1254 | 0.2660 | 11841 |
| nfcorpus | Cascade C=64 | 0.1254 | 0.2655 | 21088 |
| arguana | Static only | 0.3600 | 0.2280 | 0 |
| arguana | Contextual only | 0.3700 | 0.2502 | 9564 |
| arguana | Cascade C=5 | 0.3700 | 0.2502 | 7659 |
| arguana | Cascade C=64 | 0.3700 | 0.2502 | 9564 |

GutenQA (100 documents, 339,809 level units, 50 queries):

| Arm | Recall@10 | nDCG@10 | Contextual scored/query |
|---|---|---|---|
| Static only | 0.4800 | 0.2806 | 0 |
| Contextual only | 0.6200 | 0.4374 | 339809 |
| Cascade C=5 | 0.5800 | 0.4105 | 968 |
| Cascade C=64 | 0.6000 | 0.4268 | 11651 |

- `analysis/embed/tests/sentence_vectors_native.rs` runs the native rule
  sentence detector, subword annotator and sentence-vector step on the
  generated local tiny-BERT fixture. It checks exact source byte spans,
  empty and whitespace inputs, Unicode and CRLF handling, all 32 vector
  components against the crate-local native snapshot within 2e-6, and
  unit norms. No downloaded model, retired sentence model, or JVM output
  is used. This is an integration regression test, not a trained-model
  accuracy or external-peer parity result.

## Content-addressed incremental DAG execution

`Analyzer` (`analysis/core/src/analyzer.rs`, `analysis/core/src/analyzer/incremental.rs`, `analysis/core/src/doc/digest.rs`) supports Bazel-like content-addressed incremental execution and provenance-skip caching across both in-memory `Document` instances and exported/imported `DocumentGraph` payloads:

1. **Stage dependency declarations and DAG validation**:
   - `Annotator::requires(&self) -> &[KeyId]` and `Annotator::produces(&self) -> &[KeyId]` declare each annotator's required upstream keys and produced output keys (`Key::id` is `const fn`).
   - `Analyzer::validate_dag(&self)` (and `Builder::validate_dag(&self)`) verifies at build time that every layer name maps to one Rust type, no two stages produce the same `KeyId`, every required upstream key has a producer, every aligned output's anchor is valid, and no cycle exists.
2. **Chained 256-bit SHA-256 provenance and content digests (`Document::provenance_digest`, `Document::content_digest`, `DocumentGraph::layer_provenance_digest`)**:
   - Every layer added to `Document` computes a deterministic 256-bit SHA-256 (`[u8; 32]`) chained `ProvenanceDigest` over `(annotator_id, version, config_hash, model_ref, source_view_text_digest, sorted_view_read_digests, sorted_upstream_input_layer_digests)` alongside a deterministic structural 256-bit `ContentDigest` and `InputSnapshotDigest` (`upstream_content_hash`).
   - Exporting a `Document` via `export(&doc, &codecs)` to binary `DocumentGraph` wire bytes (`to_bytes`) and importing it back (`DocumentGraph::from_bytes` + `import`) preserves identical chained provenance digests on every view and layer.
3. **$O(1)$ incremental stage skipping and parallel branch execution (`Analyzer::analyze_incremental`)**:
   - `Analyzer::analyze_incremental(&self, doc: &mut Document) -> Result<IncrementalReport, Error>` walks topological stage levels: if all `produces()` keys of a stage are present on `doc` with matching chained provenance digests and upstream content hashes, the stage is skipped in $O(1)$ (`StageCacheStatus::Skipped`).
   - When an upstream stage's `config_hash`, `model`, or output changes, `analyze_incremental` invalidates and recomputes that stage and all transitive downstream dependents while leaving unaffected upstream stages and sibling branches untouched.
   - Independent stages at the same topological level execute concurrently on `std::thread::scope` and merge into canonical stage order, producing byte-identical `DocumentGraph` wire payloads to `Analyzer::run_sequential`.
   - `analysis/core/tests/incremental_dag.rs` verifies $O(1)$ skipping across `DocumentGraph` wire round-trips, selective downstream invalidation on mid-pipeline `config_hash` / `model` / content mutations, and bit-identical wire output between parallel and sequential DAG execution.
4. **Locality and edit splicing (`Analyzer::run_spliced`, `analysis/core/src/analyzer/splice.rs`, `analysis/core/src/splice.rs`)**:
   - `Annotator::locality(&self) -> Locality` declares what a step's outputs depend on: `Locality::Document` (the default) or `Locality::Partition(key)`, a promise that the output for each item of the partition layer (`Sentences`, `Structure`) is a pure function of the inputs inside that item. The tokenizers, `PosTagger`, `DictionaryLemmatizer`, `DependencyAnnotator` and `CrfNameAnnotator` declare `Partition(Sentences)`. The analyzer computes each step's effective locality at build time from the pipeline: `Partition(P)` only when every layer the step reads is the source text, `P` itself, or the output of another step whose effective locality is `Partition(P)`; a step that writes a view, reads a document-wide layer (`Chunker` reads the document-wide `Boundaries`, so it stays `Document` and runs whole), or reads another output of `P`'s producer, is `Document` whatever it declares. `Analyzer::localities` lists the declared and effective pair per step.
   - `Analyzer::run_spliced(&self, base: &Document, new_text, alignment: &Alignment) -> Result<(Document, SpliceReport), Error>` runs the pipeline over an edited text. The alignment maps the base source text to the new text (edits made one after another compose with `Alignment::compose`) and is checked against both texts byte for byte (`Error::Source` on a mismatch). Document-wide steps run as in `run`. A partition-local step is spliced only when it is cacheable, every output it writes is complete on the base with a provenance that matches the step as it is now (annotator, version, configuration hash, model, inputs), every layer it reads other than the partition layer and the source text was itself spliced in this run, and the partition layer's producer on the base has the provenance the current pipeline gives it; otherwise it runs whole, and the steps that read its outputs run whole after it. A spliced step has its outputs copied from the base on every partition no edit touched (an insertion at an offset from a partition's start to its end touches it, and a touched partition dirties its neighbours) whose span maps to exactly one new partition and whose partition item, moved to the new text, has the new item's fingerprint (spans, nested items and payload, through `Layer::content_sha256`; a document-wide producer may change an untouched partition's payload because of an edit elsewhere, and such a partition is dirty), with spans moved by the partition's offset and indexes by the layers they point into, and computed again only on windows of the dirty partitions, each a document of the window's text seeded with the slices of the partition layer and of its producer's other outputs as computed on the new text, so a window never reads a base layer or re-runs the partition layer's producer. Every spliced layer goes through the checked `Document::add` with the step's provenance, so the result is what `run` makes on the new text, provenance digests included, and a following `analyze_incremental` skips every stage. The `SpliceReport` lists the windows per partition layer and, per step, whether it ran whole, was spliced, or had to run whole and why (a stale or absent base output, a step that is not cacheable, an input that was not spliced, no splicer for an output, an item or index that left its partition, a failed window).
   - A layer is spliceable when it implements `Splice` (`empty_like`, `append` through a `SpliceCx` that maps spans and indexes) and returns `Splicer::<Self>::boxed()` from `Layer::splicer`; `Sentences`, `Structure`, `Tokens`, `PosTags`, `Lemmas`, `Dependencies` and `Entities` do. A step whose output has no splicer is re-run whole and the report says so.
   - `analysis/core/tests/splice.rs` checks, through the `DocumentGraph` export, that the spliced document is identical to a from-scratch run for a replacement inside a sentence, an insertion at a sentence boundary, a deletion across one, a merge, a split, several edits at once and composed edits, that only the dirty windows ran, that a base made by another configuration of a step, or by a step that is not cacheable, is computed again (with an edit and with the unchanged text aligned to itself) along with everything that reads it, that a partition layer from another configuration of its producer is not trusted and a partition whose payload changed with an edit elsewhere is dirty (with a stable control), and that a declaration the pipeline cannot bear is downgraded at build time.

The four-set long-document follow-up, its pinned contract adapters,
recovered structural screen and grouped uncertainty protocol are documented
in [eval-long-documents.md](eval-long-documents.md).

The frozen four-set result is **FAIL**: Qasper and GutenQA pass the evidence
gate; CUAD and ContractNLI do not. All four nDCG@10 floors pass under both
raw and correctly grouped uncertainty. See the full result, query coverage,
per-query oracle diagnostics and retained failures in
[eval-long-documents.md](eval-long-documents.md). The old +2 document-ranking
diagnostic remains separate; its three baseline comparisons all fail.
