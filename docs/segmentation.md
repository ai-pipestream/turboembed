# Sentence and token segmentation (`turbo-sentdetect`, `turbo-sat`, `turbo-tokenize`)

Sentence segmentation and tokenization turn a `View` into the `Sentences`
(`turbo:sentences`), `Structure` (`turbo:structure`), `Tokens`
(`turbo:tokens`), `WordTypes` (`turbo:word-types`), and `Readings`
(`turbo:readings`) layers in `turbo-analysis-layers` and
`turbo-tokenize-layers`. All offsets are UTF-8 byte offsets on character
boundaries into the view they annotate.

## Paragraph and sentence segmentation (`turbo-sentdetect`)

`turbo-sentdetect` (`analysis/sentdetect/`) provides paragraph detection and
three sentence segmenters plus classified abbreviation inventories:

| Detector | Module | Description |
|---|---|---|
| `ParagraphDetector` (`paragraph_spans`) | `analysis/sentdetect/src/paragraph.rs` | Splits a view on blank lines into paragraph `Block` items in `Structure` (`turbo:structure`) |
| `RuleSentenceDetector` (`RuleSplitter`, `UnpunctuatedSplitter`) | `analysis/sentdetect/src/rules/mod.rs` | UAX #29 sentence boundaries refined with per-language `Rules`, `AbbreviationInventory` (`AbbreviationPreset`), bracket/quote balancing, list-marker suppression, unit/initial guards, and unpunctuated script fallback (`UNPUNCTUATED_SCRIPTS`) |
| `NewlineDetector` (`newline_spans`) | `analysis/sentdetect/src/newline.rs` | Line-oriented sentence splitter writing one sentence per non-blank line into `Sentences` (`turbo:sentences`) |
| `SentenceDetector` (`SentenceModel`) | `analysis/sentdetect/src/me/mod.rs` | Maximum-entropy end-of-sentence classifier over candidate punctuation positions (`EndOfSentence`) and abbreviation dictionaries, writing `Sentences` (`turbo:sentences`) and `Confidence<Sentences>` |

The maxent detector preserves explicit model punctuation. Without it, the
trainer and loader share language-aware defaults, including Arabic `؟` and
Japanese `。！？`. The default detector scores strong Unicode terminators even
without a following space; if accepted, the split stays after the terminator
and any immediately following closing punctuation. The model still decides
whether to split. Changing defaults does not add learned weights to an
existing archive.

### Rule and abbreviation-inventory sentence detection

`RuleSentenceDetector` and `RuleSplitter` start from Unicode Standard Annex #29
(`UAX #29`) sentence breaks (`analysis/sentdetect/src/rules/uax29.rs`) and
refine them using:

- Per-language abbreviation and title tables (`Rules`,
  `analysis/sentdetect/src/rules/tables.rs` and
  `analysis/sentdetect/src/rules/languages.rs`),
- Classified abbreviation inventories (`AbbreviationInventory`,
  `AbbreviationInventories`, `AbbreviationClass`, `AbbreviationPreset`,
  `ContextRule`, `Verdict`, `analysis/sentdetect/src/inventory/mod.rs`),
- Balanced parentheses, brackets, and quotation marks
  (`analysis/sentdetect/src/rules/brackets.rs`),
- Numbered and bulleted list-item guards
  (`analysis/sentdetect/src/rules/lists.rs`), and
- Numeric unit and initialism suppression
  (`analysis/sentdetect/src/rules/units.rs`).

### Neural Segment Any Text (`turbo-sat`)

For unpunctuated, ASR, or noisy conversational text where punctuation rules
under-segment, `SatAnnotator` (`SatOptions`, `SatProvider`, `Scored`, `Head`,
`rule_detector_with_sat`, `rule_splitter_with_sat` in `analysis/sat/src/lib.rs`)
scores each token's sentence-boundary probability on the core's encoder over
wtpsplit's overlapping windows, moves each cut to a grapheme cluster boundary,
and writes `Sentences` (`turbo:sentences`) (with `Scored` also writing
`Confidence<Sentences>`).

### Opt-in contextual quote checks for Japanese and Chinese

For the native analysis library, use
`turbo_sat::QuoteContextDetector::open(tag, bundle, &options)` with an explicit
SaT bundle and a Japanese or Chinese language tag, then add the detector to
an `Analyzer`. Configured native pipelines can register
`SatQuoteContextProvider` and use the step name `sat-quote-context`, with the
bundle directory as its location and a required `language` option. Device
and precision use the same options as `sat` (CPU by default). This is not a
server preset. If the bundle cannot be opened or scoring fails, the selected
step returns an error rather than running another detector.

The step starts with the regular rule spans. It considers a cut only where a
matched quote containing final question or exclamation punctuation is
immediately followed by Han, Hiragana or Katakana text. The quotes it reads
are the corner brackets `「」` and `『』` and the curly quotes `“”` and `‘’`,
for either language, and the text inside the quote may be in any script.
Other closers, such as the title marks `《》` and `〈〉` or fullwidth straight
quotes, are not read, so the rules alone decide there. It gives the document
to the selected model, with its normal window and threshold, rather than
feeding it already separated spans. A cut can be removed when the exact
quote endpoint was scored and the model places the punctuation, closer, and
following text in one sentence. The step neither adds model cuts nor changes
plain rules, ordinary SaT, non-CJK policies, whitespace-separated cuts, or
paragraph boundaries. The seam between adjacent quotes is outside this mode:
a closing mark followed by an opening mark can be two separate turns or two
quotes governed by one clause. Keep these authored contrasts for future work:

| Text | Expected source UTF-8 spans | Current source UTF-8 spans |
| --- | --- | --- |
| `「行く？」「行きます。」彼女は笑った。` | `[0, 15), [15, 36), [36, 57)` | `[0, 36), [36, 57)` |
| `「行く？」「行きます。」を続けて読み上げた。` | `[0, 66)` | `[0, 36), [36, 66)` |

For a future turn scorer, evaluate both cut positions with the whole clause,
not just the pair of marks. Require native-reviewed positive and negative
examples of speaker changes, coordinated quotations, and following
attribution before choosing a decision rule.

The focused integration test uses the explicit native entry point on CPU:

```sh
TURBO_TEST_SAT_BUNDLE=/path/to/sealed/sat-3l \
TURBO_TEST_QUOTE_DOCUMENTS=/path/to/document-boundaries.tsv \
cargo test --locked -p turbo-sat --test quote_context -- --include-ignored --nocapture
```

Use the sealed SaT-3L artifact with the manifest recorded by the test and the
frozen `document-boundaries.tsv` from the authored document evaluation. This
test records standalone, embedded, and nested quote witnesses; it is not a
trained-model result on natural documents or a default-rules fix.

## Tokenization (`turbo-tokenize` and `turbo-tokenize-layers`)

`turbo-tokenize` (`analysis/tokenize/`) segments a `View` (or each sentence in
`Sentences`) into `Tokens` (`turbo:tokens`), and optionally writes word-type
and morphological reading columns into `WordTypes` (`turbo:word-types`) and
`Readings` (`turbo:readings`):

| Tokenizer | Module | Description |
|---|---|---|
| `WhitespaceTokenizer` (`whitespace_spans`) | `analysis/tokenize/src/whitespace.rs` | Splits on Unicode `White_Space` runs |
| `SimpleTokenizer` (`simple_spans`) | `analysis/tokenize/src/simple.rs` | Splits on transitions between alphabetic, numeric, whitespace, and punctuation character classes |
| `WordTokenizer` / `UntypedWordTokenizer` (`word_tokens`, `word_spans`, `word_boundaries`) | `analysis/tokenize/src/uax29/mod.rs` | Unicode Standard Annex #29 word-boundary segmenter writing `Tokens` and `WordTypes` (`turbo:word-types` with `WordType`), or spans alone |
| `GlinerWordTokenizer` | `analysis/tokenize/src/gliner/mod.rs` | The word splitter of GLiNER checkpoints configured with the Python whitespace splitter: runs of word characters joined by single hyphens, and every other non-space character as its own token, with CPython 3.12 (Unicode 15.0) character classes ([gliner.md](gliner.md)) |
| `TokenizerMe` (`TokenizerModel`) | `analysis/tokenize/src/me/mod.rs` | Maximum-entropy boundary classifier inside whitespace-delimited units (`WhitespaceUnits`) with an `AlphaNumeric` skip optimization, writing `Tokens` and `Confidence<Tokens>` |
| `UnigramSegmenter` (`UnigramLexicon`, `UnigramMode`) | `analysis/tokenize/src/unigram/mod.rs` | Dictionary-plus-Viterbi unigram word segmenter with out-of-vocabulary character HMM for Chinese (`cmn`, [unigram-chinese.md](unigram-chinese.md)) |
| `LatticeTokenizer` / `LatticeAnalyzer` (`MecabDictionary`, `DictionaryFormat`) | `analysis/tokenize/src/lattice/mod.rs` | Double-array trie and connection-cost matrix Viterbi morphological segmenter for Japanese and Korean, writing `Tokens`, `PosTags`, `Lemmas`, and `Readings` (`turbo:readings`) |
| `ComplexSegmenter` / `DictionaryWordTokenizer` / `UntypedDictionaryWordTokenizer` (`ComplexScript`, `dictionary_word_tokens`) | `analysis/tokenize/src/complex/mod.rs` | UAX #29 word segmenter with ICU4X dictionary segmentation for Thai, Lao, Khmer, and Burmese runs |
| `Detokenizer` (`DetokenizerDictionary`, `DictionaryOperation`, `Operation`) | `analysis/tokenize/src/detok.rs` | Rebuilds untokenized text from `Tokens` using per-token merge operations (`MergeToRight`, `MergeToLeft`, `MergeBoth`, `NoOperation`, `RightLeftMatching`) |

### Script-specific tokenizers

- **Chinese (`UnigramSegmenter`, `analysis/tokenize/src/unigram/mod.rs`)**:
  builds a word lattice over `UnigramLexicon` and decodes the minimum-cost path
  with a 4-state (`B`, `M`, `E`, `S`) character HMM fallback for unknown words
  ([unigram-chinese.md](unigram-chinese.md)).
- **Japanese and Korean (`LatticeTokenizer`, `LatticeAnalyzer`,
  `analysis/tokenize/src/lattice/mod.rs`)**: builds a word lattice over a
  double-array trie, character-category grouping table (`chardef`), and
  token-to-token connection matrix (`matrix`), decodes the minimum-cost path
  with Viterbi, and writes surface tokens to `Tokens`, part-of-speech tags to
  `PosTags`, lemmas to `Lemmas`, and reading/pronunciation columns to
  `Readings` (`turbo:readings`). Zero-copy prebuilt images
  (`analysis/tokenize/src/lattice/prebuilt/mod.rs`) load directly from aligned
  byte slices without heap allocation during lookup.
- **Southeast Asian complex scripts (`ComplexSegmenter`,
  `DictionaryWordTokenizer`, `UntypedDictionaryWordTokenizer`,
  `analysis/tokenize/src/complex/mod.rs`)**: segments Thai, Lao, Khmer, and
  Burmese runs while preserving extended grapheme cluster boundaries
  (`analysis/tokenize/tests/complex_graphemes.rs`).

## Testing, accuracy, and speed

- **Sentence segmentation tests**:
  - `analysis/sentdetect/tests/conformance.rs`,
    `analysis/sentdetect/tests/abbreviations.rs`,
    `analysis/sentdetect/tests/rules_tables.rs`, and
    `analysis/sentdetect/tests/inventory_languages.rs` verify boundary
    precision across abbreviations, initials, ellipses, nested quotes, and 35+
    languages.
  - `analysis/sentdetect/examples/throughput.rs` and
    `analysis/sentdetect/examples/inventory_whitespace_timing.rs` measure
    sentence detection throughput in MiB/s.
  - `analysis/sat/tests/unpunctuated_eval.rs` and `analysis/sat/tests/speed.rs`
    verify `SatAnnotator` sentence boundary F1 on unpunctuated text and batch
    throughput.
- **Tokenization tests**:
  - `analysis/tokenize/tests/wordbreak.rs` verifies `WordTokenizer` and
    `word_boundaries` against the official Unicode `WordBreakTest.txt`
    conformance vectors.
  - `analysis/tokenize/tests/unigram_chinese.rs` and
    `analysis/tokenize/tests/unigram_sighan.rs` evaluate `UnigramSegmenter`
    Chinese word segmentation F1 on UD GSD and SIGHAN Bakeoff benchmarks
    ([unigram-chinese.md](unigram-chinese.md)).
  - `analysis/tokenize/tests/lattice_prebuilt.rs`,
    `analysis/tokenize/tests/lattice_readings.rs`, and
    `analysis/tokenize/tests/lattice_allocations.rs` verify `LatticeTokenizer`
    and `LatticeAnalyzer` segmentation, `Readings` (`turbo:readings`) columns,
    and zero-allocation prebuilt dictionary lookup.
  - `analysis/tokenize/tests/complex_eval.rs` and
    `analysis/tokenize/tests/complex_graphemes.rs` verify `ComplexSegmenter` and
    `DictionaryWordTokenizer` Thai, Lao, Khmer, and Burmese F1 and
    grapheme-cluster invariants.
  - `analysis/tokenize/tests/detok.rs` verifies `Detokenizer` and
    `DetokenizerDictionary` span and text reconstruction.

### Multilingual document regression baseline

`analysis/sentdetect/tests/fixtures/document-boundaries.tsv` contains short
authored regression documents, not natural text or training data. Each row
records the case ID, language tag, half-open UTF-8 byte, UTF-16 unit, and
Unicode scalar spans, and the exact source text. Each span list uses
comma-separated `start:end` pairs. Retain the sentence's punctuation and
adjacent closing quotation marks, but exclude leading, trailing, and
inter-sentence whitespace. Do not normalize the source before calculating
offsets. The offset test checks all three coordinate sets independently
against the original text.

Run the baseline through the native `Analyzer` and `RuleSentenceDetector`
with explicit language tags on CPU:

```sh
cargo test --locked -p turbo-sentdetect --test document_boundaries -- --nocapture --test-threads=1
```

The authored set checks eight languages. The baseline was measured on the
unchanged detector at `9d613d6ddf5602d6caada63c635a1fc7d1ae8805`. Exact matches
compare complete source byte spans. Boundary precision, recall, and F1 count
the starts of all sentences except the first, so a one-sentence output does
not receive credit for an interior boundary. The separate
`document-rules-baseline.tsv` records measured outputs, not gold annotations.
On this set, 13 of 15 documents match exactly. Japanese and Chinese each
have one extra split at an embedded quoted question. Preserve both failures
in the receipt without rewriting their gold spans. When a detector changes,
inspect the printed report and update the receipt only to reflect measured,
reviewed changes. A passing replay means behavior matches the recorded
baseline; it does not mean every gold document passes.

This run uses no model. Native maxent and SaT were not evaluated; no bundled
per-language model availability or quality is inferred. Use a separate
natural-document corpus with pinned sources, license metadata, and fluent
reader review before drawing conclusions about accuracy. Do not import
third-party text into the portable authored fixture set, train on the
evaluation, or combine authored and natural-document scores.
