# Quality consumers

The quality consumers depend on the TextQuality and SpanQuality layers and
on the span joins in `turbo-analysis`.

## Conditional steps and execution reports

`quality_gate(view, min_score, forbidden)` checks the default TextQuality's
view, composite floor and forbidden bits. `lexical_quality_gate` checks density
and MTLD floors. The `_on` forms accept a named quality key. Direct predicate
evaluation returns false on missing quality, a mismatched view or invalid
thresholds. `ConditionalStep::from_predicate` automatically declares the quality
key as a required input and includes the rule, view, thresholds and flags in
the configuration hash. Existing closure constructors retain their behavior.

```rust,ignore
use turbo_analysis::{Bound, ConditionalStep, ViewId};
use turbo_analysis_layers::{QualityFlags, quality_gate};

let gated_step = ConditionalStep::from_predicate(
    "clean-enough",
    quality_gate(ViewId::SOURCE, 0.6,
        QualityFlags::MOJIBAKE_SUSPECT | QualityFlags::NAV_BOILERPLATE),
    Bound::new(expensive_annotator),
);
```

Add TextQualityAnnotator to the same Analyzer, or declare the appropriate
quality key with `given` when quality arrives on input documents.
`Analyzer::run_with_report` runs once and returns each document's ordinary
result alongside an ExecutionReport. It lists output keys and their actual
Complete, Skipped or Failed statuses in pipeline stage order. None explicitly
means no output record. It does not infer timings. Integration tests execute
real rule sentence-detector steps behind both gates and check skipped output,
named dependencies, configuration identity and failed-input propagation.

## Filtering chunks and retrieval candidates

`QualityChunkFilter::new(min_score, forbidden)` reads Chunks, SpanQuality and
Sentences. Bind its output to a different Chunks instance:

```rust,ignore
Bound::new(QualityChunkFilter::new(0.5, QualityFlags::NAV_BOILERPLATE)?)
    .write(0, "clean")
```

A chunk is rejected if any nonempty actual fragment overlaps a failing quality
row. Fragment gaps do not count. Uncovered text and empty chunks remain eligible;
missing coverage is not evidence of poor quality. Every retained column stays
aligned. Parent indices are remapped to the nearest retained ancestor, or None
if every ancestor was dropped. Sentence ranges continue to refer to the input
Sentences instance; bind input slot 2 when that instance is named.

`Cascade::retain_by_quality` applies the same rule before either stage-1
shortlist consumes its budget and before contextual reranking. Repeated calls
intersect eligibility; an invalid call leaves existing eligibility unchanged.
The quality mask uses `Spans::join_overlapping` and prefix counts of bad rows,
so each returned overlap range takes constant time without enumerating all
pairs. Arbitrarily ordered query fragments use stable radix sorting. Total work
and memory are O(F + S + C), for F fragments, S quality rows and C candidates.

## Fractional content term counts

`ContentTermCounter::<L, B>::new().with_quality()` adds SpanQuality as a required
input and writes DensityTermStats<L>. The ordinary counter continues to write
the original integer TermStats<L>. A token in boilerplate contributes zero;
otherwise its quality row's information_density is its contribution. Region
membership follows the existing term-counter policy: the token's start must
fall in the region. Uncovered tokens contribute one. Zero-density terms do not
enter tf, effective length or df. Fractional weights are never rounded away.

DensityTermStats has floating tf and effective lengths, integer df for positive
rows, and standard graph codecs at View, Sentences, Structure, Chunks and Levels
scope. Import validates sparse columns, vocabulary bounds and exact alignment.
`DensityCollection::new(stats, vocabulary)` computes N, mean effective length and
df without counting empty effective units. Its online mean avoids overflow when
large finite lengths are averaged. Use the existing Query constructor with
this collection, then `stats.score(&query, unit)` to retain fractions in BM25.
Single-unit scoring validates only that row rather than rescanning every unit.
The score uses scaled division to avoid overflowing a finite denominator.

The Cascade's existing lexical input remains its original TermStats-based
space; density scoring is an explicit separate path. Tests cover actual
indexing/counter pipelines, 0/0.25/0.5/1 contributions, boilerplate exclusion,
effective df and collection length, large finite values, BM25 results, byte-exact
graph roundtrips and malformed fractional counts. Contextual-stage control-flow
tests use deterministic vector inputs and make no claim of trained model
accuracy or hardware speed.

## Original and rewritten quality in a search projection

`ProjectSearchDocument` answers the quality of a document per view, in
`SearchDocumentProjection.quality.views`: the noise, artifact, whole-view
text quality and per-region span quality (`SPAN_QUALITY`) figures of the
source text under the label `ORIGINAL`, and those of every view made
from it (a normalization, a PII rewrite) under `REWRITTEN`. Each
`SearchSpanQualityRow` states `[span_start, span_end)` in the measured
view's own coordinates (`SearchViewQuality.view_id`, bounded by
`SearchViewQuality.text_len`) and the requested `OffsetMode`, never
mapped onto `target_view`. A consumer reads a figure or region row
together with its label, its `view_id` and its `lineage_views`, and
never infers the measured text from the view the answer is on.

The two are two measurements. Redacting a value changes character
ratios, readability, lexical diversity, region boundaries and the noise
and artifact counts, so a rewritten figure says nothing about the
original document and an original figure says nothing about what an
index of the rewrite holds. Both are heuristic signals about their own
text. Neither is a calibrated accuracy measure.

Where the figures come from:

- A pipeline can measure a view itself. Bind the sentence detector, the
  tokenizer, `TextQualityAnnotator`, `NoiseScorer` and `ArtifactDetector`
  to the view, and write named instances for any view but the source:

  ```rust,ignore
  use turbo_analysis::Bound;
  use turbo_normalize_layers::TextQualityAnnotator;
  use turbo_pii::rewrite::REDACTED;

  Bound::new(TextQualityAnnotator)
      .read(0, REDACTED.name) // the view
      .read(1, "rewritten")   // its own tokens
      .read(2, "rewritten")   // its own sentences
      .write(0, "rewritten")
      .write(1, "rewritten")
  ```

  The projection lists those instances as they are and measures nothing.
- A projection that is asked to (`measure_quality` on the request,
  `SearchProjectionAsk::measure_quality` in process,
  `--sink-search-quality` on the sink) measures the source view and the
  view the answer is on, where the document holds no measurement made
  from that view alone. It writes `turbo:noise`, `turbo:artifacts`,
  `turbo:text_quality` and `turbo:span_quality` instances named
  `search:original` and `search:rewritten` on a copy of the document
  that lives for the one answer. It reuses what the pipeline measured,
  in any state, and reuses a view's own complete sentences and tokens.
  A view without them is split by the rule sentence detector and the
  UAX #29 word tokenizer. The fallback rule sentence detector chooses
  its language from a complete, determined (non-empty, non-`und`)
  `turbo:language` layer on the measured view or on an ancestor view up
  to the source whose text and layer lineage may leave under the
  disclosure (refusing malformed tags on consulted layers), then the
  request's `quality_language` (`SearchProjectionAsk::quality_language`,
  `--sink-search-quality-language`), then `"en"`; a valid language code
  with no dedicated rule set falls back to the root rules (`und`), and
  the measurement's `sentences_model_ref` names the `models` entry of the
  split it read, whose `config_hash` records which rules ran. That is at most
  five linear passes over each of the two texts, and none for a document
  measured on both views.

What a consumer may read follows the PII disclosure of the answer, not
the request for measuring. On a document holding PII the original's
figures leave only with the source text (`pii_output.full_text`, which
the server's policy must allow). With `rewritten_text` alone an original
the document holds is `WITHHELD`, one it does not hold is not measured
and stays `UNASSESSED`, and the rewrite's figures are given when they
were made from the rewrite alone. A copy of a source layer projected
onto the rewrite view, or a rewrite measurement that read a source
layer, lists more than one view in `lineage_views` and is `WITHHELD`
with the source. `UNASSESSED`, `WITHHELD`, `FAILED` and `ASSESSED` are
four answers: a zero figure is a measured zero, and one side is never
filled in from the other.

The unlabelled fields 1 to 9 of `SearchQualitySummary` keep their
earlier meaning, the default instances' figures whichever view they
were measured on. New consumers read `views`. The quality gates, the
chunk filter and the fractional term counts above read the layer
instances a pipeline wrote and are not changed by any of this: the
instances a projection measures are not on the caller's document.
