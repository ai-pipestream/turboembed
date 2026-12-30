# Document entity graph

`DocumentEntities` (`turbo:document-entities`, in `turbo-analysis-layers`)
is one row per real-world entity of a document, consolidated across the
layers that mention it. `EntityConsolidator` (in `turbo-entity-linker`)
builds it.

## What each entity carries

| Field | From |
| --- | --- |
| `canonical_name` | the best knowledge-base link's name, else the longest name |
| `kind` | the entity tag with the most score among its names |
| `kb_id` | the best `LinkedEntities` link, if any |
| `geo_coord`, `country_code` | the most confident `Locations` resolution over one of its names |
| `mentions` | every name and coreference mention, in text order, with its `Entities` row, the representative flag and its head role |
| `role_counts` | subject, object, modifier and other heads from `Dependencies` (UD relations, subtype ignored) |
| `mean_sentiment`, `sentiment_mentions` | mean `positive - negative` of the explicit `Aspects` on its mentions |
| `confidence` | the best name score or link score, clamped to `[0, 1]` |

`relations` lifts every `Edges<Entities, Entities>` row to the entities its
arguments belong to, so a relation found on `Lincoln` or on a pronoun's
name is a relation of `Abraham Lincoln`. Rows of one subject, object and
kind merge into one, with the best score and the number of rows as
`support`. An edge within one entity is dropped.

## How names become entities

Only `Entities` is required; every other input is optional and recorded in
the provenance only when present. Names and mentions are merged by:

1. coreference chains (`Groups<Mentions>`, `Groups<Entities>`);
2. the same knowledge-base id;
3. the same folded surface (case and whitespace) and kind;
4. overlapping spans of the same kind;
5. a one-word name and the only longer name of its kind it ends
   (`Obama` with `Barack Obama`, but not when `Michelle Obama` is there
   too).

Rules 3 to 5 are `ConsolidatorConfig::surface_merge` and `alias_merge`,
both on by default. A coreference group with no name (pronouns only) is
not an entity.

## Evaluation

`analysis/entity-linker/tests/consolidate_eval.rs` scores pairwise
precision, recall and F1 of which names are one entity, against gold
clusters, on six short documents (13 gold pairs), one with a tagger error
(a person tagged as a place) the surface merge cannot undo.

| Inputs | P | R | F1 |
| --- | --- | --- | --- |
| no merges | 1.000 | 0.000 | 0.000 |
| coreference chains only | 1.000 | 0.385 | 0.556 |
| name merges only | 0.857 | 0.462 | 0.600 |
| default (both) | 0.929 | 1.000 | 0.963 |

The fixture is small and hand-built; it shows the merges complement each
other, not how they do on any corpus.

## Ontology concept linking

`OntologyProvider` (in `turbo-entity-linker`) links `Entities` mentions to
concept IRIs in an external concept scheme or ontology loaded from a path
or byte slice the caller supplies (no ontology datasets are bundled):

- **SKOS** (Turtle and RDF/XML): `skos:prefLabel`, `skos:altLabel`,
  `skos:hiddenLabel`, `skos:definition`, `skos:broader`, `skos:narrower`,
  `skos:related`, and BCP 47 language tags (`@lang`, `xml:lang`).
- **OWL classes** (Turtle and RDF/XML): `owl:Class` and `rdfs:Class`
  subjects with `rdfs:label`, `skos:definition` (or `rdfs:comment`), and
  named `rdfs:subClassOf` parents.
- **Apache Ossie YAML**: `name` (or `concept`), `iri` (or `IRI`, with
  `prefixes` expansion), `description`, `aliases`, `extends`, and
  `relationships`.

`SchemeReadOptions` validates every loaded scheme strictly and refuses by
name:

- duplicate concept IRIs (`SchemeError::DuplicateConceptIri`);
- a concept with no preferred label (`SchemeError::MissingLabel`);
- a concept with no preferred label matching a requested language filter
  (`SchemeError::NoLabelInRequestedLanguages`).

At load time, `ConceptEncoder` embeds each concept's canonical passage
(preferred labels, distinct alternative labels, and definitions) on the
configured device (CPU or GPU) in batched forward passes and stores the
vectors in `turbo-vector-index` (`VectorIndex`). `broader`, `narrower`,
`related`, and `subClassOf` links are symmetrized across the scheme into
`related_ids` for document-level coherence scoring.

During analysis, `EntityVectors` (in `turbo-analysis-embed`) pools
`Vectors<Entities>` on the device from the document's `Subwords` windows
via `turbo_embed_write_ranges`, and `EntityLinker` queries
`OntologyProvider` in place with no device transfers during linking.
Candidates come from both normalized alias lookup and dense
nearest-neighbour search, carrying the concept IRI as `kb_id`, the scheme
identifier as `provider_id`, and exact cosine similarity in
`vector_score`.

`analysis/entity-linker/tests/ontology_eval.rs` evaluates 44 mentions (exact
labels, acronyms, surface-divergent paraphrases, polysemous aliases, and
out-of-domain `NIL` distractors) against a 32-concept W3C SOSA, DCAT, and
clean-energy SKOS Turtle scheme:

| Mode | Encoder | P | R | F1 |
| --- | --- | --- | --- | --- |
| alias match alone | none | 1.000 | 0.650 | 0.788 |
| hybrid (alias + dense + coherence) | deterministic CI index | 1.000 | 1.000 | 1.000 |
| hybrid (alias + dense + coherence) | `nomic-ai/nomic-embed-text-v1.5` (CUDA) | 0.950 | 0.950 | 0.950 |

## Concept tag layer (`turbo:concepts`) and interchange exports

`Concepts` (`turbo:concepts`, in `turbo-analysis-layers`) stores linked concept
occurrences keyed directly by scheme identifier and canonical RFC 3987 absolute
concept IRI rather than surface text:

| Column | Meaning |
| --- | --- |
| `spans` | continuous or multi-fragment occurrence span (`Overlap::Any`) |
| `scheme_id` | validated concept scheme identifier owning `concept_iri` |
| `concept_iri` | canonical RFC 3987 absolute IRI of the linked concept |
| `pref_label` | preferred display label selected for the requested or detected language |
| `score` | disambiguation score in `[0.0, 1.0]` |
| `provider_id` | identifier of the `OntologyProvider` or `ConceptProviderEntry` that produced the link |
| `candidate_path` | `ConceptCandidatePath` (`alias`, `dense`, or `both`) recording how the winning concept was retrieved |
| `input_source` | `ConceptInputSource` (`entity`, `keyword`, or `noun_chunk`) recording which occurrence family supplied the span |

`ConceptTagger` (in `turbo-entity-linker`) runs one or more `ConceptProviderEntry`
instances (dense + alias `OntologyProvider` or encoder-free alias-only
`ConceptScheme`) over caller-selected document inputs (`Entities`,
`turbo:keywords`, and `NP` noun chunks from `PhraseChunks` or derived from
`PosTags` and `Dependencies`), reusing precomputed `Vectors<Entities>` when
compatible or batch-encoding occurrence slices through `ConceptEncoder`.

In `turbo-formats`, `JsonLdFormatter` (`jsonld`) emits `"turbo:concepts"` with
`"@id"` set to `concept_iri`, and `parse_jsonld_concepts` round-trips those
IRIs, metadata columns, and UTF-8 / UTF-16 / code-point spans back into a
validated `Concepts` layer on `ViewId::SOURCE`. `ConceptsJsonlFormatter`
(`concepts-jsonl`) and `ConceptsCsvFormatter` (`concepts-csv`) export the layer
as LF-terminated JSON Lines and RFC 4180 CRLF CSV respectively.

## Vocabulary capture and ontology training

`VocabularyEvidenceStore`, `VocabularyEvidenceHook`, `EvidenceCaptureStep`, and
`OntologyTrainer` (in `turbo_entity_linker::vocabulary_capture`) capture
domain vocabulary that an existing concept scheme does not yet cover, propose
versioned SKOS revisions (`OntologyRevision`), and publish dense embeddings
(`ConceptEmbeddingSet`) directly into `OntologyProvider` and `ConceptTagger`.

`VocabularyEvidenceStore` is keyed by `(folded_surface, language)`, stores
monotonically versioned incremental snapshots in the `TEVS0002` binary codec,
and retains counts, kinds, scores, `(doc_id, byte_span)` pointers, and at most
one bounded context sentence per entry rather than copies of full documents.
Every analysis layer present on an ingested document enriches the store without
changing the trainer. Documents come in as a `Document` (through
`EvidenceCaptureStep`) or over `TurboSinkService.StreamDocuments`, as a
`TypedDocumentResult`, as binary `DocumentGraph` bytes, or as the
`DocumentGraph` outcome that `AnalyzeStream` returns:

| Layer | Evidence saved | Decision it informs |
| --- | --- | --- |
| `Entities`, open-span NER | entity kind and score per mention | concept type and branch alignment under top concepts |
| `PosTags`, `Lemmas`, `Terms` | lemma and part-of-speech pattern | canonical `prefLabel` selection and merging inflected variants |
| `Dependencies`, `PhraseChunks` | head noun, compound modifiers, appositions, copulas (`X is a Y`) | `skos:broader` targets and appositive `skos:altLabel`s |
| `Mentions` coreference, `Abbreviations` | co-referring mentions and long/short pairs | `skos:altLabel` synonyms and acronyms on one concept |
| `Edges<Entities, Entities>` relations | relation kind and target term | `skos:related` links and taxonomic `is_a` parents |
| `LinkedEntities`, `Concepts` | existing concept IRI, scheme id, and score | `skos:altLabel` proposals on known seed concepts vs. new concepts |
| `Categories`, `Language`, `DocumentDate` | domain category, BCP 47 tag, first/last seen dates | domain scoping, language-tagged labels, and trend timestamps |
| `Keywords` (`turbo:keywords`), glossary misses | YAKE / TextRank salience and document frequency | candidate selection and cluster salience ranking |

The store reads the default instance of each layer. `Words`, coreference
chains, and relation or abbreviation edges under the default name that index
another instance of their layer (the tokens of a second tokenization, a gold
entity layer) are left out: their indices are not indices into the default
layers.

`PiiFilterConfig` is enabled by default: spans overlapping `turbo:pii` mentions
that were not exempted by an existing `PiiCandidates` allow rule are never
saved as candidate terms or context sentences. Opting out a specific PII kind
(or disabling the filter globally) requires a non-empty `permission_ref`
(refused by parameter name when blank), records `PiiTag { kind, permission_ref }`
on the evidence, propagates those tags onto every concept, label, and
definition built from it, and saves the active `PiiFilterConfig` on the output
`OntologyRevision`. At training time, `OntologyTrainer` re-evaluates stored
term, seed, and context-sentence `PiiTag`s against the run's effective
`PiiFilterConfig` before it builds `OntologyRevision` or `ConceptEmbeddingSet`.
When a PII kind is filtered out later, that drops the labels and extractive
definitions that carry it, seed concepts left without a label, links to dropped
concepts, the `DecisionEvidence` rows that quote it, and the tag itself.

On the server, `TurboOntologyTrainerService` (`turbo.ontology.v1`) configures
evidence capture and optional automatic snapshot training intervals
(`ConfigureOntologyEvidence`), inspects store snapshots
(`GetVocabularyEvidenceStatus`), trains new revisions (`TrainOntology`, with
optional live registration into `ConceptSchemes`), and lists or fetches stored
revisions and `ConceptEmbeddingSet` vectors (`ListOntologyRevisions`,
`GetOntologyRevision`).

### Feeding and keeping the store

One server analyzes and another captures. The second serves the document sink
and is where the ontology calls go:

```
turbo-kserve --listen 0.0.0.0:8082 --admin --model bundle=/models/nomic,device=cuda:0,sessions=1 \
  --ontology-trainer-sink --ontology-trainer-dir /data/ontology
turbo-kserve --listen 0.0.0.0:8081 --model bundle=/models/ner,device=cuda:0,sessions=4 \
  --sink-endpoint http://trainer:8082
```

Every document the first server completes on an `AnalyzeStream` call reaches
the store, and with `--sink-documents` those of `AnalyzeDocumentProgressive`
too (docs/grpc-sink.md). A document whose text was withheld for PII adds
nothing.

With `--ontology-trainer-dir` the store is kept in `evidence.tevs` there. The
file is the whole store, about half a kilobyte a term, so documents do not
write it. One task does, at most once a second and for at most a twentieth of
the time, however large the store is. `ConfigureOntologyEvidence` saves before
it answers, and a server that stops saves last. A server that is killed loses
the documents that came in since the last save. When the file cannot be
written, `VocabularyEvidenceStatus.snapshot_error` says why, the server logs
it, and the write is tried again; the documents stay in memory meanwhile.

The file holds the evidence, the PII filter and the default language. Beside it
`revisions/` holds one file for each of the last 64 trained revisions with its
embeddings, and `auto_train.pb` the automatic training settings. They are
written when a revision is trained and before `ConfigureOntologyEvidence`
answers, and read when the server starts, so a restart loses neither and the
next automatic run builds on the last revision. A file that cannot be read
refuses the start and is named. A copy of the directory of a stopped server is
a backup of everything. Under a PII opt-in the revisions hold the names that
were opted in, as the evidence does. Without `--ontology-trainer-dir` all of
it stays in memory.

A document counts once, by its id. One that is sent again adds what it did not
hold before and raises no count. A document without an id always counts. To
know a document again the store keeps every id and, for each term, the
documents it was in, so the store and its file grow with the documents sent
and not with the vocabulary alone. `EvidenceCaptureStep` numbers the documents
it is given, and each of them counts. Terms are read from the default layers
only: entities under another name, such as those of each voter beside the
consensus, add none.

Automatic training runs beside the streams: the document that reaches the
interval starts it and does not wait. One run goes at a time, and when the
interval is reached again meanwhile one more follows. A run that was going
when `ConfigureOntologyEvidence` changed the settings publishes nothing. One
that fails puts its reason in `VocabularyEvidenceStatus.auto_train_error`. A
server that stops waits for the run that goes. One run compares at most 16,384
candidate groups with each other; the rest, those in the fewest documents, are
candidates of their own.

A concept whose label is personal data gets an IRI that does not say it
(`PersonalConcept-<snapshot>-<n>`), and the evidence of a concept that links to
it names the kind of link and that IRI only. The label and its tag are on the
concept itself. A seed concept keeps the IRI it came with: when that IRI says
a word of the label (`Smith_Alice`, `asmith`), a concept without a tag does
not keep its link to it.

`analysis/entity-linker/tests/ontology_vocabulary_eval.rs` holds out 8 of 20
SKOS concepts plus 4 seed `skos:altLabel`s across a 20-document clean-energy
and grid-telemetry corpus and compares text-only evidence against full analysis
evidence:

| Evidence mode | Encoder | Proposed concepts | Held-out concepts | Held-out labels (`pref` + `alt`) | Seed `altLabel`s | Held-out `broader` links |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| text-only (`turbo:keywords` YAKE) | `nomic-ai/nomic-embed-text-v1.5` | 5 | 2/8 (25.0%) | 2/21 (9.5%) | 0/4 (0.0%) | 1/8 (12.5%) |
| full analysis (POS, lemma, deps, coref, NER, relations, linker) | `nomic-ai/nomic-embed-text-v1.5` | 10 | 8/8 (100.0%) | 21/21 (100.0%) | 4/4 (100.0%) | 8/8 (100.0%) |
