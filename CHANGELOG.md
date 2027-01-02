# Changelog

What changed in each release of turboembed, newest first. Every pull
request that changes the C ABI, the gRPC services, the server's flags or
variables, the bundle format, or what a release archive or image holds
adds a line under the top heading, in one of **Added**, **Changed**,
**Fixed** or **Breaking**, with its pull request number. What each of
those may contain in a minor or a patch release is in docs/release.md,
Versions and compatibility.

The top heading is the next release. Once it is tagged, a new heading
for the release after it goes above it.

## v0.2.0 (not yet tagged)

### Breaking: PII and the result envelope (#1879)

v0.1.0 shipped no `turbo.*` protos (its only service was the Open
Inference Protocol), so these break no v0.1.0 client. They change
`turbo.result.v1` in place on main: a client generated from a main
commit before them must be regenerated where a line says
**Regenerate: yes**.

- `PiiMention` carries its kind as `kind_ref` (`PiiKindRef`: a stable
  `PiiKindId` or a custom kind index) and its tier as the
  `PiiConfidenceTier` enum `confidence`, and its value as `PiiValue`;
  the string `kind`, `confidence_tier` and clear `normalized` fields
  (1, 2, 3) are deprecated and a mention that sets any of them is
  refused (#1914, #1918). **Regenerate: yes.**
- `LayerWireStatus` is renumbered with `LAYER_WIRE_STATUS_UNSPECIFIED = 0`,
  and a layer that sends `UNSPECIFIED` is refused (#1913). **Regenerate:
  yes**: stubs from before it read every status under the wrong name.
- The string `status_detail` is replaced by the typed `LayerError`
  (with `LayerErrorKind`) in three messages, each old field reserved:
  `TypedLayer.status_detail` (4) by `error` (11), `ViewInfo.status_detail`
  (3) by `error` (6), and `LayerInfo.status_detail` (4) by `error` (10)
  (#1913). **Regenerate: yes**: a reader generated before it finds no
  failure reason, and must move from the `status_detail` accessors to
  `error`.
- Results are findings only by default: PII values, the source text
  and rewritten text leave the server only when the request's
  `PiiOutputOptions` asks and the server's `--pii-output-allow` allows
  it (#1918). **Regenerate: yes**, to send `PiiOutputOptions`; a
  client that sends none gets findings only.
- `InspectDocumentGraph` refuses a graph whose layers name a view the
  graph does not hold, and validates PII layers and view chains before
  projecting (#1911). **Regenerate: no.**
- A `TypedDocumentResult` that withholds the source of a document
  holding PII (no `pii_output.full_text`) carries no unkeyed digest of
  it: `input.raw_bytes_digest`, `input.source_text_digest`,
  `result.result_id` and `result.content_digest` are empty,
  `result.graph_bytes_len` is 0, every `LayerProvenance` and
  `LayerReceipt` is listed without its digests, and a view keeps its
  `text_digest` only when its text may leave. The progressive stream's
  terminal receipt follows the same rule. `RoundTripTypedDocument`
  refuses a result that withholds its text and carries those digests. A
  short value could be recovered from them by hashing guesses (#2403).
  **Regenerate: no**: the fields are still there, left empty.
- `DocumentGraph` binary export (`TGRF`) bumps `FORMAT_VERSION` from 2
  to 3 for the typed `ErrorRecord::OverLimit` wire tag (error tag 12),
  and `TypedDocumentResult.result_identity.graph_format_version` reports
  3. Format 1 and 2 `.tgrf` / `.bin` graphs are refused with
  `ExportError::UnsupportedVersion` by the gRPC services
  (`AnalyzePipelineRequest.initial_graph`, `RoundTripDocumentGraph`,
  `InspectDocumentGraph`), the C ABI TGRF entry points and the Rust
  readers; stored v2 graphs must be regenerated (#2134, #2140, #2155).
  **Regenerate: no**: the stored graphs are made again, not the stubs.

### Added: PII and the result envelope (#1879)

- Reversible PII protection behind the `turbo-pii` feature `reversible`:
  `AesGcmEncryptor` (AES-256-GCM tokens bound to kind and context) and
  `Ff1Encryptor` (FF1 format-preserving encryption, NIST SP 800-38G).
  `PiiStrategy` gains `PII_STRATEGY_AES_256_GCM = 10` and
  `PII_STRATEGY_FF1 = 11` for the edits they write (#1885).
- With `reversible`, `RewriteStrategy::AesGcm` and `RewriteStrategy::Ff1`
  put both encryptors in a `RewritePolicy`, per kind. Their key enters the
  policy's configuration hash only as an HMAC under a fixed label (#1885).
- The server's `pii-reversible` cargo feature: the redaction policy arms
  `aes_256_gcm` (`PiiAesGcmStrategy`, field 14) and `ff1`
  (`PiiFf1Strategy`, field 15, with `PiiFf1Alphabet`), each naming a key
  registered with `--pii-encryption-key ID:VERSION:PATH`
  (`TURBO_KSERVE_PII_ENCRYPTION_KEYS`), a registry of exactly 32-byte keys
  kept apart from the token keys. A server built without the feature
  does not know the arms (#1885).
- Ciphertext value release: `--pii-grant FINGERPRINT:ciphertext:KINDS`
  releases `PII_VALUE_FORM_CIPHERTEXT` from `InspectDocumentGraph` as
  `PiiValueCiphertext` (scheme `turbo-pii-aes-256-gcm-v1`), AES-256-GCM
  under the active encryption key (`--pii-encryption-key-active`,
  `TURBO_KSERVE_PII_ENCRYPTION_KEY_ACTIVE`, among several), bound to the
  kind's exact code, its case kept (#2148). `--pii-output-allow` accepts
  `ciphertext`. Needs the `pii-reversible` feature (#1885).
- The result envelope: `InputIdentity`, `ResultIdentity`,
  `LayerProvenance`, `ViewChain`, `EditRun` and `MappingPayload` on
  `TypedDocumentResult`, so a result names what it was computed from
  and how each view maps back to the source (#1912).
- `ProcessingReceipt` and `LayerReceipt` with `ProcessingStatus`,
  `TruncationReason` and the byte ranges each detector covered (#1913).
- Stable PII kind ids (`PiiKindId`), `PiiConfidenceTier`,
  `PiiDetectorRef` and `TypedLayer.custom_pii_kinds` (field 12)
  (#1914).
- C ABI PII rows carry their numeric kind: with
  `turbo_analyzer_desc.flags` bit `TURBO_ANALYZER_PII_KIND_IDS` every
  PII row sets `TURBO_SPAN_PII_KIND` and holds a `TURBO_PII_KIND_*` id,
  or `TURBO_PII_KIND_CUSTOM_BASE` plus a custom-table index, in
  `token_start`. Off by default, so existing callers see the same rows.
  Java `TurboSpanView` and `TurboSpanData` read it as `piiKindCode()`,
  `piiKind()` and `piiCustomKindIndex()` (#1964).
- C ABI PII rows carry their detector identity, evidence facts and
  optional score through `turbo_analysis_result_pii_spans` and
  `turbo_analysis_result_pii_facts` (`turbo_pii_span`,
  `turbo_pii_fact`), and `turbo_analyzer_desc.flags` bit
  `TURBO_ANALYZER_PII_DETAIL` exposes `turbo:pii-candidates` rows
  through `turbo_analysis_result_pii_candidates` (`turbo_pii_candidate`),
  with no value or label text. Java `TurboSpanView` and `TurboSpanData`
  read `piiDetector()`, `piiEvidence()` and `piiScore()`, and
  `TurboAnalysisResult.piiCandidates()` reads candidates under
  `Config.withPiiDetail(true)` (#1941).
- Rewrites as derived views: the redacted text is a `ViewChain` over
  the source view (`TypedLayer.native_view`, field 10) and every edit is
  a `PiiEditAnnotation` in the `turbo:pii-edits` layer (`pii_edit`,
  field 98) (#1915).
- Candidate decisions and evidence: `PiiCandidateAnnotation`
  (`pii_candidate`, field 99), `PiiDisposition`, `PiiEvidence` (shape,
  checksum, label, deny-list and rule hits) and `PiiScore` (#1916).
- Disclosure options: `PiiOutputOptions` and `PiiValueForm` on
  `InspectDocumentGraph` and on sink items; `--pii-output-allow`
  (`TURBO_KSERVE_PII_OUTPUT_ALLOW`) sets the server ceiling and
  `--sink-pii-output` (`TURBO_KSERVE_SINK_PII_OUTPUT`) what the sink
  forwards (#1918).
- Java conformance smoke for the typed result in `clients/java`
  (`DocumentSmoke`), run in the proto lane (#1919).
- PII value release: per-client grants over mTLS (`--pii-grant`,
  `TURBO_KSERVE_PII_GRANTS`), keyed tokens (`PiiValueToken`,
  `--pii-token-key`, `--pii-token-key-active`,
  `TURBO_KSERVE_PII_TOKEN_KEYS`, `TURBO_KSERVE_PII_TOKEN_KEY_ACTIVE`),
  clear values, and an audit call before any value leaves
  (`turbo.audit.v1.TurboAuditService/RecordPiiAccess`, `--pii-audit-endpoint`,
  `--pii-audit-timeout-ms`, `TURBO_KSERVE_PII_AUDIT_ENDPOINT`,
  `TURBO_KSERVE_PII_AUDIT_TIMEOUT_MS`) (#1920).
- Fragment outcomes: `SpanFragment`, `FragmentMember` and `SpanOutcome`
  say what happened to every piece of a mention a rewrite touched
  (#1921).
- `turbo.result.v1.RedactionPolicy` (`turbo_pii_policy.proto`): typed
  per-kind rules, strategy entries with conditions, allow and deny
  lists, custom identifiers and a canonical policy digest (#1925).
- The `turbo-pii:redact` step and its dry run: a policy chosen per
  request or by name (`--pii-policy`) writes the redacted view and the
  edits layer, and a dry run writes only `PiiPlannedRewrite`
  candidates (#1927).
- `PiiDictionaryRef` resolves through the vocabulary store
  (`--vocabulary-dir`) by artifact id and sha256, in the
  `plain-word-list` and `headword-definition-tsv` formats, with typed
  refusals for a digest mismatch, a wrong format or an unreadable
  artifact. In a dictionary or inline map table, two keys equal once
  trimmed and folded refuse the policy (#1928).
- `PiiValueWithheld.reason` (field 1, `PiiWithheldReason`): each
  withheld mention says why, `NOT_REQUESTED` or `NOT_GRANTED`;
  `UNSPECIFIED` is refused, and `NOT_ALLOWED_BY_POLICY` is given by a
  per-kind policy ceiling (#1943). Release tokens are
  bound to the mention's kind, so one value under two kinds gives two
  tokens. Before the graph is read, a values request with no
  `operation_key` is refused with `TURBO_E_INVALID_ARGUMENT`, and one
  from a service granted the form for no kind with
  `TURBO_E_INVALID_STATE` (#1933).
- `PiiAccessMention.rule_id` (6), `policy_revision` (7) and
  `redaction_policy_digest` (8): each released mention names the
  redaction policy rule that covered it, and these feed the audit
  event id (#1928).
- `PiiKindRule.release_ceiling` (field 7, `PiiReleaseCeiling`) caps the
  value forms a release gives out for one kind; unset sets no limit and
  an empty set releases none. `InspectDocumentGraphRequest.pii_policy`
  (field 8, `PiiReleasePolicy`) names the policy a values request is
  released under, inline or by name; its digest must match the graph's
  `turbo:pii-edits`. A mention the ceiling excludes is withheld with
  `NOT_ALLOWED_BY_POLICY`, and the named policy's digest is part of the
  audit event's `policy_digest` (#1943).
- `--pii-require-recorded-policy`
  (`TURBO_KSERVE_PII_REQUIRE_RECORDED_POLICY`), off by default: a values
  request that names no `pii_policy` is refused when the graph's
  `turbo:pii-edits` recorded a policy digest (#1977).
- US identifier kinds, appended to `PiiKindId`: `vin` 31,
  `tracking-number` 32, `us-ein` 33, `url` 34 (#1959), `us-passport` 35,
  `us-drivers-licence` 36, `us-zip` 37 and `phone-extension` 38 (#1960),
  with checksum ids VIN 14, UPS mod 10 15, FedEx mod 11 16 and GS1
  mod 10 17 in `PiiChecksumAlgorithm`, the `Logistics`, `Web` and
  `PhoneExtension` extractors, and the `Logistics` and `Web` packs
  (#1878).
- `age` 39 and `street-address` 40, appended to `PiiKindId`
  (`TURBO_PII_KIND_AGE`, `TURBO_PII_KIND_STREET_ADDRESS`, Java `AGE`,
  `STREET_ADDRESS`), with the `Age` and `UsAddress` extractors
  (`turbo-pii:age`, `turbo-pii:us-address`): an age in years before
  `years old` or `y/o` or after `age` or `aged`, and a US street
  address with its unit, or a post office box (#1886).
- `date` 41 and `currency` 42, appended to `PiiKindId`
  (`TURBO_PII_KIND_DATE`, `TURBO_PII_KIND_CURRENCY`, Java `DATE`,
  `CURRENCY`), with the `Temporal` and `Money` extractors
  (`turbo-pii:temporal`, `turbo-pii:money`) and the opt-in `Dates` and
  `Money` packs, which `AllStructured` does not include: a calendar date
  naming a day or month, and an amount with its currency, read by
  the numeric crate's scanners (#1886).
- `state` 43 and `county` 44, appended to `PiiKindId`
  (`TURBO_PII_KIND_STATE`, `TURBO_PII_KIND_COUNTY`, Java `STATE`,
  `COUNTY`), with the `UsState` and `UsCounty` extractors
  (`turbo-pii:us-state`, `turbo-pii:us-county`) and the opt-in `Places`
  pack, which `AllStructured` does not include: a US state, District or
  territory by name, or by its USPS code after a state label or before a
  ZIP code, and a county or county equivalent of the Census Bureau's 2020
  county list (#1886); a USPS code before a ZIP code is a state by what
  comes before it (#2122). No letter, digit, combining mark or `_` may touch
  either end of a place name, so `x_Illinois` and `Cook County_x` hold
  none (#2089). A county name is compared in NFC, so a decomposed
  spelling finds its county (#2081).
- `city` 45, appended to `PiiKindId` (`TURBO_PII_KIND_CITY`, Java
  `CITY`), with the `City` extractor (`turbo-pii:city`) in the opt-in
  `Places` pack: a populated place of the bundled Natural Earth gazetteer
  directly before its US state or territory (`Springfield, IL`,
  `San Juan, PR`) or after a city label (`City: Phoenix`, `the city of
  Mobile`, `City: Springfield IL 62704`, `City: Mobile Alabama`). When a
  state follows a labelled city, the gazetteer must hold that place in
  that state rather than falling back to any place of that name,
  refusing 395,983 of 396,760 canonical `(name, state)` pairs (99.80%,
  such as `City: Mobile, IL`) at the cost of smaller US homonyms absent
  from the 1:10m table under that state (`City: Dublin, OH`). A bare
  city name is no mention (#1886, #2107, #2122).
- HIPAA Safe Harbor ZIP generalization: the `PiiZipSafeHarborStrategy`
  arm of `PiiRewriteStrategy` (`zip_safe_harbor`, field 11) and
  `PII_STRATEGY_ZIP_SAFE_HARBOR` (12) keep a ZIP code's first three
  digits, or `000` for a restricted area, and mask the rest; the HHS 2000
  Census table is bundled and a caller may pass its own (#1966).
- HIPAA Safe Harbor age aggregation: the `PiiAgeSafeHarborStrategy` arm
  of `PiiRewriteStrategy` (`age_safe_harbor`, field 12) and
  `PII_STRATEGY_AGE_SAFE_HARBOR` (13) keep an age of 89 or under and write
  every older age as `90+`; a mention that is not an age is masked
  (#1884).
- Date rewrites: the `PiiDateStrategy` arm of `PiiRewriteStrategy`
  (`date`, field 13) and native `DateRewrite` truncate a `date` mention to
  its year, shift it (fixed years, months and days, plus an offset a
  registered key chooses per context) keeping its written form, or write
  it relative to a reference date the caller passes, recording
  `PII_STRATEGY_DATE_YEAR` (14), `PII_STRATEGY_DATE_SHIFT` (15) or
  `PII_STRATEGY_DATE_RELATIVE` (16). A policy rule for `date` or
  `currency` turns on the opt-in `Dates` or `Money` pack of the
  `turbo-pii:pii` step (#1884).
- Safe Harbor date years: the `safe_harbor` mode of `PiiDateStrategy`
  (field 5, `PiiDateSafeHarbor` with a required `reference` date) and
  native `DateMode::SafeHarbor` keep a date's year, as the `year` mode
  does, but write every year 90 or more years before the reference year
  as one category (`1936 or earlier` for a 2026 reference), recording
  `PII_STRATEGY_DATE_SAFE_HARBOR` (17) (#2114).

### Changed: PII and the result envelope (#1879)

- The default structured pack (`AllStructured`) now also reports
  all eight new kinds: `vin`, `tracking-number`, `us-ein`, `url`,
  `us-passport`, `us-drivers-licence`, `us-zip` and `phone-extension`.
  `Contact` reports `phone-extension`, and `UsIdentity` reports
  `us-ein`, `us-passport`, `us-drivers-licence` and `us-zip`, so a caller
  of those packs gets more mentions than before. A `url` mention holds
  any digit run inside it, which drops some earlier `card`, `phone` and
  `uk-nhs` mentions inside web addresses. `us-passport` and
  `us-drivers-licence` need a label next to the value (#1959, #1960).
- `AllStructured` also reports `age` and `street-address`, and `Contact`
  reports `street-address` (#1886).
- The release audit refuses to send an event whose value form is
  `UNSPECIFIED` or unknown (#1928).
- docs/grpc.md records the PII and result envelope freeze: what is
  deprecated, what is reserved and which numbers stay unused (#1928).

### Added

- `AnalysisService` serves the pipeline step `turbo:clause-boundaries`
  (also selected by its layer, `turbo:clause-cuts`). With it in `steps`
  the chunker cuts a sentence longer than the chunk budget at clause
  boundaries, then between tokens, instead of returning it as one
  `over_budget` chunk. No profile runs it (#5241).
- `turbo:source-items`: the seed of a `pipestream_document` writes one
  entry per source item with text (its span, `self_ref`, `container_ref`,
  label and furniture flag). The layer is in the `DocumentGraph` and in the
  typed result as `SourceItemAnnotation` (typed annotation 105), so a
  client finds the items a chunk covers by span overlap (#5239).

- Open `index.html` in the unzipped manual to read the lessons and
  replay recorded answers offline. Build the same folder with
  `turbo-manual export --recorded out --base ./` (#4416).

- `turbo-manual record --text` records Views and offsets,
  Normalization, two paragraphs with subwords and four stem searches
  for offline readers (#4416).

- `turbo-manual record --values` adds the ledger and calendar to the
  offline exercises in the static manual (#4416).

- `turbo-manual record --money` saves the six currency exercises.
  `export --recorded` includes them alongside the nine CPU embedding
  exercises in the offline book (#4416).

- `turbo-manual record --embeddings` saves 9 Potion responses from
  the CPU. With `export --recorded-embeddings`, readers can replay those
  calls in the static manual without a running model server (#5167).

- `turbo-kserve --learn` starts the local lesson workbench, serves
  Potion on the CPU and keeps the catalog, vocabularies and training
  runs in a private temporary folder (#5164).

- `turbo-kserve` serves GLiNER and GLiNER2 packages with the encoder on
  an Intel NPU (`device=npu`, or `device=select` when no accelerator
  ranked before it loads the package). `turbo-bundle npu-encoder` adds the
  encoder's OpenVINO IR to a package, after checking the export's measured
  error and that it holds the package's own weights. A GLiREL package is
  refused there (#5237, docs/gliner.md).

- A bundle may hold the same OpenVINO IR at several frames, and a run
  takes the shortest one its rows fit. `turbo-bundle npu-encoder` adds one
  length a run. On an Arrow Lake NPU a served GLiNER call over 74 words
  takes 31 ms and not 55, one over 8 words 15 ms and not 47, and GLiNER2
  relations over short texts 28 ms and not 90 (#2922, docs/bundle.md,
  docs/gliner.md).

- The bundle format takes `BPE_PATTERN_O200K`, GPT-OSS's Split pattern
  (words cut where the case changes), and ModernBERT with
  `ACTIVATION_SILU` as its gate; a `bpe` tokenizer may have no
  SPECIAL_UNK when it has a SPECIAL_PAD and its file names no unknown
  token, a byte its vocabulary lacks then being dropped as upstream drops
  it and `turbo_tokenizer_info.unk_id` being -1. The catalogue adds IBM's
  `granite-embedding-small-english-r2` and
  `granite-embedding-97m-multilingual-r2`, both downloaded only after
  `--accept-terms` (#5031, docs/bundle.md, docs/zoo.md).
- `turbo-bundle make` builds the BGE v1.5 bundles (small, base, large)
  with a second NPU graph, `openvino-embeddings-f16`, which starts at
  word embeddings gathered on the host. A load still takes the token-id
  graph unless it names the other (#4918, docs/npu.md).
- `turbo_model_load_desc` loads a bundle with a `turbo_model_desc`,
  whose `graph_input` chooses among the bundle's artifacts for the
  device by where their graph starts (`TURBO_GRAPH_INPUT_TOKEN_IDS` or
  `TURBO_GRAPH_INPUT_EMBEDDINGS`). On an npu device the
  `TURBO_NPU_GRAPH_INPUT` variable makes the same choice for a load that
  names none, so the MiniLM bundle's host-gather IR runs without
  resealing it (#942, docs/npu.md).
- The zoo index lists `minishlab-potion-base-8m`, the potion-base-8M
  static model as a sealed encoder bundle (`TYPE_ENCODER_BUNDLE`,
  `CLASS_PERMISSIVE`), its files published in this repository's
  releases: the workbench installs it with nothing to accept, and
  `--model id=potion-base-8M` now fetches that bundle instead of
  sealing the recipe from its upstream files (#4459, docs/zoo.md,
  docs/licences.md).
- The zoo index lists the Spanish and Catalan word splitters,
  `turbo-es-ancora-split-xlm-roberta-base-1` and
  `turbo-ca-ancora-split-xlm-roberta-base-1`: one token split head each
  over `FacebookAI/xlm-roberta-base`, trained on UD Spanish-AnCora and UD
  Catalan-AnCora r2.16 (CC BY 4.0) and assembled with the encoder
  (`KIND_HEAD`, `COMPONENT_TOKENIZER`, `CLASS_PERMISSIVE`), their files
  published in this repository's releases. `WordSplitter::from_zoo_language`
  opens them for `es` and `ca` with nothing to accept; they cut clitics
  and contractions (`hacerse` into `hacer se`, `del` into `de el`). Test
  accuracy 0.9982 (es) and 0.9987 (ca), level with the majority baseline
  and ahead of it on words unseen in training (#1802, docs/licences.md).
- `LoadBundleRequest.accept_licences` (field 15): the licences the
  person loading a bundle has read and accepts for that load; a refused
  load names each licence still to accept in `turbo-licence` metadata,
  and the page's Load form asks the person to accept each before it
  loads again (#4527, #4529, docs/kserve.md, Licences at load).
- The manual: lessons as Markdown under `manual/`, listed in
  `manual/SUMMARY.md`, and the `turbo-manual` crate that renders them
  to HTML and checks them. A lesson carries a header, live blocks
  (`turbo run NAME`, `turbo figure NAME`, registered in
  `manual/blocks.md`) and code excerpts held to the source they quote.
  `turbo-manual check` reports each problem with its file and line, and
  `turbo-manual export OUT --base PREFIX` writes the lessons as static
  pages (docs/manual.md) (#4456).
- `turbo-kserve` serves GLiREL relation packages (`glirel.json`) on CPU
  and GPU devices for `turbo:zero-shot-relations`, beside GLiNER2, warms
  them on a config reload (`glirel_warm`), and adds `--catalog-user USER`
  (`TURBO_KSERVE_CATALOG_USER`) naming the start user whose catalog
  acceptances govern startup loads (#3861).
- `turbo-kserve` reloads its `--config` file on SIGHUP and on the new
  admin `AnalysisService.ReloadConfig` call: a model the file adds,
  changes or re-points (a bundle link aimed at a new directory) is loaded
  and warmed beside what serves, then every change is swapped in at once;
  requests holding a replaced or dropped load finish on it, health stays
  `SERVING`, and a replaced model keeps its metrics series. The file's
  profiles are checked against the models it would serve. A failed load
  or refused file changes nothing and `ReloadConfig` answers its
  `turbo-code`. The light build reloads on SIGHUP only (docs/grpc.md,
  Reloading the config file, #3520).
- A config reload warms the GLiNER and GLiNER2 packages it adds or
  replaces before the swap, as it warms bundles: one short input runs
  as a call runs it, its encoder on each encoder session once and the
  heads over the last run's states, and a package that loads but cannot
  run refuses the reload with its `turbo-code` while the old load serves
  (#4017).
- `turbo-kserve --model id=ID,device=...,sessions=N` (and `id` in a
  `--config` model or `TURBO_KSERVE_MODELS`) serves a model by its zoo
  id, model id or that id's last component: a zoo encoder bundle is
  fetched into the zoo cache with every file checked by size, SHA-256
  and SHA-512, and a catalogue recipe of a static model is fetched at its
  pinned commit and sealed once under `bundles/` in the catalog
  directory, else the zoo home; a second start fetches nothing, and
  holds the cached bundle to its recipe (the exact manifest sealing
  writes and the pinned files), so a valid bundle of another model, or
  an edited setting, at the key is refused. A model whose licence or terms need acceptance is refused
  before any fetch, on every start, unless `$USER` accepted them in the
  catalog's acceptance file, or the new `--accept-terms` flag records it
  (docs/kserve.md, Serving a model by id, #2444).
- A light build of `turbo-kserve`: `cargo build -p turbo-kserve
  --no-default-features --features kserve-lite` serves KServe v2
  (`ModelInfer` and the rest of `GRPCInferenceService`), health, the
  catalog and, of the analysis service, `Capabilities` and
  `ProjectChunks`, and links none of the crates only the other services
  use. Every other method answers `UNIMPLEMENTED`, and a flag or
  variable of a service it does not serve (`--sink-*`, `--pii-*` except
  `--pii-output-allow`, `--search-snapshot-sync`, `--training-dir`,
  `--vocabulary-dir`) is refused at start by name. The default build is
  the full server, behind the new default cargo feature `full`; a build
  that passed `--no-default-features` to get the full server without
  `catalog-http` and `tls` now adds `--features full`
  (docs/kserve-lite.md, #2428).
- `CapabilitiesResponse.methods` (field 7): the full gRPC path of every
  method the server answers, sorted, so a client can tell a light build
  from a full one and a server with a sink receiver from one without;
  a method that is not listed answers `UNIMPLEMENTED` (#2428).
- `/metrics` serves per-model series: session asks by priority lane and
  outcome (`turbo_kserve_model_session_requests_total`), the wait for a
  session (`turbo_kserve_model_queue_wait_seconds`) apart from each
  forward pass's device time (`turbo_kserve_model_device_seconds`), the
  session hold, and forward pass failures. It also serves
  `process_cpu_seconds_total`, `process_resident_memory_bytes`,
  `process_start_time_seconds`, `turbo_kserve_build_info`, and device
  memory (`turbo_kserve_device_memory_total_bytes`,
  `turbo_kserve_device_memory_used_bytes`), and answers in OpenMetrics
  1.0 when the scraper's `Accept` header prefers it. Every family is in
  docs/metrics.md (#3559).

- Request batching for `ModelInfer`: `--batching` (or
  `TURBO_KSERVE_BATCHING`) gathers concurrent text embedding and rerank
  calls for a model into one forward pass, waiting at most
  `max_queue_delay_us` for more rows, with `preferred_batch_sizes` and
  `max_queued_rows` as options. Answers are the unbatched ones bit for
  bit; a call's deadline and the `x-turbo-priority` lanes still decide
  who runs first, and a call with no header on a batching model waits
  with the `bulk` calls. Off unless set. `/metrics` adds
  `turbo_kserve_model_batch_requests`, and `turbo-bench serving` records
  calls per second with batching off and on (docs/grpc.md, Request
  batching) (#3585).

- `turbo-bench sessions` records the server's `AnalyzeDocumentProgressive`
  documents per second and latency with a `turbo:gliner` step under 1, 2
  and 4 concurrent streams, a GLiNER package served with one encoder
  session and with several, with the device memory each load took and
  the host's load (docs/benchmarks.md, "Session records") (#3684).

- HTTP/JSON routes for outside callers: `--http-listen ADDR:PORT` (or
  `TURBO_KSERVE_HTTP_LISTEN`) answers OpenAI-style `POST /v1/embeddings`
  (text or token input, `float` or `base64` vectors, `dimensions`) and
  `GET /v1/models` on a separate HTTP/1.1 listener. Each route is an
  adapter over a gRPC call (`ModelInfer`, `Capabilities`) and answers
  that call's vectors bit for bit, under the server's TLS, client
  certificates, bearer tokens, message limits, `x-turbo-priority` lanes
  and `grpc-timeout` deadlines. Off unless set; services inside the
  system call gRPC (docs/http-json.md) (#3663).

- HTTP/JSON routes `POST /v1/rerank` (the Cohere v2 and Jina rerank
  request: `query`, `documents`, `top_n`, `return_documents`,
  `relevant_spans`) and `POST /v1/chunks` (a text cut into chunks sized
  for a model, with exact offsets in UTF-8, UTF-16 or code points, token
  counts and each chunk's vector) on the `--http-listen` listener. Each
  is an adapter over a gRPC call (`RerankAndHighlight`,
  `AnalyzeDocumentProgressive`) and answers that call's scores, spans,
  offsets and vectors exactly, under the same TLS, tokens, limits,
  priority lanes and deadlines (docs/http-json.md) (#3691).

- `RerankAndHighlightRequest` gains `top_n` (answer only the best
  results) and `highlight_min_score` (leave out highlights scoring under
  a floor), and `AnalyzePipelineRequest` gains `chunk_budget`
  (`ChunkBudget`: `max_tokens`, `target_tokens`) to size the chunks
  `turbo:chunker` cuts under listed steps or a profile. All three are
  additive: unset, each call answers as before (docs/grpc-analysis.md)
  (#3691).

- `RerankAndHighlightResponse.rerank_input_tokens` (field 6): the tokens
  the candidates gave the rerank model, every window of every candidate
  scored, from the pair encoding the call makes; highlight passes are
  not counted. `POST /v1/rerank` answers it as `meta.tokens.input_tokens`
  and `usage.total_tokens`. The C API gains `turbo_session_pair_tokens`,
  the per-pair counts after `turbo_rerank_write_pairs`. Both additive
  (docs/grpc-analysis.md, docs/reranking.md) (#3745).

- `TypedResultOptions.chunk_text` (field 3) asks the progressive typed
  projection to fill `ChunkAnnotation.text` (field 12) on every chunk:
  `raw_text` from the chunk's first span to its last, so a client need
  not slice by UTF-16 or code point offsets itself. A projection whose
  text is withheld for PII has no chunk to fill. `POST /v1/chunks`
  takes `return_text` and answers each row's `text` from it. Both
  additive: unset, the answers are as before (docs/grpc-analysis.md,
  docs/http-json.md) (#3692).

- `ModelInfer` answers a `TASK_EMBED` request with an `input_tokens`
  response parameter: the tokens its rows gave the model, from the
  tokenizer pass for text rows and from the mask for token rows
  (docs/kserve.md, Response parameters) (#3663).

- The light build (`kserve-lite`) serves the admin calls `LoadBundle`,
  `UnloadBundle` and `ReloadConfig` through the full build's handlers,
  under the same `--admin` flag and admin tokens, and lists them in
  `CapabilitiesResponse.methods`. `LoadBundle` refuses a GLiNER or
  GLiNER2 package and a `vocabulary` binding naming the build
  (docs/kserve-lite.md) (#3741).

- `ModelInfer` answers a `TASK_RERANK` request with `input_tokens` too:
  the sum of `turbo_session_pair_tokens` over the request's own pairs,
  every window of every pair with the query and the template's special
  tokens once per window. A call batched with others answers its own
  pairs' sum. Additive (docs/kserve.md, Response parameters) (#3746).

- `ModelInfer` answers several outputs of one encoder run: a
  `TASK_EMBED` request may name `vectors`, `vectors_int8` (with its
  `int8_ranges`) and `vectors_ubinary` in `outputs`, and gets each one,
  in the order it names them, from one F32 run. Each code output is byte
  for byte what a request with that `quantization` answers, made by the
  core's own quantizer; model metadata lists the two code outputs.
  Additive: a request that names neither answers as before. `POST
  /v2/embed` now makes one such call for all its `embedding_types`
  instead of one `ModelInfer` per quantization, and reads an absent
  `truncate` as Cohere's `END` (docs/kserve.md, Several outputs from one
  run; docs/http-json.md) (#3840).

- Experimental Hailo-10H scheduling (#3191). The default burst is 32.
  Set `TURBO_HAILO10H_SCHEDULER_BURST` to 1, 32 or direct before opening
  a device. All modes verify duplicate frames. The runtime excludes
  historical 10H speeds from capability promotion and device ranking.

- `BundleExecution.parts` (`ExecutionParts`) names the device of each
  stage of a GLiNER or GLiNER2 package: `encoder`, `recurrent` and
  `heads`. It is unset for other bundles (docs/grpc-analysis.md) (#2916).
- The Windows x86_64 and Linux x86_64 release archives include the npu
  backend. The backend opens the Level Zero loader at run time, so a
  machine without Intel's NPU driver package lists no npu device and
  keeps working on cpu. The published cpu image does not carry npu
  (docs/release.md) (#2452).
- `turbo_embed_options.layer_alone` (field 10, in the struct's spare
  word, so its size is unchanged): with `layers` K above 1 on a range
  write, 1 pools each range from the first of those K layers alone,
  `[count, dim]`, and the device may stop its encoder there. The cpu
  and cuda backends set the field's bit in
  `turbo_capability.options_honored`; elsewhere the write is
  `TURBO_E_UNSUPPORTED_OPTION` naming field 10. The backend interface
  carries it as `turbo_backend_embed_rows.tap_alone`, in that struct's
  spare word (#2393).
- The zoo index lists `gliner-community-gliner-small-v2.5`
  (`gliner-community/gliner_small-v2.5` at `f227d3cd`), local-only by its
  training data, with its own `spm.model` (#2392).
- A per-document PII risk score and level for routing in the indexing
  pipeline: the `turbo-pii:risk` step writes `turbo:pii-risk`
  (`TypedAnnotation.pii_risk` = 100, `PiiRiskAnnotation`, `PiiRiskKind`,
  enums `PiiRiskLevel`, `PiiSeverity`, `PiiSuggestedRewrite`), kept in
  findings-only answers, with an overridable severity table and a
  suggested `RedactionPolicy` (`pii_policy::suggested_policy`, #1956).
- `RegisterModelSource.s3_keys` (field 5, `S3Keys`) and
  `SOURCE_SIGN_IN_S3_KEYS`: an `s3://` model source signs in with its
  own access key pair, region and endpoint instead of the server's
  `AWS_*` environment, and zoo mode takes such a source on AWS
  (`turbo_zoo::SignIn::S3Keys`, `S3Bucket::signed_in`). Zoo mode's
  read-through now fetches through the reading user's model sources
  before the catalog's own, as `InstallModel` does (#1853).
- A pure Java API module shared by the JNI and Panama implementations,
  with typed runtime selection, one adapter package, and shared native
  conformance tests (`clients/java-api`, #1814).

- Morphology rows in the in-process analyzer and the Java bindings
  (`clients/java-panama`, `clients/java-jni`):
  a bundle's morphology head writes `TURBO_ANALYSIS_LAYER_MORPHOLOGY`
  (`TurboLayerKind.MORPHOLOGY`) from the same encoder pass as the other
  word-level heads, one row per token with the feature string as the
  label, and `turbo_analyzer_morphology` (`TurboAnalyzer.morphology`,
  `TurboAnalyzer.morphologyCopied`) tags pre-tokenized tokens (#1812).
- The Java session (JNI and Panama) opens on any device:
  `TurboSessionOptions` names a device index or the task
  `turbo_runtime_select` picks a device for, with the precision,
  batch, sequence length and CPU threads of the session.
  `TurboEmbedOptions` and `TurboRerankOptions` carry the per-call
  options, `TurboSession.embedCodes` reads int8 codes and packed sign
  bits, and `TurboSession.modelInfo` reads `turbo_model_get_info` (#2005).
- The in-process analyzer reads a bundle's segmenting heads: a
  sentence boundary head finds the sentences of every task in place of
  the rule splitter, a token split head writes each token's syntactic
  words as `TURBO_ANALYSIS_LAYER_WORDS` rows (`TurboLayerKind.WORDS`)
  in `turbo_analyzer_tokenize` and the graph, and a span classifier is
  an entity head beside a BIO or BILOU tagger. The graph's provenance
  names the head that wrote each layer (#2001).
- `DocumentSinkItem.typed` (field 9) carries the item's graph as
  `InspectDocumentGraph` projects it: `--sink-typed-offsets` and
  `--sink-typed-view` (`TURBO_KSERVE_SINK_TYPED_OFFSETS`,
  `TURBO_KSERVE_SINK_TYPED_VIEW`, `SinkConfig::typed`) choose the offset
  mode and view, and without them items are unchanged. `--sink-documents`
  (`TURBO_KSERVE_SINK_DOCUMENTS`) forwards the complete graph of every
  `AnalyzeDocumentProgressive` call, `Server::forward_document` forwards
  one from a program embedding the server, `SinkStats::refused` counts
  graphs refused before the queue, and the sink refuses a projection
  `RoundTripTypedDocument` refuses (docs/grpc-sink.md). (#1787)
- `AnalyzeDocumentProgressive` runs a bundle's learned heads as steps
  (`turbo-tagger:pos`, `turbo-tagger:entities`, `turbo-tagger:dependencies`,
  `turbo-tagger:lemmas`, `turbo-tagger:morphology`, `turbo-tagger:spans`,
  `turbo-tagger:relations`, and `turbo-tagger:heads` for every one the
  bundle provides), the word-level ones from one encoder pass; the
  `annotate-v1` profile runs every head the bundle carries, so a bundle
  with some of the heads runs what it has, and
  `BundleCapabilities.head_steps` lists each loaded bundle's head steps (docs/grpc-analysis.md). (#1775, #1832, #2176)
- The C interface's reranking (#759) and extractive QA (#767) tasks,
  served over KServe and the analysis service (#995); a rerank session
  runs on cuda (#1211), levelzero (#1350) and metal (#1441) as well as
  the cpu, and the QA span head runs on the cuda (#1087), levelzero
  (#2059) and metal (#2057) devices.
- In `turbo-kserve`: the analysis service (docs/grpc-analysis.md):
  `Capabilities`, `LoadBundle`, `UnloadBundle` and the round-trip calls
  (#785), offset modes and the document graph round trip (#788),
  `AnalyzeStream` (#792), `AnalyzeDocumentProgressive` (#1249),
  `InspectDocumentWindow`, `ProjectChunks`, `ListOutputFormats` and
  `FormatDocument` (#1264), `RoundTripRecords` (#1162), and
  `InspectDocumentGraph` and `RoundTripTypedDocument` over
  `turbo_typed_annotations.proto` (#1253); the search (#1258),
  vocabulary (#1246), catalog (#1254), training (#1336) and sink (#1269)
  services, and `grpc.health.v1` (#1293); per-stream bounds (#792).
- The analysis layers behind the analysis service: normalisation with
  offsets kept across every view, tokenisation, segmentation, chunking,
  and the OpenNLP components ported so far (docs/analysis.md).
- Release archives with SHA-256 sums for Linux aarch64 (cpu) and Windows
  x86_64 (cpu), each with the library, the headers and the server
  (docs/release.md) (#1326).
- This changelog, and the compatibility policy in docs/release.md.
- Versioned `turbo.<name>.v1` gRPC packages, with a `buf breaking`
  check against main in CI (#1342).
- Container images of `turbo-kserve`, CPU and CUDA, pushed to GHCR for
  each tag (docs/release.md) (#1327).
- TLS and mTLS, Prometheus metrics, and gRPC deadlines on the server
  (docs/grpc.md): `--tls-cert`, `--tls-key`, `--tls-client-ca` and
  `--metrics-listen`, with their `TURBO_KSERVE_*` variables (#1343).
- The integration guide (docs/integration.md) and server examples with
  Java and Python clients (#1331, #1422).
- Named analysis profiles on `AnalyzeDocumentProgressive`: `default-v1`,
  `retrieval-v1` and `minimal-v1` (docs/grpc-analysis.md) (#1340).
- `turbo-bundle import` takes a DeBERTa-v2 checkpoint directory
  (DeBERTa-v3's shared-key profile): the architecture from config.json
  by the reader the seal checks a DeBERTa recipe with, each switch the
  DeBERTa kernels do not compute refused by its key, and the tensor
  names from the weights, under a `deberta.` prefix when a task class
  saved them, and the tokenizer from `spm.model` when the checkpoint has
  one (the SentencePiece model DeBERTa's own tokenizer runs, the only
  tokenizer file published DeBERTa-v3 checkpoints ship); the small
  DeBERTa imports as `testdata/tiny-deberta-bundle`
  (docs/setup/bundles.md, Importing a checkpoint, #3846).
- The ModernBERT and nomic-bert families in the bundle format and
  `turbo_backend.h`: rotary positions, sliding-window attention, gated
  MLPs and bias-free norms, with the core's cos/sin table appended to
  `turbo_backend_model`; no backend runs them yet (#1493).
- The CPU encoder for ModernBERT and nomic-bert: RoPE in the QKV
  product's epilogue over pair-adjacent weights, sliding-window attention
  over each block's band of keys, GeGLU and SwiGLU in one product, held to
  upstream on the sealed tiny bundles (#1544).
- The Level Zero encoder for ModernBERT and nomic-bert, in F32 at MODEL
  and EXACT and with F16 linear layers on the matrix engines at FASTEST:
  RoPE from the core's table, windowed attention, GeGLU and SwiGLU, held
  to the CPU and to upstream's reference vectors (#1461, #1561, #1739).
- The Metal encoder for ModernBERT and nomic-bert at MODEL and EXACT
  (#1560) and at FASTEST, with F16 linear layers and attention (#1577).
- The CUDA encoder for ModernBERT and nomic-bert at MODEL (F32) and
  FASTEST (F16 on the tensor cores): RoPE and the gated MLP in the GEMMs'
  epilogues over pair-adjacent weights, sliding-window attention that
  reads only each block's band of keys, held to the CPU (#1580).
- On cuda, a FASTEST session whose max_seq is over 4096 takes the
  tensor cores' attention with F32 sums of the scores and the output,
  whatever the model's family (BERT and XLM-R too, bge-m3 at 8192 for
  one): the F16 sums went over FASTEST's cosine bound at 8192 tokens.
  That attention is slower; sessions of 4096 or fewer keep the F16 sums
  (#1580).
- `clients/java-jni`, the Java binding over the Java Native Interface for
  Java 21 or newer and for Android, with the Panama binding's API and
  OpenNLP-style adapters: its `native` methods are exported by `libturbo`
  itself, so one library per platform serves both bindings. The release
  gains `turboembed-v<version>-android.tar.gz`, `libturbo.so` for the
  `arm64-v8a` and `x86_64` ABIs at API level 26, and both bindings run the
  conformance suite in `clients/java-conformance` over the sealed
  `testdata` bundles (#1801).
- `AnalyzePipelineRequest.structure_seed`: a document's text and its
  headings, lists, tables and other blocks as a `StructureSeed` protobuf
  message, offsets in the request's unit, built into the same
  `turbo:structure` layer an `initial_graph` carries, so a Java or
  Python client seeds the chunker without a DocumentGraph writer; a
  malformed block is refused naming it (#1777).
- `TurboTrainingService.TrainComponent` trains a sentence detector,
  tokenizer, POS tagger, lemmatizer, chunker, name finder, document
  categorizer or language detector from samples the client streams in
  their native format, streams each iteration as progress, and sends
  the model file back; admin only, sharing the training slot with
  `TrainStaticModel`, and stopped when the client goes away (#2012).
- `TurboTrainingService.StreamingTraining` runs one training over a
  stream the client feeds. A corpus job learns a vocabulary from the
  streamed documents, distils a static model with its terms and indexes
  the documents with that model, keeping all three or none: the
  vocabulary is stored and the index published in one last step, and a
  failure or a client that goes away removes the model. A component job
  trains the feed-forward dependency parser from CoNLL-U samples,
  streams each epoch's loss, and sends the model file back. Admin only,
  sharing the training slot with `TrainStaticModel` and `TrainComponent`
  (#2026).
- `turbo_model_info` reports the manifest's `model.license` (`license`)
  and the bundle's licence tier (`license_class`, a
  `TURBO_LICENSE_CLASS_*`), and `ModelMetadata` serves them as
  `model_info.license` and `model_info.license_class`, so a caller can
  check whether it may serve or redistribute the model. The 772-byte
  struct is still accepted, and a `model.license` of 128 bytes or more
  is `BUNDLE_INVALID` (#2019, #2041).
- A third PII reject reason, `RulePrecedence`: a model's candidate that
  overlaps a mention a rule found, other than as its repeat or strictly
  inside it, is kept in `turbo:pii-candidates` as `RejectedByRule {
  RulePrecedence }` and the rule's mention stands. It is
  `TURBO_PII_REJECT_RULE_PRECEDENCE` (3) in the C header,
  `PII_REJECT_REASON_RULE_PRECEDENCE` (3) in
  `turbo_typed_annotations.proto` and `RULE_PRECEDENCE` in the Java
  `TurboPiiDisposition.RejectReason` (#2198).

In the C interface (`include/turbo/`):

- `turbo_tokenizer_encode_spans` and `turbo_tokenizer_decode`, and
  byte-level BPE tokenizers (#140).
- Static embedding models, one vector per vocabulary entry and no
  encoder (docs/static.md): `TURBO_FAMILY_STATIC` and the
  `TURBO_STATIC_*` tensor roles in `turbo_backend.h`, `TURBO_DTYPE_I64`
  and `TURBO_DTYPE_F64` for a static model's stored mapping and table,
  and the manifest's `static_embedding` block (#139).
- A tokenizer `kind` of `sentencepiece` in `turbo_model_info`:
  SentencePiece unigram and BPE models as a subwords source (#350).
- Pooling over token ranges: `turbo_embed_write_ranges` with
  `turbo_token_range`, and `turbo_session_desc.cpu_threads` (field 6)
  and `max_ranges` (field 7); the backend interface gains
  `turbo_backend_session_desc` (#263). `turbo_embed_write_layer_ranges`
  writes each range from every layer (#1633), and
  `turbo_embed_options.layers` (field 9) pools a range write from the
  last K layers (#1763), on cuda (#2084), levelzero (#2061) and metal
  (#2058) as on the cpu.
- Vector codes: `turbo_embed_options.quantization` (field 7,
  `TURBO_QUANTIZE_MODEL`, `NONE`, `INT8` or `UBINARY`) and `int8_ranges`
  (field 8), with `TURBO_DTYPE_U8` for packed sign bits (#1483), computed
  on the cuda, levelzero and metal devices (#1668).
- `turbo_session_row_tokens` and `turbo_row_tokens`: the tokens each
  embedding row kept, the tokens the text gave, and whether the text was
  cut (#2525).
- The in-process analyzer, `turbo_analyzer` and `turbo_analysis_result`,
  with `TURBO_ANALYSIS_LAYER_*` rows and `turbo_last_error_message`, and
  the Java Panama binding over it (`clients/java-panama`) (#1478).
- Limited-lookahead attention, as SaT was trained:
  `turbo_backend_model.lookahead` in the struct's old `reserved` word and
  the manifest's `architecture.lookahead`, on the cpu (#1171), cuda
  (#2165), levelzero (#2063) and metal (#2129).
- DeBERTa-v2 and v3: `TURBO_FAMILY_DEBERTA_V2`, the `TURBO_DEBERTA_*`
  tensor roles and `turbo_backend_model.position_buckets` and
  `.max_relative_positions`, with the manifest's `FAMILY_DEBERTA_V2` and
  `architecture.relative` (#1359); the encoder runs on cuda and levelzero
  (#1384) and metal (#1432).
- `turbo_backend_model.artifact_sha256` and `artifact2_sha256`: the npu
  backend loads an artifact's compiled blob whenever the extension
  exports it (#1444).

In the gRPC services:

- `LoadBundleRequest.select_device` (field 11) loads a bundle on the
  device the runtime picks, and `LoadBundle` keeps a failure's code
  (#1109).
- `AnalyzeStream` outputs beyond vectors, chosen by `AnalyzeOutput`:
  sparse terms and token vectors (#1186), vector codes
  (`VectorCodesResult`, #1609), the document graph (#2036) and
  multi-resolution vectors (#2370). `AnalyzeOptions.quantization` and
  `int8_ranges` ask for int8 or ubinary vectors there and on KServe
  `ModelInfer` (#1489).
- `text` and `offsets` on `SparseTermsResult`, `TokenVectorsResult` and
  `ExtractionResult` (#1105); `byte_start` and `byte_end` on
  `HeatmapBucketProto` (#1307).
- Pages and bounding boxes: `ChunkLevelsResult` fields 26 to 34, the
  page fields of `ChunkAnnotation`, `LayoutBoxAnnotation` and
  `ChunkCitationAnnotation` (typed annotations 95 and 96), and the search
  service's `LayoutBoxInput`, `ChunkInput` and `SearchHit` page fields
  (#1702).
- `GrammarDiagnosticAnnotation` in the typed annotations (#1477).
- `LoadBundleRequest.user` (field 12): a bundle under licence terms loads
  for a user who accepted them in the zoo's acceptance file (#1687).
- On the catalog service: `DescribeModel`, `ResolveModel` and
  `ReadModelFile` (#1615); `RevokeLicenceAcceptance` and
  `ListLicenceAcceptances` (#1679); model sources and Google Drive
  sign-in, `ListModelSources`, `RegisterModelSource`,
  `RemoveModelSource`, `StartDriveSignIn` and `FinishDriveSignIn`, with
  the server variables `TURBO_KSERVE_DRIVE_CLIENT_ID`,
  `TURBO_KSERVE_DRIVE_CLIENT_SECRET` and `TURBO_KSERVE_DRIVE_REDIRECT`
  (#1795); `CatalogFile.also` (field 9), a file's further locations
  (#2358).
- `InputBinding` on `AnalyzeDocument` and `AnalyzeStreamResponse`
  (field 7), `AnalyzePipelineRequest` (13) and `DocumentSinkItem` (10),
  carrying the caller's binding of its input through (#1953).
- `VocabularyBinding`: stored stopword and glossary artifacts bound to a
  bundle (`LoadBundleRequest.vocabulary` 13, reported as
  `BundleCapabilities.vocabulary` 10), a document
  (`AnalyzeDocument.vocabulary` 8) or a pipeline request (17) (#2036).
- Open-label spans and relations in document graphs:
  `AnalyzePipelineRequest.open_span` (14), `relations` (15) and
  `relation_model` (16), with `OpenSpanSchema`, `OpenRelationSchema` and
  `OpenRelationLabel` (#1976), and `OpenSpanSchema.prompts` (4) (#2065).
- `DocumentWindowRequest.filter_layer_instances` (10,
  `LayerInstanceFilter`) picks single instances of a layer (#2259).
- `ProjectChunksRequest.pairwise` (9) and `query` (10): the pairwise
  cosines of one level, and a query placed in the projection (#2368).
- SPLADE impacts on `SparseTermsResult`: u8 or u16 `impact` codes with
  their scale and error bounds, and `term_key` (fields 13 to 19)
  (#2360).
- Search projection, query analysis and reranking (#2370):
  `ProjectSearchDocument`, `AnalyzeQuery`, `RerankAndHighlight`,
  `RoundTripMultiResVectors` and their round-trip calls on the analysis
  service (`turbo_search_projection.proto`, `turbo_analyze_query.proto`,
  `turbo_rerank_highlight.proto`), `AnalyzeOptions` fields 15 to 19 for
  multi-resolution vectors, `TokenArcAnnotation` (typed annotation 101),
  `DocumentSinkItem.search_projection` (11), and on the vocabulary
  service suggest lexicons, prefix suggestions, stem surfaces, query
  spellcheck, corpus statistics and Voronoi centroids. A projection's
  amounts and dates are optional fields, absent rather than zero
  (#2524).
- `AnalyzeQuery` reads a range of money or quantities as one filter with
  comparison `range`: `between $5000 and $7000`, `10-25 kg`, `de 500 a 700
  euros`. The upper end is in the new `upper` of `QueryMoneyFilterProto`
  (8) and `QueryQuantityFilterProto` (7). A rough amount (`about $5000`,
  `~25 kg`) sets the new `approximate` (9 and 8). Each of these was one or
  two exact values before (#5032, #5034).
- `CapabilitiesResponse.runtime_warnings` (5, `RuntimeLogEntry`) and
  `runtime_warnings_dropped` (6): what the runtime warned about (#2521).
- `AnalyzePipelineRequest.typed_result` (18, `TypedResultOptions`): the
  progressive stream's complete event carries the typed projection,
  `DocumentGraphResponse.typed` (6) (#2528).
- `InputTokens` (field 6) on `AnalyzeVectors` and `VectorCodesResult`:
  the tokens kept and seen and whether the text was cut (#2525);
  `RerankScoresResult.query` (6), the query's (#2620). KServe
  `ModelInfer` answers carry the same counts as response parameters:
  `truncated_rows` for embedding (#2525), and `query_tokens`,
  `query_tokens_seen` and `truncated_query` for reranking (#2620).
- `LoadBundleRequest.device_name` (14, `DeviceName`, `DeviceBackend`): a
  named device such as `cuda:0` loads there or is refused, and a device
  index whose device has moved is refused (#2532).
- KServe `ModelInfer` answers to `TASK_EMBED` text requests carry
  `empty_rows`: how many rows kept no token, which a static model
  answers with the zero vector (#2907).
- KServe `ModelInfer` answers to `TASK_EMBED` with a float output carry
  `zero_rows`: how many rows came back as the zero vector, including a
  static text whose tokens all have rows of zeros in the table (#2986).

In the server's flags and variables (docs/grpc.md, Flags):

- `--admin` (`TURBO_KSERVE_ADMIN`) serves `LoadBundle`, `UnloadBundle`
  and the other admin calls (#785). `--bundle-dir`
  (`TURBO_KSERVE_BUNDLE_DIR`) serves every bundle directory under it, and
  with `--admin` or `--bundle-dir` the server starts with no `--model`
  (#1109). `--bundle-device` (`TURBO_KSERVE_BUNDLE_DEVICE`) names the
  device `--bundle-dir` serves on, and `--model`'s `device` takes a name
  such as `cpu` or `cuda:0` (#2532).
- `--max-stream-bytes` (`TURBO_KSERVE_MAX_STREAM_BYTES`), the ceiling of
  one streamed request, 2 GiB by default (#1414).
- `--bearer-token`, `--bearer-token-file`, `--admin-bearer-token` and
  `--admin-bearer-token-file` (`TURBO_KSERVE_BEARER_TOKENS`,
  `TURBO_KSERVE_ADMIN_BEARER_TOKENS`) (#2370).
- `--vocabulary-dir` (#1246), `--training-dir` (#1336), `--sink-endpoint`,
  `--sink-queue-items` and `--sink-queue-bytes` (#1269), and
  `--sink-search-projection` (#2370), each with its `TURBO_KSERVE_*`
  variable.
- `turbo-kserve health`, the probe the images' health check runs:
  `--addr`, `--service` and `--timeout-ms` (#1327), and a TLS or mTLS
  client with `--tls-ca`, `--tls-cert`, `--tls-key` and `--tls-name`
  (`TURBO_KSERVE_HEALTH_TLS_CA`, `_CERT`, `_KEY`, `_NAME`) (#1692).
- Per-call `x-turbo-priority` metadata (`interactive` or `bulk`):
  supported calls that need a model session may wait within their
  `grpc-timeout` in a bounded two-lane queue. If the queue is full,
  excess callers receive `UNAVAILABLE` (`TURBO_E_BUSY`) immediately (#2370). For
  `ModelInfer` the queue is opt-in: without the header a call never
  waits, and is refused at once with `UNAVAILABLE` when every session
  is held or when either priority lane has waiters.
  `AnalyzeQuery`, `RerankAndHighlight`, `ProjectChunks`,
  `AnalyzeDocumentProgressive`, `Search`, `IndexDocuments` and
  `Reindex` use the queue whenever they need a model session (a
  `ProjectChunks` call without a query, for example, takes none), with
  a default lane when the header is absent: `interactive` for
  `AnalyzeQuery` and `RerankAndHighlight` (#2370), `Search` and
  `ProjectChunks` (#2614) and `AnalyzeDocumentProgressive` (#2615),
  `bulk` for `IndexDocuments` and `Reindex` (#2614). `AnalyzeStream`
  ignores the header. Its document-graph batches take no session. Its
  model-backed batches take a free session as `bulk` work: while
  `interactive` calls are queued, a batch yields until they have had
  `MAX_INTERACTIVE_BURST` (8) grants in a row and then takes the free
  session anyway; a batch that gets no session waits in the stream's
  own backlog (#2370).
- The catalog and the zoo: `--catalog-dir` and `--catalog-index`
  (#1254), `--catalog-store` (#1676), `--zoo` (#1680),
  `--catalog-prefetch` (#1691) and `--catalog-data` (#2217), each with
  its `TURBO_KSERVE_*` variable (docs/grpc-catalog.md).

In the bundle format, all optional fields under `bundle_version` 1
(docs/bundle.md):

- `task` values `TASK_RERANK` with its `rerank` block (#759) and
  `TASK_EXTRACTIVE_QA` with its `qa` block (#767).
- `classifier`, a token or sequence classification head with its labels
  (#464).
- Tokenizers: `tokenizer.added_tokens[]`, and the `normalized`,
  `single_word` and `rstrip` matching flags of `special_tokens[]`
  (#1488); GPT-2's and RoBERTa's BPE files with their special tokens
  (#522); Model2Vec's `tokenizer.unigram` normalization switches
  (`space_punctuation`, `collapse_whitespace`, `strip`, `whole_text`)
  (#139); `tokenizer.bpe.pattern` and `nfc` for Llama-3's and Qwen2's
  split (#1129), `tokenizer.unigram.whitespace_split` for XLM-RoBERTa's
  own file (#1210), and `sentencepiece` (#350).
- `embed.sparse`, SPLADE-style weighted vocabulary terms (#765), and
  `projection`, per-token vectors through a projection head (#741).
- `model.license_class`, the zoo's class of the model's licence (#1119).
- `heads[]`, task heads on the shared encoder: `HEAD_TOKEN_TAGGER`
  (#1549), `HEAD_BIAFFINE_PARSER` (#1583), `HEAD_EDIT_TREE_LEMMATIZER`
  with `pos_input` (#1591), `HEAD_SENTENCE_BOUNDARY`, `HEAD_TOKEN_SPLIT`
  and `HEAD_SPAN_CLASSIFIER` (#1637), `HEAD_RELATION_CLASSIFIER` (#1745)
  with the single-label `DECODE_RELATION` (#1856), `HEAD_OPEN_SPAN`
  (#1750) and `HEAD_COREF_RANKER` (#1761); `hash_embed` (#1593), a
  head's `license_class` (#1620), `layer_mix` (#1763) or one `layer`
  (#1844), taken by a coreference ranker and refused by an open-span
  head (#1996), a token split's `seen` lookup (#1843), a lemmatizer's
  `seen_lookup` (#1846), and `language` on taggers (#1862), parsers
  (#1863), lemmatizers (#1864) and token splits (#1865). Edit-tree
  labels gain the lowercasing node `(l T)` (#1701) and the cut nodes
  `(h N T)` and `(t N T)` (#1799), and a head may read an encoder cut
  at `architecture.layers` (#1607).
- `head_provenance[]`: the commit, corpus and licence each head was
  trained from (#1748).

In what a release holds:

- The release workflow attaches `turboembed-proto-v<version>.tar.gz`,
  the Java Maven stub artifact and the Python wheel, generated with
  pinned `protoc`, gRPC and protobuf versions (docs/release.md); this is
  the first tag to carry them (#1345, #1366).
- `SHA256SUMS` over every asset of the release; their build provenance,
  one SLSA attestation signed by the release workflow, as
  `turboembed-v<version>-provenance.jsonl` and in the repository's
  attestations; and `install.sh` (Linux, macOS) and `install.ps1`
  (Windows), which check an archive against the manifest and, where the
  GitHub CLI is installed, its provenance before unpacking it, with
  `TURBO_INSTALL_REQUIRE_CHECKSUM` and `TURBO_INSTALL_REQUIRE_ATTESTATION`
  to make either check mandatory (docs/setup/verify-downloads.md) (#4724).
- `turboembed-<version>-py3-none-any.whl`, the Python client library
  over the gRPC API (`clients/python/turboembed`): typed embeddings
  (`ModelInfer`, split at the model's `max_batch`), reranking with
  highlights (`RerankAndHighlight`) and document analysis
  (`AnalyzeDocumentProgressive`, spans in code points), with bearer
  tokens, TLS and mutual TLS, priority lanes and deadlines on every call.
  It requires `turboembed-proto` of the same version and runs no model in
  the Python process (#3733).
- The release uploads both Python wheels to PyPI once the GitHub
  release is published, `turboembed-proto` and then `turboembed`, through
  trusted publishing, and checks that PyPI holds the bytes it built. The
  wheels carry core metadata 2.4 (`License-Expression`, `License-File`
  under `.dist-info/licenses/`), which PyPI requires for licence files,
  and every build checks them as PyPI checks an upload (#4722).
- The model zoo image, `server/Dockerfile.zoo`, with its docker compose
  file and RustFS, built from the tree; the release does not publish it
  (docs/zoo-container.md) (#1685, #1692).
- `--search-snapshot-sync true` (`TURBO_KSERVE_SEARCH_SNAPSHOT_SYNC`) or
  `Server::set_search_snapshot_sync(true)` makes `PersistIndex` sync the
  snapshot file before it replaces the destination and, on Unix, the
  snapshot directory after, and return `bytes_written` only once that is
  done; a failed sync returns `INTERNAL`. The syncs cost milliseconds
  per call and are off by default, when a crash can lose a snapshot the
  call reported as written. On Unix the server now needs read
  permission on the snapshot directory as well as write and search
  (#3185).
- `SearchQualitySummary.views` on `ProjectSearchDocument`: the noise,
  artifact and text quality figures per view, each labelled `ORIGINAL`
  (the source view) or `REWRITTEN`, with the layer instance, its
  provenance and the views it was made from. A measurement is
  `UNASSESSED`, `WITHHELD`, `FAILED` or `ASSESSED`
  (`SEARCH_ASSESSMENT_STATE_WITHHELD` is new), and a zero is always a
  measured zero. Original figures and digests leave only with the
  source text; under `rewritten_text` alone they are `WITHHELD`. Fields
  1 to 9 of the summary keep their meaning (docs/grpc-analysis.md)
  (#3662).
- `ProjectSearchDocumentRequest.measure_quality`: the projection
  measures the source view and the target view for
  `SearchQualitySummary.views` where the document holds no measurement
  of that view alone, as `turbo:noise`, `turbo:artifacts` and
  `turbo:text_quality` instances named `search:original` and
  `search:rewritten`, each from its own view's text, sentences and
  tokens. Off by default; a view whose text may not leave is not
  measured, and asking grants nothing. `--sink-search-quality`
  (`TURBO_KSERVE_SINK_SEARCH_QUALITY`) asks the same of the sink's
  search projection, and `Serve::sink_search_projection` is now a
  `SinkSearch` (docs/grpc-analysis.md, docs/quality-consumers.md)
  (#3690).
- `ProjectChunks` answers with the fill-and-cut plan at a chosen budget
  and with how close each of the optimizer's cuts was.
  `BudgetSpec.fill_and_cut` asks for the plan that fills each chunk
  until the next sentence would pass `max_tokens`; the entry carries it
  as `StrategyComparisonEntryProto.fill_and_cut` (`ChunkPlanProto`: cut
  starts, tokens and cost per chunk, total cost), priced as the
  optimizer prices its own and under the same hard limits, so its total
  is never under the entry's. `StrategyComparisonEntryProto.decisions`
  carries one `CutDecisionProto` per chunk the optimizer cut: the best
  cost, the cost of the best plan that ends the chunk elsewhere, and the
  margin between them. `Chunker::fill_and_cut` is the library call. The
  comment on `SearchChunkRow.cut_margin` now says it holds the chunk's
  cost, not a margin (docs/grpc-inspect.md) (#4492).
- `ChunkBudget.size_weight` (field 3) on `AnalyzePipelineRequest`: sets
  the `turbo:chunker` size weight in boundary cost units; 0 keeps the
  1,000 default (docs/grpc-analysis.md, docs/chunker-size-weight.md)
  (#4520).
- The zoo index lists two English bundles on `answerdotai/ModernBERT-base`
  trained on UD English EWT r2.18, share-alike and fetched from this
  repository's releases only after the user accepts CC BY-SA 4.0:
  `turbo-en-ewt-deps-modernbert-base-lora16-1`, a dependency parser over
  the encoder tuned with LoRA rank 16 (test LAS 0.9134, #4457), and
  `turbo-en-ewt-syntax-modernbert-base-1`, UPOS, XPOS, features, lemma
  and dependency heads over the frozen encoder (#4461).
- `Capabilities` lists what the machine holds:
  `CapabilitiesResponse.devices` (field 8, `DetectedDevice`) is every
  device the runtime found, loaded on or not, with its backend, ordinal,
  kind, name, benchmark label, vendor and memory, and
  `CapabilitiesResponse.backends` (field 9, `BackendStatus`) says for
  each backend whether it is linked into this binary, how many devices
  it lists, and what its probes failed with, whether or not it lists a
  device. The first `Capabilities` call now creates the runtime when
  no load has, so a server with no model answers the list. Both builds
  (docs/grpc-analysis.md, Devices found) (#4473).
- The server serves the workbench page itself:
  `--workbench-listen ADDR:PORT` (`TURBO_KSERVE_WORKBENCH_LISTEN`)
  opens a second port with the page and the Connect bridge of
  `turbo-kserve-demo`, run in the server process and calling the
  server's own gRPC listener as any client does. With it come
  `--workbench-allow`, `--workbench-token-file`, `--workbench-user` and
  `--workbench-server-tls-ca`, `-cert`, `-key` and `-name`, each with a
  `TURBO_KSERVE_WORKBENCH_*` variable, and `TURBO_KSERVE_WORKBENCH_TOKEN`.
  Off unless the flag is given. It is the server's cargo feature
  `workbench`, on in the default build, which grows the stripped Linux
  x86-64 binary from 45.0 MB to 47.8 MB; a build without the feature and
  the light build refuse the flags and variables by name. The page and
  bridge moved from the `turbo-kserve-demo` crate to the new library
  crate `turbo-web`; `turbo-kserve-demo` is unchanged for its users
  (docs/demo.md, In the server) (#4470).
- `AnalyzeDocumentProgressive` step `turbo-tagger:xpos` (requirement
  `head.xpos`) runs a bundle's second tag head, the one on layer
  `turboembed:xpos` that holds a language's own tag set (the Penn tags
  of the English syntax bundle), and writes its tags as the `xpos`
  instance of `turbo:pos`, each `PosTagAnnotation.tagset` naming the
  head. The default instance stays the universal head's.
  `BundleCapabilities.head_steps` lists the step, last, for a bundle
  with such a head, and `turbo-tagger:heads` and `annotate-v1` run it.
  `FormatDocument` `conllu` writes the instance to column 5, which it
  left `_` before. No message or field changes (docs/grpc-analysis.md,
  Language-specific tags) (#4503).
- The Learn area: the workbench listener (`turbo-kserve
  --workbench-listen` and `turbo-kserve-demo`) serves the manual's
  lessons as pages under `/learn/`, rendered on the server and read
  with no script, and the workbench page links them. The lessons are
  the ones the binary was built with; `--workbench-manual-dir DIR`
  (`TURBO_KSERVE_WORKBENCH_MANUAL_DIR`) on the server and
  `--manual-dir DIR` (`TURBO_DEMO_MANUAL_DIR`) on the demo serve a
  folder instead, read again on each request, for writing lessons; a
  symbolic link under the folder is refused. The kserve-lite build
  refuses the server's flag and variable by name (docs/demo.md, The
  Learn area) (#4494).
- A lesson's live blocks run in the workbench. A `turbo run` block
  holds the lesson's texts in a box the reader may change, with Run,
  Stop, the browser's round trip time, the drawn answer with the device
  that answered, and "Show the call": the method and every field of
  the request, read from the generated descriptors. The page lists the
  devices the server found (CPU, CUDA, Intel Level Zero, Apple Metal,
  Hailo, Intel NPU), holds the lesson's `needs` against `Capabilities`
  and keeps a button off with what is missing and what provides it. A
  profile or a step is held against the models that are loaded, not
  against the server's list of profiles, and a page opened while the
  server loads its models waits and turns its buttons on by itself.
  The page reads the same with scripts off, and every call is binary
  protobuf through the bridge. Every page under `/learn/` is sent with
  a content security policy that runs the listener's own script and no
  other. The browser run checks the first lesson on potion-base-8M
  where `TURBO_E2E_LESSON_BUNDLES` names the bundle, as the `proto` job
  does (docs/manual.md, What a live block does in the workbench)
  (#4505).
- Every Run button of the manual is also a Rust program.
  `manual/examples/NAME.rs` is a run block's call written with the
  generated stubs, and the new crate `examples/manual`
  (`turbo-manual-examples`) builds and tests each one. A lesson page
  shows the program under its block with the command that runs it,
  such as `cargo run -p turbo-manual-examples --example embed --
  --text '...'`, and in the workbench the command names the texts and
  the model the reader has set. A program refuses a setting its block
  does not have, and `turbo-manual check` refuses a run block with no
  program (docs/manual.md, A run block's program) (#4507).
- The Analyze tab's panels are drawings a lesson can use. The
  similarity matrix, the meaning map, the topic seismograph, the term
  river, the annotated text, the normalization X-Ray, the entity
  constellation with its mention strips and the wire inspector's tree
  are modules under `demo/web/src/learn/figures/` that the tab and a
  lesson's block both call; what the tab shows is unchanged. A run
  block that is on ends with a link to the tab that takes it further,
  "Open in the Embed tab" for `run embed`, which opens the tab with the
  block's texts as the reader has them. A figure that moves gets one
  clock (Play, Pause, Back, Step, a scrubber), which opens on the
  finished picture with `prefers-reduced-motion` (docs/manual.md, The
  drawings there are) (#4513).
- The manual's lesson on centroids (`manual/vectors/centroids.md`), the
  first with figures that move. `run centroids` averages labelled
  example sentences into one centroid per label and labels new
  sentences by the nearest, with a softmax temperature and a threshold
  below which a sentence gets no label. `run kmeans` groups sentences
  into clusters with the trainer's own arithmetic, plays any seed and
  compares the seeds 1 to 50. `figure centroid-circle` shows why an
  average is shorter than its vectors. Both run blocks play frame by
  frame on a globe the reader turns, with every number in a table under
  it, and each is a Rust program
  (`manual/examples/centroids.rs`, `manual/examples/kmeans.rs`). A
  figure that answers the reader's own Run press now opens playing;
  with `prefers-reduced-motion` it still opens on the finished picture.
  A run block with more than eight lines has Run above its boxes, and
  the page scrolls to an answer drawn below the screen. The manual's
  check no longer reports a link to a lesson that has a problem of its
  own as leading nowhere.
  The lesson's block in other languages runs on
  potion-multilingual-128M, so the browser run now makes that bundle
  too and holds every number the lesson states to the two models
  (docs/manual.md, A figure that moves) (#4423).
- The manual's lesson on embeddings and similarity
  (`manual/vectors/embeddings-and-similarity.md`). `run nearest` ranks
  sentences by their cosine to a query and plays it on a globe with the
  query at the top: each sentence lands at its own angle from it, among
  circles of equal cosine. `run cosine` adds one cosine up from its
  products, as two strips of bars with the product in every dimension
  and the total growing across them, in eight
  parts and then largest first. Each is a Rust program
  (`manual/examples/nearest.rs`, `manual/examples/cosine.rs`), and the
  browser run holds every number the lesson states to potion-base-8M
  and potion-multilingual-128M (#4422).
- The manual's lesson on quantization
  (`manual/vectors/quantization.md`). `run recall` searches *Alice's
  Adventures in Wonderland* four times, by float32 vectors, by int8
  codes, by bits, and by bits with the first results compared again by
  float32, and counts how many of the ten sentences that float32 finds
  the smaller vectors still find. The index is drawn as a cat of
  squares, each 1,024 bytes, that keeps its head as int8 and its grin
  as binary. `run quantize` follows one number of a vector to its int8
  code and back on a ruler with its range, and shows all 256 as strips.
  Both ask `ModelInfer` for `vectors`, `vectors_int8` and
  `vectors_ubinary` together, from one run of the model. Each is a Rust
  program (`manual/examples/recall.rs`, `manual/examples/quantize.rs`),
  held to the server's rules for the codes and the bits, and the browser
  run holds every number the lesson states to the model (#4434).
- The manual's lesson on document structure
  (`manual/structure/blocks-and-tables.md`). `run blocks` sends a page
  of Markdown to the step `turbo-structure:blocks` and plays how the
  page comes apart into its sections, tables, rows, lists and items,
  each as a card in front of the block it is in, and in the end what one
  line is part of. The reader rotates the page, and may put a page of
  their own in its box. `run context` reads the blocks
  back out of the saved graph with `InspectDocumentWindow` and ranks the
  page's passages against a question twice, each by itself and each with
  its headings, items and column names in front. Each is a Rust program
  (`manual/examples/blocks.rs`, `manual/examples/context.rs`), and the
  browser run holds every number the lesson states. The workbench has a
  fifth sample text, the Markdown page `around_the_world.md`, and its
  build takes `.md` files as well as `.txt` ones (#4431).
- The manual's lesson on stemming, lemmas and stopwords
  (`manual/text/stems-lemmas-stopwords.md`). `run stems` sends a text
  and a search to `AnalyzeQuery` and plays how the words get to the
  cards of an index: the stopwords go pale, the endings of the other
  words fall off, the words with the same stem come together on one
  card, and the search finds its card the same way. It takes the ten
  languages that the server has both a stemmer and a list of stopwords
  for, and the lesson runs it in English, French and Finnish.
  `run lemmas` draws a line from each word of a text to the stem that
  rules make of it and to the lemma that a model reads in its sentence.
  Each is a Rust program (`manual/examples/stems.rs`,
  `manual/examples/lemmas.rs`), and the browser run and the Rust tests
  hold the numbers the lesson states, except the two times in its
  table. The model of `run lemmas` has a licence to agree to, so its
  numbers are tested only on a server that has it loaded
  (`TURBO_MANUAL_MODELS_SERVER`) (#4421).
- The manual's lesson on dependency parsing
  (`manual/syntax/dependency-parsing.md`). `run parse` sends a text to
  `AnalyzeDocumentProgressive` with the steps that end in
  `turbo-tagger:dependencies` and plays how the arcs from each head to
  its dependent come in and the sentence is lifted by its root into a
  tree, with a box round its subject and one round its object, or round
  the passive subject and the agent.
  `run triples` makes a table of who did what from the trees of a story:
  the verbs with a subject and an object of their own, the ones that
  share the subject of another verb, and the passive ones, whose two
  phrases change places. Each is a Rust program
  (`manual/examples/parse.rs`, `manual/examples/triples.rs`), and the
  second finds its rows with the library's `DependencyMatcher`. The
  parser has a licence to agree to, so what the lesson says of it is
  tested only on a server that has it loaded
  (`TURBO_MANUAL_MODELS_SERVER`) (#4426).
- The manual's lesson on the currency of a bare `$`
  (`manual/values/currencies.md`). `run money` sends a text to
  `AnalyzeDocumentProgressive` with `turbo-numeric:money`,
  `turbo-numeric:document-money` or `turbo-numeric:converted-money` and
  shows the currency of each amount of money in it, by the sign alone,
  with the evidence of the text and of a home country, and converted at
  the rate of the text's date. The picture sends the names in the text
  to the coin of their country and the currency back to the amounts, and
  an amount that stays undecided never looks like US dollars and says
  why it is undecided. It is a Rust program too
  (`manual/examples/money.rs`). The lesson reads a Wikinews report under
  CC BY 2.5, which is a new sample text (`flood_levy.txt`), and comes
  with a small file of exchange rates (`examples/manual/ecb-rates.csv`)
  (#5091).
- The manual's lesson on PII (`manual/privacy/pii.md`). `run checks`
  sends a text to `AnalyzeDocumentProgressive` with `turbo-pii:pii` and
  plays the sum behind the check digit of each card number, IBAN and
  Spanish DNI in it on a dial. `run pii` marks what the server finds in
  a text by how it knows it, adds the points of each kind up to the risk
  score, and with a `mask` replaces what it found with stars or
  placeholders and scores the new text. Each is a Rust program
  (`manual/examples/checks.rs`, `manual/examples/pii.rs`). The tests hold
  the lesson's numbers to the detector and to the table of its
  evaluation in `docs/pii.md` (#4438).
- The manual's lesson on precision tiers and GPU acceleration
  (`manual/devices/precision-and-devices.md`). `run tiers` sends two
  sentences to several served names of one model, which compute in
  different types or on different devices, and shows on pocket watches
  the angle between each copy's vector and the first one's, beside the
  angle between the two sentences. `run trips` sends one sentence to each
  name in 20 rounds, draws every round trip, and says whether a tossed
  coin could have won as many rounds. Both work with any model that is
  served under two names or more, and give the time of their calls
  together with how many there were; the part of the lesson that needs a
  GPU is off with the reason on a server without one. Each is a Rust
  program (`manual/examples/tiers.rs`, `manual/examples/trips.rs`)
  (#4429).
- Git ignores `bundles/`, `upstream/` and `zoo/` in the repository's
  root, the folders that the manual's commands make there. `turbo-bench`
  refuses to measure in a checkout with files that git doesn't know, and
  so refused one in which a reader had followed the first lesson (#4429).
- The manual's lesson on chunking as an exact optimization
  (`manual/chunking/exact-cuts.md`). `run cuts` sends a text to
  `AnalyzeDocumentProgressive` and draws each sentence as a block as
  wide as its tokens, the cost of every boundary between two sentences,
  and two ways to split the text with what each costs: greedy chunking
  and the server's own chunks. A slider moves the budget and the page
  works both out again; a button asks the server for its chunks at that
  budget. `run solve` plays how the chunks with the lowest total are
  found by dynamic programming: a table of the lowest cost of splitting
  the text from each sentence on, filled from the last sentence back and
  read from the front. The page's calculation
  (`demo/web/src/viz/cuts.ts`) and the library's optimizer are held to
  one table of texts and costs
  (`analysis/chunker/tests/cuts_golden.rs`). Each block is a Rust
  program (`manual/examples/cuts.rs`, `manual/examples/solve.rs`), and
  the browser run holds every number the lesson states to
  potion-base-8M. A run block may now call a method that streams its
  answer: it reads the stream to its end and draws the final message
  (docs/manual.md, A run recipe). A block whose box shows more than
  six rows of text has Run above it, and a long line counts as the
  rows it wraps to, and on a narrow page a box grows to the text it
  holds, up to twelve rows. A table under a figure is one Tab stop,
  and the arrow keys on it walk its rows. The row walked to stays lit
  when that scrolls the page under a mouse nobody moved
  (`demo/web/src/learn/rowwalk.ts`) (#4424).
- The manual's lesson on views and offsets
  (`manual/start/views-and-offsets.md`). `run views` sends a text with
  soft hyphens, no-break spaces, a ligature and full-width digits to
  `AnalyzeDocumentProgressive` and shows it above the view the server
  read, with every place the two differ marked by its kind, each word
  joined to its place in the text as sent, and a card that shows one
  word byte by byte in both. `run offsets` draws a text one character
  to a cell with a row of UTF-8 bytes, a row of UTF-16 units and a row
  of code points, and a cursor whose three counters run apart. Neither
  needs a model. Each is a Rust program (`manual/examples/views.rs`,
  `manual/examples/offsets.rs`), and the browser run holds every
  number the lesson states (#4419).
- The manual's lesson on tokens, sentences and subwords
  (`manual/text/tokens-sentences-subwords.md`). `run tokens` splits one
  text three ways in one call, into sentences, into words and into the
  subwords a model reads, and draws them as three rows under the text,
  each drawn in from left to right, with one word's subwords and their
  ids close up. A second block splits two Japanese sentences with the
  tokenizer of potion-multilingual-128M and then with that of
  potion-base-8M, whose subwords cover all but seven of the words. It is a Rust program
  (`manual/examples/tokens.rs`), held to the library's own sentence
  detector, word tokenizer and subword tokenizer, and the browser run
  holds every number the lesson states to the two models (#4420).
- The manual's lesson on streaming analysis
  (`manual/document/streaming.md`). `run stream` sends a whole
  sample book to `AnalyzeDocumentProgressive` and draws every event of
  the stream on a time axis the moment it arrives in the browser: the
  plan, one event for each step, the finished document and the receipt.
  A second block cancels the call after four events and a third gives
  the call a deadline, and the reader can press Stop. It is a Rust program
  (`manual/examples/stream.rs`). A run recipe may now load what its
  request is made of (`ready`) and may draw its call while it runs
  (`watch`) (docs/manual.md, A run recipe). While such a call runs the
  page keeps the block's Stop button on the screen. The text on
  deadlines in docs/grpc.md has a heading of its own, so the lesson
  can link to it. The sample texts are
  loaded by one module that the Analyze tab and the lessons share
  (`demo/web/src/samples.ts`). A frame of any figure that plays now
  stays as long as its sentence takes to read, counting the words the
  sentence before it did not have (`readingTimes` in
  `demo/web/src/learn/clock.ts`) (#4428).
- The manual's lesson on text normalization
  (`manual/text/normalization.md`). `run normalize` sends a telegram
  and the queries of a search through the same normalization steps, and
  plays the text from step to step, one character to a cell: what each
  step edits, which queries it makes the search find, and where each of
  them is in the text as it was sent. The reader changes the steps and
  their order, or leaves the queries as typed. `run pairs` sends pairs
  of words through a list of steps and shows after which one the two are
  the same bytes, if ever. Neither needs a model. Each is a Rust program
  (`manual/examples/normalize.rs`, `manual/examples/pairs.rs`), and the
  browser run holds every number the lesson states. A block that reads
  the escapes in its text now sends the text just as it stands in its
  box, with the spaces at the ends of its lines and its blank lines
  (docs/manual.md, A run recipe) (#4430).
- The manual's lesson on numbers, dates, money and quantities
  (`manual/values/numbers-dates-money.md`). `run values` sends a notice
  of four lines through the six steps that find values and draws the
  notice beside a ledger: every number, amount of money, quantity, date
  and time the server found, each beside its value, with the day a
  phrase such as `in 80 days` falls on worked out from the notice's own
  date. `run filters` sends a search query and a day to `AnalyzeQuery`
  and draws the filters it made on the query's words, and the days of
  a filter on time counted on a calendar from that day. Each is a Rust
  program (`manual/examples/values.rs`, `manual/examples/filters.rs`).
  Neither block needs a model, so the browser run holds every number
  the lesson states on every run. A run block may now have a box of
  one line, such as a query or a date, which may be marked as one a
  run may leave empty, and Enter in it runs the block
  (docs/manual.md, A run recipe) (#4432).
- The manual's lesson on the document graph
  (`manual/graph/document-graph.md`). `run graph` sends six paragraphs
  through the profile `default-v1` and draws the nine layers of the
  answer, one lane a layer under one ruler of bytes, so that pointing
  at a place name reads its tokens, its sentence, its chunk and the
  chunk's vector; it keeps the graph's bytes for the two blocks
  after it and offers them as a file. `run roundtrip` sends those bytes
  to `RoundTripDocumentGraph`, with one bit flipped when the reader
  asks, and draws the bytes sent beside the bytes that came back, or
  the server's refusal. `run export` sends them to `FormatDocument` and
  shows the file the server made in one of seven formats. Each is a
  Rust program (`manual/examples/graph.rs`,
  `manual/examples/roundtrip.rs`, `manual/examples/export.rs`); the
  first writes the graph to a file and the other two read it. A block
  may now keep what it received for a later block of the same page
  (docs/manual.md, A block that saves for a later block) (#4427).
- The manual's figures work under a finger. In every lesson a tap on a
  mark of a picture or on a row of a table reads what pointing at it
  with a mouse reads, and the reading stays when the finger lifts
  (`demo/web/src/learn/pointing.ts`, `demo/web/src/learn/rowwalk.ts`).
  While a figure's reading line is out of the window, its words are
  shown at the window's edge (`demo/web/src/learn/readbar.ts`). The
  browser run holds both for every lesson that `manual/SUMMARY.md`
  lists (docs/manual.md, The rules every block keeps) (#4412).
- The manual's lesson on loading models
  (`manual/start/loading-models.md`), the second of "Getting started".
  `run models` marks the places, dates and amounts of money that the
  server finds in a sample with no model, and draws a card for each of
  four models of the catalog: embeddings, part of speech, dependencies
  and lemmas. A card says what the model does, its size, its licence
  and what it asks, and has one button, which installs the model, loads
  it and tries it on the sample. The files have a bar each, which fills
  when the file has arrived and gets a tick when the server has checked
  it. A model whose terms need an agreement opens them first: the
  licence in plain words, its text in a box that scrolls, and the
  button that records the agreement. The page sends only calls the
  server was started to forward and lists each one in a table. On a
  server without a catalog, without `--zoo` or without the forwarded
  calls it says what is missing and switches the buttons off. The
  lesson explains the three kinds of terms in plain words and gives the
  command that starts a server with a catalog. Its Rust program
  (`manual/examples/models.rs`) runs the same sample and changes
  nothing. `run models` is the first run block that changes the server
  (docs/manual.md, A block that changes the server).
- `turbo.ontology.v1.TurboOntologyTrainerService`: vocabulary evidence
  captured from analyzed documents, with PII left out unless a permission
  reference allows its kind, and SKOS ontology revisions with concept
  embeddings trained over it, by call or every N documents.
  `--ontology-trainer-sink` serves `TurboSinkService.StreamDocuments` to
  feed the evidence store, and `--ontology-trainer-dir` keeps the store,
  the trained revisions and the automatic training settings across
  restarts, with `TURBO_KSERVE_ONTOLOGY_TRAINER_*` variables
  (docs/entity-graph.md, Vocabulary capture and ontology training)
  (#4910).
- PII: eight new kinds for the number a register gives a person, in the
  `EuIdentity` pack: `pl-pesel`, `se-personnummer`, `dk-cpr`,
  `no-fodselsnummer`, `fi-henkilotunnus`, `nl-bsn`, `it-codice-fiscale` and
  `cz-rodne-cislo` (ids 47 to 54 in `PiiKindId`, `TURBO_PII_KIND_*` and Java
  `TurboPiiKind`). All are critical and masked with their format kept. The
  check digit has to fit (`dk-cpr` has none) and so does the birth date
  (`nl-bsn` has none); `pl-pesel`, `dk-cpr` and `nl-bsn` need a word for the
  number near it. In a text with several numbers each takes the word that
  belongs to it, before it or after it
  (`123456789 (passport), 44051401359 (PESEL)`), and digits after a word such
  as `Serial` or `Batch` are none of these kinds unless they have their own
  word too. The other kinds are found as before, but for a `phone` with no `+`
  whose digits are those of such a number. In packs that have these kinds it
  gives way, and stays in `turbo:pii-candidates` with the reason
  `RulePrecedence`, whose comments in the C header, the proto and the Java
  enum name this fourth use. The configuration hash of the `eu-identity` and
  `all-structured` packs changes, and a caller's own kind with one of these
  names has to be renamed (#5075).
- `turbo_geo::find_countries` finds the names of countries, of their
  first-level regions and of their people in running text (`Australia`,
  `Queensland`, `Australian`), and not in `Bank of England`, `French fries`
  or `Peru, Indiana`, nor in the name of a Peter Cuban (#5091). `Turkey`, `Chad`
  and other names that are words or people need a sign of the country around
  them. Each has a score measured on LitBank, MASC and WNUT 2017. The regions
  are mostly in the language of their country (`Bayern`), with ten English
  names (`Bavaria`, `Tuscany`).
- `turbo_geo::CountryAnnotator` writes these as entities: `location` for a
  country or a region, `nationality` for the word of a people. With `after` it
  writes one layer of them and of another step's entities (#5091).
- `GeocodeAnnotator`, `GeoEntityLinker` and `DocumentRegionAnnotator` have
  `with_min_score`, which leaves out the location entities a name finder
  doubts and refuses a score outside 0 to 1.
  `DocumentRegionAnnotator::with_country_names` counts country names
  before cities of the same name, and nationality words at 0.70, and
  `GeocodeAnnotator::with_country_names` gives the name of a country or region
  no coordinates in another country (`Florida` in Uruguay). Without these
  calls the steps and their hashes are as before (#5091).
- `turbo_geo::document_region_steps` adds the whole chain to an analyzer, from
  the names in a document to its country and its money (docs/money.md)
  (#5091). `DocumentCountryAnnotator` writes, beside the vote of
  `DocumentRegionAnnotator`, how many names spoke for each country, in how many
  sentences, how many doubtful ones it has beside them, the country of the
  dateline, whether the
  text has the credit of an international news agency, and whether its dateline is
  one for readers abroad (`PERTH, Australia -`), as `turbo:country-evidence`.
- `turbo_numeric::DocumentMoneyAnnotator` decides the currency of a bare `$`
  and says how (`turbo:money-sources`) (#5091): by the amount, by the home
  country the caller gives, or by the other amounts of the document (`A$50,000`
  once and `$20,000` behind it) when the text names the country of that
  currency in two sentences and shows no sign of another country with that sign.
  `US$` says nothing of a bare `$`, and a text with the credit of Reuters, AP,
  AFP, Bloomberg or Dow Jones, or with a dateline for readers abroad, decides
  none. Each amount that stays undecided has the reason (`Undecided`). The
  dateline and the countries that a text names are
  guesses, used only when the caller asks. None of them changes how the digits
  are read. `turbo_numeric::sentence` has a few rules for where a sentence ends,
  for the steps of the country and the money. It is not the sentence step of the
  pipeline, and it misses 6 ends in 100.
- `turbo_numeric::DocumentMoneyConverter` converts amounts as of the date of
  publication the caller gives, or that of the document, and keeps the rate
  and its date (`turbo:money-rates`). It leaves out an amount whose currency is
  a guess or the default, unless the caller asks for it. Each amount that is
  not converted is counted, by the reason (#5091). A document graph with
  `turbo:country-evidence`, `turbo:money-sources` or `turbo:money-rates` that an
  unreleased build of this feature wrote is not read: these layers have more
  fields now. Send its text again.
- The server runs these steps for a document (#5091, #5083):
  `turbo-geo:countries`, `turbo-geo:geocode`, `turbo-geo:document-country`,
  `turbo-numeric:document-money` and `turbo-numeric:converted-money`. A
  request names the last one it wants. A conversion reads the amounts of
  `turbo-numeric:document-money` also when the request lists
  `turbo-numeric:money`. `AnalyzePipelineRequest.money_currency`
  has the home country of the document and the weakest evidence that decides
  a currency, and `money_conversion` the target currency, the date of
  publication, the date for an undated document, and the evidence an amount
  needs to be converted.
- The typed result has `EntityAnnotation.country_code`, `RegionVote.winner`,
  `mentions` and `words`, `CountryEvidenceAnnotation`, what decided the
  currency of an amount in `MoneyAnnotation`, the rate of a converted one, and
  `MoneyRatesAnnotation` (#5091).
- `--exchange-rates PATH` (`TURBO_KSERVE_EXCHANGE_RATES`) gives the server the
  history of the European Central Bank's reference rates. Without it the
  conversion fails with the layer error `LAYER_ERROR_KIND_UNCONFIGURED`, and
  the other steps run (#5091).
- `turbo_geo::is_country_code` says whether ISO 3166-1 assigns a code to a
  country (#5091).
- The search projection has no nationality word of the country step, as the
  merged entities have none (#5091).
- `ConsensusEntityMerger::without_type` leaves one type of an input out of the
  merged entities, and `turbo_analysis_layers::least_type_score` gives the
  least score of an entity in a typed result (#5091).

### Changed

- An analysis names the model its steps run on. With an empty `model`, a
  call for subwords, vectors, learned sparse terms, `turbo:sat` or a
  `turbo-tagger:` step, by profile or by steps, is refused with
  `TURBO_E_INVALID_ARGUMENT` on that field, and so are `turbo:rerank` and
  `turbo:extractive-qa` without `query.rerank_model` and `query.qa_model`.
  The server took the first served model that fit, which could be a tagger
  or a parser. `turbo:concepts` links by aliases alone without a `model`,
  and a configured profile has to fix the model of each step that runs on
  one. A step reads its own model's subwords where the graph it starts from
  has another model's. The demo page asks for a model where several are
  served, and the manual's example programs stop with the served names when
  `--model` is left out (#5293).
- GLiNER's span heads on the CPU take the labels through `out_project`'s
  last layer once a window, not every span: the spans of a full window
  are scored about 2.5 times as fast on four threads, on every backend
  whose heads run on the host (#2922).
- `turbo-kserve`: `ModelReady`, `ServerReady`, `grpc.health.v1.Health` and
  `/readyz` now also tell when a loaded model cannot run. After a call
  whose forward pass failed or never started, the server makes a short pass
  of its own within five seconds. While that fails, the model and the
  server are not ready. The
  server repeats its pass, less often on a device that is slow to fail,
  and they are ready again once it succeeds. Before, these answers stayed
  ready whatever the device did, so a deployment that acts on them now
  also acts on a device that stopped answering (docs/kserve.md, A model
  that is down) (#5022). In `turbo-analysis-embed`,
  `SessionRuns::with_admitted_run` gives its closure a second argument,
  which the closure tells how its forward pass ended.
- When GLiNER's encoder runs on a device and its heads on the host, the
  heads read one window while the device encodes the next. On an Arrow
  Lake NPU a served call over two windows takes 104 ms and not 124 (#2922).
- TLS in the server, the demo and the zoo clients runs on the aws-lc-rs
  rustls provider; rustls 0.23.48 deprecated `ring`. `turbo-kserve`,
  `turbo-web` and `turbo-zoo-remote` build tonic with
  `tls-aws-lc`, the server and the bridge build tokio-rustls with
  `aws_lc_rs`, and `ureq` 3.6 selects the same provider. A build with
  TLS needs a C compiler; on Windows x86_64 aws-lc-sys uses NASM when it
  is installed and its prebuilt objects when it is not. The aws-lc-rs
  defaults put the hybrid `X25519MLKEM768` key exchange first, so a TLS
  1.3 handshake offers it and its ClientHello is about 1.2 KB larger;
  the cipher suites are unchanged. The gRPC listener installs aws-lc-rs
  as the rustls process default when none is set. A process that
  installed another default first keeps it for the gRPC listener, the
  tonic clients and `ureq`, while the HTTP/JSON edge and the demo
  listener name aws-lc-rs (#4471).
- A bundle's Universal Dependencies heads read the treebank's words on
  the server when the request runs the bundle's token split head
  (`turbo-tagger:words`, always under `turbo-tagger:heads` and
  `annotate-v1` on a bundle with one): `turbo-tagger:pos`,
  `turbo-tagger:morphology`, `turbo-tagger:lemmas` and
  `turbo-tagger:dependencies` then read `turbo:words`, each word by its
  own form as the trainer reads a treebank, and write the word-anchored
  layers (`turbo:pos<turbo:words>` and so on) in place of the
  token-anchored ones, so `didn't` is tagged and parsed as `did` and
  `n't`. A sentence that splits no token costs no second encoder read,
  and a request without the split step reads the tokens as before. A
  caller that ran `annotate-v1` on a bundle with a split head and read
  `turbo:pos`, `turbo:feats`, `turbo:lemmas` or `turbo:dependencies` now
  finds the word-anchored layer of the same id
  (docs/grpc-analysis.md, What a Universal Dependencies head reads)
  (#4476).
- A bundle's token split head (`turbo-tagger:words`) also writes the
  punctuation the search tokens leave out, so the Universal Dependencies
  heads that read `turbo:words` tag and parse it:
  `She didn't answer the second question.` is read as eight words, the
  last a full stop with its own tag, lemma and `punct` arc. Each
  punctuation mark or symbol outside the tokens is a mark, a word in no
  token: its `WordAnnotation` has `token_start == token_end` (the token
  it comes before) and its own bytes as span, `subspan` and form, and a
  C API word row has the same empty token range. `turbo:tokens` and what
  search indexes are unchanged, a token takes no lemma, tag or arc from
  a mark, and `FormatDocument` `conllu` writes a row for each mark. A
  caller that counted `turbo:words` rows, or the rows of the layers
  anchored to them, now counts the marks too, and a sentence with
  punctuation is read a second time by its words when a tagging step
  runs beside the split step (docs/grpc-analysis.md, What a Universal
  Dependencies head reads) (#4495).
- `AnalyzePipeline`'s `turbo:chunker` step prices a chunk's distance from
  its target with a size weight of 1,000, one sentence boundary, at
  every target; it was twice the target, which left the target with
  almost no pull under a 510 token maximum and overweighted it for large
  windows. Chunk boundaries move for most documents: chunks sit closer
  to `target_tokens`, and there are more of them under a 510 token
  maximum (docs/chunker-size-weight.md) (#4490).
- With `--catalog-dir`, startup `--model bundle=`, `--config` and
  `--bundle-dir` loads are now licence gated as `LoadBundle` and a model
  named by id are: a bundle whose licence needs acceptance loads only
  when the start user (`--catalog-user`, else `$USER`) accepted it, or
  under `--accept-terms`. Before, only `LoadBundle` checked (#3861).
- `turbo-bundle import` writes tied weights once: an alias of a
  `pytorch_model.bin` (single or sharded) over the storage of another
  key, such as a masked-LM decoder tied to the word embeddings, is left
  out when no tensor name reads it, and the weights' `produced_by` names
  it; a BERT-base MLM checkpoint's bundle no longer carries its word
  embeddings twice. The generic converters keep every key
  (docs/setup/bundles.md, Importing a checkpoint) (#3848).

- The gRPC call series of `/metrics` are labelled by the OpenTelemetry
  RPC conventions: `rpc_system_name`, `rpc_method` (the fully-qualified
  `package.Service/Method`, `_OTHER` for a path the protos do not
  define) and `rpc_status_code`, in place of `service`, `method` and
  `code`. `turbo_kserve_rpc_duration_seconds` carries the status code
  too, and `turbo_kserve_batch_size` a `model` label. The metric names
  are unchanged; a dashboard or alert that selects on the old labels
  needs the new ones (docs/metrics.md, Changed label names) (#3559).

- Hailo-10H verifies duplicate frames before pooling (#3186). Direct
  MiniLM S128 batches of 32 took 236 ms with verification versus
  120 ms without it.

- The wire docs for `PII_REJECT_REASON_RULE_PRECEDENCE` (3) and the Java
  `TurboPiiDisposition.RejectReason.RULE_PRECEDENCE` now name all three
  uses of the reason (a scored model candidate overlapping a rule
  mention, a scored model city the city scanner's person rules refuse
  as a bare city, and an unscored bare rule city yielding to a model
  person span), so a client no longer reads every such
  row as a scored model candidate; comment-only, no wire change (#2627).
- Metal at FASTEST runs F16 linear layers and attention, with a tile
  choice and its tuner; in v0.1.0 it computed in F32. A model with a
  weight past F16's range is refused at FASTEST (#811).
- `turbo_runtime_capability` rates `TURBO_TASK_RERANK` and
  `TURBO_TASK_EXTRACTIVE_QA` from their own task benchmark records
  instead of the embedding records (#2617).
- An embed run whose F32 vectors hold a NaN or an infinity is
  `TURBO_E_INTERNAL` naming the first such row, from
  `turbo_session_run` for vectors in host memory or quantized on the
  host and from `turbo_result_read` for vectors copied from the device,
  and so from KServe `ModelInfer` and `AnalyzeStream` too: such a vector
  is a broken run, never an answer (#2525).
- Metal at FASTEST: past 1024 packed tokens `linear=auto` runs the 64 x 32
  F16 tile without range checks, in MLX's loop form; on the M2 a run of
  all-minilm-l6-v2 at 16 x 128 to 32 x 256 takes 0.85 to 0.88 of the time,
  the same bits (#812, docs/metal.md).
- `AnalyzeDocumentProgressive`: in a request with `turbo:gliner`,
  `turbo-geo:names` writes the `places` instance of `turbo:entities` and
  GLiNER the default, so both run in one request; without GLiNER the
  place names stay the default (#2392).
- The model zoo image (`server/Dockerfile.zoo`) builds on Docker
  Hardened Images pinned by digest and its runtime stage holds only
  `turbo-kserve`, `turbo-kserve-demo`, `libstdc++` and the CA bundle:
  no shell, `curl` or `apt`. Its entrypoint, health check and bucket
  helper are now `turbo-kserve` subcommands, `zoo-start`, `zoo-health`
  and `zoo-bucket` (symlinked under those names in `/opt/turbo/bin`),
  in place of the shell scripts under `server/zoo/`. Building it needs
  a `dhi.io` login (docs/zoo-container.md, #2226, #2289).
- `--pii-encryption-key` (`TURBO_KSERVE_PII_ENCRYPTION_KEYS`) no longer
  needs `--pii-grant` or mTLS: encrypting during redaction releases no
  value, so a server with no grant loads its encryption keys for the
  redaction policies' `aes_256_gcm` and `ff1` arms.
  `--pii-encryption-key-active` still needs a grant with ciphertext.
  Keys loaded without a grant serve named `--pii-policy` policies only;
  an inline policy naming one is refused. A named `ff1` policy still
  encrypts any text a caller sends, so such a server must sit behind an
  authenticating ingress or run with mTLS (#2111, #2164).
- Over-limit step failures are carried as the typed
  `turbo_analysis::Error::OverLimit` and `ErrorRecord::OverLimit`
  variants (`{ annotator, limit, max, got }`, with `Display` changed
  from `"{annotator}: limit: {limit} {max}, got {got}"` to
  `"{annotator}: over its {limit} {max}, got {got}"`) instead of an
  `Error::Annotator` detail string, and an imported
  `ErrorRecord::OverLimit` keeps its typed form only when `limit` is in
  `turbo_analysis::error::known_limit` (#2134, #2140, #2155).
- The in-process analyzer (`turbo_analyzer_desc`) loads a bundle:
  `bundle_path` names a bundle whose heads write the part-of-speech,
  lemma, dependency and entity layers from one encoder pass a sentence,
  as the Rust annotators write them. The five model path fields are
  retired: they keep their offsets, a `struct_size` of 104 stays accepted
  and names no bundle, and a non-empty value fails with
  `TURBO_E_INVALID_ARGUMENT` naming its field. Dependency rows are the
  new `TURBO_ANALYSIS_LAYER_DEPENDENCIES` layer kind: the relation as the
  label, the head token plus one as the classification, zero for a root.
  The Java Panama binding's `TurboAnalyzer.Config` takes the bundle path
  in place of the model paths, and the binding now requires Java 25 or
  newer, the current long-term release with the final Foreign Function
  and Memory API. The heads' sigmoid and tanh (LSTM adapters, poolers)
  use the cpu backend's own exponential in place of the C library's, so
  a head gives the same bits on every machine (#1779).
- `turbo_runtime_select` never picks a CPU for rerank or extractive QA
  either, as it never did for embedding: on a runtime with no other
  device the choice is `TURBO_E_DEVICE_NOT_FOUND`, and an explicit CPU
  device index still opens one (#2600).
- `turbo-kserve` on stop waits at most 5 seconds for open calls, then
  cuts them, so a stream nobody closes no longer holds the stop (#2352).
- `turbo-kserve`: a GLiNER or GLiNER2 package with a core encoder
  bundle opens the model's `sessions` encoder sessions and a call takes
  an idle one, where every call used to wait on a single session.
  `max_batch` on a GLiNER package encodes that many windows of a long
  document in one run (0 and 1 keep one window a run), and `max_seq`
  below the bundle's becomes the package's `context_limit`; a value
  over the bundle's, or `max_batch` over 1 on a GLiNER2 package, is
  refused at load with `TURBO_E_UNSUPPORTED_OPTION`. `Capabilities`
  `batch_limit` and `ModelMetadata` `session_info.max_batch` report the
  session's limit, and the device session gauges count each session
  (#3684).

- `turbo-kserve`: a `turbo:gliner` or `turbo:zero-shot-relations` step
  that finds every encoder session of its GLiNER, GLiNER2 or GLiREL
  package taken waits in its call's `x-turbo-priority` lane, as an
  embedding step waits for its model, where it used to wait with no
  limit. The wait ends with `DEADLINE_EXCEEDED` when the call's
  deadline passes and stops when the client goes away, and a step that
  asks while 128 asks already wait fails at once. Such a package now
  has the `turbo_kserve_model_session_requests_total`,
  `turbo_kserve_model_queue_wait_seconds` and
  `turbo_kserve_model_session_hold_seconds` series, and `/metrics` adds
  `turbo_kserve_model_queue_depth`, the asks waiting in each lane of
  every model (docs/gliner.md, Sessions and limits in the server;
  docs/metrics.md) (#4725).
- `turbo-kserve` refuses to start with `--max-message-bytes`
  (`TURBO_KSERVE_MAX_MESSAGE_BYTES`) over 2 GiB, the most one protobuf
  message may be. `--max-stream-bytes` counts the frames of a whole
  call, each a message of its own, and may still be set past 2 GiB
  (docs/grpc.md, #4787).

- `turbo-kserve`: an `AnalyzeDocumentProgressive` step whose ask for a
  session is refused because the model's queue is full now fails with
  `TURBO_E_BUSY`, the code a unary call refused by the same queue gets,
  where it reported `TURBO_E_INTERNAL`: the embedding steps,
  `turbo:sat`, the `turbo-tagger:` head steps, `turbo:rerank`,
  `turbo:extractive-qa`, `turbo:gliner` and `turbo:zero-shot-relations`.
  The step's `AnalysisStepFailure` and each layer it could not write
  carry the new error kind `LAYER_ERROR_KIND_BUSY` (16), and
  `turbo_kserve_steps_total` counts the step under `TURBO_E_BUSY`. A
  client generated before this reads the kind as an unknown number. A
  document graph records such a failure as a new error record, which an
  older reader refuses (docs/grpc.md, Flags; docs/gliner.md, Sessions
  and limits in the server). In the library the same holds for an
  annotator whose encoder run a run gate or session source refuses with
  `BUSY`: it fails with `Error::Busy`, and `SchemaAnnotator` does too,
  through the new `ExtractError::Busy` (docs/schema-extract.md, Layers)
  (#4776).
- `turbo-kserve`: the bytes of an
  `AnalyzePipelineRequest.pipestream_document` are bounded by
  `--max-message-bytes` and no longer by `max_graph_bytes` as well, so a
  server started with a larger request limit takes a Document that is
  over 64 MiB in page and picture images. The text laid out from the
  Document is bounded by `max_graph_bytes` as before, and with the
  default request limit no request changes (docs/grpc-analysis.md,
  Seeding from an `ai.pipestream.document.v1.Document`) (#5246).

### Fixed

- `AnalyzeQuery` reads a bound written after an amount (`$5000 or less`,
  `$5000 and up`, `25 kg max`, `$5000+`), a price list's opening price
  (`from $5000`), and bounds in more words before an amount (`upwards of
  $5000`, `cheaper than $5000`, `menos de $5000`, `onder 25 kg`, `unter 25
  kg`). The amount was an exact value (#5033, #5050). A negation turns the
  bound after it round: `not at most $50` is more than $50 (#3903).
- PII: digits of the same length are told apart by layout, length and
  label (docs/pii.md). A `phone` without `+` has to be grouped as a
  numbering plan writes it or stand near a phone label, so the end of an
  IBAN, a mistyped NHS number, an ISBN and a hardware address are no
  phones; a `card` has to have a length its network issues, so an IMEI is
  no card. An `imei` takes its label from its sentence
  (`The IMEI of the phone is ...`), not only from the words right before
  it. `call`, `contact`, `my number` and the words for a telephone and a
  payment card in six other languages are labels too, and a labelled card
  may have any length. On the external documents false phones go from 15 to
  4 and false cards from 4 to 0, and both `imei` are found.
- PII: `+44 (0)20 7946 0123` and `+49 (0)30 23125 123` are one `phone`
  each. The mention used to end after `+44 (0)20 7946`, which left the
  last digits in a masked text. The zero is part of the mention and not of
  the normalized number.
- PII: two phones written one after the other (`202 555 0143 202 555 0187`)
  are two `phone` mentions, also when the first 13 to 19 digits pass Luhn
  and used to be a `card`.
- PII: ten digits grouped 3-3-4 that pass the NHS check are one kind when
  the sentence says which: `My NHS number is 943 476 5919` is only
  `uk-nhs` and `Call 333 123 4567` only `phone`. Both used to be both.
- PII: version and section numbers (`version 1.2.3.4`, `section 3.4.5.6`)
  are no `ipv4`, unless an IP label is near. On the external documents
  false `ipv4` go from 3 to 0, and all 10 true ones are still found.
- PII: digits right after `order`, `booking`, `invoice`, `ticket` or
  `reference`, or the same word in six other languages, are no `phone` and
  no `uk-nhs` (`Order 987 654 4321`), unless a phone label is near or
  only a phone is written that way (`Order: 1-800-555-0199`).
- PII: a `phone` with no phone word near it is also found in the usual
  layouts of Australia (`1800 123 456`), Greece (`694 123 4567`,
  `2310 123456`), India (`9876 543210`), Italy (`339 12 34 567`), Mexico
  (`998 123 4567`) and Russia (`495 555 0123`), and ten or eleven digits with
  no separator are one right after a phone word (`Call 2025550143`).
  `Tel 9434765919` is therefore `phone` and no longer `uk-nhs`. No false
  phone is added on the evaluation sets.
- PII: `passport-number` takes its label in German, French, Spanish,
  Italian, Portuguese and Dutch (`Meine Reisepassnummer ist ...`) and reads
  the layouts of those countries, such as `C01X00T47`, `12AB34567` and
  `YA1234567`. Before, only an English label and the layouts of the United
  States, the United Kingdom and China were known.
- PII: `street-address` also reads German, Dutch, French, Spanish, Catalan,
  Portuguese and Italian addresses: `Lindenstraße 5`, `Hauptstr. 12`,
  `12 rue de la Paix`, `Calle Mayor 15`, `Rua Augusta, 100`. Before, only
  addresses with an English street word were found. An English name may also
  stand before its number (`Baker Street 221B`).
- PII: `us-passport` is reported only when the text next to the passport
  label names the United States. Other labelled passport numbers get the
  new kind `passport-number` (id 46 in `PiiKindId`, `TURBO_PII_KIND_*` and
  Java `TurboPiiKind`), with the same severity and masking. A policy,
  allow list or label rule kept for `us-passport` has to name
  `passport-number` as well, and a caller's own kind called
  `passport-number` has to be renamed.
- PII: the words for a phone, a passport, a payment card and an address are
  labels in Polish, Swedish, Danish, Norwegian, Finnish and Czech too, in
  the forms a sentence uses (`Mój numer paszportu to 123456789`,
  `Passnummeret mitt er ...`, `Číslo mého pasu je ...`). Eight digits after
  a passport label are a `passport-number` unless they are a date (#5075).
- PII: a `phone` may have eight or nine digits right after a word for a
  phone (`Tlf. 22 55 01 23`, `Telefon: 601 555 012`, `Puh. 09 555 0123`).
  Such a number used to be missed. Where it passes the check of an
  `fr-siren` or `aba-routing` it stays that kind (#5075).
- PII: the search for the label of a number takes time in step with the
  text where thousands of numbers are joined into one word with `_`, `'` or an
  accent. It grew with the square of such text before, 19 seconds for 80 kB of
  `021000021'`. What it finds is unchanged (#5075).
- PII: a mention found with the new labels, streets and numbers of persons can
  overlap one that the rules found before, where a text had only the one
  (`736028/5163 22 55 01 23 (Telefon)`, `Kortnummer, CPR: 2105 070761-4285`).
  The replacers join the two. One with `refusing_overlaps` returns
  `RewriteError::Overlap` for such a text (#5075).
- PII: `street-address` finds Swedish, Danish, Norwegian and Finnish streets
  by their ending (`Storgatan 5`, `Østergade 12`, `Karl Johans gate 22`,
  `Hämeenkatu 12 A 4`), Polish ones after `ul.`, `al.` or `pl.` (`ul. Długa
  7 m. 4`), and Czech ones with a postal code or a word for an address
  (`Václavské náměstí 1, 110 00 Praha`) (#5075). A square written `pl.`
  needs a sign of an address next to it (`przy pl. Zbawiciela 1`, `Adres
  zamieszkania:`, a flat or a postal code), because `pl.` is "for example"
  in Hungarian (`pl. Boeing 747`).
- On a bundle without a token split head, the part-of-speech (`pos` and
  `xpos`), morphology, lemma and dependency steps, and `PosTagger`,
  `Lemmatizer`, `DependencyParser` and `MultiTask` in the library, read a
  sentence with its commas and other punctuation, as their heads were
  trained; they read the search tokens alone, which leave punctuation
  out, and lists of verbs came out wrong. The layers are still on the
  tokens, one row a token, and tags, lemmas and trees change. On UD
  English EWT r2.18 test, over the words that are no punctuation, the
  parser head of `turbo-en-ewt-deps-modernbert-base-lora16-1` goes from
  UAS 0.9195 and LAS 0.8882 to 0.9399 and 0.9132, and the heads of
  `turbo-en-ewt-syntax-modernbert-base-1` go from 0.9020 to 0.9219
  (universal tags), 0.8944 to 0.9128 (`xpos`), 0.9073 to 0.9243
  (morphology) and 0.9459 to 0.9501 (lemmas). These steps share one
  encoder read. Beside an entity, span, relation, coreference or sentence
  step, which read the tokens as before, the encoder reads the sentences
  that hold punctuation a second time. `Words::project_dependencies` gives
  a sentence whose root is a punctuation mark one root token instead of
  several. A gap between two tokens gives eight marks at most, its first
  four and its last four (`Words::MAX_GAP_MARKS`), on a bundle with a
  split head too: each mark is a word a head reads, and the dot leaders
  of a table of contents or a ruled line, 1,600 marks between two words,
  cost the parser gigabytes.
- The place-name step (`turbo-geo:names`, in `default-v1`) no longer takes
  words, letters and first names for cities: `It was a nice day for
  reading` gave Nice and Reading, and `20 C` gave Cordoba. A name needs a
  capital and, in one word, three letters, and a common word or first name
  needs evidence that it is a place (`in Reading`, `Reading, MA`); see
  docs/grpc-analysis.md. Names are found before a possessive too (`Oslo's
  harbour`). In
  `turbo_geo`, `NameAnnotator::with_policy(NamePolicy::Prose)` and
  `NameFinder::find_in_prose` do the same, and without them every match is
  still given.
- The place-name step no longer takes the place that starts the name of a
  newspaper, a school, a company or a public body for a place by itself:
  `The New York Times` gave New York and `Columbia University` gave
  Columbia (#5074). `New York City` and `Marion County` keep theirs, and
  the names of teams (`the Chicago Bulls`) still give the place. In a list
  of fields, a table and before a line that starts a new sentence the place
  stays, and so does one after `in` when another name follows (`In Detroit
  Ford Motor Company announced`).
- The place-name step takes a name right after a title or a first name for a
  person's, there and wherever else the text has it without evidence of a
  place: `Lady Warwick`, `Mr. Ogden` and `Jack Lawton` gave the cities of
  those names, and so did every later `Warwick` (#5074). A place stays
  after a word that only looks like a title or a first name (`1 Science Dr`
  and then `Boston, MA`, `Park Lane London`, `Von Hamburg bis Bremen`, `the
  Sydney Melbourne route`), and so does a city of 500,000 people or more
  in the text around a title or a first name and its name (`Miss London
  smiled. London is big.`, `The Hilton Berlin opened. Berlin grows.`). A
  text that has both for the same city, at one mention or at two, gives it
  to the person everywhere (`Mr. Jack Oslo came. Oslo left.`), but for
  *Queen*, *King*, *Lord*, *Prince* and *Princess* before a first name.
- With `NamePolicy::Prose`, `turbo_geo` gives each place name a score, how
  often a name that a text uses like it is a place in LitBank, MASC and
  WNUT 2017 (`NameMatch::score`, and the entity's score of `NameAnnotator`),
  and `NameFinder::find_in_prose` no longer drops the doubtful ones: the
  start of an organisation's name (0.19), a person's (0.01), and a word or a
  first name with nothing that shows a place (0.22 and 0.15). A place has
  `PLACE_SCORE` (0.80) or more (#5074). `NameAnnotator` still writes the
  places alone: `GeocodeAnnotator` and `DocumentRegionAnnotator` take every
  location entity at face value and do not look at its score, so they need
  names of `PLACE_SCORE` or more. `NameAnnotator::with_both_readings` or
  `NameAnnotator::with_min_score` asks for the doubtful ones.
  `NameMatch` is no longer `Eq`, `Ord` and `Hash`.
- Where a place's name is a part of an organisation's or a person's name,
  the place-name step reports both (#5074): `Glasgow School of Art` as an
  `organization` with the location Glasgow, `University of Leeds` with
  Leeds, `Lord Halifax` as a `person` with Halifax. An organisation has
  the score 0.77 and a person 0.57, the share of them that the labels of the
  same texts have with the same words. The step is no name finder: it does
  not see an organisation or a person without a place in the name.
  `NameAnnotator` writes them with `with_both_readings`, or with
  `with_kinds` and a `with_min_score` below theirs, and `NameMatch` has a
  `kind`.
- The server's place-name step (`turbo-geo:names`) writes the doubtful names
  too, each with its score as the entity's `probability`, so `Boston Globe`
  gives Boston with 0.19 (#5074). A caller that wants the places alone keeps
  the entities of 0.80 or more. The server's own readers do that: the merge
  of `turbo-namefind:rule-entities`, concepts, relations, coreference, the
  search projection, the TSV and CSV formats and the ontology trainer. In
  the crates, `turbo_analysis_layers::least_entity_score` is the least score
  of a layer and `Entities::is_below` tests an entity;
  `ConsensusEntityMerger::with_least_score` and
  `ZeroShotRelationConfig::min_entity_score` take one, and
  `relations_with` and `resolve_with` of `turbo-tagger` take it with the
  entities. The entity lane of `DocumentHeatmap` leaves them out as well.
  The demo's entity view does not draw a doubtful name, its Analyze view
  does not mark or list one, and both tell how many there are.
- The entity tag set `turbo-geo:names` of `NameAnnotator::with_both_readings`
  and of the server's step has three kinds, `location`, `organization` and
  `person`, where it had `location` alone (#5074). `Analyzer::run_spliced`
  refuses to join layers with unequal tag sets, so a document analyzed by an
  earlier version cannot be the old one of an edit: analyze it again.
- The place-name step reads more forms that show a place, for the names
  that are also words or first names: `the city of Denver`, `Denver
  (Colorado)`, `the Phoenix police`, `Sofia is the capital of Bulgaria`,
  `Welcome to Dallas`, `They landed at Houston`, and for a name that is no
  common first name `He went to Shanghai` and `We visited Shanghai`
  (#5072, #5074). `He visited Leo` and `He visited Castro` give none: Leo
  is a first name, though the list of common names lacks it, and Castro a
  family name.
- A place in the possessive (`London's bridges`, with either apostrophe) has
  the token it is in (#5074). The word tokenizer makes one token of
  `London's`, and the place-name step gave `London` the tokens inside its
  span, which are none. The typed result failed in `RoundTripTypedDocument`,
  in a debug build of the server the request for it and `InspectDocumentGraph`
  failed too, and `turbo-tagger:coref` wrote an error in place of its chains.
  `New York's port` failed in every build after `turbo:normalize:whitespace`:
  the entity had the token `New`, and an entity went back to the source view
  only with the span of its tokens. The span is that of the name, as before,
  and `project_layer` takes an entity that is a part of a token. The
  coreference head keeps two names inside one token, such as the cities of
  `Paris-Berlin` over the words of GLiNER, in chains of their own.
- The place-name step finds places in a line without capitals (`i moved to
  austin, texas last year`, `my sister lives in new york now`), where a
  name of one word needs evidence of a place; `in nice weather` and
  `skills in reading` still give none (#5074). A name made of ordinary
  words, or that is a phrase of another language, needs evidence there too:
  `i live in little rock` gives the city, and `sat down by the little rock`
  and `vive en la paz` give none.
- The dependency parser takes a sentence of any length, in the gRPC steps
  and in the native API. Its time and memory grew with the cube of the
  words: a sentence of 960 words took 2 GB, one of 2,400 stopped the
  process, and a text without sentence breaks is one sentence. The tree
  search now holds the scores once, with the same trees as before, and a
  sentence of more than 640 words is parsed in pieces that end at a
  punctuation mark where there is one; the roots of the later pieces hang
  from the first one's root as `parataxis`. `parse_sequences` and
  `parse_sequences_language` in `turbo::head::run` take the words' text
  too.
- Stems of French and Italian words written with an elided article or
  pronoun (`l'éléphant`, `dell'università`), with either apostrophe, are
  the stems of the words alone; they kept the elision, so a search for
  `éléphant` did not find `l'éléphant`. The two languages use the
  algorithms of Snowball 3.2.1, which also change about 70 of 43,000 other
  French words (`française` now has the stem of `français`). An index
  that holds French or Italian stems has to be built again. In both
  languages `C'était`, `qu'il` and `c'è` are now stopwords, as two
  stopwords joined by an apostrophe. Every other language keeps its stems
  and stopwords.
- docs/pii.md: the evaluation tables give what the tests measure. The
  mixed set was described with 9 documents and 131 gold mentions and has
  10 and 147, and the synthetic table counted 40 false mentions where the
  test found 43. The tests now fail when a table or a count in the
  document differs from the measurement.
- hailo: a run of up to 32 rows takes one pass through the model's
  contexts on a Hailo-8 and two on a Hailo-10H, which encodes each row
  twice. It took two or more, because HailoRT's scheduler starts on the
  first frame queued. On a Hailo-8 two rows now take 41% to 46% less time
  and 32 rows 10% to 19% less. On a Hailo-10H, in a session opened for 64
  rows as the server opens it, two rows take 4% to 22% less and other sizes
  from 17% less to 5% more (256 tokens at 16 and 24 rows); in one opened for
  two, two rows take 29% to 38% less. The two copies of a row on a Hailo-10H
  now go in separate passes, where most shared one before. With HailoRT 4 the
  backend sets `HAILO_DISABLE_IDLE_OPT=1` in the process's environment once it
  finds a device, unless the caller set the variable. While two models made
  from one HEF are loaded on a device, their runs start on the first frame
  as before (docs/hailo.md, Rows a run) (#5000).
- hailo: a frame that fails, times out or is refused on a Hailo device now
  fails its own run and not the ones after it. Before, the session took no
  more rows, and once HailoRT had refused a frame every new session of the
  model failed too. `turbo-kserve` therefore answered 503 for that model
  until it was restarted. A run that fails now releases the configured
  model, which brings its frames back, and the next run configures it
  again. While a Hailo-8 is silent each run on it and each load fails after
  a second, and the first one after it answers again works (docs/hailo.md,
  Sessions) (#5022, #5070).
- `ProjectSearchDocument`, `InspectDocumentWindow` and `turbo-stem:terms`
  now read the word-anchored tagging layers (`turbo:pos<turbo:words>`,
  `turbo:lemmas<turbo:words>`, `turbo:dependencies<turbo:words>`) over
  `turbo:words` when a request runs a bundle's token split head and no
  token-anchored layer of the same kind is present: one-word tokens take
  their word's lemma and tag, split tokens join their words' non-empty
  lemmas in order with a single space, word dependency arcs contract onto
  their owning tokens with intra-token arcs dropped for entity modality
  and negation scoping, and `InspectDocumentWindow` labels one-word
  tokens from `WordPosTags` while showing split tokens' words on
  `turbo:tokens` and `turbo:words` (docs/grpc-analysis.md,
  docs/grpc-inspect.md, #4496).
- `FormatDocument` `conllu` no longer writes empty LEMMA, UPOS, FEATS,
  HEAD and DEPREL columns for a graph that has a `turbo:words` layer
  beside token-anchored tags, lemmas or dependencies (a bundle with a
  token split head and tagging heads under `annotate-v1`). The rows are
  the units the columns describe: the words, their own forms kept, when
  every word is its token or a word-anchored layer fills the columns, and
  the tokens when the words are not the tokens and only token-anchored
  layers fill them; a token-anchored column beside word-anchored ones
  over words that are not the tokens is refused, naming the layer and the
  first such word (docs/grpc-inspect.md, #4476).
- The demo's page listener, and the workbench in the server, on a
  loopback address answer only under a loopback name: a request whose
  `Host` is not `localhost` or a loopback address (any port) is
  answered 403 before the page, the bridge and the uploads. Before, a
  call whose `Host` and `Origin` carried the same other name passed
  the origin check, which is what a page whose host name was
  re-pointed at `127.0.0.1` sends. A listener on another address is
  unchanged (docs/demo.md, The gate) (#4470).
- The start-up check of configured profiles no longer overwrites a
  `Server::reload_profiles` that landed while it ran (#3782).
- The zoo's HTTP transport (`turbo-zoo fetch`, `InstallModel`, a
  server start that fetches a model by id) no longer waits without end
  on a host that accepts and then stops sending: resolving and
  connecting time out after 30 seconds, a read that waits 60 seconds
  for bytes fails naming the timeout, and a slow host that keeps
  sending is not cut off (docs/zoo.md, fetch rule 4, #3842).
- `ProjectSearchDocument` assigns model references in the same order
  for a document and its exported graph, so direct projections, RPC
  replies and sink items agree byte for byte. References now follow
  full layer name and instance name, not the order the steps ran, so
  a document can number its `m0`, `m1`, ... differently than before;
  match rows to models by reference within one answer. The graph
  digest and result ID stay the same (#3783).
- `AnalyzeDocumentProgressive`: the rule sentence step of the built-in
  profiles (`turbo-sentdetect:rules`) keeps an English abbreviation
  inside its sentence. It was built for the tag `eng`, which selects no
  abbreviation inventory, so `Dr.`, `Mr.` and `Jan.` each ended a
  sentence, and the chunks were cut there too (#2899).
- `AnalyzeStream`: a stream that ends with documents no session was
  given counts once in `turbo_kserve_cancelled_before_exec_total`,
  whatever ended it. Only a deadline counted: a client's cancel, input
  that failed and a client that went away dropped their queued
  documents uncounted (#2722).
- `AnalyzeDocumentProgressive`: a `model` named for a profile or step
  list that reads none is refused as what it is. A name that is not
  served is `TURBO_E_BUNDLE_NOT_FOUND`, "no model X is served here",
  where it was `TURBO_E_INVALID_ARGUMENT`. A served model with no
  vocabulary to bind stays `TURBO_E_INVALID_ARGUMENT`, now naming field
  7 (`model`) and the profile; it was called an unknown model bundle. A
  served model that is not loaded yet is `TURBO_E_INVALID_STATE`, "model
  X is not loaded yet". A step list overrides the profile sent with it,
  so its refusals name the pipeline and no profile (#2906).
- KServe `ModelReady` reports a loaded GLiNER or GLiNER2 package ready,
  checking a requested version against the package's revision; it
  answered false (#2650).
- KServe `ModelMetadata` answers for a loaded GLiNER or GLiNER2 package
  with its revision, sequence limits and placement properties and empty
  tensor lists; it answered `TURBO_E_INVALID_STATE`, "not loaded yet".
  `Capabilities` and the load log line report placement from the core
  encoder session or, for native CPU packages, runtime device info.
  `turbo_kserve_loaded_bundles` includes loaded packages. The per-device
  session gauges count their core encoder sessions, and queue depth
  counts documents charged to the device during package work
  (docs/kserve.md, docs/grpc.md) (#2916).
- A GLiNER package with a HEF opens on a Hailo without `max_seq`: the
  session takes the HEF's window, and GLiNER packs its windows to that
  length. The load was refused with `TURBO_E_UNSUPPORTED_OPTION` when the
  package's own sequence was longer than the HEF's (docs/gliner.md)
  (#2923).
- `/metrics` reports `turbo_kserve_device_poisoned_package_sessions`:
  the loaded GLiNER and GLiNER2 core encoder sessions on each device
  whose run lock was poisoned by a run that panicked. Such a session
  keeps serving and still counts as active or idle; it was reported as
  idle with no sign of the panic. A scrape reads the session gauges
  without taking the encoder run lock (docs/grpc.md) (#3180).
- A `--model` with `sessions=0` is refused, and an empty `TURBO_KSERVE_*`
  variable counts as unset (#611).
- `manifest.json` must end after its value, with only whitespace after
  it; a manifest string copied into a C header buffer may not hold a
  NUL; and a malformed unigram tokenizer file is refused (#657).
- `AnalyzeStream`: a client's cancel drops the documents queued for
  the stream. The server took the cancel for the end of the input, so
  it could dispatch what was queued past the linger and, now and then,
  run it for a client that was gone (#2711).
- `InspectDocumentGraph` with `pii_output.values`: a release build
  validates the projection before it plans a release, as a debug build
  does, so a graph whose `turbo:pii-edits` name a rule with no policy
  digest is `INVALID_ARGUMENT` before any audit call. A release build
  wrote the audit event for it and released the values (#2541).
- cuda, built with `cuda-cublas`: `turbo_session_create` could fail with
  `TURBO_E_RUNTIME` (`cudaErrorStreamCaptureInvalidated`) when another
  thread released a context at the same time, because `cublasDestroy`
  synchronizes the device in the middle of the session's graph capture.
  Captures and cuBLAS handle releases now take turns (#2548).
- Server flags and variables, `--model` settings and `turbo-kserve health`:
  a value that is refused, or an unknown `health` argument, is described
  by its length in the error and never repeated (#2196).
- `AnalyzeDocumentProgressive`: a document over a limit of
  `turbo:zero-shot-relations` (such as the GLiNER2 encoder's 512 word
  pieces) fails the step with `TURBO_E_CAPACITY` and a message naming the
  limit and the counts, instead of `TURBO_E_INTERNAL` with no detail.
  The layer's error has the new kind `LAYER_ERROR_KIND_LIMIT` with the
  same code (#2125).
- `AnalyzeDocumentProgressive`: a sentence over a limit of `turbo:gliner`
  (more than 384 tokens, or more word pieces than fit the encoder beside
  the schema prompt) fails the step with `TURBO_E_CAPACITY` and the same
  counts-only message, instead of `TURBO_E_INTERNAL` with no detail
  (#2125).
- `turbo:gliner`: labels whose prompt alone fills the encoder's sequence
  fail the step under the limit name `label prompt max_sequence`, not
  `encoder max_sequence`, so a caller can tell "use fewer labels" from
  "shorten the sentence" (#2268).
- PII policies: an `ff1` arm whose alphabet cannot hold a character
  every value of its rule's kind has (the digit alphabet on `email`, for
  one) is refused when the policy loads, naming the entry and the kind,
  instead of failing every document with such a mention. A stored policy
  with such a pair, which loaded before, now fails to load (#2111).
- `AnalyzeDocumentProgressive`: in a step chain that folds case,
  `turbo-sentdetect:rules` reads the last view before the fold, so a
  folded document keeps its sentence boundaries instead of becoming one
  sentence (#2086).
- `--pii-token-key`, `--pii-token-key-active` and `--pii-encryption-key`
  (and their variables):
  a value that does not parse is described by its length and parts, never
  repeated, and a key file that cannot be loaded is named by its reference
  and the path's length, so key text pasted into the flag does not reach
  stderr (#2093).
- `turbo-kserve`: an argument no flag claims is named without its value.
  A misspelled `--flag=value` reads `unknown argument --flag=...`, and a
  stray non-flag word, or `--` followed by text no flag could be, is
  described by its length, so key text pasted there does not reach stderr
  (#2102). Even after `--`, a name is repeated only when it is within two
  edits of a known flag, since a lowercase hex key looks like a flag name
  (#2137).
- `TurboTrainingService.TrainComponent`: a `MAXENT_QN` training whose
  client goes away stops at its next iteration and frees the training
  slot, as GIS and the perceptron do (#2067).
- levelzero: a context on an Intel GPU under the `xe` driver no longer
  loses its device (`0x70000001`) when a desktop client draws while the
  device pages an evicted buffer back in. The backend sets
  `NEOReadDebugKeys=1` and `EnableRecoverablePageFaults=0` in the process's
  environment before it opens the Level Zero loader, unless the caller set
  `EnableRecoverablePageFaults` itself (docs/levelzero.md, A lost device)
  (#1765).
- levelzero: the page-fault switch is set only once a Level Zero loader
  is found, before its drivers start, and only in builds with the
  `levelzero` feature (an `npu`-only build sets nothing); a caller that
  set `NEOReadDebugKeys` to anything but `1` keeps it, and neither
  variable is written. turbo.h says the first `turbo_runtime_create` may
  write the environment and how to opt out (#2023).
- levelzero: with the `levelzero-onednn` feature on Linux, opening oneDNN
  for the first session no longer closes a file or a connection of
  another thread. Intel's driver closes one descriptor twice when SYCL
  starts it; the backend now has the driver do that part first, with its
  closes held back and made once each (docs/levelzero.md, oneDNN for the
  linear layers) (#5232).
- The cpu backend's embed cells set field 9's bit (`layers`) in
  `turbo_capability.options_honored`, which reads `0b1_1111_1111` there,
  and a layer count of 0 or over an encoder's layers is
  `TURBO_E_INVALID_ARGUMENT` naming field 9 on every device, checked
  before whether the device reads the earlier layers; off the CPU it
  was `TURBO_E_UNSUPPORTED_OPTION` (#1851).
- `turbo_analyzer_inspect_graph` refuses a caller's graph holding a
  part-of-speech probability or entity score outside 0..=1, which graph
  import takes, with `TURBO_E_INVALID_ARGUMENT` where it answered
  `TURBO_E_CAPACITY`; every other refusal of what a caller's graph holds
  is `TURBO_E_INVALID_ARGUMENT` too. turbo.h's analyzer comments describe
  the bundle heads in place of the retired model paths, and state the
  rules the calls apply: no input is no rows whatever the bundle,
  `turbo_analyzer_desc.flags` must be 0, a bundle that does not open
  names field 7, and which rows are `TURBO_E_CAPACITY` (#1852).
- `turbo_analyzer_create` decodes `turbo_analyzer_desc` through raw
  field reads after validating `struct_size`, without forming a
  reference to the 120-byte struct over a legacy 104-byte allocation
  from before `bundle_path` was appended (#1833).
- `turbo_model_load` skips an artifact whose backend has no encoder for
  the manifest's family or no attention for its `lookahead` (loader rule
  6), so a bundle with no other is `TURBO_E_BUNDLE_NO_ARTIFACT`, saying
  why each was skipped, before any artifact's file is hashed; it was
  `TURBO_E_UNSUPPORTED` after the weights were verified. The rotary
  families' reason names levelzero among the backends that run them,
  and `bundle/recipes/sat-3l.json` lists `cpu` alone (#1855).
- `ProjectChunks` with `include_strategy_matrix` answers when a row holds
  a sentence that was split at its clause cuts: a budget under one
  sentence on a graph with `turbo:clause-cuts`, or a graph whose own
  chunks were cut that way. It refused the whole call with
  `strategy compare: run A: its chunks need to start and end where its
  sentences do`. The matrix compares cuts by offset alone; the counts
  it returned before are unchanged (docs/grpc-inspect.md) (#4504,
  #4492).
- `turbo-kserve --model id=ID` serves a zoo bundle of trained heads (an
  analysis artifact, `KIND_HEAD` or `KIND_MODEL` in
  `FORMAT_SAFETENSORS` with `manifest.json` among its files) by its zoo
  id; it was refused as not an encoder bundle, although the workbench
  installs and loads it (docs/kserve.md, #4457, #4461).
- `AnalysisService/LoadBundle` on a server with a catalog asks for the
  loading user's acceptance of the licence each head was trained under
  (`head_provenance[].spdx`), not only of `model.license`: a bundle of
  heads trained on share-alike data over a permissive encoder loaded
  from a path with no acceptance on record. A head whose `license_class`
  needs acceptance and that names no such licence is refused by name
  (docs/grpc-analysis.md, #4478).
- The workbench says that the server is busy when a call finds every
  session of a model in use (`UNAVAILABLE`, `TURBO_E_BUSY`). It said that
  the server was not reachable (#4412).

### Breaking

Apart from the first two, none of these touch a surface v0.1.0
shipped: its C ABI had no analyzer or PII calls, and its gRPC was the
Open Inference Protocol alone, unchanged since. Each says whether a
gRPC client generated from main before it must be regenerated
(**Regenerate**).

- `turbo-kserve` loads a model whose licence is not permissive only
  after a person's yes, with or without `--catalog-dir` (#4527): every
  `--model bundle=`, `--bundle-dir`, `--config`, reload and `LoadBundle`
  load, and GLiNER, GLiNER2 and GLiREL packages, checked against each
  licence the model names (its own, each head's training data, each
  package part's). Restricted terms (the zoo's refused class, such as
  research-only, no-derivatives or proprietary) and licence strings the
  zoo does not know now load after a yes instead of loading unasked or
  being refused outright; a v0.1.0 server loaded any bundle by path. A
  yes is `--accept-terms` at start (recorded in the acceptance file
  where it can be, else for that start only), an acceptance already
  recorded, or `LoadBundleRequest.accept_licences` for one load;
  without a catalog the zoo home's acceptance file counts, as for
  `--model id=`. Permissive bundles load as before (docs/kserve.md,
  Licences at load) (#4529). **Regenerate: no.**
- A numeric device index in `--model ...,device=N` (and
  `TURBO_KSERVE_MODELS`, `LoadBundleRequest.device`, and `--bundle-dir`
  without `--bundle-device`) is refused with `TURBO_E_DEVICE_NOT_FOUND`
  when a backend linked ahead of that device lists none, instead of
  loading on whatever device moved into its place (#2532). With the
  linux-x86_64 archive now linking cuda and npu ahead of cpu, and the
  windows-x86_64 archive npu ahead of cpu (#2571), v0.1.0's `device=0`
  on a host with no GPU, or `device=1` for the CPU behind one GPU with no
  Intel NPU, no longer starts. Name the device instead: `device=cpu` or
  `device=cuda:0`, and `TURBO_KSERVE_BUNDLE_DEVICE=cpu` for the cuda
  image on a host without a GPU. **Regenerate: no**; **yes** for a
  client generated from main that moves from `LoadBundleRequest.device`
  to `device_name`.

- Backend interface (`turbo_backend.h`): v0.1.0's
  `turbo_backend_embed_rows.reserved` is now `head`, at the same offset
  (52) with the same type, so a backend built against v0.1.0 runs
  unchanged, but source that names `.reserved` no longer compiles (#1087).
  A backend author removes uses of the old field and zero-initializes
  the struct. **Regenerate: no.**

- Wire changes on main before this release, for a client generated
  from main before them: the `turbo.*` packages became
  `turbo.<name>.v1` (#1342); `ModelRef`, `OffsetMode`,
  `LayerWireStatus` and `ViewInfo` moved from `turbo_analysis.proto` to
  `turbo_typed_annotations.proto` (#1253); `SchemaLimits` fields 2 to 4
  (`max_label_sets`, `max_fields`, `max_depth`) are reserved, with new
  limits in fields 5 to 11 (#1162); and `SearchMoneyValue.amount_f64`
  (4), `SearchQuantityValue.value_f64` (4) and
  `SearchTemporalRange.start_epoch_seconds` and `end_epoch_seconds` (6,
  7) became `optional`, the same on the wire but with presence in the
  generated code (a `FIELD_SAME_CARDINALITY` exemption in
  `server/proto/buf.yaml`, #2524). **Regenerate: yes.**
- C ABI `TURBO_PII_CONFIDENCE_LABELLED` moved from `3` to `4` and code `3`
  is now `TURBO_PII_CONFIDENCE_LABELLED_CHECKSUM`, and Java
  `TurboPiiConfidence` has `LABELLED_CHECKSUM(3)` and `LABELLED(4)` (#1899).
  **Regenerate: no**; a C program rebuilds against the new `turbo.h`.
- `KindReport.suppressed` and `PiiAuditReport.total_suppressed` were added as
  public fields on `turbo_pii::rewrite::KindReport` and `PiiAuditReport`
  (breaking struct-literal construction outside the crate; `of()` and
  `with_suppressed()` are unaffected; #1898). **Regenerate: no**; the
  Rust crates' APIs are not a promised surface (docs/release.md).
- The in-process analyzer withholds PII values by default: a PII row from
  `turbo_analyzer_detect_pii`, `turbo_analyzer_analyze_graph` or
  `turbo_analyzer_inspect_graph` has its kind, tier and ranges, with
  `TURBO_SPAN_VALUE` clear and no value bytes in the string pool.
  `turbo_analyzer_desc.flags` bit `TURBO_ANALYZER_PII_VALUES` (Java
  `TurboAnalyzer.Config.withPiiValues(true)`) opts in; any other bit is
  still refused. `InspectDocumentWindow` and `ProjectChunks` refuse a
  document holding PII with `TURBO_E_INVALID_STATE` unless
  `pii_output` discloses the text of every view the answer shows
  (`DocumentWindowRequest.pii_output` 9, `ProjectChunksRequest.pii_output`
  8; #1929). **Regenerate: yes**, for a gRPC client that sends
  `pii_output`; a C or Java caller sets the flag.
- Java callers now import shared values, exceptions and interfaces from
  `ai.pipestream.turboembed`, and adapters from its `opennlp` package.
  Add `turboembed-api` alongside either matching-version bridge jar.
  The duplicated bridge-local value classes and JNI adapter package are
  removed. JNI retains its old exception name as a deprecated subclass
  for existing native libraries; catch the shared exception in new code.
  Bridge-local analyzer, result, session and span-view classes implement
  the common contracts; Panama's buffer callbacks remain concrete-only.
  Native entry points and layouts are unchanged (#1814). **Regenerate:
  no**; a Java caller recompiles against `turboembed-api`.
- The model ids layers record (`ModelRef.id`, in `TypedLayer`
  provenance, DocumentGraph bytes and evidence records) moved from the
  `opennlp:` namespace to `turbo:`: `turbo:SentenceDetectorME:<lang>`,
  `turbo:POSTaggerME:<lang>`, `turbo:ChunkerME:<lang>`,
  `turbo:DocumentCategorizerME:<lang>`, `turbo:SentimentME:<lang>`,
  `turbo:SvmDoccatModel:<lang>`, `turbo:CorefAnnotator:<lang>`,
  `turbo:LanguageDetectorME:<lang>`, `turbo:DictionaryLemmatizer:<name>`,
  `turbo:UnigramSegmenter`, `turbo:MecabDictionary`,
  `turbo:MorfologikDictionary`, `turbo:MorfologikDictionaryReader`,
  `turbo:PoliMorfDictionaryReader`, `turbo:FeedforwardPOSModel` and
  `turbo:BilstmPOSModel`. A DocumentGraph or an evidence record written
  with an old id reads as the new id. The JSON-LD export's sentence,
  token and entity objects are typed `turbo:Sentence`, `turbo:Token` and
  `turbo:Entity`, like `turbo:Category` (#1797). **Regenerate: no**:
  the ids are values, and old ones still read.
- The shared analysis layers' ids moved from the `opennlp:` namespace
  to `turbo:`: `turbo:sentences`, `turbo:tokens`, `turbo:subwords`,
  `turbo:entities`, `turbo:pos`, `turbo:lemmas`, `turbo:language`,
  `turbo:embeddings`, `turbo:dependencies`, `turbo:chunk-tags`,
  `turbo:phrases`, `turbo:mentions`, `turbo:speakers` and
  `turbo:relations`; phrase chunks are `turbo:phrase-chunks`, apart
  from the retrieval chunks' `turbo:chunks`. `TypedLayer.id`,
  `LayerInfo`, DocumentGraph bytes and C ABI layer names carry the new
  ids. Readers still accept the old ids: a DocumentGraph, a golden file
  or a progressive step name written with one reads as the new id. The
  document categorizer and dependency parser steps are
  `turbo-doccat:maxent`, `turbo-doccat:maxent-spans`, `turbo-doccat:dl`,
  `turbo-doccat:dl-spans` and `turbo-depparse:parser` (#1780).
  **Regenerate: no**: the ids are values, and old ones still read.

- `turbo-client`'s `tls` feature no longer compiles the `ring` rustls
  provider into tonic. It is the TLS and mTLS API only. A consumer that
  enabled `tls` now also enables `tls-aws-lc` or `tls-ring`, or installs
  a rustls process default; without one, a TLS endpoint returns
  `InvalidArgument` naming the missing provider. A provider feature set
  on tonic or rustls by another crate is not seen by the client, so such
  a build installs a process default (#4460). **Regenerate: no.**

### Not in this release yet

Publishing the Java client stubs to Maven Central (#2440, #2451) is
still open, in the Integration v0 milestone with #1297. The release
workflow already attaches the proto archive and the Java and Python
stub artifacts to the GitHub release (#1345).

## v0.1.0 (2026-10-09)

The first release. Everything below is new.

### Added

- The C interface, `include/turbo/turbo.h` and `turbo_backend.h`: the
  text embedding task; runtimes, devices and their capability cells;
  sessions at the `MODEL`, `FASTEST` and `EXACT` precision tiers; device
  selection from the benchmark records the library carries.
- Backends: cpu everywhere; cuda (NVIDIA, Turing and later), levelzero
  (Intel Arc Xe2), npu (Intel Core Ultra), metal (Apple silicon) and hailo
  (Hailo-8 and Hailo-10H), each a Cargo feature (README.md).
- The bundle format, `bundle_version` 1 (docs/bundle.md), with reference
  vectors a bundle carries and the conformance check against them
  (docs/conformance.md).
- `turbo-kserve`, the gRPC server (docs/grpc.md): the Open Inference
  Protocol, configured by flags or `TURBO_KSERVE_*` variables, with a
  message size limit.
- Release archives with SHA-256 sums: Linux x86_64 (cpu and cuda), with
  the library, the headers and the server, and macOS arm64 (metal and
  cpu), with the library and the headers (docs/release.md).
