# PII detection

`turbo-pii` (`analysis/pii/`) finds personal and sensitive identifiers in
a text view and writes them as the `turbo:pii` layer: e-mail addresses,
phone numbers, payment cards, IBANs, ABA routing numbers, network
addresses, credentials, Bitcoin and Ethereum addresses, national
identifiers, device identifiers, vehicle identification numbers, parcel
tracking numbers, web addresses, passport numbers, US driver's licence
and ZIP codes, and phone extensions. Each kind with a check character or
checksum is validated with it:

| Type | Role |
|---|---|
| `PiiDetector` | Runs one or more `Scanner`s and orders mentions into `Pii` (`turbo:pii`) |
| `Pack`, `PiiDetector::pack` | Preconfigured scanner packs (`Payment`, `Contact`, `Network`, `Secrets`, `Crypto`, `UsIdentity`, `EuIdentity`, `BrIdentity`, `CaIdentity`, `Device`, `Logistics`, `Web`, `AllStructured`) |
| `Extractor`, `Scanner`, `CustomExtractor`, `PiiSink` | Built-in and caller-defined byte scanners and kind filters |
| `Pii`, `PiiMention`, `PiiKind`, `PiiKind::Custom` | Typed layer, mention accessor, and built-in/custom kind identifiers |
| `AllowList`, `DenyList`, `Pattern`, `PatternKind`, `Case`, `ListError` | Global and per-kind ignore lists, regex-free shape/glob patterns, and Aho-Corasick/fuzzy deny lists (`analysis/pii/src/lists/`) |
| `PiiEvidence`, `ChecksumAlgorithm`, `EvidenceList` | The typed facts a detector records for each candidate: shape, checksum (algorithm and result), label (span and phrase id), deny hit (list and term), rule |
| `PiiDetectors`, `PiiDetectorRef` | The per-layer table of detector ids and versions every mention refers to |
| `PiiScore`, `PiiScoreKind` | An optional model score with its kind, model and calibration flag; absent is not zero |
| `PiiConfidence` | `Format`, `Labelled`, `Checksum`, or `LabelledChecksum`, derived from the facts by `PiiConfidence::derive` |
| `PiiCandidates`, `PiiCandidate`, `PiiDisposition`, `RejectReason`, `AllowScope`, `AllowRule` | The `turbo:pii-candidates` layer: every span a detector considered and what became of it, with no values |
| `window`, `LabelPolicy`, `window::has_label` | UAX #29 context-word window helper, per-kind label policies, and caller overrides |
| `rewrite::mask`, `mask_all`, `mask_by_kind`, `MaskPolicy` | Byte-length-preserving character masking (with `keeping_format`, `keeping_leading`, `keeping_trailing`, `first_n`, `last_n`) |
| `rewrite::MaskedView`, `mask_view` | Derived `View` with bidirectional UTF-8 offset alignment |
| `rewrite::Pseudonymizer`, `HmacTokenizer`, `PiiRewrite` | Deterministic label replacement and HMAC-SHA-256 tokenization |
| `rewrite::FormatRedactor`, `StaticReplacer`, `Sha256Tokenizer`, `MapReplacer`, `Truncate`, `Abbreviator`, `ZipSafeHarbor`, `AgeSafeHarbor`, `DateRewrite` | Template redaction, static replacement, unkeyed SHA-256 hex digest, lookup-table replacement, partial character retention, initials abbreviation, HIPAA Safe Harbor ZIP generalization, HIPAA Safe Harbor age aggregation, and date truncation, shifting, relative dates and Safe Harbor date years |
| `rewrite::RewritePolicy`, `RewriteStrategy` | Composable per-`PiiKind` rewrite dispatcher with a default fallback strategy |
| `rewrite::PiiAuditReport` | Redacted mention counts, suppressed counts, and keyed token summaries |
| `checksum::luhn`, `mod97`, `mod11`, `persons`, `icao9303`, `es`, `fr`, `bic`, `vin`, `parcel`, `verhoeff`, `damm`, `sha256`, `keccak`, `base58`, `bech32` | Checksum, national ID, and cryptographic validators |
| `nemotron`, `NEMOTRON_TYPES`, `resolve_nemotron_kind`, `resolve_model_with_rules` | Mapping of all 55 `Nemotron-PII` entity types to `PiiKind` (16 built-ins, 39 custom kinds) and rule-overlap precedence |
| `turbo_tagger::PiiTagger` | Neural `HEAD_TOKEN_TAGGER` (`SCHEME_BIO`) annotator writing `(Pii, PiiCandidates)` with calibrated `PiiScore` (`analysis/tagger/src/pii.rs`) |

The crate depends on `turbo-analysis`, `turbo-analysis-layers`,
`turbo-glossary` and `turbo-unicode` only. SHA-256, HMAC-SHA-256, Keccak-256, base58check,
bech32 and bech32m, mod 97 and Luhn are written in the crate, and the
scanners are hand-written byte scanners with no regular expressions.

## Use

```rust
use turbo_analysis::{Analyzer, Document};
use turbo_pii::{Pack, Pii, PiiDetector};

let analyzer = Analyzer::builder().add(PiiDetector::pack(Pack::AllStructured)).build()?;
let mut docs = vec![Document::new("Write to desk@example.com or call +44 20 7946 0958.")];
for result in analyzer.run(&mut docs) {
    result?;
}
let pii = docs[0].get::<Pii>().unwrap();
for m in pii.mentions() {
    println!("{}..{} {} {} {}", m.span.start, m.span.end, m.kind, m.confidence().name(), m.normalized);
}
```

`PiiDetector::layer(text, view)` and `PiiDetector::detect(text, &mut pii)`
run the detector outside an analyzer. A detector of several scanners
(`PiiDetector::new`) orders the candidates of all of them together, as
`CompositePiiExtractor` does. `Scanner::with_kinds` limits an extractor to
some of its kinds and refuses an empty set or a kind the extractor does
not find (`ScannerError`).

## Packs

| `Pack` | `PiiPacks` method | Scanners | Kinds |
|---|---|---|---|
| `Payment` | `payment()` | the cursor scanner limited to IBANs and cards, then banking | `iban`, `card`, `aba-routing` |
| `Contact` | `contact()` | the cursor scanner limited to e-mail and phone, then phone extension, then US address | `email`, `phone`, `phone-extension`, `street-address` |
| `Network` | `network()` | network | `ipv4`, `ipv6`, `mac` |
| `Secrets` | `secrets()` | secrets | `aws-access-key`, `github-token`, `jwt`, `url-credential` |
| `Crypto` | `crypto()` | crypto | `btc-address`, `eth-address` |
| `UsIdentity` | `usIdentity()` | US identity | `us-ssn`, `us-itin`, `us-ein`, `us-passport`, `passport-number`, `us-drivers-licence`, `us-zip` |
| `EuIdentity` | `euIdentity()` | EU identity | `uk-nhs`, `de-steuer-id`, `es-dni`, `es-nie`, `es-cif`, `de-personalausweis`, `fr-nir`, `fr-siren`, `fr-siret`, `bic`, `pl-pesel`, `se-personnummer`, `dk-cpr`, `no-fodselsnummer`, `fi-henkilotunnus`, `nl-bsn`, `it-codice-fiscale`, `cz-rodne-cislo` |
| `BrIdentity` | `brIdentity()` | BR identity | `br-cpf`, `br-cnpj` |
| `CaIdentity` | `caIdentity()` | CA identity | `ca-sin` |
| `Device` | `device()` | device | `imei` |
| `Logistics` | (none) | logistics | `vin`, `tracking-number` |
| `Web` | (none) | web | `url` |
| `AllStructured` | `allStructured()` | cursor, secrets, crypto, network, US, EU, BR and CA identity, device, banking, logistics, web, phone extension, US address, age | every kind but `date`, `currency`, `state` and `county` |
| `Dates` | (none) | temporal | `date` |
| `Money` | (none) | money | `currency` |
| `Places` | (none) | US state, US county | `state`, `county` |

`Dates`, `Money` and `Places` are opt-in and not in `AllStructured`:
dates, amounts and places are in most texts, and only some of them are
a person's.

`PiiDetector::cursor()` is the default `CursorPiiExtractor`: e-mail,
phone, IBAN and card.

## The layer

`Pii`, in `turbo-analysis-layers`, has one item per mention with the
columns `spans` (UTF-8 byte offsets into the view, on character
boundaries), `kind`, `detector`, `evidence`, `score` and `normalized`,
plus the `custom_kinds` and `detectors` tables those columns index
(`PiiMention::confidence()` derives the tier from the facts). The
`normalized` column is the detected value itself, so it is a
`Sensitive<Strs>`: its `Debug`, like a `PiiMention`'s, prints
`<withheld>`, and reading it is spelled `expose()`. Outputs copy it only
where their disclosure decision allows values (docs/grpc-analysis.md, PII
output). Mentions are ordered
by start, then longer first, then by kind priority; equal mentions (span,
kind and normalized form) appear once, the first found kept. By default,
a mention strictly nested inside a longer mention (such as a phone or
card inside a grouped IBAN, or an NHS number inside an international
phone number) is dropped; `PiiDetector::keeping_nested` retains strictly
nested mentions when requested. One case is kept by default: a mention that the
second of the two rule passes adds (see [Numbers a register gives a
person](#numbers-a-register-gives-a-person)) hides nothing of the first pass,
and an added card, passport or street hides no person's number, so
`Kortnummer, CPR: 2105 070761-4285` has a `card` and a `dk-cpr` inside it.
Mentions of different kinds may still share an exact
span or cross each other: `943 476 5919` with no label is both a valid NHS
number and laid out like a phone, and `https://user:pass@example.com` has a URL credential
crossing an e-mail address. `Pii::check` holds a layer to this order.

The kinds, in id order (`PiiKind::TABLE`, `PiiKind::builtin_id`), with the
normalized form and the confidence each gets. Each row of the table has a
stable id (1 to 54), its name and a priority; the ids are the numbers of
the proto `PiiKindId` enum, the C `TURBO_PII_KIND_*` defines, the Java
`TurboPiiKind` enum and the binary codec, and never change. Priority
alone decides ordering and cluster winners; `PiiKind` has no `Ord`.
A C ABI PII row carries its kind as a number in `token_start` under
`TURBO_SPAN_PII_KIND` when the analyzer is created with
`TURBO_ANALYZER_PII_KIND_IDS`: the id for a built-in kind, and
`TURBO_PII_KIND_CUSTOM_BASE` (`1 << 16`, the codec's custom kind code)
plus the custom-table index for a custom kind. The Java bindings always
ask for it and expose it as `piiKindCode()`, `piiKind()` and
`piiCustomKindIndex()`.
Confidence ids are format 1, checksum 2, labelled checksum 3 and
labelled 4 everywhere; 0 is unspecified and refused.

| Kind | Normalized form | Confidence |
|---|---|---|
| `jwt` | as written | format |
| `aws-access-key` | as written | format |
| `github-token` | as written | format |
| `url-credential` | the `user:password` userinfo | format |
| `email` | the domain in lower case | format |
| `iban` | upper case, no separators | checksum (mod 97) |
| `imei` | the digits | labelled checksum (Luhn) |
| `card` | the digits | checksum (Luhn) |
| `btc-address` | bech32 in lower case, base58 as written | checksum (base58check, bech32, bech32m) |
| `eth-address` | EIP-55 case | checksum when written in mixed case, format when in one case |
| `mac` | lower case pairs split by `:` | format |
| `ipv6` | RFC 5952 | format |
| `ipv4` | dotted decimal | format |
| `us-ssn` | `ddd-dd-dddd` | format |
| `us-itin` | `ddd-dd-dddd` | format |
| `uk-nhs` | the digits | checksum (mod 11) |
| `de-steuer-id` | the digits | checksum (ISO 7064 MOD 11,10 and the repetition rules) |
| `es-dni` | 8 digits and uppercase control letter | checksum (mod 23) |
| `es-nie` | `X`/`Y`/`Z`, 7 digits, and uppercase control letter | checksum (mod 23) |
| `es-cif` | organization letter, 7 digits, and control digit/letter | checksum (weighted digit/letter) |
| `de-personalausweis` | 10-character alphanumeric Ausweisnummer | checksum (ICAO Doc 9303 7, 3, 1 weights) |
| `fr-nir` | 15 characters without separators (`2A`/`2B` preserved) | checksum (mod 97 key `01..=97`) |
| `fr-siren` | 9 digits without separators | checksum (Luhn) |
| `fr-siret` | 14 digits without separators | checksum (Luhn or La Poste mod 5) |
| `br-cpf` | 11 digits without separators | checksum (double mod 11) |
| `br-cnpj` | 14 characters without separators | checksum (double mod 11, numeric or compact/punctuated alphanumeric) |
| `bic` | 8 or 11 uppercase characters after a `BIC`/`SWIFT` label | labelled (ISO 9362 + ISO 3166-1 alpha-2) |
| `ca-sin` | the digits | labelled checksum (Luhn) |
| `aba-routing` | the digits | checksum (3, 7, 1 weights) |
| `phone` | `+` and digits, or the digits | format |
| `vin` | 17 uppercase characters | checksum (ISO 3779 / 49 CFR 565 check character); labelled checksum near a `VIN` label |
| `tracking-number` | `1Z` and 16 characters, or the digits | checksum (UPS mod 10, FedEx Express mod 11, GS1 mod 10); labelled checksum near a carrier or tracking label |
| `us-ein` | `dd-ddddddd` | format (assigned IRS prefix); labelled near an `EIN` label |
| `url` | scheme and host in lower case, the rest as written | format |
| `us-passport` | 9 characters | labelled |
| `us-drivers-licence` | upper case, no separators | labelled |
| `us-zip` | `ddddd` or `ddddd-dddd` | format after a state code, labelled after a ZIP label |
| `phone-extension` | the digits | format |
| `age` | the number, no leading zeros | format |
| `street-address` | as written | format |
| `date` | ISO 8601 (`YYYY-MM-DD` or `YYYY-MM`) | format |
| `currency` | ISO 4217 code, amount and any rate unit (see [money](money.md)) | format |
| `state` | USPS abbreviation | format |
| `county` | spelling in the county table | format |
| `city` | spelling in the gazetteer | format |
| `passport-number` | 7 to 9 characters | labelled |
| `pl-pesel` | 11 digits | labelled checksum (weights 1, 3, 7, 9 mod 10) |
| `se-personnummer` | 10 digits, no century; `+` before the last four when written | checksum (Luhn) |
| `dk-cpr` | 10 digits | labelled (a birth date, no check) |
| `no-fodselsnummer` | 11 digits | checksum (double mod 11) |
| `fi-henkilotunnus` | 11 characters as written | checksum (mod 31) |
| `nl-bsn` | 9 digits | labelled checksum (mod 11) |
| `it-codice-fiscale` | 16 upper case characters, no spaces | checksum (mod 26) |
| `cz-rodne-cislo` | 9 or 10 digits | checksum (mod 11); labelled for 9 digits, which have no check |

`PiiConfidence` is ordered `Format < Labelled < Checksum < LabelledChecksum`:
`Format` (`"format"`, C ABI `TURBO_PII_CONFIDENCE_FORMAT = 1`, Java
`TurboPiiConfidence.FORMAT(1)`) when only the shape backs the kind, `Labelled`
(`"labelled"`, `TURBO_PII_CONFIDENCE_LABELLED = 4`, `LABELLED(4)`) when a
context label within the kind's word window names a format-only mention,
`Checksum` (`"checksum"`, `TURBO_PII_CONFIDENCE_CHECKSUM = 2`, `CHECKSUM(2)`)
when a check character or checksum over the value passes without a context label,
and `LabelledChecksum` (`"labelled-checksum"`,
`TURBO_PII_CONFIDENCE_LABELLED_CHECKSUM = 3`, `LABELLED_CHECKSUM(3)`) when a
context label names the kind and its checksum passes. The tier is
never stored or set: `PiiConfidence::derive(facts)` reads it off the
evidence, a passed `Checksum` fact and a `Label` fact being the two
inputs of the table below, and nothing in detector policy reads the tier
(see "Evidence, detectors, scores and candidates").

| passed checksum fact | label fact | tier |
|---|---|---|
| no | no | `Format` |
| yes | no | `Checksum` |
| no | yes | `Labelled` |
| yes | yes | `LabelledChecksum` |

### Context-word window

`turbo_pii::window` (`analysis/pii/src/window.rs`, tested in
`analysis/pii/tests/window.rs`) checks whether any label term or
multi-word label phrase for a `PiiKind` appears within `N` UAX #29 word
tokens (`turbo_unicode::word_break`) before `span.start` or after
`span.end`. Word tokens are compared with ASCII case folding (`sin`,
`SIN`, `Sin`), non-word punctuation and whitespace segments (`:`, `#`,
`=`, `.`, parentheses, line breaks) are skipped, and multi-word phrases
(`"social insurance number"`, `"social insurance no"`,
`"social security number"`) match when their near boundary lies within
`N` words of the candidate span:

- **Per-kind defaults**: `window::default_labels(kind)` returns the built-in
  label list for each of the 54 built-in kinds (`&[]` for
  `PiiKind::Custom`). `window::default_window(kind)` is `1` for `ca-sin`,
  `imei`, and `bic`, `2` for `us-passport`, `passport-number` and
  `us-drivers-licence`, `3` for `dk-cpr`, `nl-bsn` and `pl-pesel`, and
  `window::DEFAULT_WINDOW_WORDS` (`4`) for every other kind. `window::default_policy(kind)` is `LabelPolicy::Required` for
  `ca-sin`, `imei`, `bic`, `us-passport`, `passport-number`,
  `us-drivers-licence` (these three with a window of `2` words), `dk-cpr`,
  `nl-bsn` and `pl-pesel`, `LabelPolicy::Boosts` for `vin`, `tracking-number`,
  `us-ein`, `us-zip`, `se-personnummer`, `no-fodselsnummer`,
  `fi-henkilotunnus`, `it-codice-fiscale` and `cz-rodne-cislo` (a label
  raises the tier and never drops a candidate), and `LabelPolicy::None` for the other 36
  built-in kinds and custom kinds, so existing detector outputs stay unchanged
  unless a caller opts in. When no caller override is configured
  on `ca-sin` or `bic`, `PiiDetector` uses
  `window::has_strict_prefix_label` (the strict prefix rule: a label
  before `span.start` separated only by whitespace and `:`, `#`, `=` or
  `.`). `imei` without an override takes the same rule
  first and then `IMEI` in the same sentence (see "Phones, cards and
  IMEIs of the same length"); configuring
  `with_label_window`, `with_extra_label`, or `with_label_policy` on
  `ca-sin`, `imei`, or `bic` switches that kind onto the general
  bidirectional `N`-word UAX #29 window.
- **Policies and caller overrides**: `PiiDetector::label_required(kind)`
  (`LabelPolicy::Required`) rejects unlabelled candidates of `kind`
  (recorded in `turbo:pii-candidates` as `RejectedByRule { LabelRequired }`)
  and records a `Label` fact on labelled ones;
  `PiiDetector::label_boosts(kind)` (`LabelPolicy::Boosts`) keeps
  unlabelled candidates and records a `Label` fact on labelled ones (so
  their tier derives to `Labelled` or `LabelledChecksum`). The label
  search is the detector's alone: a scanner or custom extractor cannot
  record a `Label` fact, so a candidate marked "labelled" by an extractor
  never passes a `Required` policy (`analysis/pii/tests/window.rs`);
  `PiiDetector::with_label_policy(kind, policy)` sets any `LabelPolicy`
  (including relaxing `ca-sin` or `imei` to `Boosts` or `None`);
  `PiiDetector::with_label_window(kind, n)` overrides the word window
  width `N`; and `PiiDetector::with_extra_label(kind, label)` /
  `with_extra_labels` append caller terms or multi-word phrases. Non-default
  overrides fold deterministically into `PiiDetector::config_hash()`.
- **Known limitation**: the context window checks word distance only and
  does not parse clause or field structure. When a label inside the
  `N`-word window belongs to a different nearby number (for example
  `"Passport 123456789, order 987654321"` when `"987654321"` lies within
  `N` words of `"Passport"`), the second number also matches the window.
  Callers can narrow the window for that kind with
  `PiiDetector::with_label_window(kind, 1)`.
- A word may be of any length: base64, names joined with `_`, and a sentence
  of Thai, which has no spaces, are one word each. Where such words start and
  end is kept while a text is read (`analysis/pii/src/window/long_words.rs`), so
  the work grows in step with the text.

## Evidence, detectors, scores and candidates

Every mention records why it was found, by whom, and (when a model
scored it) how strongly, and every candidate a detector considered is
kept with the decision taken on it. Facts are primary: the
confidence tier, the audit report and every policy decision read them.

- **Evidence** (`PiiEvidence`, packed per mention in `EvidenceList`):
  `Shape` (the text has the kind's shape), `Checksum { algorithm, passed }`
  (`ChecksumAlgorithm`: Luhn 1, mod 97 2, mod 11 3, mod 23 4, Spanish CIF
  5, ISO 7064 mod 11,10 6, ICAO 9303 7, Base58Check 8, Bech32 9, EIP-55
  10, ABA weights 11, other 12, La Poste SIRET mod 5 13, VIN 14,
  UPS mod 10 15, FedEx mod 11 16, GS1 mod 10 17), `Label { span, phrase }` (the label
  phrase's span in the layer's view and its index in the kind's phrase
  table: built-in phrases first, then `with_extra_label` phrases in
  registration order), `DenyHit { list, term }` and `Rule { rule }`. Each
  mention holds at least one fact; a failed checksum is recorded as a
  fact too (`passed: false`). Label spans are projected with the layer
  (`turbo:pii` on a derived view carries them in that view's offsets).
  Fact kinds have stable tags (shape 1, checksum 2, label 3, deny hit 4,
  rule 5) in the binary codec; an unknown tag, algorithm, score kind or
  disposition on import is an error, never skipped.
- **Detectors** (`PiiDetectors`): a per-layer table of
  `(id, version)` pairs, at most 1024 entries of 128 bytes each. Built-in
  scanners are `turbo-pii:<extractor>` (`turbo-pii:cursor`,
  `turbo-pii:iban`, ...) at `BUILTIN_VERSION` (the crate version); deny
  lists are `DENY_LIST_DETECTOR` (`turbo-pii:deny-list`); a
  `CustomExtractor` names itself with `id()` and `version()` (default
  `"0"`). Every mention's `detector` column refers to the table.
- **Scores** (`PiiScore`): optional per mention; `value`, `kind`
  (`Probability` 1 in `[0, 1]`, `Logit` 2, `Heuristic` 3 in `[0, 1]`),
  `model` (a detector ref) and `calibrated`. A mention with no score is
  `None`, which is not a score of zero.
  `PiiDetector::with_score_threshold(min)` rejects scored candidates
  below `min` (`RejectedByRule { Threshold }`) and leaves unscored ones
  alone.
- **Candidates** (`PiiCandidates`, `turbo:pii-candidates`, written next
  to `turbo:pii` by the annotator): one item per candidate any detector
  produced, with the same kind, detector, evidence and score columns and
  a `PiiDisposition`: `Kept { mention }` (its row in `turbo:pii`),
  `AllowedByRule { scope, rule }` (`AllowScope::Global` or `Kind`,
  `AllowRule::Term(i)` or `Pattern(i)` by registration index, or
  `AllowScope::Enclosing` with `AllowRule::Owner(row)` for a person's name
  inside an allowed span, naming the row whose rule it was; see Allow and
  deny lists),
  `NestedIn { mention }`, `RejectedByRule { reason }` (`LabelRequired`,
  `Threshold`, or `RulePrecedence` when a candidate yields to a rule,
  a bare Places city yields to an admitted person span, a phone to the number
  of a person on its digits, or a card, passport number or street of the second
  pass to the first pass's own) or
  `Repeats { mention }`. The layer has no value or normalized column by
  construction, so a suppressed candidate never carries text. `PiiAuditReport::with_candidates` counts suppressed
  candidates per kind from it, and `PiiCandidates::check_against` holds
  mention references to the `turbo:pii` layer of the same run.
- **On the wire**: `PiiMention` carries `detector` (5), `evidence` (6)
  and `score` (7) next to its kind, tier and normalized form, and
  `TypedAnnotation.pii_candidate` (99) carries a `PiiCandidateAnnotation`;
  the typed validator refuses a mention whose tier is not the one its
  evidence derives to, an unknown fact, algorithm, score kind, scope or
  reason, a missing detector, and a candidate whose mention index lies
  outside the `turbo:pii` layer of the same instance. The C ABI borrows
  `turbo_pii_span`, `turbo_pii_fact` and (under
  `TURBO_ANALYZER_PII_DETAIL`) `turbo_pii_candidate` slices from
  `turbo_analysis_result` alongside `turbo_span`, and the Java bindings
  read them as `piiDetector()`, `piiEvidence()`, `piiScore()` and
  `piiCandidates()`, with no value or label text by default.

## Per-document risk

The `turbo-pii:risk` step (aliases `turbo:pii-risk`, `pii-risk`;
`turbo_pii::PiiRiskScorer`) reads the view and its `turbo:pii` layer and
writes `turbo:pii-risk` (`PiiRisk`): one score and level per document, so
the indexing pipeline can index a document as is, redact it, or
quarantine it. It is computed from the layer alone and holds kinds,
counts and weights, never a value, so it stays in a findings-only answer.

Each kind has a severity, and each severity a weight:

| Severity | Weight | Built-in kinds |
| --- | --- | --- |
| critical | 10 | jwt, aws-access-key, github-token, url-credential, card, us-ssn, us-itin, uk-nhs, de-steuer-id, es-dni, es-nie, de-personalausweis, fr-nir, br-cpf, ca-sin, us-passport, passport-number, us-drivers-licence, pl-pesel, se-personnummer, dk-cpr, no-fodselsnummer, fi-henkilotunnus, nl-bsn, it-codice-fiscale, cz-rodne-cislo |
| high | 5 | iban |
| medium | 2 | email, phone, street-address, imei, mac, ipv4, ipv6, btc-address, eth-address, vin, every custom kind |
| low | 0.5 | es-cif, fr-siren, fr-siret, br-cnpj, bic, aba-routing, us-ein, tracking-number, url, us-zip, phone-extension, age |

`PiiSeverityTable` overrides any built-in kind (`with`), a custom kind by
name (`with_custom`) and the custom default (`with_custom_default`). The
table's digest is the step's configuration hash and is recorded on the
layer, so a cached risk is never reused under another table.

Each mention has a confidence weight, a documented heuristic over its
evidence facts and never a probability: 1 for a deny list hit or a label
with a passed checksum, 0.9 for a passed checksum, 0.85 for a label, and
0.75 for the shape alone or a rule. A failed checksum counts for nothing.

A kind's weighted count `c` is the sum of its mentions' confidence
weights, and its contribution is `severity weight x log2(1 + c)`: one
fully supported mention scores its weight, three score twice it, seven
three times, so no kind dominates by volume. The score is the sum of the
contributions in kind order. Every contribution is positive and grows
with its count, so adding a mention never lowers the score, and the same
layer and table always give the same bits.

| Level | Score |
| --- | --- |
| NONE | 0 (no mention) |
| LOW | above 0, below 3 |
| MEDIUM | from 3, below 6 |
| HIGH | from 6, below 9 |
| CRITICAL | from 9 |

So one Luhn-checked card is critical (9.26), one unlabelled SSN high
(8.07) and two critical (13.2), one e-mail address low (1.61), ten high
(6.17), and fifty Luhn-checked company numbers stay low (2.76). The layer also
reports the mention count, the view's length in Unicode scalar values,
and the density in mentions per 1,000 characters.

Each kind also carries a suggested rewrite: a `[%t]` label for
credentials, contact, network, URL and custom kinds; the last four kept
for cards and IBANs; a format-keeping mask for identity, licence, vehicle,
parcel, postal and business numbers and phone extensions.
None needs a key, a dictionary or per-document numbering.
`turbo_kserve::pii_policy::suggested_policy` turns a projected
`turbo:pii-risk` layer into a `RedactionPolicy` message (id
`turbo-pii:risk-suggested`, one enabled rule per kind found, rule ids
`suggested:<kind>`, a `*` mask by default) that a caller can review,
change and send back as `pii_redaction`.

On the wire, `TypedAnnotation.pii_risk` (100) carries a
`PiiRiskAnnotation` with `PiiRiskLevel`, and one `PiiRiskKind` per kind
with its `PiiSeverity` and `PiiSuggestedRewrite`; custom kinds index the
layer's `custom_pii_kinds`. The layer is document-scoped: its one
annotation has no span. The typed validator refuses a level its score
does not give, an unknown or unspecified enum, kinds out of order or
outside the table, a mention count that is not their sum, a non-finite
number, a span and a second annotation.

## Neural BIO PII head

`turbo_tagger::PiiTagger` (`analysis/tagger/src/pii.rs`, step id
`turbo-tagger-pii`) runs a bundle's `HEAD_TOKEN_TAGGER` (`SCHEME_BIO`,
layer `turboembed:pii`) over `(View, Tokens, Option<Subwords>)` and writes
`(Pii, PiiCandidates)`. The default-tier zoo head
`turbo-en-nemotron-pii-modernbert-base-1` (`COMPONENT_PII_DETECTOR`, resolved
by `PiiTagger::from_zoo` or `PiiTagger::from_zoo_language(zoo, "en", ...)`) is
trained in pure Rust (`turbo-trainer`) on `nvidia/Nemotron-PII` over
`answerdotai/ModernBERT-base` (`trainer/recipes/src/nemotron_pii.rs`) to
cover contextual PII that format and checksum scanners cannot recognize
(person names, medical record and health-plan numbers, free-form
addresses, credentials, occupations, and identifiers without check
digits).

```rust
use turbo_analysis::{Analyzer, Document};
use turbo_analysis_embed::EncoderOptions;
use turbo_pii::{Pack, Pii, PiiDetector};
use turbo_tagger::{NEMOTRON_PII_TEMPERATURE, PiiTagger};
use turbo_tokenize::SimpleTokenizer;

let tagger = PiiTagger::open(&bundle_dir, None, &EncoderOptions::default())?
    .with_temperature(NEMOTRON_PII_TEMPERATURE)?
    .with_score_threshold(0.50)?
    .with_rules(PiiDetector::pack(Pack::AllStructured));

let analyzer = Analyzer::builder()
    .add(SimpleTokenizer::default())
    .add(tagger)
    .build()?;
let mut docs = vec![Document::new("Patient Jane Doe, SSN 123-45-6789, MRN 884210.")];
for r in analyzer.run(&mut docs) {
    r?;
}
let pii = docs[0].get::<Pii>().unwrap();
```

### Label mapping (`turbo_pii::nemotron`)

All 55 `Nemotron-PII` entity types map deterministically through
`NEMOTRON_TYPES` (`analysis/pii/src/nemotron.rs`):

- **16 built-in `PiiKind` variants**: `age` (`Age`), `bank_routing_number`
  (`AbaRouting`), `city` (`City`), `county` (`County`), `credit_debit_card`
  (`Card`), `date` (`Date`), `email` (`Email`), `ipv4` (`Ipv4`), `ipv6`
  (`Ipv6`), `mac_address` (`Mac`), `phone_number` (`Phone`), `ssn` (`UsSsn`),
  `state` (`State`), `street_address` (`StreetAddress`), `swift_bic` (`Bic`),
  and `url` (`Url`).
- **39 kebab-case `CustomKinds` entries** (registered automatically in
  canonical order): `account-number`, `api-key`, `biometric-identifier`,
  `blood-type`, `certificate-license-number`, `company-name`, `coordinate`,
  `country`, `customer-id`, `cvv`, `date-of-birth`, `date-time`,
  `device-identifier`, `education-level`, `employee-id`, `employment-status`,
  `fax-number`, `first-name`, `gender`, `health-plan-beneficiary-number`,
  `http-cookie`, `language`, `last-name`, `license-plate`,
  `medical-record-number`, `national-id`, `occupation`, `password`, `pin`,
  `political-view`, `postcode`, `race-ethnicity`, `religious-belief`,
  `sexuality`, `tax-id`, `time`, `unique-id`, `user-name`, and
  `vehicle-identifier` (39 custom + 16 built-in = 55 total; structured kinds
  outside `Nemotron-PII`'s 55 types such as `iban` are covered directly by
  `PiiDetector` packs).

If any custom kind is promoted to a built-in `PiiKind` in a future schema
revision, `resolve_nemotron_kind` automatically resolves its kebab-case
wire name via `PiiKind::parse` first.

### Rule-overlap precedence, `PiiScore`, and policy integration

- **Rules win on overlap**: `PiiTagger::with_rules(PiiDetector)` runs the
  configured scanner pack alongside the BIO head in one `Annotator` step
  (respecting `Analyzer`'s single-producer invariant on `turbo:pii`).
  Whenever a neural span overlaps an admitted rule mention, the rule
  mention wins so checksum and format guarantees (`Checksum`, `Format`,
  `LabelledChecksum`) are never diluted by a neural span:
  - Exact `(span, kind)` twins appear in `turbo:pii-candidates` with
    `PiiDisposition::Repeats` pointing to the kept rule mention.
  - Neural spans strictly inside a kept rule mention record
    `PiiDisposition::NestedIn` pointing to that rule mention.
  - Enclosing, partially overlapping, or cross-kind neural spans (`postcode`
    on a `us-zip` span) yield to the kept rule mention and keep a row in
    `turbo:pii-candidates` with
    `PiiDisposition::RejectedByRule { RejectReason::RulePrecedence }`, as
    does a neural span inside a rule mention when nested mentions are
    kept. Every scored candidate the head produced has a row.
- **Scores and temperature calibration**: Rule mentions record
  `score: None`; neural mentions record
  `Some(PiiScore { value, kind: PiiScoreKind::Probability, model, calibrated })`
  with mean token probability in `[0.0, 1.0]` (`Some(0.0)` is distinct from
  `None`), detector id `turbo-tagger:pii` (`PII_TAGGER_DETECTOR`) on
  `mention.detector`, and model
  id/version in `score.model` (`PiiDetectors`). Calling
  `PiiTagger::with_temperature(T)` scales token logits by `1 / T` (fitted on
  held-out `dev` via `turbo-train-head calibrate`, never `test`;
  `NEMOTRON_PII_TEMPERATURE = 1.093_758`) and sets
  `calibrated: true`.
- **Policy integration**: `RedactionPolicy` rules in
  `turbo-kserve` evaluate `ScoreAtLeast` (`PiiScoreKind::Probability`,
  `min`, `calibrated`), `Detector` (`turbo-tagger:pii`), and
  `ChecksumPassed` uniformly across rule and neural mentions in the same
  `turbo:pii` layer.

### Held-out evaluation and calibration

Receipts under `trainer/recipes/records/nemotron-pii-1888/` score
`turbo-en-nemotron-pii-modernbert-base-1` (`answerdotai/ModernBERT-base`
layer 22, `WORD_POOLING_FIRST`, 128-wide hashed word features) on the
100,000-document held-out `test` split of `nvidia/Nemotron-PII`
(`b70ffaf5ff39e079776134c5bf4381f00a9fd1ed`, 18,710,937 words, 848,257 gold
spans across 55 types):

- **Full 55-type micro span F1**: `0.6096` (`P = 0.5299`, `R = 0.7176`) vs
  majority baseline `0.1677` (`+0.4419`, paired bootstrap 95% CI
  `[+0.4404, +0.4434]`).
- **Shared OntoNotes 4-type subset** (`company_name`, `date`, `time`,
  `language`; 161,289 gold test spans): micro span F1 `0.6127` vs
  `Stanza 1.10.1-en` `0.4832`, `spaCy en_core_web_lg 3.8.0` `0.2909`, and
  majority `0.0809`, beating both peers on all four shared types
  (`company_name` `0.5425`, `date` `0.6621`, `time` `0.5323`, `language`
  `0.9002`).
- **Coarse group highlights**: `person` `0.8794` (`first_name` `0.9243`,
  `last_name` `0.8905`), `financial` `0.7723`, `location` `0.7714`,
  `temporal_demographic` `0.6652`, and `medical_phi` `0.6554`. Punctuation-split
  structured identifiers (`email`, `url`, `ssn`, `ipv6`) are covered by
  `PiiDetector::pack(Pack::AllStructured)` winning on overlap via
  `PiiTagger::with_rules`.
- **Held-out `dev` calibration (`calibration.json`)**: fitted on the
  10,000-document persona-disjoint `dev` split (1,969,973 tokens, 380,348
  entity tokens), yielding `NEMOTRON_PII_TEMPERATURE = 1.093_758` (NLL
  `0.09079 -> 0.09005`, ECE `0.00246 -> 0.00197`, entity ECE
  `0.04808 -> 0.03848`).

## Masking and labels

`rewrite::mask` overwrites the characters of each span with a policy;
`mask_by_kind` uses `MaskPolicy::for_kind` (cards
and IBANs keep separators and their last four letters or digits, contact,
network, national and device identifiers and routing numbers keep
separators, credentials and wallet addresses are masked whole), and
`mask_all` masks every character. Each span is masked against the
original text, in order, and what a later policy keeps readable does not
undo an earlier mask, so overlapping mentions are both masked.

The mask character is one ASCII byte (`MaskPolicy::new` refuses any other,
`MaskError::NotAscii`) and a masked character becomes as many mask bytes as
it has UTF-8 bytes, so the masked text has the byte length of the original
and every byte offset stays valid.

`Pseudonymizer` replaces each mention with a numbered label (`EMAIL-1`),
the same label for the same kind and value within one text.
`HmacTokenizer` replaces it with the kind in capitals, `-` and the first
hexadecimal digits of the HMAC-SHA-256 of the kind name, a zero byte and
the normalized value, under a key of at least 32 bytes; the label is the
same in every text for one key. Both return a `PiiRewrite`: the new text
as a `View` derived from the one read, written with `ViewBuilder` so its
alignment maps both ways, the labels as a layer of it, and its
`turbo:pii-edits` layer (see "The redacted view" below); `to_derived` and
`to_original` map a span either way through the alignment; overlapping mentions are coalesced by
default into their union span under the kind of highest priority, while
`refusing_overlaps` and invalid or empty spans are refused
(`RewriteError`). A text whose mentions of the two rule passes overlap
(`736028/5163 22 55 01 23 (Telefon)`) is refused in the same way.
`PiiAuditReport` counts mentions by kind, with keyed
tokens in place of values. `analysis/pii/tests/rewrite_audit.rs` checks,
for every pack over every text of the `pii` input set, that no mention's
covered text or normalized value appears in the report's `Display` or
`Debug` output.

The key comes from the caller and is at least 32 bytes. `HmacTokenizer`
copies it and leaves it out of its `Debug` output. Tokens made with one
key are linkable across texts, so they need the access control of the
values they stand for.

### Additional rewrite strategies and per-kind composition

Every strategy below works standalone via `.rewrite(&view, &pii)` (with
`rewrite::source_view(text)` for a text outside a document) and inside
a composable per-`PiiKind` `RewritePolicy` (`RewritePolicy::new(default).with(kind, strategy)`),
producing a `PiiRewrite` whose derived view maps UTF-8 byte spans from
the source text into the rewritten text and back
(`analysis/pii/tests/rewrite_strategies.rs` and
`analysis/pii/tests/rewrite_audit.rs`):

- **Format-string redaction (`FormatRedactor`, `FormatError`):** expands a
  caller template supporting `%t` (uppercase kind name, such as `EMAIL` or
  `US-SSN`, matching `Pseudonymizer`), `%k` (lowercase kind name, such as
  `email` or `us-ssn`), `%v` (1-based per-kind pseudonym number, reusing
  the same number for equal `(kind, normalized)` within one rewrite), and
  `%%` (literal `%`), for example `{{{REDACTED-%t}}}` or `[%t-%v]`.
- **Static replace (`StaticReplacer`):** replaces mentions with fixed text
  (default `"[REDACTED]"`, or overridden per `PiiKind` via
  `StaticReplacer::new(default).with(kind, text)`), producing identical
  output within a document and across documents.
- **Unkeyed SHA-256 (`Sha256Tokenizer`, `Sha256Replacer`):** replaces each
  mention with the 64 lowercase hexadecimal digits of
  `checksum::sha256::digest` over its normalized UTF-8 value (or a 4-to-64
  hex digit prefix via `Sha256Tokenizer::with_length`, with optional
  `with_kind_prefix` or `with_prefix`). **Security warning:** because
  unkeyed SHA-256 uses no secret key, digests are linkable across all
  documents and datasets and can be reversed by brute-force search or
  precomputed tables for low-entropy or bounded-domain identifiers (such
  as 9-digit US SSNs, phone numbers, or known e-mail lists). Use
  `HmacTokenizer` whenever a secret key can be held.
- **Map replace (`MapReplacer`, `MapTarget`, `MapError`):** replaces
  mentions from a caller-provided lookup table (constructed inline with
  `MapReplacer::new` or loaded from a caller TSV or delimited file with
  `from_tsv`, `from_delimited`, `from_tsv_file` or `from_delimited_file`,
  never bundled), with a `case_sensitive` flag, target selection
  (`MapTarget::NormalizedOrSurface`, `Normalized`, or `Surface`), and a
  configurable fallback `RewriteStrategy` (`with_fallback`) for values not
  present in the table.
- **Truncate / keep N (`Truncate`, `KeepSide`, and `MaskPolicy`):**
  `Truncate::keep_start(n)` (`KeepSide::Start`) and
  `Truncate::keep_end(n)` / `Truncate::last_n(n)` (`KeepSide::End`) keep
  `n` Unicode scalar values (`char`, preserving multi-byte UTF-8
  boundaries) at the start or end of a mention and replace the remaining
  characters with a configurable mask character (`with_mask`, default
  `'*'`), optionally preserving non-alphanumeric separators
  (`keeping_format`). When a mention has `<= n` characters (or `<= n`
  letters or digits with `keeping_format`), all of its characters are
  masked so that a short secret is never left in the clear. For
  byte-length-preserving in-place masking and `MaskedView`, `MaskPolicy`
  also provides `keeping_leading(n)`, `keeping_trailing(n)`,
  `MaskPolicy::first_n(n, mask)`, `MaskPolicy::last_n(n, mask)` and
  `MaskPolicy::rewrite`; note that in-place `MaskPolicy` leaves spans with
  `<= n` letters or digits unmasked (matching `MaskPolicy::last_four`), so
  callers who need short values masked should use `Truncate::keep_start(n)`
  or `Truncate::last_n(n)`.
- **Abbreviate (`Abbreviator`):** reduces a mention to the initials of its
  Unicode words (`"John Fitzgerald Kennedy"` to `"J.F.K."` with
  `Abbreviator::dotted()` or `"JFK"` with `Abbreviator::compact()`, or
  custom punctuation via `Abbreviator::with_punctuation`), with optional
  hyphen preservation (`preserving_hyphens`, turning `"Jean-Luc Picard"`
  into `"J.-L.P."` or `"J-LP"`) and case preservation (`preserving_case`).
  `Abbreviator` is intended for name or multi-word phrase kinds and should
  not be used as a default strategy on numeric kinds (for example,
  `123-45-6789` would abbreviate to `1.4.6.`).
- **ZIP Safe Harbor (`ZipSafeHarbor`):** HIPAA Safe Harbor
  (45 CFR 164.514(b)(2)(i)(B)) for `us-zip`: keeps the first three digits
  of a ZIP code, writes `000` when that three-digit area holds 20,000
  people or fewer, and masks every other digit (`62704-1234` becomes
  `627**-****`, `03601` becomes `000**`). The restricted areas are the
  17 prefixes HHS published from the 2000 Census
  (`HHS_2000_RESTRICTED_PREFIXES`, `ZipSafeHarbor::hhs_2000()`) or a
  caller's own three-digit list (`ZipSafeHarbor::with_restricted`, for a
  later Census). A mention of another kind than `us-zip`, or that is not
  five ASCII digits optionally followed by `-` and four more, is masked
  whole, and so is a cluster of
  overlapping mentions, so the strategy never leaves another kind's value
  readable. Edits record `PiiStrategyKind::ZipSafeHarbor`
  (`PII_STRATEGY_ZIP_SAFE_HARBOR`); the gRPC arm is
  `PiiZipSafeHarborStrategy`.
- **Age Safe Harbor (`AgeSafeHarbor`):** HIPAA Safe Harbor
  (45 CFR 164.514(b)(2)(i)(C)) for `age`: keeps an age of 89 or under as
  written and writes every older age as `90+`, the single category the
  rule allows (`aged 93` becomes `aged 90+`, `34-year-old` stays). The
  `age` mention is the number alone, so the words around it stay. Leading
  zeros do not make an age younger (`093` becomes `90+`). A mention of
  another kind than `age`, digits or not, or that is not one or more ASCII
  digits, is masked whole with the mask character
  (`*` by default), and so is a cluster of overlapping mentions. Edits
  record `PiiStrategyKind::AgeSafeHarbor` (`PII_STRATEGY_AGE_SAFE_HARBOR`);
  the gRPC arm is `PiiAgeSafeHarborStrategy`.
- **Dates (`DateRewrite`):** for `date`, the mention's text is read again
  with the temporal scanner, so the value is the one the detector saw,
  then, by `DateMode`:
  - `Year`: the year alone (`July 14, 2026` becomes `2026`), which Safe
    Harbor (45 CFR 164.514(b)(2)(i)(C)) lets a record keep. Edits record
    `DateYear` (`PII_STRATEGY_DATE_YEAR`).
  - `Shift(DateShift)`: moved by years and months as one count of months,
    then days, then an optional keyed offset, and written in the form it
    was written in: month names full or three letters in their case,
    ordinals (`14th` becomes `2nd`), zero-padded days and separators stay.
    A day past the end of the new month becomes its last day (January 31
    plus one month is the end of February, a leap day plus a year is
    February 28), and a month mention moves as its first day does, or one
    month the days' way when they would leave it in its own month
    (`July 2026` under a 10-day shift becomes `August 2026`). A shift
    whose net effect would write a value back as it was (no offset, or a
    fixed shift that cancels the keyed one) masks it whole, so no date
    under a shift stays readable.
    `DateShift::keyed(key, context, max_days)` adds 1 to `max_days` days,
    earlier or later, chosen by HMAC-SHA-256 of `context` under a key of
    at least 32 bytes: never zero, and the same for every date with that
    context, so intervals within a document or patient stay. Edits record
    `DateShift` (`PII_STRATEGY_DATE_SHIFT`).
  - `Relative(reference)`: relative to a reference date the caller passes,
    never the clock (`3 months ago`, `in 2 weeks`, `today`), counted in
    the largest whole unit that fits: days under a week, weeks under 31
    days, calendar months under a year, then years; a month mention in
    months, then years. The temporal scanner reads each phrase back with
    the same reference. Edits record `DateRelative`
    (`PII_STRATEGY_DATE_RELATIVE`).
  - `SafeHarbor(reference)`: the year alone, as `Year` writes it, except
    that every year 90 or more years before the reference year is written
    as one category, `1936 or earlier` for a 2026 reference
    (`safe_harbor_category`). Someone born in such a year can be older
    than 89 on the reference date, so Safe Harbor
    (45 CFR 164.514(b)(2)(i)(C)) counts the year as an element of a date
    indicative of an age over 89, which may be kept only aggregated into
    one category of age 90 or older. The cutoff is by year alone
    (`safe_harbor_cutoff`), so the category also takes a year whose
    people are 89 on part of it, and no year whose people may be 90 is
    left ungrouped.
    The reference is passed in, usually the release date of the record,
    never the clock. The rule does not know which date is a birth date,
    so it groups every old enough date; pair it with `AgeSafeHarbor` for
    the `age` kind. Edits record `DateSafeHarbor`
    (`PII_STRATEGY_DATE_SAFE_HARBOR`).

  A mention of another kind, a text that is not one whole absolute day or
  month mention (the scanner reads four-digit years only, so `7/14/26` or
  `July 14, 26`), a date shifted out of the years `0001` to `9999`, and a
  cluster of overlapping mentions are masked whole (`*` by default). The
  gRPC arm is `PiiDateStrategy`, with `year`, `shift` (a keyed offset
  names a registered key; `max_days` 0 means 30), `relative` and
  `safe_harbor` (each with a required `reference` as `yyyy-MM-dd`).
- **Per-kind policy (`RewritePolicy`, `RewriteStrategy`):** assigns a
  `RewriteStrategy` per built-in or `PiiKind::Custom` kind with a default
  fallback strategy (`RewriteStrategy::default()`, and so
  `RewritePolicy::default()`, is a whole-value `'*'` mask, never a
  per-document pseudonym or an unkeyed SHA-256; a
  `MapReplacer` built without `with_fallback` still falls back to a
  pseudonym, and the typed redaction policy always sets that fallback), sharing per-document pseudonym counters across all
  mentions in a single `rewrite` call. When mentions overlap in a cluster,
  any strategy in the cluster configured with `refusing_overlaps` (including
  via a `MapReplacer` fallback) causes `RewritePolicy::rewrite` to return
  `RewriteError::Overlap`; when coalesced, a source character inside the
  union span is kept only when every overlapping mention covering that byte
  permits keeping it under its own strategy.

### Reversible protection (`reversible` feature)

With the `reversible` cargo feature of `turbo-pii`, two strategies
replace each mention with a value that a holder of the key can decrypt
back to the mention as it was written (its surface). The feature brings
in the RustCrypto `aes-gcm` crate and the `fpe` crate (both MIT or
Apache-2.0). The default build has no crypto crate.

- **AES-256-GCM tokens (`AesGcmEncryptor`):** the token is the kind in
  capitals, `:`, then the unpadded base64url of the 12-byte nonce, the
  ciphertext and the 16-byte tag, for example `EMAIL:...`. The associated
  data binds the kind as the token writes it, plus a caller context
  (`with_context`, such as a document id or a field name). A token moved
  to another kind or context, decrypted with another key, or changed in
  any character fails authentication (`CryptError::Authentication`).
  Every token draws a fresh nonce, so one value gives a different token
  each time and tokens are not linkable. `decrypt(token)` returns the
  kind and the value.
- **FF1 format-preserving encryption (`Ff1Encryptor`, NIST SP 800-38G):**
  encrypts the characters of an alphabet (`Ff1Alphabet::Digits`,
  `UpperAlphanumeric` or `Alphanumeric`, radix 10, 36 or 62) under a
  caller tweak (`with_tweak`). Every other character keeps its place, so
  `123-45-6789` encrypts to another `ddd-dd-dddd`. A value with a letter
  or digit outside the alphabet is refused (`CryptError::OutsideAlphabet`,
  which names its byte offset, never the character) rather than leaving
  that character in the clear. FF1 needs a domain of
  at least a million values, so a value with fewer than 6 digits, or 4
  letters and digits, is refused (`CryptError::TooFewNumerals`). One value
  under one key and tweak always encrypts the same way, so ciphertexts
  are linkable, as `HmacTokenizer` labels are.

Both take a 32-byte AES-256 key from the caller (`CryptError::KeyLength`
otherwise). The key is kept only in the cipher's key schedule, which is
zeroised on drop, and it never appears in `Debug` output. In a rewrite,
a mention that cannot be encrypted fails the rewrite with
`RewriteError::Encrypt`. The edits record the strategy as
`PiiStrategyKind::Aes256Gcm` (10) or `PiiStrategyKind::Ff1` (11), which
are `PII_STRATEGY_AES_256_GCM` and `PII_STRATEGY_FF1` on the wire.

With the feature, both are `RewriteStrategy` arms (`RewriteStrategy::AesGcm`
and `RewriteStrategy::Ff1`, from `AesGcmEncryptor` or `Ff1Encryptor` with
`.into()`), so a `RewritePolicy` can give each kind its own encryptor and
mask or tokenize the rest. Each mention is encrypted as written. When
mentions overlap, the merged run is encrypted once, as one value. Two
encryptors are equal, and fold the same into the policy's configuration
hash, when their key, context or tweak, alphabet and overlap rule match.
The key enters as an HMAC-SHA-256 under a fixed label, as an
`HmacTokenizer` key does, never as itself. A clone of an
`AesGcmEncryptor` draws a nonce seed of its own and is still equal,
since it decrypts the same tokens. A gRPC redaction policy cannot name
them yet: on the server, keys are to be registered key references,
never key bytes in a message.
`analysis/pii/tests/reversible.rs` runs the NIST FF1 AES-256 samples
through `Ff1Encryptor` and the round trip of both strategies for every
built-in kind and a custom one. `analysis/pii/tests/reversible_policy.rs`
runs them as policy strategies beside a mask. The encryptor's unit test
checks the cipher against NIST CAVP AES-256-GCM vectors.

### The redacted view

The server's `turbo-pii:redact` step writes the same view and edits from
a typed `RedactionPolicy` (docs/grpc-analysis.md, "The redact step"),
choosing each mention's strategy with `rewrite::rewrite_chosen` and a
`StrategyChooser`; its edits also carry the policy rule id and digest.
Policy dictionaries (`PiiDictionaryRef`) resolve through the vocabulary
store, pinned by content, and release audit events name each released
mention's covering rule, revision and digest. The PII wire
messages are frozen under the proto compatibility policy:
see docs/grpc.md, "PII and result envelope freeze".

`RedactedView` is the pipeline step for a `RewritePolicy`: it reads a
`View` and the `turbo:pii` layer over it and writes the rewritten text as
a `View` derived from it, with the `turbo:pii-edits` layer over that view,
both as the instance named `redacted` (`rewrite::REDACTED`). The step
writes the view first and the edits second; the edits are made over
`ViewId::PENDING` and moved onto the id the document gives the view as the
two are stored (`Layer::bind_pending_view`).

`turbo:pii-edits` (`PiiEdits`) has one item a replacement: its span in the
redacted view, its source span in the parent view, the covered mentions
of the pii layer as a list of rows (any subset, so overlapping members are
listed one by one), the rule of the policy that chose the strategy
(`PiiRule::Default` or `PiiRule::Kind`), the strategy kind
(`PiiStrategyKind`), and the caller's policy revision
(`RewritePolicy::with_revision`). It holds no original value. The
document refuses an edits layer whose spans disagree with the view's
alignment in either direction, or whose members are not exactly the
mentions under each source span. Across the rewrite a span maps source to
redacted to source as containment, not equality: a span touching a
replacement comes back as the whole mention it replaced
(`analysis/pii/tests/redacted_view.rs`, which builds view chains with
`ViewBuilder` for combining marks, ZWJ emoji, a split ligature, overlaps,
unequal lengths, and deletion and insertion anchors).
`Document::map_span_outcome` says whether a projected span is exact,
widened or deleted, and `Document::project_fragments` reports which of an
item's fragments coalesced, as a separate fact.

### The masked view

`MaskedView` is an annotator that reads a `View` and the `turbo:pii`
layer over it and writes the masked text as a `View` derived from it,
bound by `MaskedView::bound` as the instance named `masked`
(`rewrite::MASKED`):

```rust
use turbo_analysis::{Analyzer, Document};
use turbo_pii::rewrite::{MASKED, MaskedView};
use turbo_pii::{Pack, PiiDetector};

let analyzer = Analyzer::builder()
    .add(PiiDetector::pack(Pack::Contact))
    .step(MaskedView::by_kind('*')?.bound())
    .build()?;
let mut docs = vec![Document::new("Write to desk@example.com.")];
for result in analyzer.run(&mut docs) {
    result?;
}
assert_eq!(docs[0].get_key(&MASKED).unwrap().text(), "Write to ****@*******.***.");
```

`MaskedView::by_kind` masks each kind with `MaskPolicy::for_kind`,
`MaskedView::all` every mention with one policy, and `with` sets the
policy of one kind. `MaskedView::view` and `mask_view` make the view
outside an analyzer, and `mask_into` writes into a caller's
`ViewBuilder`. The text is the one `mask` writes for the same spans and
policies, overlapping spans included; the view is built with
`ViewBuilder` as it is written, with no copy of the text beyond the view
itself.

The view has the byte length of its parent, and each masked character
is its own edit, so the alignment maps exactly in UTF-8 bytes both ways:
every character boundary of the source maps to the same offset of the
view, a mask byte maps back to the one character it stands for (a byte
inside the four mask bytes of `𝕒` maps to `𝕒`), and adjacent mentions
keep the boundary between them. A character whose bytes already are the
mask (a `*` masked with `*`) is not an edit.
`analysis/pii/tests/masked_view.rs` checks every offset of every pair of
spans over multi-byte texts, and that the text equals `mask`.

## Vehicles, parcels, EINs and web addresses

Four kinds added after the kind registry take the next ids,
appended: `vin` 31, `tracking-number` 32, `us-ein` 33 and `url` 34. Their
checks record the checksum ids `vin` 14, `ups-mod10` 15, `fedex-mod11` 16
and `gs1-mod10` 17. The scanners are byte scanners with no regular
expressions:

- `vin` (`Logistics`, `analysis/pii/src/scan/logistics.rs`): 17 uppercase
  letters and digits at a word start, no `I`, `O` or `Q`, at least one
  letter and one digit, a tenth (model year) character that is not `U`,
  `Z` or `0`, and the ninth character the check character of
  `checksum::vin` (49 CFR 565.15 transliteration and weights, modulus 11,
  `X` for 10). VINs outside North America need not carry a check
  character, so they are not found.
- `tracking-number` (`Logistics`): compact, or in groups of four split by
  single spaces. UPS: `1Z` and 16 uppercase letters or digits, single
  spaces allowed, with the UPS check digit. FedEx Express 12 digits
  (weights 3, 1, 7, modulus 11, modulus 10) and FedEx Ground 15 digits
  (GS1 modulus 10), both only when the digits fail Luhn, since a
  Luhn-valid run is read as a card or an IMEI. USPS 20 digits starting
  `0` or `7` (GS1 over the digits as written, or with the `91` prefix the
  legacy numbers imply). 22 digits starting `91` to `95` (USPS, GS1 over
  21 digits) or `96` (FedEx Ground, GS1 over the 14-digit serial). A
  12-digit number passes the FedEx check about one time in ten, so an
  unlabelled 12-digit reference can be read as a tracking number;
  `PiiDetector::label_required(PiiKind::TrackingNumber)` admits only
  labelled ones.
- `us-ein` (`UsIdentity`, `analysis/pii/src/scan/us.rs`): `dd-ddddddd`
  at a number start and end whose prefix the IRS assigns (every prefix
  but 00, 07 to 09, 17 to 19, 28, 29, 49, 69, 70, 78, 79, 89, 96 and 97)
  and whose serial is not all zeros. A bare nine-digit run is not read
  as an EIN.
- `url` (`Web`, `analysis/pii/src/scan/url.rs`): `http://`, `https://`,
  `ftp://` or `ftps://` in any case, or `www.`, at a token start; a host
  of two or more labels ending in a registered top-level domain (the
  e-mail scanner's IANA table), or after a scheme a dotted IPv4 address;
  an optional port; RFC 3986 path, query and fragment characters.
  Trailing sentence punctuation, quotes and an unbalanced closing bracket
  are left out. A URL with userinfo is left to `url-credential`, so a
  credential is never hidden inside a longer `url` mention. Bare domains
  (`example.com`) are not URLs. A `url` mention holds any address,
  number or e-mail address inside it, which the default detector drops
  as nested (`keeping_nested` keeps them).

`vin`, `tracking-number` and `us-ein` default to `LabelPolicy::Boosts`:
a label in the word window (`VIN`, `vehicle identification number`;
`tracking`, `UPS`, `FedEx`, `USPS`, `shipment`, `waybill`; `EIN`,
`FEIN`, `employer identification number`, `tax id`) raises the tier and
an unlabelled mention is kept. Masking keeps separators of the three
number kinds and masks a `url` whole. `checksum::verhoeff` and
`checksum::damm` are reusable validators for kinds to come.

Evaluation: `analysis/pii/tests/us_identifiers.rs` has positive,
negative and check digit failure cases and single-digit mutation sweeps
per scanner; `analysis/pii/tests/us_identifiers_eval.rs` scores a seeded
synthetic set of 200 valid values and 200 near misses per kind (800
true, 0 missed; the 3 false mentions are near-miss digit runs that pass
Luhn as cards). In the mixed set the project-authored
`us-identifiers-memos.txt` adds 20 gold spans for these kinds, and the six real web
addresses already in the set are `url` gold: `vin` 4/0/0, `tracking-number`
9/0/0, `us-ein` 3/0/0, `url` 10/0/0 (true, false, missed). The external partition was
annotated before `url` existed: its 496 web addresses are counted and
pinned but not scored, and it has one false `tracking-number` (a 12-digit
test card that fails Luhn and passes the FedEx check).

### Phones, cards and IMEIs of the same length

Ten or eleven digits can be a phone, an NHS number, the end of an IBAN or
a piece of a serial number, and fifteen digits that pass Luhn can be a
card or a device. The scanners tell them apart by how the digits are laid
out, how many there are, and the label near them.

- `phone` without a `+` (`analysis/pii/src/scan/phone_layout.rs`): the
  separators have to stand where a numbering plan puts them. North
  America: after a leading `1`, the area code and the exchange, with an
  area code the plan can assign (not starting with 0 or 1, no 9 in the
  middle, not ending in `11`). Plans with a trunk `0`: groups of two
  digits or more after it. Italian and Colombian mobiles
  (`391 234 5678`), Mexico, Brazil, India, China, Russia and Turkey: the
  groups in the module's table. A second table has groups that other
  numbers have too, each with a test on the first digits: Australian
  `1300` and `1800` numbers (`1800 123 456`, `13 00 12 34 56`), Greek
  mobiles and lines outside Athens (`694 123 4567`, `6941 234567`,
  `2310 123456`), Indian mobiles (`9876 543 210`, `9876 543210`), Italian
  mobiles (`339 12 34 567`, `391 2345678`), and area codes and prefixes
  with a 9 in the middle that Mexico, Russia, Greece or India assign
  (`998 123 4567`, `495 555 0123`). These are not read where another
  number stands right next to them, so the tasks of a load average
  (`4/6218 159054`) and columns of counts are no phones. An area code in
  parentheses (`(999) 123 4567`) may have a 9 in the middle or end in `11`.
  The plans the tests on the digits come from are named in the module. With
  a phone label in the
  word window (`tel`, `phone`, `mobile`, `cell`, `fax`, `call`,
  `contact`, `my number`, and the words for a telephone in German, French,
  Spanish, Italian, Portuguese and Dutch, such as `Rufnummer` or `móvil`)
  any groups of two digits or more are taken. Digits with no separator are
  a phone only right after such a label (`Call 2025550143`,
  `Tel: 02079460958`, `My number is 2025550143`), with at most two words
  such as `number is` or `me at` between them. `contact` does not count
  there, nor do numbers no plan dials: a Unix time, or a date and an hour.
  The words in Polish, Czech, Swedish, Danish, Norwegian and Finnish
  (`telefonu`, `volejte`, `tfn`, `tlf`, `tlf.nr.`, `puhelin`) take the same
  groups and digits together, but only right before the number (`Tlf. 4155
  550 123`, `Tfn 0701234567`).
- `phone` with eight or nine digits (`analysis/pii/src/scan/phone_short.rs`)
  needs a phone label, or `mob.`, `gsm` or `komórka`, right before it, with at
  most two words such as `numer`, `er` or `do mnie` between:
  `Tel. 22 555 01 23` and `Zadzwoń do mnie: 601 555 012` (Poland),
  `Mobil: 601 555 012` (Czech Republic), `Tlf. 22 55 01 23`,
  `Mobil: 412 34 567` (Denmark and Norway), `Puh. 09 555 0123` (Finland),
  `Telefon 08-12 34 56` (Sweden), `Teléfono: 612 345 678` (Spain). The digits
  stand in the groups of the module's table or behind a trunk `0`, or together
  (`Telefon 601555012`), but not together after an English word:
  `Call 202555014` lacks a digit. Not read: dates in either order
  (`Telefon 15032024`, `Fax 01-02-2024`) and two years (`2019-2020`), amounts
  (`601 555 012,50`), and digits with another number right next to them.
  A word after the digits that says what they count makes them none:
  `Telefon 300 400 500 Euro` (`UNITS` in that module, 28 words). Before
  another number the word belongs to that one, so `Tlf. 22 55 01 23 kr 50` and
  `Tel. 601 555 012 EUR 50` are phones. A name that starts with such a word
  costs the phone: `Tel. 601 555 012 MB Transport`, `Tel. 601 555 012 Dollar
  Tree`.
  Opening hours that start with 0 or 2 are told apart only where they are two
  times with 00, 15, 30 or 45 minutes, the earlier one first, and are written
  `08 00 16 00`, `0800-1600` or, from eight in the evening, `2000 2400`; pairs
  with two separators (`09-12 13-15`) are none either. `Tel. 0800 1600`,
  `Tel. 07 50 16 20` and `Tel. 20 00 24 00` are phones. After `TFN`, also
  short for Australia's tax file number, a phone starts with 0, and after `GSM`
  round groups (`GSM 2100 1900`) or a weight before the word (`80 gsm 212 245
  301`) make it none. Only digits that no other rule reports are read, and a
  phone ends before a date, an opening parenthesis and the next number, so
  nine digits that pass the check of an `fr-siren` or an `aba-routing`, as
  one number in ten does, keep that kind after `Telefon` too.
- Ten or eleven digits with their only separator after the sixth
  (`070761-4285`) are a `phone` where a phone is written like that, and give
  way to the number of a person where the check and the words say it is one
  and the detector looks for that kind
  ([Numbers a register gives a person](#numbers-a-register-gives-a-person)).
  The `Contact` pack does not, so there they stay a `phone`.
- `phone` with a `+`: a trunk zero in parentheses after the calling code,
  as in `+44 (0)20 7946 0123` or `+49 (0)30 23125 123`, is part of the
  mention and left out of the normalized number (`+442079460123`), because
  it is not dialled from abroad. Italian numbers keep it (`+39 (0)55 ...`).
- No phone is read from digits joined by a hyphen to another token with a
  digit in it (`02-00-5E-10-00-00-00-FF`), from single digits in a row,
  from groups of four that follow more digits, or from a number whose own
  label says NHS number or Steuer-ID, when it has that identifier's
  groups. `NHS 943 476 5918` is a mistyped NHS number;
  `NHS 0300 123 4567` is a phone.
- `uk-nhs` or `phone`: ten digits grouped 3-3-4 that pass the NHS check
  are what the nearest word in the sentence says, `NHS` or a phone word:
  `My NHS number is 943 476 5919` is only `uk-nhs`, `Call 333 123 4567`
  only `phone`. The words `numero`, `número`, `numéro` and `Nummer` mean
  a phone here. Without such a word (`Patient 943 476 5919`) both kinds
  are reported. With no separator, `Tel 9434765919` is only `phone` and
  any other ten digits that pass the check only `uk-nhs`.
- Digits right after `order`, `booking`, `invoice`, `ticket`, `reference`
  or the same words in German, French, Spanish, Italian, Portuguese and
  Dutch (`Order 987 654 4321`, `Rechnung Nr. 987 654 4321`) are no `phone`
  and, grouped 3-3-4, no `uk-nhs`. They stay a `phone` when a phone label
  is in the word window, when they start with `+`, when they are written
  as only a phone is (`Reservation (212) 555-0123`,
  `Order: 1-800-555-0199`), after the verb in `To order 202-555-0143`, and
  after a plain `Booking` or `Ticket` when they start with 0.
- Not found without a phone label: numbers in other groups
  (`4155 550 123`, `55 55 50 12 34`, `1300 12 34 56`), numbers that start
  with 1 (`123-456-7890`), numbers with eight or nine digits, and ten digits
  with no separator. Three real prefixes written 3-3-4 are left out as well. Mexico
  and India assign 999, but the NHS keeps `999 000 0000` to `999 999 9999`
  for tests; 990 and 891 to 899 look like any batch number
  (`899-100-2000`). An order or reservation number and a phone right after
  that word look the same too (`Reservation: 212-555-0123`). A phone label
  brings all of them back. The second of two numbers after one label is not
  found when it has no separator (`Call 2025550143 or 2025550187`) or eight
  or nine digits (`Tel. 22 555 01 23, 22 555 01 24`).
- `card`: the number of digits has to be one the network behind the first
  digits issues: Visa 13, 16 or 19 (18 in the former Switch ranges),
  American Express 15, Mastercard 16, JCB and Mir 16 to 19, Diners Club 14
  to 19. Maestro, Discover and UnionPay keep 13 to 19. So the IMEI
  `490154203237518` is no Visa number, with or without a label. With a
  card label in the word window (`card`, `Kreditkarte`, `carte
  bancaire`, `kortnummer`, `luottokortti`, `karty`, `American Express`) any 13 to 19 digits that pass Luhn are a card when no part of
  them has an issued length (`My card number is 34343434343434`). Fifteen
  digits with an `IMEI` label are no card, even when they start like an
  American Express number. Digits whose first ten or eleven end a group
  and are laid out like a phone are no card: `202 555 0143 202 555 0187`
  is two phones, although its first sixteen digits pass Luhn.
- `imei`: fifteen digits, compact or grouped (`49-015420-323751-8`), that
  pass Luhn, with `IMEI`, `IMEI number`, `IMEI no` or `IMEI code` right
  before them, or with `IMEI` in the same sentence, at most eight words
  before the number or four after it and with no other number between
  (`The IMEI of the phone is 490154203237518`,
  `490154203237518 (IMEI)`). Digits that start like an American Express
  number take a label only before them, and none that a card word parts
  from them (`The IMEI is ..., the card is 378282246310005`). Any other
  number takes the label of the IMEI before it in a series
  (`IMEI 356938035643809 / 490154203237518`).

`analysis/pii/tests/number_layouts.rs` has the development examples these
rules were written against. `analysis/pii/tests/phone_countries.rs` has 198
phones as 53 countries write them, each in the middle and at the start of a
sentence with no phone word, all found, and ten layouts that are not.

### Passports, driver's licences, ZIP codes and phone extensions

The label-dependent kinds take ids 35 to 38: `us-passport`,
`us-drivers-licence`, `us-zip` and `phone-extension`. `passport-number`
has id 46.

- `us-passport` (`UsIdentity`, `analysis/pii/src/scan/us_labelled.rs`):
  nine digits, or one capital letter and eight digits, with no separator.
  `LabelPolicy::Required` with a two-word window (`passport`, `passport
  number`, `passport no`, `passport card`), and the country has to stand
  right before or after that label: `US`, `USA`, `U.S.`, `U.S.A.` (in
  capitals), `United States` or `American`.
- `passport-number` (`UsIdentity`): the same digits and label with no such
  country. British passports have nine digits and Chinese ones a letter
  and eight digits, so the digits do not say whose passport it is. A
  scanner limited to `passport-number` reports passports of the United
  States under it too. The label can also be `Reisepass`,
  `Reisepassnummer`, `Passnummer`, `passeport`, `pasaporte`, `passaporto`,
  `passaporte`, `paspoort` or `paspoortnummer`, and in the languages below
  `paszport`, `paszportu` and `paszportem` (Polish), `passnumret`,
  `passnummeret`, `passnr` and `pass nr` (Swedish and Norwegian),
  `pasnummer`, `pasnummeret`, `pasnr` and `pas nr` (Danish), `passin
  numero`, `passini numero`, `passinumero` and `passinumeroni` (Finnish),
  and `číslo pasu`, `mého pasu`, `cestovního pasu`, `cestovní pas`, `pas č.`
  and `pas číslo` (Czech). `pass`, `pas`, `pasu` and `passi` alone are no
  labels: they are words of English, German, French, Dutch, Polish and
  Italian (`Je ne sais pas`, `Szerokość pasu`), so `Passi: 123456789` is not
  found. With any of these labels the
  layouts of other countries are read too: one to three letters and then
  six or seven digits (`YA1234567`, `AAA123456`), France's `12AB34567`, and
  nine mixed letters and digits as in Germany and the Netherlands
  (`C01X00T47`), with one to three letters first, a digit last and five
  digits or more. Eight digits, as Sweden, Norway and the Czech Republic
  print them, need the label before them and must not be a date
  (`Passport 20240315`). A Dutch number with fewer digits is missed, and so is a number more
  than two words from its label. Before this kind existed, all of
  these were `us-passport`: a caller who kept a policy, an allow list or a
  label rule for `us-passport` needs the same for `passport-number`.
- `us-drivers-licence` (`UsIdentity`): the union of the shapes the states
  issue: seven to thirteen digits, one or two capitals and four to
  fourteen digits, or two digits, three capitals and five digits; a
  hyphen may split two digits, and the normalized form drops it.
  `LabelPolicy::Required` with a two-word window (`driver's license` in
  its spellings, `driving licence`, `license number`, `DL`, `DLN`). The
  two-word window keeps a passport label from naming a licence a few
  words on, and the reverse.
- `us-zip` (`UsIdentity`): five digits, or five, a hyphen and four, not
  all zeros, read only one space after a state, territory or armed forces
  code in capitals (`Springfield, IL 62704`, format) or after a `ZIP`,
  `ZIP code`, `zipcode` or `postal code` label (labelled; the scanner
  reads the label as part of the shape, like `1Z` for UPS, and the
  `Boosts` policy records it). A bare five-digit number is not a ZIP code.
- `phone-extension` (new `PhoneExtension` extractor, in `Contact` and
  `AllStructured`): one to six digits after a phone the phone scan finds,
  introduced by `ext`, `ext.`, `extn`, `extension`, `x` or `#`. The
  mention is the digits alone, next to the phone mention. The extractor
  runs the phone scan itself to find the phones.

Every passport and licence shape is a candidate, so an unlabelled one is
in `turbo:pii-candidates` as `RejectedByRule { LabelRequired }`, as for
`ca-sin`. `PiiDetector::with_label_policy`, `with_label_window` and
`with_extra_label` change the rules. Masking keeps separators. In the
mixed evaluation set the memo document gains a travel and badging
section, and the seven real ZIP codes in the MASC letters are gold:
`passport-number` 2/0/0, `us-drivers-licence` 2/0/0, `us-zip` 10/0/0,
`phone-extension` 2/0/0. The seeded synthetic set has 200 labelled
values and 200 unlabelled ones per kind: all labelled ones found, no
unlabelled one read as one of these kinds; the false mentions are other
kinds on the same digits (Spanish CIFs, ABA numbers, cards).

### Numbers a register gives a person

The kinds `pl-pesel`, `se-personnummer`, `dk-cpr`, `no-fodselsnummer`,
`fi-henkilotunnus`, `nl-bsn`, `it-codice-fiscale` and `cz-rodne-cislo`
have ids 47 to 54 and are in the `EuIdentity` pack
(`analysis/pii/src/scan/persons.rs`, checks in
`analysis/pii/src/checksum/persons.rs`). Each needs its check to pass and,
but for `nl-bsn`, a birth date that a calendar has.

| Kind | Written | Without a word for it |
|---|---|---|
| `pl-pesel` | `44051401359` | not found: other numbers have eleven digits too |
| `se-personnummer` | `811228-9874`, `19811228-9874`, `811228+9874` | found |
| | `8112289874`, `198112289874`, `811228 9874`, a samordningsnummer (60 added to the day) | not found |
| `dk-cpr` | `070761-4285`, `070761 4285`, `0707614285` | not found: it has no check |
| `no-fodselsnummer` | `15044560191`, `150445 60191` | found, but for a D-number (40 added to the day) |
| `fi-henkilotunnus` | `131052-308T`, also with the century signs from 2023 | found |
| `nl-bsn` | `111222333`, `111.222.333`, `1112.22.333`, `111 222 333` | not found: one number in eleven passes the check |
| `it-codice-fiscale` | `RSSMRA85T10A562S`, `RSS MRA 85T10 A562S`, in lower case too | found |
| `cz-rodne-cislo` | `736028/5163` | found |
| | `7360285163`, `010101/999` (before 1954, no check), 20 added to the month | not found |

- The words are those of the language: `PESEL`; `personnummer`,
  `personnumret`; `CPR`, `CPR-nummer`; `fødselsnummer`; `henkilötunnus`,
  `hetu`; `BSN`, `burgerservicenummer`; `codice fiscale`; `rodné číslo`, `rč`,
  `r.č.`, `rodného č.`. `personnummer` is a word of Swedish, Danish and
  Norwegian, so the check and the length decide.
- Digits that may be a date and a time (`240115-1430`), or a year, a month
  and a serial number (`201201/1234`), need the word as well.
- The nearest word in the sentence decides, first one before the number,
  then one after it that does not belong to the next number (`811228-9874,
  tel 070-123 45 67`). A word in parentheses right after the number comes
  before both, and a word that follows another number and ends its part of the
  sentence belongs to that one: in `123456789 (passport), 44051401359 (PESEL)`,
  in `123456789 is my passport, 44051401359 is my PESEL` and in a table with
  the word after the number, each number has its own. A word counts only for
  digits that pass the check of its kind: `131052-308T is my hetu:
  070761-4285 is my CPR` has both numbers, and `CPR 811228-9874` is the
  Swedish number that it is without the word. After `Telefon` or `Order`
  digits are none of these kinds; a Finnish number with a letter in it and an
  Italian code are found all the same. A word for another number, such as `NHS`, `CPF`, `Steuer-ID`, `routing`, `tracking`,
  `passport` or `card`, counts too: `CPR card no. 0707614285` is no
  `dk-cpr`. It does not count where it only explains the word before it, or
  stands beside it in a list or a table's head: `PESEL (tax id): 44051401359`,
  `PESEL / passport: 44051401359 / AB1234567`. With a comma between them the
  second word counts (`PESEL, passport: 44051401359` is no `pl-pesel`).
- In a table with its head in the line above, the first number of a row takes
  the word in the first cell of the head: `pesel,passport` over
  `44051401359,AB1234567`, with commas, semicolons, tabs or `|`. This holds
  for the row right below the head and the first column only. In other rows
  and columns a number is found where it is found without a word. A comma with
  four digits or more after it ends a number, also with separators in them
  (`44051401359,601 555 012`, `8112289874,2024-12-05`). Up to three are read
  as decimals, so a short cell hides a number without a sign
  (`44051401359,34`), not one with a sign (`070761-4285,34`). After a
  comma a number is read where it has six digits or more in a row, and needs
  the same words as elsewhere: `nr,personnummer` over `1,8112289874` has one,
  `1,8112289874` with no word near it has none, and `1,811228-9874` is found
  without one. So a decimal fraction of eleven digits that passes the check of
  a `no-fodselsnummer` is one (`x=12,01010750160`), as 0.03% of random ones do.
  Quoted cells and the other separators have no limit on digits.
- Right after a word for the number of a thing, a customer or a release
  (`Serial`, `Part no.`, `Batch`, `Lot`, `SKU`, `ISBN`, `Token`, `Version`,
  `Build`, `Model`, `Serienummer`, `Kundnummer`, `Faktura` and others in
  `THINGS`, `analysis/pii/src/scan/persons.rs`) digits are none of these
  kinds, unless they have their own word after them or beside that one:
  `Kundenummer 070761-4285 (CPR)`, `CPR / kundenr.: 070761-4285`. With a comma
  between them they are none (`Personnummer, serial 811228-9874`).
- These kinds and the words in Polish, Czech and the northern languages are
  the second of two passes, which only adds to the first
  (`analysis/pii/src/hits.rs`). Every other kind is found as if there were no
  second pass, so a word such as `CPR` or `BSN`, which are English words of
  first aid and nursing too, takes no `uk-nhs`, `aba-routing`, `fr-siren`,
  `de-steuer-id` or `tracking-number` away. One hit gives way: a `phone` with
  no `+` whose digits are those of a person's number (`811228-9874`,
  `CPR 070761-4285`). It stays in `turbo:pii-candidates`, rejected with
  `RulePrecedence`. A phone with more digits than the number stays and is the
  only mention (`BSN 0 111 222 333`), and where the two overlap both are
  mentions (`736028/5163 22 55 01 23 (Telefon)`), so no digit under a mention
  of the first pass is left under none. A card or a street of the second pass
  hides neither a phone nor a person's number inside it
  (`Kortnummer, CPR: 2105 070761-4285` has a `card` and a `dk-cpr`). Digits
  that pass the checks of two kinds are reported as both, as one CPR number in
  eleven is after `NHS patient, CPR`. An allow list is the one exception to
  all this: a term that the second pass finds as a street,
  `Gustav Adolfsgatan 5`, also allows a person's name inside it (see [Allow
  and deny lists](#allow-and-deny-lists)). `analysis/pii/src/passes_tests.rs`
  compares the two passes with the first over 20,000 lines of two and three
  numbers with their words.
- The second pass costs 7% of the time or less on log lines, prose and rows of
  numbers of any length, and 11 to 16% on tables whose cells are nine to eleven
  digits with commas between them and on log lines that each have a number of
  eight digits, against the crate as it was before it. One text is worse:
  `44051401359,` over and over takes 2.9 times as long (35 ms instead of 12 for
  320 kB), because each number passes the check of a PESEL and is a candidate
  whose words are read, where the first pass has none.
- How often a real phone gives way: of 200,000 random numbers in the layout,
  the check and the date pass for 9.1% as `nl-bsn` (nine digits), 3.7% as
  `dk-cpr` (11% of those that start with 0), 2.3% as
  `it-codice-fiscale`, 1.0% as `cz-rodne-cislo`, 0.7% as `pl-pesel`, 0.6% as
  `se-personnummer`, 0.1% as `fi-henkilotunnus` and 0.06% as
  `no-fodselsnummer`. The number also needs its layout and, but for the kinds
  the table above says are found without one, its word. So near `CPR` or
  `personnummer` 11% of ten digits that start with 0 and are written
  together or after a six-digit area code (`Phone 0707614285 (CPR)`,
  `CPR 070761 4285`) are a `dk-cpr`, and nine digits after a trunk 0 near
  `BSN` stay a `phone`.
- `pl-pesel`, `dk-cpr` and `nl-bsn` have `LabelPolicy::Required` with a
  window of three words. A caller who wants them without a word sets
  `with_label_policy(kind, LabelPolicy::None)`.
- Not found: a Danish number without a word, which stays a `phone` where
  its layout is one (`070761-4285`); PESEL numbers of people born before
  1900 or after 2099; the tax code of an Italian company, which has eleven
  digits; an Italian code with no letter after `F`, which looks like a hash,
  or with no digit left; Norwegian numbers with 40 or 80 added to the
  month, which hospitals and tests use. A century is not checked against
  the serial number.

In treebanks of 28 languages, 5 MB of other English text and the files of
this repository, the eight kinds report nothing but one made up number,
twice in one test file. None of those texts has real numbers of this kind,
so this says that the rules are quiet, not how many numbers they find.
`analysis/pii/tests/persons.rs` has the cases.

### Ages and street addresses

`age` and `street-address` take ids 39 and 40. Both are rule scanners;
names, free-form addresses and other kinds with no fixed shape are left
to a trained head.

- `age` (new `Age` extractor, `AgePiiExtractor`, `turbo-pii:age`, in
  `AllStructured`; `analysis/pii/src/scan/age.rs`): a number from 0 to
  125 before `years old`, `year old`, `yrs old` or `yr old`, the pieces
  joined by spaces or hyphens (`34-year-old`), before `y/o` or `y.o.`,
  or after `age`, `age:`, `age of` or `aged`, in any case. The mention is
  the number alone and its normalized form has no leading zeros, so a
  rewrite acts on the number and keeps the words (`a **-year-old`). Not
  ages: a number inside a decimal or a grouped number, `aged` or `age`
  before a number of months, weeks, days or hours or a percentage,
  `years ago`, `years older`, `page 34`, `usage 34`, `ages 5 to 10`.
- `street-address` (new `UsAddress` extractor, `UsAddressPiiExtractor`,
  `turbo-pii:us-address`, in `Contact` and `AllStructured`;
  `analysis/pii/src/scan/address.rs`): a house number of one to six
  digits not starting with 0 (one capital letter may follow it, `221B`),
  an optional direction (`N`, `NW`, `North`), one to four capitalized
  words or ordinals (`42nd`), and a street suffix, every primary name and
  standard abbreviation of USPS Publication 28 Appendix C1
  (`analysis/pii/src/tables/street_suffixes.rs`, in any case once the
  word is capitalized); the last suffix in the run ends the street
  (`18 Mill Creek Road`). A street-only suffix (`St`, `Street`, `Ave`,
  `Avenue`, `Rd`, `Road`, `Blvd`, `Ct`, `Court`, `Loop` and the like) may
  be followed on the same line by a comma-less city (`12 Main Street
  Boston`, `12 Oak Court Springfield`, `1 Infinite Loop Cupertino`, not
  `the 12 Wall Street Journal`), whereas a general noun suffix (`Park`,
  `Point`, `Summit`, `Center`, `Plan`) may not be followed by unconsumed
  capitalized words (`3 Point Lane`, not `the 3 Five Point Plan` or
  `2020 Vision Center Plan`). When the house number is a four-digit year
  (`1900` to `2099`) and the suffix is a general noun (or `Court`, `Ct`
  or `Loop`, as in `2024 Supreme Court`, `2024 Supreme Ct` or `2023
  Feedback Loop`) rather than an unambiguous street-only suffix, a
  post-direction, a unit or a comma and capitalized city word must
  follow (`2016 Central Park West`, `2016 Central Park, New York`,
  `2024 Oak Ct, Springfield`, not `2016 Central Park`, `2024 Supreme
  Court`, `2024 Supreme Ct`, `2023 Feedback Loop` or `2024 Annual Bay
  Summit`). A direction may follow the suffix (`Main St NW`, or a
  quadrant after a `.` or a comma, `L St., NW`), then a unit: an
  optional comma, `Apt`, `Suite`, `Ste`, `Unit`, `Floor`, `Room`,
  `Building`, `Lot` and the like with an optional `.`, or `#`, then one
  to six letters, digits and hyphens. Post office boxes are the same
  kind: `PO`, `P.O.`, `P. O.`, `P O` or `Post Office`, then `Box` and one
  to ten digits, in any case. Every piece is on one line and joined by
  one horizontal space (`' '`, `'\t'`, `U+00A0` or `U+202F`), so a city,
  state and ZIP code after a comma, or the next line of a letter, stay
  outside the mention. Lower case street words,
  a house number inside a decimal, an ordinal alone (`5th Avenue`) and
  a number with no suffix after its words (`Table 4 Summary`, `Route
  66`, `the 3 Point Plan`) are not addresses.
- `street-address` in other languages (the same extractor,
  `analysis/pii/src/scan/street_abroad.rs`): a house number has one to four
  digits, and a letter (`7a`) or a second number (`11-13`) may follow.
  - German and Dutch: a capitalized name that ends in `straße`, `strasse`,
    `str.`, `gasse`, `allee`, `chaussee`, `straat`, `gracht` or `laan`, then
    the number (`Lindenstraße 5`, `Berliner Str. 9`). Names in `platz`,
    `weg`, `ring`, `damm`, `ufer`, `plein`, `kade`, `singel`, `dijk` and
    `steeg` need a postal code and a city after the number (`Marktplatz 3,
    80331 München`), because `Listenplatz 3` and `Rijksweg 33` look the
    same. `Bundesstraße 176` and other numbered roads are not addresses.
  - French: the number, perhaps `bis` or `ter`, then `rue`, `avenue`,
    `boulevard`, `impasse`, `allée`, `quai` or `faubourg` and a name
    (`12 rue de la Paix`). `place`, `chemin`, `route`, `square` and
    `passage` need `de`, `du` or `des` before the name, or a postal code;
    `cours` needs the postal code.
  - Spanish, Catalan, Portuguese and Italian: `calle`, `C/`, `avenida`,
    `avda.`, `carrer`, `rua`, `travessa`, `viale` and the like, a
    capitalized name and the number, with a comma or `n.º` between them or
    neither (`Calle Mayor 15`, `Rua Augusta, 100`). `Plaza`, `Paseo`, `Via`,
    `Piazza`, `Corso`, `Largo` and `Praça` need a capital and a comma,
    `n.º`, a postal code, or a word such as `en la` or `in` before them.
  - A number before a noun or a measure (`Hauptstraße 12 Menschen`, `Plaza
    Mayor, 15 personas`), a time (`19.00`), a year from 1900 to 2099 with
    no postal code after it, and a rank (`5e place`) are not house numbers.
  - A German name that starts with a preposition needs a postal code and a
    city after the number (`An der Alster 12, 20099 Hamburg`), because `In
    der Formel 1` looks the same. `Unter den Linden 77` is taken without one.
  - An English name before its number (`Baker Street 221B`,
    `Abbey Road 50, London`): up to three capitalized words, then `Street`,
    `Road`, `Avenue` or `Lane`. The number has a letter, or two or three
    digits at the end of the phrase, so `A Nightmare on Elm Street 2` and
    `Main Street 11 years ago` are no addresses.
  - Swedish, Danish, Norwegian and Finnish
    (`analysis/pii/src/scan/street_north.rs`): a capitalized name that ends
    in `gatan`, `vägen`, `gränd`, `gade`, `vej`, `stræde`, `gata`, `gaten`,
    `veien`, `katu`, `kuja`, `polku` or `esplanadi`, then the number
    (`Storgatan 5`, `Østergade 12`, `Storgata 5`), or `gata`, `väg`, `vej`
    or `vei` after a genitive (`Olof Palmes gata 5`). Words such as `Norra`,
    `Vester`, `Gl.`, `S:t` or `Pieni` before the name belong to it, and so do
    the first names of well-known persons streets are named after (`Birger
    Jarlsgatan 5`, `John Ericssonsgatan 5`, `Niels Juelsgade 5`; `PERSONS` in
    `analysis/pii/src/scan/street_north/words.rs`). Any other word before the name stays out
    (`Stockholm Hornsgatan 5`). A Danish floor and
    side (`14, 2. th`), a Finnish flat (`12 A 4`) and a Swedish `lgh 1102`
    belong to the address. Endings that other words share need a postal
    code in a layout of their country and a city, or a word such as
    `Adress:`: `torget`, `plan`, `stigen`, `plads`, `pladsen`, `plass`,
    `torv`, `bakken`, `tori`, `ranta` and more. A name in `-agata` or
    `-igata` needs them too, because `Niigata 3` is a football result;
    `Vasagata` and `Villagata` do not. `tie` needs a name in `-in` or with
    `ä` or `ö`, a flat, or a postal code, because `Vakantie 5` is Dutch and
    `Qualitätsgarantie 10` German. `Kongens gate 5` and `Olavs veg 5` need
    `i`, `på` or `ved` before them or a postal code, because `Dallas gate 5`
    is at an airport and `Morrisons veg 5` in a shop; `Karl Johans gate 22`
    and `Olav Duuns veg 5` are taken without. Numbered roads (`Riksvägen
    40`, `Ringvej 3`) are no addresses.
  - Polish (`analysis/pii/src/scan/street_slavic.rs`): `ul.`, `al.`, `pl.`,
    or `ulica`, `aleja` and `plac` in the cases a sentence uses, then one to
    four capitalized words, `i` between two of them, and the number (`ul.
    Długa 7 m. 4`, `al. Jerozolimskie 44`, `ul. 3 Maja 5`, `ul. Żwirki i
    Wigury 5`). A flat after `m.` or `lok.` belongs to the address. `pl.`
    is also `például` ("for example") in Hungarian (`pl. Boeing 747`), so a
    square written `pl.` needs one of these: right before it a word such as
    `przy`, `na`, `z` or `do`, one for where somebody lives or has a seat
    (`zam.`, `Adres zamieszkania:`, `Siedziba:`), or a word for an address
    there or one word further (`Adres firmy: pl. Bankowy 3/5`); a flat; or a
    Polish postal code on its line or at the start of the next (`00-950
    Warszawa, pl. Bankowy 3/5`). `pl. Zbawiciela 1` alone and `Warszawa, pl.
    Bankowy 3/5` are not read, since the number of a model is written like
    that of a house (`pl. Boeing 737-800`); `plac` in full needs none of
    them.
  - Czech and Slovak: a name before or after `ulice` or `ulica`
    (`Hlavná ulica 12`). These need a postal code and a city after the number
    (`Václavské náměstí 1, 110 00 Praha`) or a word such as `adrese` before
    them: names with `náměstí`, `nám.`, `třída`, `tř.` or `nábřeží`, names of
    one word in `á`, `í` or `ova` (`Vinohradská`, `Karlova`), and names of two
    or three words after a preposition (`Na Příkopě 12`, `U Lužického
    semináře 5`). The postal code has its space (`Karlova 12, 120 00 Praha
    2`); five digits together, as many countries write them, are taken only
    after a name with `náměstí` or one of the words like it, or in `á` or `í`
    (`Vinohradská 12, 12000 Praha 2`, but not `Karlova 12, 12000 Praha 2` or
    `Na Příkopě 12, 11000 Praha 1`). `Vinohradská 12` with neither is not
    found, nor is any other name with both (`Jiřího z Poděbrad 5, 130 00 Praha 3`).
  - After a northern, Polish or Czech number only a name, punctuation or one
    of a list of words may follow (`Storgatan 5 är stängd`, `ul. Długa 7
    tel. 22 555 01 23`, `Drottninggatan 5 klockan 10`). `Storgatan 12
    personer` counts people, and an address before another word in lower
    case is not found.
  - Not found: `Baker Street 5`, `Marktplatz 3` with no postal code,
    `Stortorget 7` with no postal code, `Długa 7` without `ul.`,
    `Via Roma 12` with no sign of an address near it, and any name that is
    all lower case, except after `rue de la`, `rue du` and `rue des`.
  In 109,808 sentences of the UD treebanks German GSD, French GSD, Spanish
  AnCora, Italian MarkIT, Portuguese GSD, Dutch Alpino, Catalan AnCora and
  English EWT these rules add 56 mentions, all read by hand: each is an
  address. The end is one word too long in one of them (`5905, rue Turenne
  Montréal`). The Italian treebank is small and holds none. The last two
  forms, English names before a number and German prepositions, add nothing
  there, nor in 71 MB of English text (EWT, MASC and LitBank).
  The Nordic, Polish and Czech forms add 18 mentions in UD treebanks of 28
  languages and nothing in the English texts: Danish DDT 7, Swedish
  Talbanken 4, Norwegian Bokmål 4, Finnish FTB 2 and Slovenian SSJ 1
  (`ulica` is Slovenian too). All were read by hand, and each is an address.
  In the Polish and Czech PUD treebanks, 1,000 sentences each of news and
  Wikipedia, no rule for any kind reports anything. They hold next to no
  addresses or numbers of persons, so this shows that the rules add no false
  mention there, not how many they find.

`age` is low severity and `street-address` medium; both are suggested a
label rewrite and are masked keeping separators. Neither needs a label
(`LabelPolicy::None`); `age`, `aged`, `address`, `street address`,
`mailing address` and `home address`, and the word for an address in
Polish, Swedish, Danish, Norwegian, Finnish and Czech, are their label
phrases for the context window. In the mixed evaluation set, project-authored clinic
intake memos (`intake-memos.txt`) carry seven ages and six addresses
with near misses, and the two addresses in the MASC letters are gold:
`age` 7/0/0, `street-address` 8/0/1 (the missed one is `P0 Box 1163`,
written with a zero). The external partition was annotated before
these kinds existed: its five postal addresses (RFC author and registry
blocks and one example) and one age are counted and pinned but not
scored.

### Dates and amounts of money

`date` and `currency` take ids 41 and 42. Their scanners read the text
with the numeric crate's own scanners (docs/temporal.md, docs/money.md),
so a date or an amount is found exactly where `turbo:temporal` or
`turbo:money` would find it.

- `date` (new `Temporal` extractor, `TemporalPiiExtractor`,
  `turbo-pii:temporal`, in `Dates`; `analysis/pii/src/scan/date.rs`):
  the absolute mentions of the temporal scanner that name a day or a
  month (`2026-07-14`, `July 4, 1952`, `14th March 2025`,
  `August 2026`). A year alone and a quarter are not date elements HIPAA
  counts, and a relative expression (`3 weeks ago`) needs a reference
  date the scanner never takes, so none is a mention; nor is a
  calendar-invalid one (`2026-13-40`). The normalized form is the value
  in ISO 8601 (`1952-07-04`, `2026-08`).
- `currency` (new `Money` extractor, `MoneyPiiExtractor`,
  `turbo-pii:money`, in `Money`; `analysis/pii/src/scan/money.rs`): the
  mentions of the money scanner with its default symbol table, amounts
  read in US notation (`$1,250.00`, `EUR 40`, `-$3`, `40 euros`). A bare
  number is never money. The normalized form is the ISO 4217 code and
  the amount (`USD 1250.00`, `EUR 40`).

Both are low severity, suggested a label rewrite and masked keeping
separators (`****-**-**`). Neither needs a label; `date`, `date of
birth`, `dob` and `born`, and `amount`, `balance`, `salary` and
`payment`, are their label phrases for the context window. They are the
kinds the date rewrites act on.

A redaction policy over gRPC turns `Dates`, `Money` or `Places` on
itself: an enabled rule for `date`, `currency`, `state` or `county`
adds that pack's scanners to the `turbo-pii:pii` step, which otherwise
runs `AllStructured` (`RedactionPolicy::opted_in_packs`).

### States, counties and cities

`state`, `county` and `city` take ids 43, 44 and 45, in the opt-in
`Places` pack.

- `state` (new `UsState` extractor, `UsStatePiiExtractor`,
  `turbo-pii:us-state`; `analysis/pii/src/scan/state.rs`): the name of a
  state, the District of Columbia or an inhabited territory (`Illinois`,
  `New York`, `Puerto Rico`, `U.S. Virgin Islands`), as written or all in
  capitals, at word boundaries, single spaces between its words.
  `Washington, D.C.` and `Washington DC` are the District; with a word
  character joined to that suffix (`Washington DC_x`) the text names
  neither the District nor the state. `New York
  City` is a city and `Washington County` a county, so neither is a
  state; a county word that makes no county of the list leaves the state
  (`the Texas area`, `Illinois County`). A two-letter USPS code is also a common word (`IN`, `OR`, `ME`,
  `OK`), so it is a mention only in capitals and only directly after a
  state label (`State: OR`) or before a ZIP code that ends an address,
  by what comes before the code: a comma and horizontal blanks
  (`Springfield, IL 62704`), the start of a line when only blanks follow
  the ZIP code to the line's end or a clause's end (`IL 62704`,
  `\u{a0}IL 62704`, `IL 62704, USA`), or, when the ZIP code's
  three-digit prefix belongs to that state, a capitalized word and a
  bare comma (`Springfield,IL 62704`), brackets around the code and ZIP
  code (`(IL 62704)`), a colon label (`Address: IL 62704`), or a
  capitalized word and horizontal blanks (`Springfield IL 62704 is`,
  `Springfield  IL 62704`, `Springfield\tIL 62704`,
  `Saint Louis MO 63101`, `Reading PA 19601`). After a small word or
  with another state's prefix (`(see IN 12345)`, `(IN 12345)`,
  `Order: IN 12345`, `Order,IN 12345`, `Order IN 12345.`,
  `PART OR 90210`), or with a word after a line's code and number
  (`IN 12345 units`), the number is a count, not a state. The
  normalized form is the USPS code (`IL`).
- `county` (new `UsCounty` extractor, `UsCountyPiiExtractor`,
  `turbo-pii:us-county`; `analysis/pii/src/scan/county.rs`): a county or
  county equivalent of the Census Bureau's 2020 county list
  (`national_county2020.txt`, public domain, SHA-256
  `9f6e5f6eb6ac2f5e9a36d5fd01dec77991bddc75118f748a069441a4782970d6`),
  with its own last word: `County`, `Parish`, `Borough`, `Census Area`,
  `Municipality` or `Municipio` (`Cook County`, `Orleans Parish`,
  `Matanuska-Susitna Borough`, `Mayagüez Municipio`). Each word reads as
  the list writes it or in capitals, and the last also in small letters
  (`Cook county`); a right single quotation mark reads as an apostrophe.
  The independent cities (`Baltimore city`) are cities, not counties. A
  name shared by several states (`Washington County`) is one mention,
  normalized as the list spells it; a state named beside it (`Cook
  County, Illinois`) is a mention of its own.
  The 1,918 names are in `analysis/pii/src/tables/us_counties.txt`.
- `city` (new `City` extractor, `CityPiiExtractor`, `turbo-pii:city`;
  `analysis/pii/src/scan/city.rs`): a populated place of the bundled
  gazetteer (`turbo_geo::BundledGazetteer`, Natural Earth's 7,342
  populated places, public domain), matched by the gazetteer's own rule
  (case, accents and punctuation folded). Many city names are also
  common words or given names (`Mobile`, `Phoenix`, `Jackson`), so a name
  is a mention in one of two anchored settings, or bare under the rules
  further down:
  - directly before a comma, a space and a US state's or territory's
    name or USPS code, when the gazetteer holds a place of that name
    there (`Springfield, IL`, `Mobile, Alabama`, `San Juan, PR`; not
    `Mobile, IL`). The gazetteer files the territories under their own
    country codes, which are their USPS codes;
  - directly after a city label, as any place of that name when no state
    follows, or as a place of that state when a state follows (`City:
    Springfield, IL`, `City: Springfield IL 62704`, `City: Mobile
    Alabama`): `city of residence`, `place of birth`, `city of` and
    `town of` with or without a colon, and `birthplace`, `city/town`,
    `city` and `town` only with one (`City: Phoenix`, `the city of
    Mobile`), as `the city Council` names none. When a state follows
    (after `, ` by name or USPS code, or after a space by state name or
    by a capital USPS code before a ZIP code), the gazetteer must
    hold a place of that name in that state rather than falling back to
    any place of that name: across the 7,085 distinct canonical place
    names of `BundledGazetteer` and the 56 US states and territories
    (396,760 pairs), only 777 pairs are in-state matches and 395,983
    mismatched pairs (99.80%, or 40,719 of 41,496 pairs, 98.13%, across
    the 741 distinct US and territory city names, such as `City: Mobile,
    IL`, `City: Mobile Illinois` and `City: Mobile IL 62704`) are
    refused, at the cost of smaller US homonyms below Natural Earth's
    1:10m population floor under that state (`City: Dublin, OH`, `City:
    Rome, NY`, `City: Moscow, ID`, which match the foreign capital only
    when no conflicting US state follows). When no state follows, a
    known name that a space and another capitalized word follow is the
    start of a longer name (`City: San Foo`, `the city of Paris
    Hilton`), so it is no mention.

  - bare, in running prose with neither (`analysis/pii/src/scan/city_bare.rs`; `lunch in Rouen`, `the Boston
    area`, `a Pasadena native`, `SAN FRANCISCO --`), only where it is
    unlikely to be a word, a person or part of a longer name:
    - the gazetteer holds a place of that name with at least 100,000
      people (smaller places' names are more often words of other
      languages or surnames, and the Antarctic stations carry country
      names: `Ende`, `Nord`, `Australia`), and the normalized form is that
      place's name;
    - it is not a US state's name (`Virginia`, `New York`, which the
      state scanner reads), not a country's English name (`Luxembourg`,
      `Kuwait`, `Djibouti`), and a one-word name has four letters or more
      and is not in `analysis/geo/src/names/common_words.txt`: the
      266 one-word gazetteer names that are lower-case words in SCOWL's
      lists of sizes 10 to 50 or among the 1,000 most frequent first names
      or surnames of the US Census Bureau's 1990 name files (`Mobile`,
      `Reading`, `Price`, `Nice`, `Jackson`, `Florence`, `Austin`), which
      stay mentions only in the anchored settings;
    - no state follows it, so the anchored rule's refusals stand (`Mobile,
      IL`, `Paris, Alaska`);
    - no capitalized word follows it after a space, past a possessive
      `'s` (`The San Francisco Chronicle`, `Orleans Parish`, `Prince
      George's County`, `New York City`, `the Paris Hilton story`);
    - the word one space before it is not capitalized, or is one of a
      short list of words that start a sentence before a place (`In`,
      `The`, `From`, `Between`), and is not `of` after a capitalized word
      (`Harry Denton`, `Mr. Lincoln`, `University of Bristol`);
    - no verb of speech or address follows it after one space (`said`,
      `told`, `wrote` and a few more: `Madison said`, `Columbus wrote`),
      as a person's name does, unless one of the sentence-start words
      above stands before it (`people in Paris said so`, `a source in
      Boston told reporters`);
    - no person context stands around it (`analysis/pii/src/scan/city_person.rs`): a verb that takes a person
      as its object right before it (`met`, `asked`, `thanked`, `hired`,
      `invited` and a few more: `we met Madison`, `ask Columbus`), or
      after it `who` (`Salem, who`), a reflexive pronoun (`Madison
      herself`), `she` or `he` after a verb of thought or speech (`knew`,
      `thought`, `felt`, `hoped` and a few more: `Dayton knew she`), or a
      possessive before a kin or body noun (`Paris's mother`). The rules
      after the name give way to a sentence-start word before it, on the
      same line or the line before (`a donor in Columbus who`, `people
      in` / `Paris who`). A verb as ready to take a place (`visited`,
      `left`, `called`) is not one of them, and any other word between
      the name and the pronoun leaves it a place (`we left Atlanta then
      she moved`, `Boston where he lived`);
    - no word, path or address touches it (`Grand-Rouen`,
      `example.com/Rouen`, `Rouen.example.com`, `Rouen@example.com`,
      `#Rouen`). A possessive name ends before its `'s` (`San
      Francisco's`), and a hyphenated name is one name (`Winston-Salem`).

  The name has at most five words with single spaces between them, and
  each word starts with a capital where the gazetteer's name has one
  (`Rio de Janeiro`, `Coeur d'Alene`). The longest name wins, and the normalized form is the gazetteer's name
  (`Sao Paulo` for `São Paulo`). A city and the state after it are two
  mentions. The bare reading costs one probe of a table of the eligible
  names' first words per capitalized word, so prose with no city adds
  that probe and nothing else (`analysis/pii/examples/places_bench.rs`:
  on 256 KB of city-free prose, release build, both builds on one shared
  container, the Places pack took 2.5 ms before and 3.5 ms after; a
  comparison on the same machine and text, not a timing claim).

A place name starts and ends where no letter, digit, combining mark or
`_` touches it (`text::name_char`, `on_name_start`, `on_name_end`), at
both ends of a state name, a county name, a city name and a USPS code. So
`x_Illinois`, `Illinois_x`, `e` + U+0301 + `Illinois`, `Cook County_x`
and `Washington_County` hold no place, while `Illinois-based` and
`(Cook County)` do. The other scanners keep the shared letter-or-digit
rule (`on_word_start`, `on_end`), so their spans and pack snapshots stay
those of the port.

A county name is compared in Unicode normalization form C, as the
Census list is written. A decomposed spelling (`Doña Ana County` with
`n` + U+0303, `Mayagüez Municipio` with `u` + U+0308) is the same
county: its mention keeps the source's bytes and its value is the
list's spelling. A candidate that is ASCII or already NFC is compared in
place, with no copy. Every state name is ASCII, so the state scanner
needs no folding.

Both are low severity, suggested a label rewrite and masked keeping
spaces (`**** ******`). Neither needs a label; `state`, `state of
residence`, `county` and `county of residence` are their label phrases.
HIPAA Safe Harbor removes every geographic subdivision smaller than a
state, so `county` is an identifier and `state` is not; the state kind
is there for policies that want the whole place gone.

Scored on its own (`places_eval.rs`, gold in
`analysis/pii/tests/data/human-eval/labels-places.tsv`), the `Places`
pack over the ten documents of the human-written set and a
project-authored memo of places and near misses (`places-memos.txt`):

| Kind | Source | TP | FP | FN | Precision | Recall |
|---|---|---:|---:|---:|---:|---:|
| `state` | third-party MASC (`29`) + project-authored (`11`) | 40 | 0 | 0 | 1.000 | 1.000 |
| `county` | project-authored (`places-memos.txt`) | 9 | 0 | 0 | 1.000 | 1.000 |
| `city` | third-party MASC (`24`) + project-authored (`12`) | 35 | 0 | 1 | 1.000 | 0.972 |

The MASC documents name no county, so the county figures are only those
of the memo written for it. The `city` gold marks every reference to a
city, bare names in running prose included (`in Rouen`, `the Boston
area`). Before the bare reading the anchored settings found 9
and missed 27, every miss a bare name; the one miss left is `New York
City`, which the gazetteer does not hold, so `New York` before `City` is
part of a longer name. The bare rules were written against this set, so
its figures are not held-out ones; a sweep over the other English test
texts of the workspace (Wikipedia identifier articles, the PII inputs,
the name finder corpora) found the bare names there to be places, apart
from country names, which the country rule then removed, and names after
`University of` or `Bank of`, which the `of` rule removed.

A second project-authored memo (`places-person-names.txt`, gold in
`labels-places-person.tsv`, scored by `places_eval.rs`) holds people who
share a city's name with no Census-list entry (`Madison`, `Paris`,
`Dayton`, `Salem`, `Columbus`) beside city uses of the same names. Before
the person rules the Places pack read 12 of the people as cities
(10 TP, 12 FP, 0 FN); with them it reads none (10 TP, 0 FP, 0 FN). The
rules were written against that memo, so these are not held-out figures.
The rules read the word before the name once for every rule that looks at
it, and test a word's first letter and length before its spelling. On
`places_bench.rs -- 256 100` (256 KB with city names, release builds, one
shared container, 11 interleaved pairs against the commit before them)
the pack took a median 3.25 ms before and 3.22 ms after, with 2 of 11
pairs slower, and it ran 64.8 million instructions a round after against
65.3 million before (valgrind). City-free prose (`-- 256 20 plain`) took
2.7 to 2.8 ms both ways. These compare runs on the same machine and text
and are not timing claims.

With rules alone, the bare reading still tags a person who shares a
city's name when no rule above sees person context: a name alone as a
subject before a verb that takes no pronoun one word on (`Paris won the
race`), or after a verb the rules leave out (`we saw Madison`). With the
trained PII token head loaded and the Places pack as its rules
(`PiiTagger::with_rules`, or `resolve_model_with_rules` with the head's
candidates), a bare city name inside a `first-name` or `last-name` span
the head admits (at or above the score threshold) is the person's
(`analysis/pii/src/nemotron/person_city.rs`): the person candidate
stands; the Places city retains an unscored audit row marked
`rule-precedence` but is not a mention. A name before a state or
after a city label (`Columbus, Ohio`, `City: Columbus`) stays a city
whatever the head says, and so does a city another scanner finds on the
same span. On the person-name memo the rules alone score `13` true, `5`
false and `0` missed cities; with person spans on every person use, `13`,
`0` and `0` (`places_eval.rs`).

One exception is an eligible Places city at the start of the text with
an attached residence clause, such as `Boston where he lived` or
`Paris is where she grew up`. It stays a city over an exact-span person
candidate, which retains its model score and a `rule-precedence` audit
row. A wider person span still takes precedence. The exception does not
apply if the caller allowlist excludes the city by its canonical spelling
alone or by a City-scoped match on its surface text. A global surface-text
match also allows the person candidate on that span.

The head also tags cities of its own, and the person rules above decide
those too: a `city` candidate of the head on a name with a
person verb before it (at a sentence's start as well, `Ask Dayton`), or
a verb of speech or a person word after it and no sentence-start word
before it, is rejected with `rule-precedence` and keeps its row in the
candidates layer, though no rule mention overlaps it. A head city before
a state or after a city label stays, as does one with no person word
around it, and with no city scanner among the rules the head's cities
are left alone. The trained head at threshold `0.50` gave a person span
to `Madison` alone on the memo and a city span to the other names, which
read `13` true, `12` false and `0` missed before this rule. With the
head's spans stood in for (`places_eval.rs`: `first-name` on each person
use of `Madison`, `city` on every use of the other four names) the memo
scores `13`, `4` and `0`: the four left are the names standing alone
that the head gives no person span (`Paris won the race`, `Columbus
drove home`, `called Salem`, `Dayton answered`), which only better
person recall of the head settles. The run with the head itself is
gated (`analysis/tagger/tests/pii_places_person.rs`).

Three cheaper ways to settle those names were measured with the trained
head on 2026-11-17 and turned down, so the gap stays a training
question:

- A person reading under the head's `city` label. The share of
  probability the head gives `first-name` and `last-name` on a word it
  labels `city` is `0.01` to `0.12` on the four people standing alone and
  up to `0.14` on city uses (`flew from Madison`, `went to Paris`), so no
  lower bar for a person reading tells them apart.
- The head's `city` probability. The four people read `0.72`, `0.76`,
  `0.81` and `0.95`; city uses start at `0.81`.
- The text's own person uses of the name (`Paris's mother` earlier, so
  `Paris won the race` is the person), kept to names with no place word
  before them and a `city` under `0.85`. On the first memo that left `13`
  true, `1` false and `0` missed. On a second memo written before the
  head was run on it (`places-person-names-2.txt`, gold in
  `labels-places-person-2.tsv`) it removed none of the `5` false cities
  and lost a city use (`We watched Raleigh from the hill` at `0.72`,
  while the person in `and Raleigh locked up` read `0.86`), so the bar
  was fitted to the first memo and the rule was not kept. Without the
  bar the rule would give up `2` of `13` and `3` of `8` city uses by
  its own conditions, each a city with no place word before it (`Salem
  is where the old office was`).

The held-out memo stays as a check: the rules alone read `8` true, `5`
false and `0` missed cities on it (`places_eval.rs`), and the gated test
prints every scored candidate of the head on both memos. On single
sentences the head also gave a `first-name` span to cities in subject
position (`Paris is lovely in the spring` at `0.95`, `Milan has two
football clubs` at `0.60`), which takes the rules' bare city away by
the person-span rule above.

What was kept instead:

- Both readings. Where the head's first reading of a name is `city` and
  `first-name` or `last-name` has at least `0.05` of the probability, or
  the other way round, the tagger gives the second reading as a
  candidate of its own on the same span with its own score
  (`SECOND_READING_MIN`, `turbo:pii-candidates`; no message changed). A
  policy or a reviewer sees `first-name 0.56` beside `city 0.40` and
  can choose. The second reading is given only below the first one's
  score, so a score threshold between the two keeps the likelier as the
  mention and the other as a candidate rejected by the threshold; with
  no threshold every candidate of the head is a mention, and such a
  name carries both kinds on one span. A person candidate under a
  likelier `city` on the same span is no person span for the person-span
  rule. The tagger's configuration hash holds the second reading and
  its bar, so layers cached before it are computed again.
- A refitted head. The training mix `nemotron-pii-names` adds `6,000`
  generated documents to `Nemotron-PII`
  (`trainer/recipes/src/nemotron_pii/shared_names.rs`): names a
  person and a city share, as a person and as a city in the same
  document, at a sentence's start and inside it, with and without a
  preposition. Training, development and a frozen holdout share no name
  and no name template: the holdout has pinned lists of its own (`15`
  shared names, `4` given names, `4` cities, `14` templates), and
  training and development are cut from the rest by a hash of each
  entry. The holdout is checked in as `shared-names-holdout`
  (`analysis/pii/tests/data/human-eval`); a score on it measures those
  `23` names and `14` templates only, and it judges version 3 and
  later, not the version 2 candidate below, which trained on the lists
  before the split. None of the memos' names or
  sentences is used, and no name of the single sentences of
  `pii_shared_name_sentences`. The mix of the candidate below has `48`
  shared names, `13` of them names of those sentences, so its
  single-sentence results are not held out. The candidate `turbo-en-nemotron-pii-modernbert-base-2` (not released;
  receipts in `trainer/recipes/records/nemotron-pii-names-2398`) read,
  against the released head:

  | | released head | refitted head |
  |---|---|---|
  | `Nemotron-PII` test span F1 | `0.6096` | `0.6185` |
  | first memo (true, false, missed) | `13`, `4`, `0` | `13`, `4`, `0` |
  | second memo | `8`, `5`, `0` | `8`, `3`, `0` |
  | third memo (rules alone `8`, `6`, `0`) | not run | `7`, `4`, `1` |
  | `22` single sentences on a city | `4` | `19` |
  | `20` single sentences on a person | `10` | `9` |

  The refit reads cities in subject position and some of the
  people standing alone on names it never saw (`Milan kept score`,
  `Kingston` on the second memo). It does not move the four people of
  the first memo, which it still reads as `city` at `0.89` to `0.99`:
  a head fitted on a frozen encoder follows what the encoder gives for
  the name. The one city use it loses on the third memo (`back from
  Vienna`) it reads as `first-name` at `0.56` with `city` at `0.40`
  beside it. A first refit without the same name in both roles per
  document lost three city uses after `from` and `to` and was dropped.

The real-head gate for cities in subject position loads both measured bundles by manifest
digest. Set `TURBO_NEMOTRON_PII_BUNDLE` to the catalog head (version 1)
and `TURBO_NEMOTRON_PII_REFIT_BUNDLE` to the refitted candidate (version
2), then run:

```sh
cargo test --locked -p turbo-tagger --test pii_shared_name_sentences single_sentences -- --ignored --nocapture
```

The gate checks the head alone and the head with Places. With Places,
the refit must keep at least seven of the eight city subjects in its set
and beat the catalog bundle on those eight, not just on the larger
22-sentence set. Neither false nor missed cities may increase on either
of the first two person memos. The 20 standalone **person** sentences are
a different control: the catalog head gets 10 and the refit gets 9. A
passing gate records that tradeoff; it does not promote the refit.

A new candidate head is checked against the catalog head by
`candidate_checks` in the same file. Set `TURBO_NEMOTRON_PII_BUNDLE` to
the catalog head, `TURBO_NEMOTRON_PII_CANDIDATE_BUNDLE` to the
candidate, `TURBO_NEMOTRON_PII_CANDIDATE_CALIBRATION` to its
`calibration.json` (which must be a development-split calibration; its
temperature is used) and `TURBO_NEMOTRON_PII_CANDIDATE_RECEIPT` to its
`Nemotron-PII` test-split receipt, then run:

```sh
cargo test --locked -p turbo-tagger --test pii_shared_name_sentences candidate_checks -- --ignored --nocapture
```

It prints each failed check and fails if there is one. The candidate
must, against the catalog head at its own temperature:

- read at least as many of the 20 person sentences, head alone and with
  Places;
- read at least `7` of the `8` reported city subjects and `20` of the
  `22` city sentences with Places;
- have no more false and no more missed cities with Places on each of
  the three person-name memos;
- reach at least the catalog's F1 with Places for `city` and
  `first-name` on the frozen `shared-names-holdout`, a `last-name`
  answer on a person counted as a person (as the person sentences
  and memos count it, since `Nemotron-PII` marks names such as
  `Nelson` as last names more often than first names); the strict
  score, by exact kind, is printed beside it for each head;
- reach at least the catalog's `Nemotron-PII` test F1 for `city`,
  `company_name`, `first_name` and `last_name`, the catalog's from
  `trainer/recipes/records/nemotron-pii-1888/head.json`.

The bars are the catalog's own measured results, not tuned thresholds;
the version 2 refit fails six of them.

Without the head, a policy that needs
higher precision on person-heavy text can leave `city` out and keep
`state` and `county`.

## Custom extractors and scanner rules

- Offsets are UTF-8 bytes on character boundaries.
- Masks preserve the UTF-8 byte length of the input (above).
- Caller-defined extractors implement `CustomExtractor` (with optional
  `config_hash` for stateful settings, or pass a scan function to
  `Scanner::custom_fn` / `PiiDetector::with_custom_fn`) and emit
  mentions of a `PiiKind::Custom(CustomKindId)` with their evidence
  facts (`PiiEvidence::Shape`, `PiiEvidence::Checksum`,
  `PiiEvidence::Rule`) and an optional `PiiScore` through `PiiSink`
  (`PiiSink::model` names the detector and version every mention carries;
  `try_add_candidate` takes a score). The sink refuses an empty fact list
  and the detector-owned `Label` and `DenyHit` facts
  (`SinkError::ForeignEvidence`), and a score it cannot hold
  (`analysis/pii/tests/custom_extractors.rs`). A custom kind indexes the
  `CustomKinds` table the detector is given with
  `PiiDetector::with_custom_kinds`; every `Pii` layer carries its own
  table, so there is no process-wide state. Custom kinds order after
  built-in kinds on an exact span tie, then by table index. A custom
  kind name must be 1 to 64 UTF-8 bytes (`CustomKinds::MAX_NAME_BYTES`)
  and not a built-in name; a table holds up to 256 names
  (`CustomKinds::MAX`), checked when the table is built. A kind outside
  the table is refused (`KindError`) by the detector builder,
  `PiiSink`, `Pii::check`, export, import and every rewrite. Caller kinds flow
  through `mask_all`, `mask_by_kind`, `MaskedView` (with
  `MaskedView::with` overrides), `Pseudonymizer`, `HmacTokenizer`,
  `PiiAuditReport` and binary graph export/import.
- By default, `PiiDetector` drops a mention whose span lies strictly
  inside a longer mention, so trailing groups of a grouped IBAN are not
  also reported as a phone or card and ten digits inside an
  international phone number are not also reported as an NHS number.
  `PiiDetector::keeping_nested` retains strictly nested mentions. A longer
  mention of the second rule pass drops none of the first and no person's
  number (`CPR-070761-4285-Østergade 12`).

## Allow and deny lists

`AllowList` and `DenyList` (`analysis/pii/src/lists/`, tested in
`analysis/pii/tests/allow_deny.rs`) let a caller suppress known non-PII
values or flag domain-specific terms without writing a custom byte scanner:

- **Allow list (`AllowList`)**: applied after detection and nesting
  resolution. A mention whose covered text (`&text[start..end]`) or
  normalized form (`mention.normalized`) matches an active allow rule is
  dropped. A `first-name` or `last-name` candidate strictly inside a span
  an allow rule dropped is part of that allowed name (`Paulo` in an
  allowed `São Paulo`), so it is dropped too, as
  `AllowedByRule { scope: AllowScope::Enclosing, rule: AllowRule::Owner(row) }`:
  `row` is the earlier candidate of the same layer, allowed under the
  `Global` or `Kind` scope, whose rule it was, and that row's rule names
  the term or pattern. A candidate of any other kind inside it, or a name
  crossing its edge, is decided on its own. When nested mentions are kept
  (`keeping_nested`), no candidate is dropped for lying inside an allowed
  span; a model name inside a rule's own mention is still refused by rule
  precedence (`RejectedByRule { RulePrecedence }`) before the allow lists
  are read, as it is without one.
  - Scope is either global (`PiiDetector::with_allow_list`,
    `allow_term`, `allow_terms`, `allow_file`, `allow_pattern`,
    `allow_shape`, `allow_glob`) or scoped to a single `PiiKind`
    (`PiiDetector::with_kind_allow_list`, `allow_kind_term`,
    `allow_kind_terms`, `allow_kind_file`, `allow_kind_pattern`,
    `allow_kind_shape`, `allow_kind_glob`), leaving mentions of other
    kinds on the same or other spans untouched.
  - Terms and patterns compare case-sensitively (`Case::Sensitive`) by
    default, or case-insensitively (`Case::Insensitive`, via
    `AllowList::case_insensitive` / `AllowList::with_case` /
    `Pattern::case_insensitive`) using `turbo-unicode`'s per-scalar
    lowercase mapping. Duplicate terms and patterns are deduplicated on
    insertion and when changing case mode.
- **Regex-free pattern language (`Pattern`, `PatternKind`)**: patterns
  match a whole candidate value from start to end using a deterministic,
  non-backtracking two-pointer wildcard pass with no regular expressions:
  - `Pattern::shape(spec)` (`PatternKind::Shape`):
    - `d`: any ASCII decimal digit (`0..=9`)
    - `a`: any ASCII letter (`A..=Z`, `a..=z`)
    - `w`: any ASCII letter or digit (`A..=Z`, `a..=z`, `0..=9`)
    - `?`: any single Unicode scalar (`char`)
    - `*`: any sequence of zero or more characters
    - `\x`: literal character `x` (such as `\d`, `\a`, `\w`, `\?`, `\*`, `\\`)
    - any other character (including uppercase letters `A..=Z`, digits,
      and punctuation such as `-`, ` `, `@`, `.`): literal match
  - `Pattern::glob(spec)` (`PatternKind::Glob`):
    - `*`: any sequence of zero or more characters
    - `?`: any single Unicode scalar (`char`)
    - `\x`: literal character `x` (such as `\*`, `\?`, `\\`)
    - any other character (including `d`, `a`, `w`): literal match
- **Deny list (`DenyList`)**: terms that are always reported under a
  custom kind of the detector's table (`DenyList::new`,
  `DenyList::from_terms`, `DenyList::from_file`, attached via
  `PiiDetector::with_deny_list`) under the detector `turbo-pii:deny-list`
  with a `PiiEvidence::DenyHit { list, term }` fact naming the list's
  registration index and the term's index in it.
  - Exact terms are matched with `turbo-glossary`'s Aho-Corasick
    `TextMatcher` (`Case::Sensitive` or `Case::Insensitive`) at word
    boundaries (`text::on_word_start` and `text::on_end`), with overlaps
    resolved leftmost-longest by `turbo_glossary::select`. Duplicate terms
    are deduplicated on insertion and when changing case mode.
  - Optional fuzzy matching (`DenyList::with_max_edits`) admits word-token
    candidates within `0`, `1`, or `2` Levenshtein edits (insertions,
    deletions, or substitutions of one Unicode scalar). Edit distances
    above `2` are refused (`ListError::InvalidEditDistance`). To prevent
    short terms from matching arbitrary short words, a term word must have
    at least `2 * k + 2` characters to allow `k >= 1` edits (`>= 4`
    characters for `1` edit, `>= 6` characters for `2` edits; words
    shorter than `4` characters only match at `0` edits).
    Fuzzy terms are indexed by their first word (`analysis/pii/src/lists/fuzzy.rs`): a
    first word of up to 24 characters by the hashes of every string left
    after deleting up to its edit budget of characters, a longer one by
    length, so a text word is only checked against terms that share one of
    its own deletion hashes. Two words within `k` edits always share one,
    so the index never drops a match.
    `cargo run --release -p turbo-pii --example fuzzy_deny_bench` times the
    fuzzy scan against the exact scan.
  - `DenyList::capitalised_only` (`with_capitalised_only`,
    `capitalized_only`) requires a candidate in the text to start with an
    uppercase or titlecase letter (`Lu` or `Lt`), preventing fuzzy matches
    against common lowercase words.
- **File loading**: `AllowList::from_file`, `AllowList::with_file`,
  `AllowList::with_shapes_file`, `AllowList::with_globs_file`,
  `DenyList::from_file`, and `DenyList::with_file` read caller-supplied
  UTF-8 files one entry per line, stripping an optional UTF-8 BOM and
  ignoring blank lines and lines starting with `#`. Lists are loaded only
  from caller paths and are never bundled.
- **Configuration hash and audit reporting**:
  - `PiiDetector::config_hash` folds all global allow rules, per-kind
    allow rules, and deny lists (target kinds, terms, pattern syntax and
    tokens, case mode, max edit distance, and `capitalised_only`).
  - `PiiAuditReport` (`KindReport::suppressed`,
    `PiiAuditReport::total_suppressed`, `PiiAuditReport::suppressed`,
    `PiiAuditReport::with_suppressed`, `PiiDetector::audit`,
    `PiiDetector::detect_and_audit`) counts suppressed mentions by
    `PiiKind` without ever storing, tokenizing, or displaying the
    suppressed values (`analysis/pii/tests/rewrite_audit.rs`).

Scanner edge-case rules:

- Four numbers with dots are no `ipv4` when the text calls them a version
  or a part of a document: a word such as `version`, `firmware`, `section`,
  `Abschnitt` or `§` stands right before them (`Version 0.9.5.1`,
  `versions 1.2.3.4 and 1.2.3.5`), or they start a line below the heading
  one level up (`2.3.2.1. Changes` after `2.3.2. The Series`). An IP label
  in the word window (`IP version 1.2.3.4`) keeps them.
- The IPv6 filter refuses an address with fewer than two groups written,
  or with no group of three digits or more unless all eight are written,
  so `::1`, `::` and `a:b:c` are not found. This keeps times and C++
  namespaces out, by design.
- The TLD check of an e-mail domain folds ASCII case only.
- An Ethereum address in one case (all lower or all upper) has no EIP-55
  checksum to check, as the EIP says, and is reported with the format
  confidence. Its normalized form is the EIP-55 case.
- Phone prefixes are tried longest first, and a shorter prefix that fits
  a national length is reported when the whole does not.
- Ten digits grouped `ddd ddd dddd` on the same span that pass the NHS
  mod 11 check are both an NHS number and a phone number in the wide
  pack, when no word near them says which (see "Phones, cards and IMEIs of
  the same length").

## Fixtures

Every fixture is synthetic. Where a test or corpus fixture would otherwise
hold a value that could be real, it uses documented test values or
synthetic specimens:

- The P2PKH (`1...`) Bitcoin addresses of the test corpora
  (`analysis/pii/tests/data/golden-true-positives.tsv`,
  `analysis/pii/tests/data/golden-false-positives.txt`) and of the crypto
  tests are made up: a version byte over a hash of a fixed string, with
  its base58check checksum.
- Public DNS resolver addresses are replaced by documentation ranges
  (`192.0.2.0/24`, `2001:db8::/32`) or made up addresses, and real host
  names by `example.com`.
- An SSN known to have been published in an advertisement is left out.

## Snapshot tests

The snapshots are reviewed outputs of this crate, checked in next to its
tests. No other implementation produces or checks them.

- Inputs: `analysis/pii/tests/inputs/`, 80 texts written for the packs
  with only documented test values, example ranges and made up values.
- Detection snapshots: `analysis/pii/tests/snapshots/<pack>/<id>.tsv`,
  one directory per pack (`payment`, `contact`, `network`, `secrets`,
  `crypto`, `us-identity`, `eu-identity`, `br-identity`, `ca-identity`,
  `device`, `logistics`, `web`, `all-structured`), one row per `turbo:pii` mention with its `start`
  and `end` (UTF-8 byte offsets), kind and TSV-escaped normalized form.
- Rewrite snapshots: `analysis/pii/tests/rewrite_snapshots/<pack>/<id>.txt`,
  what `MaskedView`, `mask_all`, `Pseudonymizer`, `HmacTokenizer` and
  `PiiAuditReport` make of the pack's mentions under a fixed test key:
  the masked text, the text with every mention masked, both rewrites (or
  `OVERLAP` when both refuse overlapping mentions), their labels with the
  spans they replaced, and the audit report.

`analysis/pii/tests/goldens.rs` runs every pack with
`PiiDetector::keeping_nested` over the inputs, checks each layer with
`Layer::check`, that spans are in bounds and that kind names parse back,
and compares the rows with the detection snapshots.
`analysis/pii/tests/rewrite_goldens.rs` does the same for the rewrites,
and also checks that every rewrite label maps back to a source mention
and that both rewrites refuse the same overlaps. A missing snapshot fails
the test. After a reviewed change in behaviour, rewrite them with

```
TURBO_BLESS=1 cargo test -p turbo-pii --test goldens --test rewrite_goldens
```

The fuzz catalog (`analysis/fuzz/src/runs/catalog.rs`) runs every pack
natively over generated texts.

## Precision and recall

`analysis/pii/tests/precision_recall.rs` measures the widest pack
(`Pack::AllStructured`) on two sets: a synthetic set built to exercise
the scanners' rules, and a mixed evaluation set providing partial
human-written-text evidence in
`analysis/pii/tests/data/human-eval/` (`analysis/pii/tests/data/human-eval/README.md`).
A found mention is true when a label has its span and kind; every other
found mention is false. `PII_SHOW_FALSE=1` lists the false mentions.

### Synthetic set

`precision_and_recall_on_the_synthetic_set` runs on a labelled set made
from a fixed seed (40 values of every kind built to pass their checks,
each in a sentence, and near misses of the checksummed kinds with no
label) together with the checked-in true and false positive corpora
(`analysis/pii/tests/data/golden-true-positives.tsv` and
`analysis/pii/tests/data/golden-false-positives.txt`):
1917 texts, 1080 labels made in the test.

| | true | false | missed | precision | recall |
|---|---|---|---|---|---|
| all kinds | 1102 | 3 | 0 | 0.997 | 1.000 |
| `phone` | 81 | 0 | 0 | 1.000 | 1.000 |
| `url` | 0 | 3 | 0 | 0.000 | N/A |
| every other kind | 1021 | 0 | 0 | 1.000 | 1.000 |

The three false mentions are the web addresses with a port in the false
positive corpus (`https://example.com:8443/path` and two like it), which
that corpus holds for their ports and gives no label. Phones and cards
nested inside grouped IBANs and NHS numbers nested inside US phone
numbers are dropped by default.
The set is made to pass the checks the scanners make, so recall on it
says the scanners find what they are built to find, not how they do on
text written by people.

### Mixed evaluation set (third-party MASC, adapted specifications, and project-authored memos)

`precision_and_recall_on_human_written_text` scores the same pack on a
mixed set of 10 documents (`49,093` UTF-8 bytes, `147` gold
mentions across 30 of the 54 built-in kinds in
`analysis/pii/tests/data/human-eval/labels.tsv`; licences and SHA-256
digests in `analysis/pii/tests/data/human-eval/README.md` and
`docs/licences.md`). On its own, this mixed set is partial; the external partition below completes its licensed
human-written-text requirement per kind. In the mixed set, `phone`,
`us-zip` and `street-address` have gold in unedited third-party prose
(`masc-*.escaped`), `btc-address`
and `eth-address` are evaluated on project-adapted specification summaries
embedding the canonical BIP-173/350 and ERC-55 test vectors, and the
other kinds are evaluated on project-authored memos (web addresses are
gold in every document that has one):

- Five third-party documents from MASC 3.0.0 (`34,969` bytes, CC BY 3.0
  US, `21` gold spans: `12` `phone` with `10` true, `0` false, `2` missed,
  precision `1.000`, recall `0.833`, `7` `us-zip`, all found, and `2`
  `street-address`, one found): three corporate and non-profit
  solicitation letters (`masc-att2.escaped`, `masc-hsus4.escaped`,
  `masc-united1.escaped`), one New York Times News Service travel
  dispatch (`masc-nyt6.escaped`), and one Legal Services Corporation
  protocol full of CFR, statutory and federal case citations
  (`masc-lsc-access.escaped`, `0` gold spans).
- Two project-adapted specification summaries (`4,360` bytes, Apache-2.0
  prose, `18` gold spans) embedding the canonical published checksum test
  vectors from ERC-55 (`analysis/pii/tests/data/human-eval/eip-55.txt`,
  `10` `eth-address` spans, CC0-1.0) and BIP-173 / BIP-350
  (`analysis/pii/tests/data/human-eval/bip-173-350.txt`, `8`
  `btc-address` spans, BSD-2-Clause), plus invalid mixed-case and
  Bech32/Bech32m near misses and the detector's all-zero burn-address
  exclusion.
- Project-authored incident, treasury, network, payroll/tax, clinical
  and mobile fleet memos (`analysis/pii/tests/data/human-eval/operational-memos.txt`,
  `6,072` bytes, Apache-2.0, `57` gold spans: `3` `phone` spans and every
  gold mention of 17 other kinds) written with documentation,
  test, and synthetic checksum-valid specimen identifiers (RFC 2606,
  RFC 5737, RFC 3849, RFC 7042, RFC 7519, AWS documentation example keys,
  ISO 13616 / Bundesbank specimen IBANs, Federal Reserve routing numbers,
  NHS test numbers, ISO 7064 test Steuer-IDs, SIN `046 454 286`, and
  Luhn-valid test IMEIs), paired with mistyped check digits, order and
  invoice numbers, timestamps, software versions and statutory citations.
- Project-authored fleet, shipping and vendor memos
  (`analysis/pii/tests/data/human-eval/us-identifiers-memos.txt`, `2,635`
  bytes, Apache-2.0, `31` gold spans: `vin`, `tracking-number`, `us-ein`,
  `url`, `passport-number`, `us-drivers-licence`, `us-zip`, `phone` and
  `phone-extension`) with check-digit-valid VINs, the UPS sample number,
  checksum-valid parcel numbers and documentation domains, next to
  near misses; the six web addresses already in the other documents
  are `url` gold as well, and the seven ZIP codes in the MASC letters
  are `us-zip` gold.
- Project-authored clinic intake memos
  (`analysis/pii/tests/data/human-eval/intake-memos.txt`, `1,057` bytes,
  Apache-2.0, `14` gold spans: `7` `age` and `7` `street-address`) with
  made up ages, street addresses and post office boxes, next to near
  misses (`page 34`, `11 years ago`, `aged 3 months`, `Table 4 Summary`,
  `the 5th Avenue satellite`, `Route 9`).

| Kind | Source partition | true | false | missed | precision | recall |
|---|---|---:|---:|---:|---:|---:|
| `jwt` | project-authored (`operational-memos.txt`) | 3 | 0 | 0 | 1.000 | 1.000 |
| `aws-access-key` | project-authored (`operational-memos.txt`) | 2 | 0 | 0 | 1.000 | 1.000 |
| `github-token` | project-authored (`operational-memos.txt`) | 3 | 0 | 0 | 1.000 | 1.000 |
| `url-credential` | project-authored (`operational-memos.txt`) | 2 | 0 | 0 | 1.000 | 1.000 |
| `email` | project-authored (`operational-memos.txt`) | 3 | 2 | 0 | 0.600 | 1.000 |
| `iban` | project-authored (`operational-memos.txt`) | 4 | 0 | 0 | 1.000 | 1.000 |
| `imei` | project-authored (`operational-memos.txt`) | 4 | 0 | 1 | 1.000 | 0.800 |
| `card` | project-authored (`operational-memos.txt`) | 4 | 0 | 0 | 1.000 | 1.000 |
| `btc-address` | adapted spec (`bip-173-350.txt`, BSD-2-Clause vectors) | 8 | 0 | 0 | 1.000 | 1.000 |
| `eth-address` | adapted spec (`eip-55.txt`, CC0-1.0 vectors) | 10 | 0 | 0 | 1.000 | 1.000 |
| `mac` | project-authored (`operational-memos.txt`) | 3 | 0 | 0 | 1.000 | 1.000 |
| `ipv6` | project-authored (`operational-memos.txt`) | 3 | 0 | 0 | 1.000 | 1.000 |
| `ipv4` | project-authored (`operational-memos.txt`) | 3 | 0 | 0 | 1.000 | 1.000 |
| `us-ssn` | project-authored (`operational-memos.txt`) | 3 | 0 | 0 | 1.000 | 1.000 |
| `us-itin` | project-authored (`operational-memos.txt`) | 3 | 0 | 0 | 1.000 | 1.000 |
| `uk-nhs` | project-authored (`operational-memos.txt`) | 3 | 0 | 0 | 1.000 | 1.000 |
| `de-steuer-id` | project-authored (`operational-memos.txt`) | 3 | 0 | 0 | 1.000 | 1.000 |
| `ca-sin` | project-authored (`operational-memos.txt`) | 3 | 0 | 1 | 1.000 | 0.750 |
| `aba-routing` | project-authored (`operational-memos.txt`) | 3 | 0 | 0 | 1.000 | 1.000 |
| `phone` (MASC only) | third-party human-written (`masc-*.escaped`, CC BY 3.0 US) | 10 | 0 | 2 | 1.000 | 0.833 |
| `vin` | project-authored (`us-identifiers-memos.txt`) | 4 | 0 | 0 | 1.000 | 1.000 |
| `tracking-number` | project-authored (`us-identifiers-memos.txt`) | 9 | 0 | 0 | 1.000 | 1.000 |
| `us-ein` | project-authored (`us-identifiers-memos.txt`) | 3 | 0 | 0 | 1.000 | 1.000 |
| `url` | project-authored (`us-identifiers-memos.txt`, `4`) + existing documents (`6`) | 10 | 0 | 0 | 1.000 | 1.000 |
| `passport-number` | project-authored (`us-identifiers-memos.txt`) | 2 | 0 | 0 | 1.000 | 1.000 |
| `us-drivers-licence` | project-authored (`us-identifiers-memos.txt`) | 2 | 0 | 0 | 1.000 | 1.000 |
| `us-zip` | third-party MASC (`7`) + project-authored (`3`) | 10 | 0 | 0 | 1.000 | 1.000 |
| `phone-extension` | project-authored (`us-identifiers-memos.txt`) | 2 | 0 | 0 | 1.000 | 1.000 |
| `age` | project-authored (`intake-memos.txt`) | 7 | 0 | 0 | 1.000 | 1.000 |
| `street-address` | third-party MASC (`2`) + project-authored (`7`) | 8 | 0 | 1 | 1.000 | 0.889 |
| `phone` (all) | third-party MASC (`12`) + project-authored (`3` + `2`) | 15 | 0 | 2 | 1.000 | 0.882 |
| **all kinds** | **mixed (`21` MASC + `18` adapted spec + `57` operational memos + `31` US identifier memos + `14` intake memos + `6` url in existing documents)** | **142** | **2** | **5** | **0.986** | **0.966** |

### External prose partition (whole third-party documents)

A separately scored partition of twenty-three whole third-party documents
(`496,469` bytes, `491` gold mentions,
`precision_and_recall_on_external_prose`, gold in
`analysis/pii/tests/data/human-eval/labels-external.tsv`, provenance in
that directory's `README.md`): RFC 7519, RFC 5737, RFC 3849 and RFC 7042
as retrieved from the RFC Editor (publication-era BCP 78 notices), nine Wikipedia
articles as wikitext at pinned revisions (CC BY-SA 4.0): "International
Bank Account Number", "Social Security number", "Social insurance
number", "NHS number", "International Mobile Equipment Identity",
"Routing transit number", "Individual Taxpayer Identification
Number", "Steuerliche Identifikationsnummer" and "Payment card
number" (the ITIN and Steuer-ID articles carry no gold themselves
and measure precision on identifier-dense prose; their positive
specimens are in the validator READMEs below, as `card` positives
are in the Test Payment Cards list), the BIP-173
and BIP-350 specification texts (BSD-2-Clause) with ERC-55
(CC0-1.0) at pinned source commits, the Everything curl URL
authentication chapter (CC BY 4.0), two AWS documentation
chapters (CC BY-SA 4.0) at pinned awsdocs commits, and the GitHub
Docs REST data file for the credentials-revoke endpoint (CC BY 4.0),
the Test Payment Cards gateway list (CC BY-SA 4.0), and the Uphold
`itin-validator` and Kontist `validate-steuerid` READMEs (both MIT)
at pinned commits.
These rows never pool with the mixed set above.

| Kind | Source partition | true | false | missed | precision | recall |
|---|---|---:|---:|---:|---:|---:|
| `aba-routing` | external (Wikipedia routing wikitext) | 4 | 0 | 4 | 1.000 | 0.500 |
| `aws-access-key` | external (AWS EKS and Rekognition documentation chapters) | 4 | 0 | 0 | 1.000 | 1.000 |
| `btc-address` | external (BIP-173, BIP-350 mediawiki) | 8 | 0 | 3 | 1.000 | 0.727 |
| `ca-sin` | external (Wikipedia SIN wikitext) | 0 | 0 | 2 | N/A | 0.000 |
| `card` | external (Test Payment Cards gateway list) | 314 | 0 | 41 | 1.000 | 0.885 |
| `de-steuer-id` | external (Kontist validate-steuerid README) | 2 | 0 | 0 | 1.000 | 1.000 |
| `email` | external (RFC 7519, RFC 5737, RFC 3849, RFC 7042, BIP-173, BIP-350, ERC-55) | 22 | 2 | 1 | 0.917 | 0.957 |
| `eth-address` | external (ERC-55 markdown) | 14 | 0 | 0 | 1.000 | 1.000 |
| `github-token` | external (GitHub Docs REST credentials data) | 5 | 0 | 0 | 1.000 | 1.000 |
| `iban` | external (Wikipedia IBAN wikitext) | 4 | 0 | 0 | 1.000 | 1.000 |
| `imei` | external (Wikipedia IMEI wikitext) | 2 | 0 | 0 | 1.000 | 1.000 |
| `ipv4` | external (RFC 5737, AWS Rekognition CloudTrail chapter) | 10 | 0 | 0 | 1.000 | 1.000 |
| `ipv6` | external (RFC 3849) | 3 | 0 | 0 | 1.000 | 1.000 |
| `jwt` | external (RFC 7519) | 0 | 0 | 2 | N/A | 0.000 |
| `mac` | external (RFC 7042) | 29 | 0 | 0 | 1.000 | 1.000 |
| `phone` | external (RFC 5737, RFC 7042) | 5 | 4 | 0 | 0.556 | 1.000 |
| `url-credential` | external (Everything curl URL authentication chapter) | 1 | 0 | 0 | 1.000 | 1.000 |
| `uk-nhs` | external (Wikipedia NHS wikitext) | 1 | 1 | 3 | 0.500 | 0.250 |
| `tracking-number` | external (Test Payment Cards gateway list) | 0 | 1 | 0 | 0.000 | N/A |
| `us-itin` | external (Uphold itin-validator README) | 2 | 0 | 2 | 1.000 | 0.500 |
| `us-ssn` | external (Wikipedia SSN wikitext) | 3 | 0 | 0 | 1.000 | 1.000 |
| **all kinds** | **external (`491` gold; false mentions of kinds without gold included, `url` not annotated and not scored)** | **433** | **8** | **58** | **0.982** | **0.882** |

Zero prediction or gold support makes the corresponding precision or
recall **N/A**, including the card recall when no card is gold-labelled.
These metrics describe the documented annotation scope, not all possible
identifier formats.

What the external false positives and misses are:

- **`email` false positives (2) and miss (1)**: RFC 3849 prints
  `ietf-\n   ipr@ietf.org` over a display line break (bytes 7658..7679).
  The detector finds only the suffix `ipr@ietf.org` (7667..7679), so the
  full address is missed and the suffix is a false positive. The
  second false positive is `password@example.com`, the tail of the
  Everything curl credential URL whose userinfo carries the
  `url-credential` gold; the tail is not an address occurrence and
  is not labelled.

- **`phone` false positives (4)**: `987 654 4321`, `010 100 0000`,
  `311 299 9999` and `943 476 5919` in the NHS article, which are NHS
  numbers in the groups of a phone, with no label next to them. The first
  and the last have an area code North America can assign, the second is
  laid out like a number with a trunk `0`, and the third like a Colombian
  mobile. The last one is also found as `uk-nhs`.
- **`card` misses (41)**: all in the Test Payment Cards list: 34 Pay360
  test numbers in the 9905 and 9900 ranges and two 1-series UATP
  numbers, whose first digit is outside the scanner's 2-to-6 or 81
  rule, and five numbers the gateways publish as test cards whose check
  digit fails Luhn. `34343434343434`, a test number with 14 digits where
  American Express has 15, is found by the label next to it.
- **`uk-nhs` false positive (1)**: `0123456789` in ERC-55's hexadecimal
  digit alphabet, which satisfies the modulus-11 check. The NHS-valid
  `0110201035` in the SSN article's citations, and the article
  identifier `2101-153765` that was a `phone` false positive in the
  Steuer-ID article, are both inside citation URLs, and the `url`
  mention now holds them.
- **`tracking-number` false positive (1)**: `491748000000` in the Test
  Payment Cards list, a 12-digit expiry-driven test number that fails
  Luhn and passes the FedEx Express check by coincidence (about one
  12-digit run in eleven does). `label_required(PiiKind::TrackingNumber)`
  removes it.
- **`btc-address` misses (3)**: the witness version 1, 2 and 16
  addresses of BIP-173's own valid list. BIP-173 encodes every
  version with the original bech32 checksum; BIP-350 replaced it
  with bech32m for version 1 and up, and the scanner follows
  BIP-350, so the three BIP-173-era encodings fail its checksum
  split. The document publishes them as valid mainnet addresses,
  so they are gold occurrences in a form the scanner does not take.
  Testnet addresses in both BIPs are not labelled.
- **`aba-routing` misses (4)**: the dashed forms `0260-0959-3` and
  `2260-7352-3`, which the scanner does not take, and the historical
  check-image MICR example `129131673` (twice), whose check digit does
  not satisfy the modern ABA checksum.
- **`ca-sin` misses (2)**: the scanner needs its label right before the
  number, and the SIN examples carry none.
- **`uk-nhs` misses (3)**: the article's given example `987 654 4321`
  fails the modulus-11 check digit, as does the reserved test-range
  start `999 000 0000`; `999 999 9999` passes the checksum but is
  refused by the scanner's repeated-digit defences.
- **`jwt` misses (2)**: the signed and unsecured examples in RFC 7519
  sections 3.1 and 6.1 are line-wrapped for display, with separating
  periods on separate lines. They are the evaluated subset; Appendix A
  also publishes complete encrypted/nested JWTs (JWE serializations),
  excluded by this partition's annotation policy. The scanner requires
  contiguous nonempty segments; wrapping and the unsecured example's
  empty signature are unsupported. This subset's recall is `0.000`.
- **`us-itin` misses (2)**: the compact `900700000` form printed
  twice by the Uphold README. The scanner takes hyphen- and
  space-grouped ITINs, so both dashed occurrences are found and
  both compact occurrences are missed.

#### External coverage

The external partition establishes positive third-party coverage for
every built-in kind: `aba-routing`, `aws-access-key`, `btc-address`,
`ca-sin`, `card`, `de-steuer-id`, `email`, `eth-address`,
`github-token`, `iban`, `imei`, `ipv4`, `ipv6`, `jwt` (recall
`0.000` on the signed/unsecured subset, which is display-wrapped),
`mac`, `uk-nhs`, `url-credential`, `us-itin`, `us-ssn`, and further
third-party `phone`. The ITIN and Steuer-ID Wikipedia articles and
IRS Publication 1915 print format patterns and algorithms but no
complete specimen, so those documents remain precision evidence;
the positive specimens are in the MIT validator READMEs above. The
`btc-address` and `eth-address` coverage is the whole BIP-173,
BIP-350 and ERC-55 specification texts, superseding the adapted
summaries as the crypto evidence.

Future corpus additions still need attributable, licensed source
passages with appropriate context and per-occurrence gold labels,
including scanner misses and negative examples. Preserve the fixture
policy for safe specimen values; where a source requires replacement
of a value, record that transformation and retain the source context
rather than authoring replacement prose. Pin the source version,
licence, text digest and final UTF-8 annotation offsets. The mixed
metrics remain separate from measurements on external prose.

What the false positives and misses are:

- **`email` false positives (2)**: in the `https://` and `ftp://`
  credential URLs of `operational-memos.txt`, the `password@host` tails
  (`stage-pass99@artifacts.example.com` and `mirror-key42@ftp.example.org`)
  match `email` crossing `url-credential`.
- **`phone` misses (2)**: `973.504.6215` and `(919) 807.2214` in the
  state charity-registration disclosures of `masc-hsus4.escaped` use `.`
  as a digit group separator, whereas the phone scanner accepts spaces,
  hyphens and parentheses only.
- **`ca-sin` (1) and `imei` (1) misses**: `SIN (ON) 046 454 286` in
  `operational-memos.txt` places a parenthesised word between the label
  and the digits, outside the strict prefix rule of `ca-sin`; and the
  second occurrence of `490154203237518` in
  `"Note that 490154203237518 begins with..."` (`operational-memos.txt`)
  has no `IMEI` in its sentence.
