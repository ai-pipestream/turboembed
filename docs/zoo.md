# The model zoo

The zoo lists the models, classifier heads, lexicons, label centroid
sets and datasets the analysis add-ons use, and fetches them according
to the licence policy below. Annotators ask it for an artifact by id
and get back local files whose size, SHA-256 and SHA-512 have been
checked. `turbo-zoo` (`analysis/zoo/`) is the library and the command;
docs/licences.md is the table of datasets and checkpoints the index is
built from.

The zoo builds on the bundle (docs/bundle.md): like a bundle shipped as
a recipe, an index entry carries each file's size and digests and the
address it is fetched from, and nothing is handed out until every check
passes. The zoo adds a licence class per artifact, the licences of the
data the artifact was trained on, and an acceptance record per user and
licence, checked before any fetch.

## Licence classes

Every licence the zoo knows belongs to one class. An artifact's class is
the most restrictive of its own licence's class and the classes of the
licences of every dataset it was trained on. A model published under
Apache-2.0 but trained on a CC BY-SA treebank is `CLASS_SHARE_ALIKE`.

| Class | Licences | Bundled, checked in, shipped | Fetched |
|---|---|---|---|
| `CLASS_PERMISSIVE` | Apache-2.0, MIT, BSD-2-Clause, BSD-3-Clause, CC0-1.0, LicenseRef-CC-BY-2.0-FR, CC-BY-2.5, CC-BY-3.0, CC-BY-3.0-US, CC-BY-4.0, ODC-By-1.0, PDDL-1.0, LicenseRef-PublicDomain | yes, with the attribution the licence asks for | yes |
| `CLASS_LGPL` | LGPL-2.1-only, LGPL-2.1-or-later, LGPL-3.0-only, LGPL-3.0-or-later | no, and not attributed to this project | after the user accepts the licence |
| `CLASS_SHARE_ALIKE` | CC-BY-SA-3.0, CC-BY-SA-4.0, ODbL-1.0 | no | after the user accepts the licence (decided 2026-10-14) |
| `CLASS_GPL` | GPL-2.0-only, GPL-2.0-or-later, GPL-3.0-only, GPL-3.0-or-later | no | yes; by default after the user accepts the licence |
| `CLASS_LOCAL_ONLY` | LicenseRef-RestrictedPublic, CC-BY-NC-4.0, CC-BY-NC-SA-3.0, CC-BY-NC-SA-4.0 | no, and no model trained on it is either (Publishing, below, says what a person may decide for a model made over another publisher's) | requested only at addresses under its original source (`origin`), after the user accepts the host's terms (restricted data) or the licence (non-commercial data), under every policy; by this project's policy the data is never shipped, and a model trained on the data itself stays on the user's machine |
| `CLASS_REFUSED` | CC-BY-ND-4.0, CC-BY-NC-ND-4.0, LicenseRef-ResearchOnly, LicenseRef-PlatformTerms, LicenseRef-NoLicence, LicenseRef-Proprietary, LicenseRef-Unconfirmed | no | never; not listed |

The order, least to most restrictive, is permissive, LGPL, share-alike,
GPL, local-only, refused. LGPL sits below CC BY-SA because its copyleft
is weaker; GPL sits above it as the strongest copyleft the zoo fetches.
Under the default policy those three classes behave the same, so the
order between them only decides which class an artifact reports.
Local-only sits above them because the zoo requests it only under its
original source and keeps no copy of it anywhere else, and a model
trained on such data stays on the user's machine, which also covers what
the share-alike term of CC BY-NC-SA asks; a refused licence anywhere
still wins over everything.

### Publishing

This project never publishes anything against a licence's terms: the
artifact's own licence, or the licence or terms of any data or model it
was trained on or made from (maintainer's decision, 2026-12-24).
Publishing is putting an artifact where another user can fetch it: a
release of this repository, a bundle, the checked-in tree or an image.
The classes are how the tools apply that rule on their own:

- A permissive artifact may be bundled, checked in and published, with
  the attribution its licences ask for (`LicenceClass::may_bundle`,
  `Index::shippable`).
- A share-alike, LGPL or GPL artifact is not bundled or checked in; the
  zoo fetches it after the user accepts the licence.
- A local-only artifact is never bundled, checked in, mirrored or kept
  in a store, and the zoo requests it only under its `origin`, after the
  user accepts. No tool publishes one: a recipe's model card makes no
  zoo entry for it (`turbo_train_recipes::card::publishable_class`), and
  `LicenceClass::may_redistribute` is false for it.
- A refused artifact is never fetched or listed.

The data an upstream model was trained on counts as an artifact's own:
the entry lists it in `trained_on`, and the class follows. The
maintainer may decide otherwise for a named artifact that was made over,
or distilled from, a model whose publisher released it under a
permissive licence, when the artifact holds none of that data. The
decision is recorded in docs/licences.md with its reasons. The entry
then leaves that data out of `trained_on`, takes the class the rest
gives, and names the upstream model in its `attribution`, with the data
and its terms for any decision from 2026-12-24 on, so a user can read
them before using it. No tool makes that decision, and one artifact's
decision covers no other. A model trained on restricted or
non-commercial data itself is never covered: it stays on the user's
machine, as the next two sections say.

Eight artifacts have such a decision: `minishlab-potion-base-8m`
(2026-12-18) and seven heads (2026-12-24; docs/licences.md, "Heads made
over MiniLM and BGE"): `turbo-en-masc-3.0.0-aspect-sentiment-1`,
`turbo-en-goemotions-minilm-l6-v2-head-1`,
`turbo-en-goemotions-bge-small-en-v1.5-head-1`,
`turbo-en-civil-comments-minilm-l6-v2-head-1`,
`turbo-en-civil-comments-minilm-l6-v2-context-head-1`,
`turbo-en-civil-comments-bge-small-en-v1.5-head-1` and
`turbo-en-civil-comments-bge-small-en-v1.5-context-head-1`. All eight
are `CLASS_PERMISSIVE`: nothing is asked before a fetch, and they may be
mirrored and bundled. The encoders the heads need keep their own
classes and terms.

The classes decide what the zoo fetches. What a server loads from a
path the user gives is checked against them too (docs/kserve.md,
Licences at load): a model under a permissive licence loads as it is,
and one under any other class, a refused one or a licence the zoo does
not know included, loads only after a person's yes. An acceptance in
this file counts for an accept-first licence; a refused or unknown one
has no text the file can hold, so its yes is given per start
(`--accept-terms`) or per load (`accept_licences`).

### Granite requires an explicit download decision

Users may download these Granite encoders after accepting the notice:

| Model | Commit |
|---|---|
| `ibm-granite/granite-embedding-30m-english` | `9b5b096411652ec1189c68fcfb90d0a82c5b45af` |
| `ibm-granite/granite-embedding-small-english-r2` | `2ab6fa8ea2d674564defd37171ae19079b864b33` |
| `ibm-granite/granite-embedding-97m-multilingual-r2` | `d0638e6c9b1f30388df3fd3187951b547c422883` |

TurboEmbed must not include the weights or generated bundles in releases
or download them automatically. The distribution rules above still apply.

The project inventory assigns `CLASS_SHARE_ALIKE` due to CC BY-SA training
inputs. IBM licenses the weights under Apache-2.0 and excludes MS MARCO
from their training. The R2 models reuse the first generation's training
data (arXiv 2508.21085 and 2605.13521, section 3.1), so they take the same
class. Each recipe notice also identifies web-scraped and IBM-internal
text with no auditable grant. The exception permits these named local
downloads after user acceptance; it grants no rights to training text
and approves no other model.

`turbo-bundle fetch` and `make` require acceptance of the notice, even for
cached inputs. `turbo-fetch.json` saves the notice and acceptance. For a
model whose licence itself needs acceptance or whose recipe carries
`notice_terms` (Granite's model card README, MS MARCO's terms page), the
tool reads and writes the zoo's acceptance file
(`$TURBO_ZOO_HOME/acceptances.json`, for `$USER`): `notice_terms` is
recorded under `LicenseRef-RestrictedPublic` with that address as
`license_text`, so a requirement the user accepted before, with the tool,
`turbo-zoo accept` or the catalog service on the page, needs no
`--accept-terms` flag, and `--accept-terms` records the acceptance there. A
recipe notice with no single `notice_terms` address stays a per-run
`--accept-terms` decision. API clients
must set `accept_terms=true` only after an explicit user decision through
configuration or a prompt. The manifest identifies the weight licence;
the notice adds the project download restriction. The existing handling
of `deepset/roberta-base-squad2` is unchanged, and its recipe now shows the
share-alike notice before a fetch too. Where a recipe and an index entry
name the same commit of the same repository, a test in
`bundle/tests/seal/licence.rs` holds the recipe to the entry: the same
licence, the same SHA-256 for every file a catalogued model shares with
it, a fetch that asks for what the zoo asks, and, where the zoo asks for
restricted-data terms, `notice_terms` at the same address, so the BGE
v1.5 encoders, ColBERT, the sparse encoder, the GLiNER encoders and the
MS MARCO reranker take one acceptance for both tools.

### Restricted but public data

`CLASS_LOCAL_ONLY` holds two kinds of data: restricted but public data,
described here, and non-commercial data, described in the next section.
Restricted but public data is data anyone can download from its
publisher but that carries terms of its own: IMDB (no stated licence),
Sentiment140 and the SemEval Twitter sets (Twitter's terms). The rule
(2026-10-12):

- The zoo requests it only at addresses on the original host, after the
  user accepts that host's terms, so the user takes on the terms. The
  project never carries, mirrors or checks in the data. The index
  enforces this: an artifact of the class must name its `origin`, the
  publisher's own location, and every file's `url` must lie under it
  (the `.origin` row of the index table gives the rule; fetch rule 4
  says how redirects are treated).
- It is used for local training and evaluation only. Evaluation numbers
  may be recorded; the files are not.
- A model trained on it is in the class too, by the class rule: the
  most restrictive licence among its own and its training data's. Such
  a model stays with the user who trained it. It is never bundled,
  checked in, shipped, or listed as a shipped model
  (`Index::shippable`, `LicenceClass::may_redistribute`).
  `turbo_zoo::class_of` gives the class of a model trained locally from
  the licences of its data. A model made over another publisher's model
  that learned from such data is in the class as well, unless the
  maintainer decides otherwise for it (Publishing, above).

The licence is `LicenseRef-RestrictedPublic`. It names a kind of terms,
not one text, so its `license_terms` in the index is the host's terms
page, and the user accepts that page, not the licence as a whole:
accepting IMDB's terms never covers Sentiment140's.

Research-only data stays `CLASS_REFUSED`. An entry moves such data into
`CLASS_LOCAL_ONLY` only by naming `LicenseRef-RestrictedPublic` for it,
which is a decision recorded with the entry in docs/licences.md. Refused
data mixed into a local-only artifact keeps it refused.

### Non-commercial data

Data under CC BY-NC or CC BY-NC-SA, such as English GUM in Universal
Dependencies (CC BY-NC-SA 4.0), is `CLASS_LOCAL_ONLY` as well. The rule,
from 2026-10-14, covers data the project cannot distribute.
It is this project's policy, stricter than the
licences, which allow sharing the data and adapted material for
non-commercial purposes:

- Our code reads such data when the user supplies the files. A format
  reader needs no acceptance.
- The zoo requests it only at addresses under its original source
  (`origin`, checked as for restricted data), after the user accepts the
  licence, under every policy.
- The project never ships, bundles, mirrors or checks in the data, or
  any model trained on it. A model a user trains on it is in the class
  by the class rule (`turbo_zoo::class_of`); by accepting, the user
  agrees to treat it as non-commercial and keep it on their machine. A
  recipe's model card makes no zoo entry for it
  (`turbo_train_recipes::card::publishable_class`). The maintainer's
  decision for a model made over another publisher's model (Publishing,
  above) is the only exception.

What the user accepts is the licence's legal code (its `legal_url`, at
creativecommons.org), once per licence, as for CC BY-SA. That differs
from restricted data on purpose: a CC licence is one published text,
the same at every host, while `LicenseRef-RestrictedPublic` names a kind
of terms whose text is different at each host. The entry's
`license_terms` still records where the publisher states the licence
(for a UD treebank, its README at the release). `turbo-zoo accept` and
`turbo-zoo show` print the address of the text and two statements kept
apart: what the licence itself allows, its rights for non-commercial
purposes only (`LocalOnlyReason::terms`), and this project's policy,
which accepting agrees to (`LocalOnlyReason::policy`): the zoo requests
the data only at addresses under its original source, the project never
ships the data or any model trained on it, and the user treats any model
they train on it as non-commercial and keeps it on their machine.

Non-commercial terms with no-derivatives (CC BY-NC-ND 4.0) stay
`CLASS_REFUSED`, as CC BY-ND 4.0 does. That is this project's default
(2026-10-14), not what the licences require: CC BY-ND 4.0 and CC BY-NC-ND
4.0 allow producing adapted material (the latter for non-commercial
purposes) and forbid only sharing it, so they would allow a model
trained on such data and kept on the user's machine. Earlier versions
differ: CC BY-ND 3.0 grants no right to make adaptations (its section
3).

Licences are named by their SPDX identifiers, case and all. Terms SPDX
has no identifier for use `LicenseRef-`: `LicenseRef-Unconfirmed` is for
terms whose sources disagree (the Leipzig corpora), refused until they
are confirmed. A licence not in the table is an error, not a default.

GPL acceptance is a policy choice: the policy says "download only" and
leaves open whether the user must accept first. The default
(`GplAcceptance::Required`) asks, as for LGPL and CC BY-SA;
`GplAcceptance::NotRequired` fetches GPL artifacts without asking.

## Index

The index is JSON in one canonical form, as the bundle manifest is:
field names in snake_case, enum values as `KIND_*`, `COMPONENT_*`,
`FORMAT_*` and `CLASS_*` constants, licences as SPDX strings, sizes as
JSON numbers, lists rather than maps. A field the table marks required
is present even when it is empty; a field marked "no" may be left out.
Nothing else is accepted: no unknown field or constant, no number
written as a string, no field filled in from a default. The canonical
form is what serde_json's pretty printer writes (two-space indent,
fields in the table's order) with a final newline; the built-in index
is in that form and a test keeps it there.

```json
{
  "zoo_version": 1,
  "artifacts": [
    {
      "id": "symspell-frequency-dictionary-en-82-765",
      "kind": "KIND_LEXICON",
      "language": "en",
      "format": "FORMAT_TEXT",
      "version": "c239062ae02961df18ab7da1671d01b4388204e0",
      "license": "MIT",
      "license_terms": "https://github.com/wolfgarbe/SymSpell/blob/c239062ae02961df18ab7da1671d01b4388204e0/LICENSE",
      "trained_on": [
        {
          "name": "Google Books Ngram data",
          "license": "CC-BY-3.0",
          "license_terms": "https://storage.googleapis.com/books/ngrams/books/datasetsv2.html"
        }
      ],
      "class": "CLASS_PERMISSIVE",
      "attribution": "SymSpell frequency lists by Wolf Garbe at c239062ae02961df18ab7da1671d01b4388204e0 (MIT, https://github.com/wolfgarbe/SymSpell/blob/c239062ae02961df18ab7da1671d01b4388204e0/LICENSE), compiled as the intersection of Google Books Ngram data (CC-BY-3.0, https://storage.googleapis.com/books/ngrams/books/datasetsv2.html) with SCOWL (http://wordlist.aspell.net/).",
      "files": [
        {
          "path": "frequency_dictionary_en_82_765.txt",
          "url": "https://raw.githubusercontent.com/wolfgarbe/SymSpell/c239062ae02961df18ab7da1671d01b4388204e0/SymSpell/frequency_dictionary_en_82_765.txt",
          "size": 1332881,
          "sha256": "c604e1121e398ae7c7fbf777f11e0a0f2fa66eda932cb9fba1321466cf3acd7b",
          "sha512": "c89ad6785ba97e6179049e7033dc2b9c1f7d000982b24c12bfb66841c7b5344a96b7b2d6bbfa8c679bf081ffdb1da9a41fa50c2a9bf7d7aef6a02181d48c04e7"
        }
      ]
    }
  ]
}
```

| Field | Type | Required | Meaning |
|---|---|---|---|
| `zoo_version` | uint32 | yes | 1. Anything else is rejected. |
| `artifacts[].id` | string | yes | Unique. Lowercase ASCII letters, digits, `.`, `_`, `-`, starting with a letter or digit, at most 128 bytes. It names the artifact's cache directory. For a published file it is the file name without its extension. |
| `.type` | enum | no | Which schema the entry follows beside the fields every entry has ("Model types", below): `TYPE_ANALYSIS_ARTIFACT` or `TYPE_ENCODER_BUNDLE`. An entry without the field is an analysis artifact, and the canonical form leaves that default out. |
| `.kind` | enum | yes | `KIND_MODEL`, `KIND_HEAD` (a classifier head over an encoder), `KIND_LEXICON`, `KIND_CENTROIDS` (a label centroid set), `KIND_DATASET`. |
| `.component` | enum | no | The component a model serves: `COMPONENT_LEMMATIZER`, `COMPONENT_TOKENIZER`, `COMPONENT_SENTENCE_DETECTOR`, `COMPONENT_POS`, `COMPONENT_NAME_FINDER`, `COMPONENT_CHUNKER`, `COMPONENT_PARSER`, `COMPONENT_LANGUAGE_DETECTOR`, `COMPONENT_DOCUMENT_CATEGORIZER`, `COMPONENT_ENTITY_EXTRACTOR` (GLiNER), `COMPONENT_SCHEMA_EXTRACTOR` (GLiNER2), `COMPONENT_RELATION_EXTRACTOR` (GLiREL), `COMPONENT_EXTRACTIVE_QA`, `COMPONENT_ZERO_SHOT_CATEGORIZER` (an NLI cross-encoder), `COMPONENT_DEPENDENCY_PARSER`, `COMPONENT_COREFERENCE_RESOLVER` (mentions grouped into chains by an antecedent-ranking head), `COMPONENT_DENSE_ENCODER` (one pooled vector per text, the BGE v1.5 encoders), `COMPONENT_SPARSE_ENCODER` (SPLADE term weights), `COMPONENT_LATE_INTERACTION_ENCODER` (ColBERT token vectors), `COMPONENT_RERANKER` (one relevance score per query and passage pair, from a cross-encoder), `COMPONENT_PII_DETECTOR` (personally identifiable information spans, `turbo:pii`) and `COMPONENT_ASPECT_SENTIMENT` (aspect spans with a polarity each). Every listed model names one, except a tokenizer fetched beside a model by id. |
| `.language` | string | no | A language tag: two or three lowercase letters, then optional `-` subtags of one to eight letters or digits. Absent for a multilingual artifact. |
| `.format` | enum | yes | `FORMAT_SAFETENSORS`, `FORMAT_CONLLU`, `FORMAT_TEXT`, `FORMAT_TSV`, `FORMAT_CSV`, `FORMAT_PARQUET`, `FORMAT_ZIP`, `FORMAT_TAR_BZ2`, `FORMAT_PYTORCH` (a `torch.save` checkpoint in its zip form, read without running its pickle), `FORMAT_SENTENCEPIECE` (an `spm.model` with the model's `config.json`), `FORMAT_HEAD` (a binary classifier head over an encoder, `TEVH`, `TIVH` or `THEAD001`), `FORMAT_BUNDLE` (a sealed bundle directory, docs/bundle.md, whatever format each of its files has), or a packaged `.bin` archive. |
| `.device_tier` | enum | no | Target hardware tier: `TIER_EDGE`, `TIER_CPU`, `TIER_GPU`, `TIER_NPU` or `TIER_HAILO`. Derived from compiled device files or total byte size when left out ("Searching the index", below). |
| `.version` | string | yes | The publisher's version. Not empty, no leading or trailing whitespace, no `@` or control character, and no `-no-revision` or `-revision-` revision selector. |
| `.title` | string | no | Short display title. Not empty, no leading or trailing whitespace, no control character. Derived from `.bundle.model`, `.attribution`, `.component` or `.id` when left out. |
| `.description` | string | no | Plain one-line summary of what the artifact computes or holds, under the same rule as `.title`. Derived from the component or kind purpose, `.trained_on` and `.attribution` when left out. |
| `.license` | SPDX string | yes | The artifact's own licence. |
| `.license_terms` | https URL | yes | Where the artifact's publisher states that licence. |
| `.trained_on[]` | message | yes | What the artifact was trained or derived from; empty for an artifact made from no data (a dataset, a hand-written lexicon). The data an upstream model was trained on is listed too, unless a recorded decision for the artifact leaves it out (Publishing). |
| `.trained_on[].name` | string | yes | The dataset and release as its publisher names them. |
| `.trained_on[].license` | SPDX string | yes | The dataset's licence. |
| `.trained_on[].license_terms` | https URL | yes | Where the dataset's publisher states it, at the release used. |
| `.class` | enum | yes | The class `license` and every `trained_on[].license` give. Written out so a reader that does not know a licence still sees the class; a value that differs from the computed one rejects the index. |
| `.attribution` | string | when any licence asks for it | The copyright and attribution notice for the artifact and its training data. Required whenever `license` or any `trained_on[].license` requires attribution (`Licence::requires_attribution`, true for every licence except `CC0-1.0`, `PDDL-1.0`, `LicenseRef-PublicDomain`, `LicenseRef-RestrictedPublic`, and the `LicenseRef-` refusal terms); optional otherwise, and rejected if empty, whitespace-only, or containing control characters. Printed by `turbo-zoo show <id>`. For models trained by `turbo-train-recipes`, it equals the model card's `attribution` field (`<id>.card.json`). |
| `.origin` | https URL | for `CLASS_LOCAL_ONLY`, and only for it | The original publisher's own location: for a dataset the data's own place on its host (a treebank's repository path on `raw.githubusercontent.com`), for a model the model publisher's. Its path has at least one non-empty segment, so it is never a whole host (`https://raw.githubusercontent.com/` is rejected); a file at the root of a host is named as the origin by its own address. Every `files[].url` must lie under it: the same host, compared without regard to case, and a path that is the origin's or continues it after a `/`, so `.../UD_English-GUM` holds `.../UD_English-GUM/r2.16/...` but not `.../UD_English-GUM-copy/...`; a trailing `/` on the origin makes no difference. No user information, query or fragment in the origin. In its path and a file's: no `.` or `..` segment (plain or percent-encoded); no `\` or `;`, plain or percent-encoded (some servers read `\` as `/`, and strip a `;` with what follows it, so `..;` reads as `..`); no percent-encoded `/`, `%` or NUL (`%2f`, `%25`, `%00`, in either case); every `%` followed by two hex digits, so malformed escapes such as `%%32%65` and IIS's `%u002e` are rejected; and percent-encoded bytes that decode to valid UTF-8 (RFC 3629), so no overlong form (`%c0%ae`), surrogate, five- or six-byte form, byte from `%f5` up, or lone or missing continuation byte. A query or fragment on a file's address is not checked. The rule covers the addresses the index names; fetch rule 4 says how redirects are treated. |
| `.bundle` | message | for `TYPE_ENCODER_BUNDLE`, and only for it | What the bundle's manifest records, so a reader picks a bundle without fetching it. |
| `.bundle.model` | string | yes | The manifest's `model.id`. Not empty, no leading or trailing whitespace, no control character. |
| `.bundle.revision` | string | yes | The manifest's `model.revision`, under the same rule. |
| `.bundle.task` | enum | yes | The manifest's `task`: `TASK_EMBED`, `TASK_RERANK` or `TASK_EXTRACTIVE_QA`. |
| `.files[]` | message | yes | At least one. |
| `.files[].path` | path | yes | Where the file goes in the artifact's directory: relative, `/` separated, no empty, `.` or `..` component, no backslash, no control character. Unique in the artifact. |
| `.files[].url` | https URL | yes | Where it is fetched from. The address must serve the same bytes for as long as the entry exists: a release archive (`archive.apache.org/dist`, not the mirror network, which drops old releases), a repository path at a commit, or an asset of a release of this repository (the models the recipes train, `analysis/train-recipes`, and bundles the bundle tool made from pinned upstream files, such as `minishlab-potion-base-8m`). A release asset can be deleted or replaced by the repository's maintainers, so the models releases are made once and their assets are never replaced; a replaced file fails the digests below. |
| `.files[].also[]` | https URL | no | Further locations of the same bytes, tried in order after `url` (fetch rule 4), each held to the rule `url` is: a repository path at a commit, never a branch. Only on a `CLASS_PERMISSIVE` artifact: a file fetched after acceptance, or only under its `origin`, has one address, and a further location on it rejects the index. An address that repeats `url` or another entry rejects it too. For a file with a `download` entry a location serves either the compressed bytes or the file itself. Left out when there is none. |
| `.files[].size` | uint64 | yes | Bytes. |
| `.files[].sha256` | 64 lowercase hex | yes | Checked as the bundle tool checks files. |
| `.files[].sha512` | 128 lowercase hex | yes | Checked against the published 512-bit digest. |
| `.files[].download` | message | for a file served compressed | The file as the `url` serves it. `size`, `sha256` and `sha512` above stay the unpacked file's, which is what the cache holds. |
| `.files[].download.compression` | `gzip` or `zstd` | yes | `gzip` is one RFC 1952 member, whose trailer CRC-32 and length must match; `zstd` is one or more RFC 8878 frames. |
| `.files[].download.download_bytes` | uint64 | yes | The compressed bytes' size. |
| `.files[].download.download_sha256` | 64 lowercase hex | yes | The compressed bytes' SHA-256. |
| `.revisions[]` | message | no | Chronological corrections of this `(id, version)` ("Immutable artifacts and revisions", below), in strictly ascending `.date` order; omitted when empty. `.files[]` (and `.bundle`, when present) on the entry itself always keep the original release (`<id>@<version>-no-revision`). |
| `.revisions[].date` | `YYYY-MM-DD` | yes | Calendar date of the revision (validated year, month, and day, leap years included), unique within the artifact and strictly after any earlier revision's `.date`. |
| `.revisions[].reason` | string | yes | Plain-text reason the revision was published. Not empty, no leading or trailing whitespace, no control character. |
| `.revisions[].bundle` | message | no | Updated `.bundle` manifest summary for a re-sealed `TYPE_ENCODER_BUNDLE` entry; inherits the entry's `.bundle` when omitted, and rejected on `TYPE_ANALYSIS_ARTIFACT`. |
| `.revisions[].files[]` | message | yes | At least one file, held to every rule of `.files[]` (including `.origin` containment for `CLASS_LOCAL_ONLY` and `manifest.json` presence for `TYPE_ENCODER_BUNDLE`). |

Every field of type https URL (`.license_terms`,
`.trained_on[].license_terms`, `.origin`, `.files[].url` and
`.files[].also[]` here, and
`accepted[].license_text` in the acceptance file) is an `https://`
address that names a host, in printable ASCII with no space and no
backslash. `https:///x`, `https://user@/x` and `https://:443/x` name no
host and are rejected.

An artifact whose class is `CLASS_REFUSED` is set aside when the index
is read: it is not listed, and asking for it is an error naming the
refused licences. The built-in index holds none; a test keeps it so.
Refused artifacts are listed in docs/licences.md instead, with the
reason.

## Immutable artifacts and revisions

Published zoo files never change in place. Once an artifact is published
at `<id>` and `<version>`, its original `.files[]` (and `.bundle`) stay
pinned at those exact digests forever. When a corrected artifact of the
same version is published (a re-sealed bundle, a fixed card, or a
re-trained head of the same version), it is appended to `.revisions[]`
with a strictly ascending `YYYY-MM-DD` calendar `.date`, a non-empty
plain-text `.reason`, and the revision's `.files[]` (plus an updated
`.bundle` when a re-sealed encoder bundle changes its manifest summary):

```json
"revisions": [
  {
    "date": "2026-05-01",
    "reason": "Re-seal bundle with corrected manifest metadata.",
    "files": [
      {
        "path": "manifest.json",
        "url": "https://github.com/ai-pipestream/turboembed/releases/download/models-potion-2026-05-01/manifest.json",
        "size": 4128,
        "sha256": "...",
        "sha512": "..."
      }
    ]
  }
]
```

### Reference forms and resolution

`turbo-zoo` (`Index::resolve`, `Index::get`, `Zoo::fetch`, `turbo-zoo
show`, `turbo-zoo fetch`), `TurboCatalogService` (`DescribeModel`,
`InstallModel`, `ResolveModel`, `ReadModelFile`), and `turbo-kserve
--model id=<ref>` accept four reference forms (`ArtifactRef`):

| Reference | Resolves to | Cache directory |
|---|---|---|
| `<id>` | The latest revision of `<id>` (or the original release when `.revisions` is empty). | `artifacts/<id>@revision-<latest-date>/` when revised, `artifacts/<id>/` when unrevised. |
| `<id>@<version>` | The latest revision of `<id>` at `<version>` (or the original release when `.revisions` is empty). `NotFound` when `<id>` has another version. | `artifacts/<id>@revision-<latest-date>/` when revised, `artifacts/<id>/` when unrevised. |
| `<id>@<version>-revision-<YYYY-MM-DD>` | That exact dated revision of `<id>` at `<version>`. `NotFound` when `<version>` or `<date>` is absent. | `artifacts/<id>@revision-<YYYY-MM-DD>/` |
| `<id>@<version>-no-revision` | Strictly the original unrevised release of `<id>` at `<version>`, even when newer revisions exist. | `artifacts/<id>/` |

Because `ArtifactId` never contains `@`, `artifacts/<id>/` and
`artifacts/<id>@revision-<date>/` never collide on disk: a deployment or
lockfile that pins `<id>@<version>-no-revision` and another that pins
`<id>@<version>-revision-<date>` share one cache without overwriting each
other's verified files. A refused artifact returns `ZooError::Refused`
under every reference form, and malformed `@` syntax returns
`ZooError::InvalidReference`.

### Refusal of in-place digest changes

`Index::check_immutable_update(&published, &candidate)` and
`Index::check_immutable_bytes(published_bytes, candidate_bytes)` reject
any candidate index that mutates an already-published release in place:

- Changing a published file's `sha256`, `sha512`, `size`, or `download`
  metadata on `<id>@<version>-no-revision` or on any existing
  `<id>@<version>-revision-<date>`.
- Adding or removing files, or changing `.version` or `.bundle`, in
  place on an already-published release.
- Removing an already-published revision or inserting a revision whose
  date is not after the latest published revision date.

Adding a new artifact, adding further mirror locations (`.files[].also[]`)
that serve the identical pinned digests, or appending a new chronological
revision with its `.reason` is permitted. `turbo-zoo import-bundle`,
`import-hf`, and `import-oci` enforce this check whenever `--into
<zoo.json>` updates an existing index file: replacing an entry's file
digests in place without `--revision <YYYY-MM-DD> --reason <text>` is
refused.

## Project manifest and lockfile

A deployment, container image build, or CI job pins the exact set of
artifacts and companion files it needs with two committed files
(`analysis/zoo/src/project/mod.rs`):

- `turbo-zoo.yaml` (`Project`, `analysis/zoo/src/project/yaml.rs`): the
  desired artifact references.
- `turbo-zoo.lock.json` (`Lockfile`, `analysis/zoo/src/project/lock.rs`):
  every resolved artifact and every companion artifact it needs at
  runtime (such as a DeBERTa checkpoint's standalone `*-tokenizer` entry
  or an unbundled `KIND_HEAD` entry's base encoder and tokenizer), with
  the exact URL, mirror URLs, byte size, SHA-256, SHA-512, and optional
  compressed wire metadata of every file.

### `turbo-zoo.yaml` format

`turbo-zoo.yaml` is read and written by a zero-dependency YAML parser
and canonical writer. Tabs, UTF-8 byte-order marks, control characters,
unknown fields, and duplicate artifact IDs are rejected. `#` starts a
comment at the start of a line or after spaces outside quotes.

```yaml
zoo_project_version: 1
artifacts:
  - minishlab-potion-base-8m@1
  - symspell-frequency-dictionary-en-82-765
```

| Field | Type | Required | Meaning |
|---|---|---|---|
| `zoo_project_version` | uint32 | yes | `1`. Any other format version is rejected. |
| `artifacts` | list | yes | `[]` when empty, or a block list of `- <ref>` (or `- ref: <ref>`) entries at a consistent space indentation. Each `<ref>` is an `ArtifactRef` (`<id>`, `<id>@<version>`, `<id>@<version>-revision-<YYYY-MM-DD>`, or `<id>@<version>-no-revision`), unquoted or single/double quoted, with at most one entry per artifact `id`. |

### `turbo-zoo.lock.json` format

`turbo-zoo.lock.json` is strict JSON in canonical two-space indented
form ending with a newline (`serde_json` with unknown fields rejected),
sorted deterministically by `artifacts[].id`:

```json
{
  "zoo_lock_version": 1,
  "artifacts": [
    {
      "id": "symspell-frequency-dictionary-en-82-765",
      "version": "c239062ae02961df18ab7da1671d01b4388204e0",
      "requested": true,
      "kind": "KIND_LEXICON",
      "language": "en",
      "format": "FORMAT_TEXT",
      "license": "MIT",
      "license_terms": "https://github.com/wolfgarbe/SymSpell/blob/c239062ae02961df18ab7da1671d01b4388204e0/LICENSE",
      "trained_on": [
        {
          "name": "Google Books Ngram data",
          "license": "CC-BY-3.0",
          "license_terms": "https://storage.googleapis.com/books/ngrams/books/datasetsv2.html"
        }
      ],
      "class": "CLASS_PERMISSIVE",
      "attribution": "SymSpell frequency lists by Wolf Garbe at c239062ae02961df18ab7da1671d01b4388204e0 (MIT, https://github.com/wolfgarbe/SymSpell/blob/c239062ae02961df18ab7da1671d01b4388204e0/LICENSE), compiled as the intersection of Google Books Ngram data (CC-BY-3.0, https://storage.googleapis.com/books/ngrams/books/datasetsv2.html) with SCOWL (http://wordlist.aspell.net/).",
      "files": [
        {
          "path": "frequency_dictionary_en_82_765.txt",
          "url": "https://raw.githubusercontent.com/wolfgarbe/SymSpell/c239062ae02961df18ab7da1671d01b4388204e0/SymSpell/frequency_dictionary_en_82_765.txt",
          "size": 1332881,
          "sha256": "c604e1121e398ae7c7fbf777f11e0a0f2fa66eda932cb9fba1321466cf3acd7b",
          "sha512": "c89ad6785ba97e6179049e7033dc2b9c1f7d000982b24c12bfb66841c7b5344a96b7b2d6bbfa8c679bf081ffdb1da9a41fa50c2a9bf7d7aef6a02181d48c04e7"
        }
      ]
    }
  ]
}
```

| Field | Type | Required | Meaning |
|---|---|---|---|
| `zoo_lock_version` | uint32 | yes | `1`. Any other format version is rejected. |
| `artifacts[].id` | string | yes | Unique `ArtifactId`, sorted in ascending ASCII order. |
| `.version` | string | yes | Pinned base version of the artifact. |
| `.revision` | object | when pinned to a dated revision | `{ "date": "YYYY-MM-DD", "reason": "..." }`. Omitted for an unrevised release or `-no-revision`; when present, files restore into `artifacts/<id>@revision-<date>/`. |
| `.requested` | bool | yes | `true` when requested directly in `turbo-zoo.yaml`; `false` when pulled in solely as a companion of another locked entry. |
| `.dependency_of[]` | string | when pulled in as a companion | Sorted `ArtifactId` list of locked artifacts that depend on this companion. Every locked entry must be `requested: true` or transitively reachable from a requested entry. |
| `.type`, `.kind`, `.component`, `.language`, `.format`, `.device_tier`, `.license`, `.license_terms`, `.trained_on[]`, `.class`, `.attribution`, `.origin`, `.bundle`, `.files[]` | index schema | as in `zoo.json` | Validated by the same schema, licence-class, `origin` containment, and bundle-manifest checks as `Index::parse`. Refused licences are rejected. |

### Companion resolution

When resolving `turbo-zoo.yaml` against an `Index` (`Index::companions`,
`analysis/zoo/src/project/resolve.rs`), companion artifacts in the index
are locked transitively beside the requested entry:

- **Base encoders for unbundled heads**: a `KIND_HEAD` entry without its
  own assembled `manifest.json` (for example a `FORMAT_HEAD` linear head
  such as `turbo-en-goemotions-bge-small-en-v1.5-head-1`) pulls in any
  `KIND_MODEL` entry in the index matching `trained_on[].name` by
  `bundle.model` or canonical id slug (such as `baai-bge-small-en-v1.5`,
  including its weights, config, and `tokenizer.json`). Assembled head
  bundles that already carry `manifest.json`, `tokenizer.json`, and
  `weights/model.safetensors` need no external encoder entry.
  If the index has no matching encoder for a head without a manifest,
  `add` and `lock` print one warning to stderr for that head, listing
  its `trained_on` names. A tokenizer alone cannot run the head. The
  commands still succeed so you can supply the encoder separately.
  `sync` restores only the files listed in the lock.
- **Standalone tokenizers**: a `KIND_MODEL` or `KIND_HEAD` entry without
  an embedded complete tokenizer (`tokenizer.json`, `vocab.json`, or
  `spm.model` paired with `config.json`) pulls in any matching
  `<encoder>-tokenizer` entry in the index (for example
  `urchade-gliner-small-v2.1` locks
  `microsoft-deberta-v3-small-tokenizer`, and `jackboyla-glirel-large-v0`
  locks `microsoft-deberta-v3-large-tokenizer`).

### Commands: `init`, `add`, `lock`, and `sync`

All four commands default to `turbo-zoo.yaml` and
`turbo-zoo.lock.json` in the current directory, and accept `--dir <dir>`,
`--project <file>`, and `--lock <file>` to point elsewhere:

- `turbo-zoo init`: creates `turbo-zoo.yaml` and an empty
  `turbo-zoo.lock.json`, refusing when either file already exists.
- `turbo-zoo [--index <zoo.json>] add <ref>... [--accept-terms] [--no-fetch] [--from <dir>]`:
  parses each `<ref>`, resolves it and its companions against the index,
  checks licence acceptances in `$TURBO_ZOO_HOME/acceptances.json` for
  `$USER` (recording missing acceptances first when `--accept-terms` is
  passed), fetches and verifies every locked file into
  `$TURBO_ZOO_HOME/artifacts/` (unless `--no-fetch` is passed), and
  writes `turbo-zoo.yaml` and `turbo-zoo.lock.json` atomically.
- `turbo-zoo [--index <zoo.json>] lock [--upgrade]`: resolves
  `turbo-zoo.yaml` into `turbo-zoo.lock.json` without fetching. Without
  `--upgrade`, already-locked entries that still satisfy their selector
  in `turbo-zoo.yaml` keep their pinned release. With `--upgrade`, bare
  `<id>` and `<id>@<version>` entries (and their companions) move to the
  newest revision the index lists, while explicit
  `<id>@<version>-revision-<date>` and `<id>@<version>-no-revision`
  selectors stay pinned.
- `turbo-zoo sync [--lock <turbo-zoo.lock.json>] [--offline] [--frozen] [--shippable-only] [--accept-terms] [--from <dir>]`:
  restores every locked file into `$TURBO_ZOO_HOME/artifacts/` **from
  the lockfile alone**, without reading `zoo.json`. When `turbo-zoo.yaml`
  is present beside the lockfile (or when `--frozen` or `--project` is
  passed), `sync` first checks that the lockfile covers every requested
  entry in `turbo-zoo.yaml` with no stale entries. Every file already in
  the cache and every newly downloaded file is verified by exact byte
  size, SHA-256, SHA-512, and encoder-bundle `manifest.json`; any
  tampered cached or downloaded file fails immediately with
  `ZooError::Integrity` and leaves no corrupt file in the cache.
  `--from <dir>` reads from a local artifact directory or `blobs/sha256`
  store; `--offline` verifies from the existing cache alone; and
  `--shippable-only` refuses any entry whose class is not
  `CLASS_PERMISSIVE` (used when baking models into a container image).

## Model types

Every entry has the fields above: an id, files pinned by size, SHA-256
and SHA-512, the licences and the class they give. `type` names the
schema an entry follows beside them. A reader that does not know a type
still has every shared field, and this build rejects a type it does not
know.

| Type | Entries | Beside the shared fields |
|---|---|---|
| `TYPE_ANALYSIS_ARTIFACT` | The models, heads, lexicons, centroid sets and datasets the analysis add-ons read. The type of an entry with no `type`. | Nothing. `bundle` is rejected. |
| `TYPE_ENCODER_BUNDLE` | A sealed encoder bundle (docs/bundle.md): an embedding model, a reranker or an extractive QA model as the core loads it. | `bundle`, required. `kind` is `KIND_MODEL`, `format` is `FORMAT_BUNDLE`, and `files` lists `manifest.json` and every file the manifest names, each at its path in the bundle directory. |

An encoder bundle is pinned twice. The index pins every file, the
manifest among them, and the manifest pins every other file by size and
SHA-256. Once the files are fetched and verified (fetch rule 6) the
manifest must describe the entry: its `model.id`, `model.revision` and
`task` are the entry's `bundle`, its `model.license` is the entry's
`license`, every file it names is listed in the entry with that size and
SHA-256, and the entry lists no file but the manifest that it does not
name. The entry's class comes from its licences by the table above, as
for any artifact, so a bundle of a model trained on restricted data is
`CLASS_LOCAL_ONLY` and fetched only under its `origin`. The artifact's
directory in the cache is the bundle directory, and `turbo-kserve
--model id=<id>` serves it from there (docs/kserve.md, Serving a model
by id).

The built-in index lists one encoder bundle, `minishlab-potion-base-8m`:
the potion-base-8M static model as the bundle tool makes it from its
recipe, its four files published in this repository's releases. A
release asset has a flat name, so each file's `url` ends in the file's
base name while its `path` keeps the bundle's directories.

A bundle of heads that `turbo-train-head assemble` writes is listed as
an analysis artifact instead (`KIND_HEAD` or `KIND_MODEL` in
`FORMAT_SAFETENSORS`, with its `manifest.json` among its files), where
the tagger's lookups by language and component find it
(analysis/tagger/src/zoo.rs). `turbo-kserve --model id=<id>` serves it
from its cache directory too, by its zoo id alone, and the workbench
installs it and loads the installed directory as it does any bundle.

### Importing a sealed bundle

The zoo reads only its own index. A model that exists in another layout
gets an entry through an importer (`turbo_zoo::import`), which reads the
model, verifies it, and writes the entry; nothing is taken on trust from
the layout it came in.

`turbo-zoo import-bundle <bundle-dir>` (`import::bundle`) writes the
`TYPE_ENCODER_BUNDLE` entry of a sealed bundle directory, one the bundle
tool made or sealed. It reads `manifest.json` and every file the
manifest names, holds each to the size and SHA-256 the manifest pins,
and records its SHA-512. The model id, revision, task and licence are
the manifest's; `version` is the revision. The flags give what a bundle
does not say of itself:

| Flag | Entry field |
|---|---|
| `--id <id>` | `id`. Required. |
| `--base <https url>` | Where the directory is published: each file's `url` is `<base>/<path>`. Required. |
| `--license-terms <https url>` | `license_terms`. Required. |
| `--trained-on <name> <licence> <https url>` | One `trained_on` entry; repeat it for each dataset. The entry's class is the most restrictive of the manifest's licence and these. |
| `--attribution <text>` | `attribution`, required whenever a licence asks for it. |
| `--origin <https url>` | `origin`, for a class of `CLASS_LOCAL_ONLY`; `--base` must lie under it. |
| `--component <COMPONENT_*>` | `component`. Without it an embedding bundle is `COMPONENT_DENSE_ENCODER`, an extractive QA bundle `COMPONENT_EXTRACTIVE_QA`, and a reranker `COMPONENT_RERANKER`. |
| `--language <tag>` | `language`. |
| `--into <zoo.json>` | Adds a new entry to that index file (or updates an existing entry only when no published file digest or bundle summary changes in place), and writes the file in the canonical form through a temporary name. Every other entry of the file is kept, one the zoo refuses and does not list among them, and a file that does not load as an index or violates immutability is left as it is. A file that is absent is made holding the one entry. Without the flag the entry is printed as an index of its own. |
| `--revision <YYYY-MM-DD> --reason <text>` | With `--into <zoo.json>`, appends the imported files as a new dated revision on the existing entry of `--id`, leaving the original release and earlier revisions untouched. |

A file that is absent, a symlink, under a directory of the bundle that
is a symlink, or not the bytes its manifest pins refuses the import (no
byte is read from outside the bundle directory), and so does an entry the index would not load: a
class that needs an `origin` and has none, a missing attribution, a
refused licence. `turbo-zoo index` prints the index the command reads
(the built-in one, or `--index <zoo.json>`) in the canonical form, with
any entry the zoo refuses, to
start an index file that also lists the built-in entries.

### Importing from Hugging Face

`turbo-zoo import-hf <owner/name> <commit>` (`import::hugging_face`)
writes the entry of a Hugging Face model repository at one commit. The
commit is 40 lowercase hex digits; a branch or a tag may move and is
refused before anything is asked. The importer reads the repository's
own listing of that commit
(`/api/models/<owner>/<name>/tree/<commit>?recursive=true`), fetches
each file at `https://huggingface.co/<owner>/<name>/resolve/<commit>/<path>`,
which becomes its `url`, and refuses a file that is not the size the
listing gives or not the bytes the repository records for it: by
SHA-256 for a file in large file storage, and for any other by the id
git gives the file (the listing's `oid`, the SHA-1 of `blob <size>`, a
zero byte and the bytes). The git id only ties the file to the commit;
the entry pins the size, SHA-256 and SHA-512 of the bytes read. A listing of 1000 entries or more is refused, since
it may have been cut. A file's path is percent-encoded in its address
where an address would not carry it as it is (a space, a character
outside ASCII). A file the importer cannot take (a path that leaves the
repository, a file in large file storage with no SHA-256, any other
file with no git id) is refused
when it is imported, and holds up no other: with `--file`, only the
files named are read.

| Flag | Entry field |
|---|---|
| `--id`, `--license-terms`, `--trained-on`, `--attribution`, `--origin`, `--component`, `--language`, `--into` | As for `import-bundle`. |
| `--license <SPDX id>` | `license`. Required: the importer does not read a model card for it. |
| `--kind <KIND_*>`, `--format <FORMAT_*>` | `kind` and `format` of an analysis artifact. Required without `--bundle`. |
| `--version <text>` | `version`; the commit when left out. |
| `--file <path>` | One file of the repository to list; repeat it, in the entry's order. Without it every file of the commit is listed, in the listing's order. |
| `--bundle` | The repository holds a sealed bundle directory: the entry is a `TYPE_ENCODER_BUNDLE` one, with `kind`, `format`, `version` and `bundle` from `manifest.json`, checked against the entry as fetch rule 6 does. `--license` must be the manifest's. |

A model whose class is `CLASS_LOCAL_ONLY` takes
`--origin https://huggingface.co/<owner>/<name>`, which every file's
address lies under.

### Importing an OCI artifact

`turbo-zoo import-oci <registry>/<name>@sha256:<digest>` (`import::oci`)
writes the entry of an OCI artifact in a registry, such as one `oras
push` made from a model's files. The reference names the manifest by
its digest; a tag may move and is refused before anything is asked. The
manifest is held to that digest and each layer to the size and SHA-256
digest the manifest gives it. A layer is one file: its `path` is the
layer's `org.opencontainers.image.title` annotation and its `url` is the
blob's own address, `https://<registry>/v2/<name>/blobs/sha256:<hex>`,
which names its bytes. The flags are `import-hf`'s without `--file`;
`version` is `sha256:<digest>` when left out, and `--bundle` reads a
sealed bundle directory from the layers.

Docker Hub's registry is `registry-1.docker.io`. A reference that names
`docker.io` or `index.docker.io`, as image references spell it, is read
as that host, and the entry's addresses name it.

An image index, a layer that names no file (a container image's file
system layer, so a model packed into an image's file system is not
imported), a layer that is a directory packed as one archive (what
`oras push` makes of a directory; push each file as a layer of its
own), and a digest that is not SHA-256 are refused.

`OciRegistry` (the `http` feature) is the registry client and a
`Transport`: it reads manifests and blobs by digest without
credentials, answers a registry's `WWW-Authenticate: Bearer` challenge
once per repository with an anonymous token from the service the
challenge names, and follows a redirect to the registry's storage
without the token, over HTTPS only. Each redirect is followed one hop at a time, and a manifest
request that any hop sends on to another host is reported as that
redirect and is not followed.
Most registries ask for such a
token for public repositories too, so a file at a blob address is
fetched through it: `turbo-zoo fetch` and a zoo server (`Catalog::http`)
read an index's addresses through `Sources::https()`, which asks each
address plainly and then through `OciRegistry`. The ignored test
`analysis/zoo/tests/registry_address.rs` fetches a file of the
published POS model from its Docker Hub blob address that way. `OciRegistry::with` sends a registry's requests
to another address: an `https://` one, such as a pull-through mirror,
or `http://` on this machine alone (`127.0.0.1:<port>`, `[::1]:<port>`,
or `localhost:<port>`), and refuses any other. Even when a loopback
`http://` base is given, every token endpoint, token redirect, and
manifest or blob redirect hop is validated before a request is sent so
plaintext traffic can never escape to a non-loopback host.
`analysis/zoo/tests/import_oci.rs` and `analysis/zoo/tests/oci_transport.rs`
run the importer and client against an in-process loopback registry that
issues the challenge, the token and the redirects. The manifest and the
challenge Docker Hub itself serves for the published model are kept as
recorded (`analysis/zoo/testdata/recorded/`, the manifest held to its
digest), and unit tests read them.

### What an import keeps

`import-hf` and `import-oci` read every file to pin it, and keep each
one in the cache as the entry's file (`<cache>/<id>/<path>`, the
directory `fetch` uses), so the `fetch` that follows downloads nothing
more. Run again, the same import takes every file from the cache: its
source names each one's bytes beforehand, by SHA-256 for a layer of an
OCI artifact and a Hugging Face file in large file storage, by git id
for any other Hugging Face file. A kept file is held to that size and
digest before it is used, and one that holds other bytes is downloaded
again and replaced. `--no-keep` imports without keeping anything.

Only an accepted entry's files go into the cache. While the import
runs, each file it downloads is written whole under a temporary name
beside its place (`<name>.partial.<pid>.<n>`), and they are put in
place together once the entry is accepted. An import that fails, on a
later file or because the entry is refused, removes what it wrote and
every directory it leaves empty: the cache is as the import found it,
and files it already held under that id, another entry's among them,
are not replaced. Run again, a failed import downloads its files again.
Two cases leave something behind: an import that is killed leaves its
temporary files, which nothing reads and a later run does not reuse,
and when one file cannot be put in place after the entry was accepted,
the files put in place before it stay (each is whole and verified) and
the import fails. In the library the importers take the cache directory as
`keep` (`RepoImport::keep`, `OciImport::keep`), and keep nothing
without it.

The two importer network tests keep their downloads in the directory
`TURBO_TEST_ZOO_CACHE` names when it is set, and leave it in place, so
a later run on the same machine does not download the files again.

### Test stand-ins and real-service checks

The repository's no-mocks rule forbids replacing production logic with
stubbed answers that bypass real verification or protocol handling. In
`turbo-zoo`, tests fall into three explicit categories whose module
names appear directly in `cargo test` output:

1. **In-memory `Transport` implementations** (`in_memory_transport` in
   `analysis/zoo/tests/import_hugging_face.rs`, plus `Always`, `Down`,
   and `One` in `analysis/zoo/tests/sources.rs` and
   `analysis/zoo/tests/transfer.rs`): `Transport` is the public trait
   boundary whose contract is to return bytes for a URL while the zoo
   itself enforces size, SHA-256, SHA-512, unpacking, and cache rules.
   Implementing `Transport` in memory exercises the production importer,
   cache, and verifier without stubbing out any check.
2. **Protocol-level in-process loopback servers** (`socket_protocol` in
   `analysis/zoo/tests/import_oci.rs` and
   `analysis/zoo/tests/oci_transport.rs`, plus `analysis/zoo/tests/s3.rs`,
   `analysis/zoo/tests/drive.rs`, and `analysis/zoo/tests/oauth.rs`):
   HTTP clients that speak a wire protocol (`OciRegistry`, `S3Bucket`,
   `GoogleDrive`, `GoogleOAuth`) bind a real loopback `TcpListener`
   (`127.0.0.1:0` or `[::1]:0`) and exercise the production `ureq` stack
   over real sockets, including challenges, signatures, token isolation,
   and redirect hops.
3. **Real-service integrations** (`real_service`, marked `#[ignore]` so
   default `cargo test` runs stay offline and deterministic, and listed as
   `ignored` in test reports):
   - Hugging Face (`analysis/zoo/tests/import_hugging_face.rs`,
     `real_service::a_real_repository_imports_as_the_entry_the_builtin_index_holds`):
     imports `BAAI/bge-small-en-v1.5` at the commit pinned in
     `Index::builtin()` (~134 MB download) over `Http::new()` and
     compares the result file-for-file against the built-in index. Run
     with `cargo test -p turbo-zoo --test import_hugging_face -- --ignored`.
   - OCI (`analysis/zoo/tests/import_oci.rs`,
     `real_service::a_real_artifact_imports_and_fetches_from_its_registry`):
     imports `registry-1.docker.io/pipestreamai/turbo-en-masc-pos-modernbert-base-2@sha256:ac9d7e33c8f91cfaab3f6279d4b5adccaa8c651f6ac29b5cfece6ccba6fa0092`
     (~615 MB download, matching
     `analysis/zoo/testdata/recorded/docker-hub-artifact-manifest.json`;
     overridable via `TURBO_TEST_OCI_REFERENCE`) over `OciRegistry::new()`
     and fetches it back through `Zoo`. Run with
     `cargo test -p turbo-zoo --test import_oci -- --ignored`.

Production endpoint overrides follow strict transport rules:
- `OciRegistry::with` allows `https://` mirrors or explicit loopback
  `http://` (`127.0.0.1:<port>`, `[::1]:<port>`, `localhost:<port>`) and
  validates every token endpoint and redirect hop before sending.
- `GoogleOAuth::with_endpoints` allows `https://` or loopback
  `http://127.0.0.1:<port>` / `http://localhost:<port>` with
  `max_redirects(0)`.
- `S3Bucket::with` intentionally allows `http://host:port` as well as
  `https://host` for self-hosted S3-compatible stores (such as RustFS)
  with `max_redirects(0)`.
- `GoogleDrive::with` allows HTTPS or the same explicit loopback HTTP
  authorities as OCI. List redirects stay on the API endpoint. Media redirects may use another
  HTTPS authority, or an explicit loopback HTTP authority when the API endpoint
  uses loopback HTTP. Only the initial request carries credentials.

A zoo server lists the imported bundles when it is started with that
file (`--catalog-index`, docs/grpc-catalog.md), and serves their files
from its store or from a directory that holds the bundle at
`<root>/<id>/` (`Directory`), each verified against the entry.

## Acceptance file

Which user accepted which licence, in the zoo's home directory as
`acceptances.json`. Strict JSON in canonical form, like the index:

```json
{
  "acceptances_version": 1,
  "accepted": [
    {
      "user": "alice",
      "license": "CC-BY-SA-4.0",
      "license_text": "https://creativecommons.org/licenses/by-sa/4.0/legalcode",
      "accepted_at": 1792000000
    }
  ]
}
```

| Field | Type | Meaning |
|---|---|---|
| `acceptances_version` | uint32 | 1, or 2 when an acceptance holds `artifact` or `license_text_sha256`. The file is written at the lowest version that holds it, so a reader of version 1 reads every file made without a page. Both versions read. |
| `accepted[].user` | string | Who accepted: 1 to 256 bytes, no control characters, no leading or trailing whitespace. |
| `accepted[].license` | SPDX string | A licence of `CLASS_LGPL`, `CLASS_SHARE_ALIKE`, `CLASS_GPL` or `CLASS_LOCAL_ONLY`. A permissive licence needs no acceptance and a refused one cannot be accepted; either rejects the file. |
| `accepted[].license_text` | https URL | The text the user was shown. For a licence with one text, the zoo's address for it; for `LicenseRef-RestrictedPublic`, the host's terms page as the index gives it (`license_terms`), so each host's terms are accepted on their own. |
| `accepted[].accepted_at` | uint64 | Seconds since the Unix epoch, UTC. |
| `accepted[].artifact` | artifact id | Version 2, optional: the artifact whose page showed the terms (the demo's Models tab, through `RecordLicenceAcceptance`). For audit only; the acceptance covers every artifact under the same terms. |
| `accepted[].license_text_sha256` | SHA-256 | Version 2, optional: the SHA-256 of `license_text` as the page displayed it. A digest of other text rejects the file. |

Every field of version 1 is required; a version 1 file with a version 2
field is rejected. One user accepts one licence and text at most
once. An absent file means nothing has been accepted. The zoo never
writes the file on its own: only the user's explicit action adds an
entry. `turbo-zoo accept <licence>` (or `turbo-zoo accept
LicenseRef-RestrictedPublic <terms>`, with the address `turbo-zoo show`
prints) prints the address of the text, and for local-only terms,
restricted or non-commercial, what they allow, and records nothing; the
same command with `--yes`, run after reading it, records the
acceptance. A permissive or refused licence is not offered: the command
says why and records nothing. `turbo-zoo revoke` removes one, and names
a permissive or refused licence the same way.

## Fetch rules

For `fetch(id, user)`:

1. An id the index does not have: `NotFound`. A refused artifact:
   `Refused`, naming each refused licence and why.
2. Every distinct licence among the artifact's own and its training
   data's whose class needs acceptance under the policy must be
   accepted by `user`, with its text: the licence's own address, or for
   `LicenseRef-RestrictedPublic` the `license_terms` next to it.
   Otherwise `NotAccepted`, naming the class, the user and each missing
   licence with its text's address. Nothing is read, fetched or
   written. The `CLASS_LOCAL_ONLY` check of step 2 does not depend on
   the GPL policy. The acceptance file is read only when the artifact
   needs some acceptance (`Zoo::fetch_with`), so a malformed or stale
   file never blocks a permissive artifact; when it is read, an
   unusable entry is reported with the file's path and the entry's
   position (`accepted[3]`).
3. Each file goes to `<cache>/<id>/<path>`. The directories below the
   cache are checked one at a time, from the top, before anything is
   made below them: a symlink or a non-directory on the way, or a
   symlink at the file's own path, is an error, so the zoo never
   creates, reads or writes anything elsewhere on disk.
4. A file already in the cache is read and checked by size, SHA-256 and
   SHA-512 on every call. One that is absent or fails is fetched from
   its `url`. A file that lists further locations (`also`) is asked for
   at `url` first and then at each of them in order: a location that
   fails, or serves bytes that are not the file by the checks of step
   5, passes the request to the next, and the first whose bytes are the
   file is the one kept. When none serves it the error names what each
   location said, and nothing is written. The HTTP transport follows the redirects the server
   issues, up to 10, over HTTPS only: a redirect to an `http://` address
   is an error. Where a redirect leads is not checked against the index
   or the `origin` (a GitHub release redirects to another host), so the
   `origin` rule covers the addresses the index names, not every host a
   download passes through. Step 5 checks the bytes, so they are the
   ones the index records wherever a redirect leads. The HTTP transport
   gives up on resolving or connecting after 30 seconds and on a read
   that waits 60 seconds for bytes (`CONNECT_TIMEOUT`, `READ_TIMEOUT`),
   naming the timeout: a host that stops sending fails, one that keeps
   sending slowly does not. `Http::with_call_limit` also bounds each
   whole request.
5. Fetched bytes are checked by size, then SHA-256, then SHA-512, before
   they are written. The first failure is `Integrity`, naming the
   artifact, the path, the check and both values; nothing is written.
   Bytes that pass are written through a temporary name beside the
   file that is this write's own (`<path>.partial.<pid>.<n>`), created
   anew, never opened through a link, and renamed onto the file; it is
   removed if the write fails. Fetches of one artifact in several
   threads or processes therefore never touch each other's bytes, and
   each rename puts a whole, verified file in place. The acceptance file
   is saved the same way. The transport is told the expected size; the HTTP transport reads at
   most one byte more, and asks for the bytes unencoded
   (`Accept-Encoding: identity`). For a file with a `download` entry,
   the transport is told the larger of `download_bytes` and `size`; the
   fetched bytes are checked by `download_bytes` and `download_sha256`
   (`Check::DownloadSize`, `Check::DownloadSha256`), unpacked to exactly
   `size` bytes (`Check::Unpack` when they do not), and the unpacked
   bytes are then checked by size, SHA-256 and SHA-512 as any other
   file before they are written. Fetched bytes that fail the wire check
   but verify as the file itself are kept: a server encoded the file
   anyway (`Content-Encoding: gzip`) and the transport decoded it. The
   zoo's own HTTP transport is built without that decoding.

6. For a `TYPE_ENCODER_BUNDLE` entry the cached `manifest.json`, verified
   in steps 4 and 5 as the entry's file, is read and checked against the
   entry ("Model types", above). A manifest that describes another
   model, or names other files than the entry lists, is
   `ZooError::Bundle` and the artifact is not handed out.

Step 2 runs on every call, cached files or not, so a revoked acceptance
takes effect at once. There is no hash cache, as in the bundle loader.

`Zoo::ensure` (and `Zoo::ensure_with`) wraps `Zoo::fetch_with` for
redistributable models and heads: it enforces `Acceptances` for
`CLASS_LGPL`, `CLASS_SHARE_ALIKE`, and `CLASS_GPL` and refuses
`CLASS_LOCAL_ONLY` with `ZooError::LocalOnly` before touching the
transport. `Index::find(language, component)` orders matching entries
from least to most restrictive licence class (`CLASS_PERMISSIVE` first,
in index order within a class) so callers default to a permissive model
or head when several serve the same language and component. Beside
`Blobs` and `Http`, `Directory` serves verified bundle files from a
local directory root (`<root>/<id>/<path>` or `<root>/<path>`).

## Self-hosted mirrors

An artifact file's `url` is any `https://` address that serves the
recorded bytes for as long as the entry exists; the fetch checks in step
4 above make the transport untrusted. A self-hosted store needs no zoo
changes when it serves plain HTTPS GETs: an S3 bucket with public-read
objects (or presigned URLs) works as is, with object keys named so they
never change bytes (`<artifact>@<commit>/<path>`, or the file's SHA-256
in the key; never a mutable `latest`).

Two knobs in `turbo_zoo` cover the cases plain HTTPS does not:

- A mirror served with a publicly trusted certificate (a wildcard
  certificate for the organization's domain, for example) needs no zoo
  knob at all: the default transport's public roots already trust it.
  Certificates and private keys live on the host only and are never
  committed; the tree test refuses a committed private key block.
- `Http::with_root_ca_bundle_pem` builds an HTTPS transport trusting
  only the PEM-encoded CA bundle it is given, for a mirror served with a
  private CA. Every `-----BEGIN CERTIFICATE-----` block in the bundle
  must parse. The public roots are not in the set; a deployment that
  fetches both mirrored and public artifacts keeps `Http::new()` for the
  public ones and the custom transport for the mirror.
- `Mirror::new(base, inner)` rewrites every fetch to
  `<base>/<original host>/<original path>`, so one mirror of several
  origins keeps them apart, and a file's further locations (`also`) are
  rewritten the same way. The base cannot include a query or fragment.
  Digest checks run unchanged on what the mirror serves.

An OCI registry also works: blobs are served by digest over HTTPS
(`/v2/<name>/blobs/sha256:<digest>`), so the address is self-pinning and
cross-checks the index's `sha256`. Bundles go up as OCI artifacts (ORAS)
when containers and models should share one pipeline; otherwise the S3
bucket is the simpler host.

`Zoo::cache_status(id)` reads and checks the cached files as step 4
does, and reports `Cached`, `Missing` (the first absent file) or
`Corrupt` (the first file that fails, and why), with no fetch, no write
and no directory made. An encoder bundle whose files all verify and
whose manifest does not describe its entry is `Corrupt` at
`manifest.json`, with the reason a fetch refuses it for, and a zoo
server does not list such a bundle as installed. It checks no licence and hands out no path:
`fetch` does that. `Home::from_env` finds the directory the `turbo-zoo`
command uses (`$TURBO_ZOO_HOME`, else `$XDG_DATA_HOME/turbo-zoo`, else
`~/.local/share/turbo-zoo`), with the cache at `Home::artifacts` and the
acceptance file at `Home::acceptances`; `UserId::from_env` reads `$USER`,
else `$USERNAME`.

### Other sources: a content-addressed store and a list of sources

The zoo asks its transport for each file with `Transport::get_file`,
which gets the artifact and the index's record of the file. By default
it fetches the file's address, as before; a transport that finds files
another way overrides it.

- `Blobs::new(root)` is a content-addressed store on disk: each file,
  unpacked, at `<root>/blobs/sha256/<hex>` of its SHA-256. The same
  layout serves a zoo server's store, a library's local copy and an S3
  bucket, so any one can seed another, and a key always names the bytes
  the index pins. `Blobs::put(bytes)` keeps bytes under their own
  SHA-256, written whole through a temporary name. As a transport it
  serves a file by its SHA-256 alone, never by address, and refuses a
  symlink or anything but a plain file.
- `Sources::new().then(name, source)...` tries its sources in order for
  each file and keeps the first answer that verifies by size, SHA-256
  and SHA-512 (after the wire check, for a file served compressed); a
  source that lacks the file, fails or serves other bytes passes the
  request on. When none has it, the error names what each said. A
  typical list is the local store, then a zoo server, then `Http`
  for the index's own address.
- `Sources::then_keep(name, store)` adds a store (anything that is a
  `Transport` and a `Keep`: `Blobs` or `S3Bucket`) that also keeps every
  file a later source serves, once it verifies, so the next read is
  local. A file it cannot keep is still handed over. The keeping store
  neither serves nor keeps an artifact whose class may not be
  redistributed (`CLASS_LOCAL_ONLY`, refused): such a file comes only
  from the sources after it, and no copy of it is made, on a server's
  store or on a user's own machine.
- `S3Bucket` (the `http` feature) is an S3 bucket or prefix, on AWS or
  an S3-compatible store such as RustFS, in the same
  `<prefix>/blobs/sha256/<hex>` layout: a file is read with one GET and
  kept with one PUT, each signed with AWS Signature Version 4 (computed
  with `turbo-sha256`, no AWS SDK), or unsigned for a public bucket.
  `S3Bucket::new("s3://bucket/prefix")` is configured the way the AWS
  tools are: `AWS_ENDPOINT_URL_S3` or `AWS_ENDPOINT_URL` for a store
  other than AWS (addressed path-style), `AWS_REGION` or
  `AWS_DEFAULT_REGION` (else `us-east-1`), and `AWS_ACCESS_KEY_ID`,
  `AWS_SECRET_ACCESS_KEY` and `AWS_SESSION_TOKEN`.
  `S3Bucket::signed_in(address, &sign_in)` opens a holder's bucket: from
  that environment for `SignIn::Environment`, or with the holder's own
  `SignIn::S3Keys`, which read nothing from the environment. Redirects
  are not followed, so a signed request is not replayed elsewhere.
  `analysis/zoo/tests/s3.rs` runs it against an in-process stand-in that checks each
  signature; `analysis/zoo/src/fetch/sigv4.rs` checks HMAC-SHA-256 against RFC 4231
  and the signatures against the S3 documentation's GET and PUT Object
  examples.

- `GoogleDrive` (the `http` feature) is a Google Drive folder, read
  through the Drive API v3 over the same HTTPS stack (no SDK), shared
  drives included. `GoogleDrive::new("gdrive://<folder-id>[/name/...]")`
  names the folder by its Drive id (`root` is My Drive), and the names
  after the id walk down from it. A file is looked for at
  `blobs/sha256/<hex>`, the layout the other stores share, and when it
  is not there at `<artifact-id>/<path>`, the zoo cache's own layout,
  so a store or a cache copied to Drive serves as is. Each folder on the
  way is found with one `files.list` query and remembered; the file is
  the first of its name whose size is the index's (read page by page),
  so a file of another size is never downloaded, and is read with one
  `files.get?alt=media`, at most its size and one byte more. Sign-in comes from `GOOGLE_OAUTH_ACCESS_TOKEN`, sent as a bearer
  token (one from `gcloud auth print-access-token`, or any OAuth flow
  the caller runs), or else `GOOGLE_API_KEY`, enough for a folder
  shared with anyone who has the link (sent as `X-Goog-Api-Key`); one
  of them is required. Neither ever travels in a URL, and a redirect is
  followed unsigned. List replies stay on the API endpoint, while media
  downloads may redirect to a separate HTTPS content server. `GoogleDrive::with` takes
  another endpoint; a plain `http://` one sends the token in clear text
  and is only for a stand-in on loopback in tests. It
  reads and does not keep: a library puts its own `file://` store first
  to keep what Drive serves. `analysis/zoo/tests/drive.rs` runs it
  against an in-process stand-in that answers the Drive API calls.

A zoo server keeps its files in such a store with
`--catalog-store file:///dir` or `--catalog-store s3://bucket/prefix`,
or in a data directory several servers share with `--catalog-data DIR`
(docs/grpc-catalog.md, The data directory). That directory's `public/`
side is a store of its own holding only files that need no acceptance,
so a library with the directory mounted reads it directly, with no
server running. Mount it read-only, or name a local store before it,
`TURBO_ZOO_SOURCE=file:///local/store,file:///mount/public,origin`,
since the first `file://` store named keeps what later sources serve.
An accept-first file is never there and is read through a server.
Started with `--zoo`, a server fetches an artifact on
its first read, so a library pointed at it with `grpc(s)://` needs no
separate install step. docs/zoo-container.md packs that server, the
page and a RustFS store into one `docker compose`. `turbo-zoo-remote`
(top-level `zoo-remote/`) adds the library's remote sources: a zoo
server over `grpc://` or `grpcs://`, an S3 bucket over `s3://`, a
Google Drive folder over `gdrive://` (the `gdrive` feature), and the
`TURBO_ZOO_SOURCE` list that names them.

### Holders: sources a user registers

An application that lets each user bring a store keeps the user's
sources as holders rather than in one process-wide
`TURBO_ZOO_SOURCE`. A holder (`turbo_zoo::Holder`) is a name the user
picks (1 to 64 characters, no comma or control character, unique per
user), a source address, and how it signs in (`SignIn`):

- `environment`: from the process environment, as `TURBO_ZOO_SOURCE`
  does, or not at all for a source that needs none;
- `google_oauth`: a Google grant, kept as the OAuth client id (and
  secret, for a client type that has one) and the grant's refresh token;
- `api_key`: a key, for a Drive folder shared by link;
- `s3_keys`: an S3 access key pair (`access_key_id`,
  `secret_access_key`, and `session_token` for temporary keys) that an
  `s3://` holder signs its requests with in place of the process
  `AWS_*` environment, with the bucket's `region` (else `us-east-1`)
  and, for an S3-compatible store, its `endpoint` (`http://host:port`
  or `https://host`, addressed path-style).

`Holders` keeps every user's holders, in the order they are tried, in
one strict JSON file (`Home::holders()`, `holders.json` beside the
acceptance file), one canonical form, unknown fields refused:

```json
{
  "holders_version": 1,
  "users": [
    {
      "user": "alice",
      "holders": [
        { "name": "laptop", "address": "file:///srv/zoo" },
        {
          "name": "team drive",
          "address": "gdrive://<folder-id>",
          "sign_in": { "kind": "google_oauth", "client_id": "...", "refresh_token": "..." }
        }
      ]
    }
  ]
}
```

The file holds sign-in secrets, so it is written through a temporary
name readable and writable by its owner alone on Unix. `register` adds a
holder last or replaces the one of the same name where it was; `remove`
and `move_to` change the list.

Signing a user in to Drive is `turbo_zoo::GoogleOAuth` (the `http`
feature): OAuth 2.0 authorization code with PKCE (RFC 7636, S256), scope
`drive.readonly`, offline so the grant carries a refresh token, over the
zoo's HTTPS stack. A web application sends the user to
`authorize_url(redirect, &pkce)` and calls `exchange(code, redirect,
&pkce)` from its redirect, after checking the `state` it got back; a
command line or desktop calls `sign_in_loopback`, which listens once on
`127.0.0.1`, hands the consent page's address to a callback that opens
a browser, and checks the `state` itself. Only the refresh token is
kept. `DriveAuth::Refresh(Renewing)` gets an access token from it on
first use, again a minute before each runs out, and once more when Drive
answers 401. `analysis/zoo/tests/oauth.rs` runs all of it against an
in-process server that answers both the token endpoint and the Drive
API.

Holders open into sources through `turbo_zoo_remote::Registry`, the
kinds of source by scheme. `Registry::builtin()` has `file`, `grpc` and
`grpcs`, `s3` and `gdrive` (a scheme whose feature the build leaves out
is still known, and refused when opened); an application adds a kind of
its own by implementing `Kind` (the schemes it claims, and how it opens
a holder into a transport or a keeping store) and calling `register`,
which also lets it take a built-in scheme over.
`Registry::sources(holders.list(&user), &user, Some(origin))` is the
user's list, in order, then the index's own addresses; the first store in it keeps what the
sources after it serve, as the first `file://` store of
`TURBO_ZOO_SOURCE` does. `TURBO_ZOO_SOURCE` itself is parsed through
the same registry (`Registry::spec`), each entry a holder that signs in
from the environment. A `file` or `grpc` holder signs in from the
environment only; an `s3` holder from the environment or with its own
`s3_keys`; a `gdrive` holder from the environment, with an API key or
with a Google grant.

Whatever the source, the licence check runs first: no source is asked
for an artifact whose terms the user has not accepted.

### The Hugging Face copies of the published models

The permissive models this project trains and publishes are release
assets of this repository (`url`) and, except the seven heads made over
MiniLM and BGE (Publishing), are also kept on Hugging Face, one
model repository per artifact named by its id under `pipestream-ai`,
holding each indexed file at its `path`. Each such file lists
`https://huggingface.co/pipestream-ai/<id>/resolve/<commit>/<path>` in
`also`, at the 40-digit commit that holds those bytes, so the artifact
installs when either host is unreachable. `turbo-zoo show <id>` prints
every location. `analysis/zoo/tests/builtin/hugging_face.rs` keeps the
list, and its ignored test installs each model from Hugging Face alone
(`cargo test -p turbo-zoo -- --ignored hugging_face`).

`turbo-en-masc-pos-modernbert-base-2` is kept in an OCI registry as
well, as the artifact
`docker.io/pipestreamai/turbo-en-masc-pos-modernbert-base-2:2` (manifest
`sha256:ac9d7e33c8f91cfaab3f6279d4b5adccaa8c651f6ac29b5cfece6ccba6fa0092`),
and each of its files lists a third location, the blob of its own SHA-256
(`https://registry-1.docker.io/v2/pipestreamai/<id>/blobs/sha256:<hex>`).
A registry answers only a request that carries its anonymous token, so
this location is read through `OciRegistry`: `turbo-zoo fetch` asks it
after plain HTTPS, and a caller of the library adds it to its `Sources`
the same way. The ignored test
`the_model_kept_in_a_registry_installs_from_the_registry_alone` installs
the model from the registry alone
(`cargo test -p turbo-zoo -- --ignored registry`). It keeps its cache in
the directory `TURBO_TEST_ZOO_CACHE` names when that is set: a later run
takes the weights from there, verified against the index, and downloads
only the small files again, so each run still reads the registry.

## Searching the index

`turbo-zoo search [<query>...] [options]` queries the local index (`Index::builtin()`,
or `--index <zoo.json>`) without calling a service. External Rust clients run the
same query engine through `Index::search(&SearchQuery) -> SearchResults`
(`analysis/zoo/src/search.rs`).

### Text matching and ranking

A free-text `<query>` is split on Unicode whitespace and case-folded in pure
Rust (ASCII fast path, plus full Unicode lower-upper-lower folding so `ß`/`ẞ`/`SS`,
dotted `İ` and Greek final sigma `ς`/`σ` compare equal). Every query term must
appear in at least one of the entry's `id`, effective `title`
(`Artifact::effective_title`), or effective `description`
(`Artifact::effective_description`). An empty or omitted `<query>` matches every
listed entry that passes the active filters.

Matches are ranked deterministically:

1. Exact `id` match, then `id` prefix match, then all terms matched in `id`.
2. Exact `title` match, then `title` prefix match, then all terms matched in `title`.
3. Summed per-term field weights (`id` above `title` above `description`) and
   token-boundary alignment scores.
4. Lexicographical `id` tie-breaking.

### Filters and facet dimensions

Every filter narrows the matched set before facet aggregation and paging. On the
command line, enum filters accept either the canonical index constant or the
lowercase shorthand without its prefix:

| Flag | Rust field | Values |
|---|---|---|
| `--component <value>` | `SearchQuery::component` | Any `Component` (`COMPONENT_POS` or `pos`, `COMPONENT_DENSE_ENCODER` or `dense-encoder`, and the rest of `.component`). |
| `--language <tag>`, `--lang <tag>` | `SearchQuery::language` | Any valid `Language` tag (`en`, `es`, `ca`, `fi`, `it`, `mul`). |
| `--class <value>`, `--licence <value>`, `--license <value>` | `SearchQuery::licence_class` | Any `LicenceClass` (`CLASS_PERMISSIVE` or `permissive`, `CLASS_LGPL` or `lgpl`, `CLASS_SHARE_ALIKE` or `share-alike`, `CLASS_GPL` or `gpl`, `CLASS_LOCAL_ONLY` or `local-only`, `CLASS_REFUSED` or `refused`). |
| `--task <value>` | `SearchQuery::task` | `ZooTask` (`Artifact::zoo_task`): `TASK_EMBED` (`embed`), `TASK_RERANK` (`rerank`), `TASK_EXTRACTIVE_QA` (`extractive-qa`), `TASK_CLASSIFICATION` (`classification`), `TASK_EXTRACTION` (`extraction`), `TASK_SYNTAX` (`syntax`), `TASK_SEGMENTATION` (`segmentation`), `TASK_LEXICON` (`lexicon`), `TASK_DATASET` (`dataset`). Derived from `.bundle.task` when present, else from `.component`, `.kind` and `.format`. |
| `--device <value>`, `--device-tier <value>` | `SearchQuery::device_tier` | `DeviceTier` (`Artifact::effective_device_tier`): explicit `.device_tier` when recorded; otherwise `None` for `KIND_DATASET`, `TIER_HAILO` (`hailo`) when any file ends in `.hef`, `TIER_NPU` (`npu`) when any file is OpenVINO IR (`openvino/...` or `.xml`), `TIER_EDGE` (`edge`) up to 64 MiB (`EDGE_TIER_MAX_BYTES`), `TIER_CPU` (`cpu`) above 64 MiB up to 768 MiB (`CPU_TIER_MAX_BYTES`), and `TIER_GPU` (`gpu`) above 768 MiB. |
| `--all-revisions` | `SearchQuery::all_revisions` | Boolean (`false` by default). By default, superseded revisions in the same series (older `bundle.revision` builds of the same model, task and device tier, older numeric `<stem>-<n>` versions, or entries superseded by a `<id>-revision-<date>` revision) are hidden from both results and facet counts. Passing `--all-revisions` includes every revision. |

`SearchResults::facets` (`SearchFacets`) reports counts across all five
dimensions (`component`, `language`, `licence_class`, `task`, `device_tier`)
over the full unpaged matched set, ordered by descending count and tie-broken
by canonical constant or tag order. Values with zero matches are omitted.

### Paging and output formats

- `--limit <n>` (`SearchQuery::limit`, default `20`, `DEFAULT_SEARCH_LIMIT`):
  maximum number of entries returned on the page. The CLI requires `n >= 1`; in
  the Rust API, `limit == 0` performs a count-and-facets-only query returning
  an empty `items` slice alongside `total` and `facets`.
- `--offset <n>` (`SearchQuery::offset`, default `0`): zero-based index of the
  first returned item. An offset at or past `total` returns an empty `items`
  slice while keeping `total` and `facets` for the full matched set.
- Human output prints the page header (`showing 1..20 of 52 results`,
  `0 results`, or `showing 0 of N results (offset M)`), two lines per matched
  entry (`id`, class, language, component or kind, task, device tier, version,
  followed by indented title and summary), and the `facets:` block.
- `--json` serializes `SearchResults` as pretty JSON (`total`, `offset`,
  `limit`, canonical `items` entries, and `facets` lists of `{"value", "count"}`
  objects).
- Unknown flags, duplicate flags, missing values, invalid enum or language
  values, and invalid `--limit` or `--offset` integers exit non-zero with a
  diagnostic on standard error.

## Card quality scores

Every entry in an index has a deterministic card quality score from `0`
to `100` (`turbo_zoo::CardQualityScore`, `analysis/zoo/src/score/mod.rs`)
that summarizes what the entry and its card document. It measures
documentation and measurement completeness, never model quality itself.

The score is always computed from the `Artifact` index entry and optional
verified card or bundle files (`README.md`, `manifest.json`, `card.json`,
`gate.json`); no manual score field exists in `zoo.json`. A card's YAML
frontmatter is the block it opens with as given, found before anything is
taken out of it. Three parts of a Markdown card are not read as evidence:

- A `## Card Quality Score` section, rendered or typed: everything from that
  heading to the next heading of its level or above, or to the end of the
  card. A score marker is a comment and ends no section, so text typed under
  the heading is the score's with or without markers, and a section of its
  own behind it is the card's. A table with the score's `Part`, `Score`,
  `Weight` and `Details` columns is not read either, and a score marker
  counts only on a line of its own; text after it on the same line is text.
  Rendering a card again replaces the section, so text typed in it goes. The
  text around it stays byte for byte, with a blank line where a section stood
  between two lines of text so they never join into one paragraph, heading or
  table. The block goes before the first section after the card's title, or
  at the end of the card, in front of a code fence that never closes. A body
  that would open like frontmatter once a marker is out keeps a blank first
  line, so it stays a body.
- The file table under `## Files`.
- Text copied from the index entry, which a rendered card puts between
  `<!-- turbo-zoo:index:start -->` and `<!-- turbo-zoo:index:end -->`. The
  entry is scored itself, so its description, attribution and revision
  reasons count once and only for what they are. A block counts as copied
  only when it is closed and holds exactly what the renderer writes there for
  the entry; markers around any other text, or left open, are comments like
  any other.

An incomplete-disclosure caveat is read in the card the entry and its verified
files render to, and in a given card's own text: frontmatter, tables, code and
copied index text included. A phrase counts as a reader sees it: across a line
break in a wrapped paragraph or a quote, and with marks of emphasis or code, a
comment, a tag, a link, quote marks or a character reference in it (`does
**not** enumerate`, `source is [unconfirmed][note]`). A frontmatter scalar
counts as YAML reads it, with the escapes of a double-quoted scalar decoded
(`"source\x20is unconfirmed"` is `source is unconfirmed`). A score section is
no text of the card, so a caveat typed in one is not read, and the
`licence_and_data` details name a counted caveat in words that are none. A
caveat goes when its text goes: take the sentence out of the card and the next
score counts none.

A verified `manifest.json`, `card.json` or `gate.json` speaks for itself: a
card cannot add to what the file says. A rendered card also names what it
read from those files, one line for each, so it scores the same on a machine
that has not fetched the bundle. Its evaluation table, the one with the
columns `Head`, `Dataset`, `Split`, `Metric`, `Score` and `Baseline` as the
renderer writes them, is read for metrics alone: a corpus name in it that
reads like a speed or a receipt is a name.

The first heading of a card, when it is at the top level, is the card's title
and stays with its text, even when it reads `# Card Quality Score`. A title in
the index that would read as the heading of a score section (`## Card Quality
Score`) is written with the entry's id behind it.

### Text about something absent

Text counts for what it says is there. The rules are word lists, not a
reading of the language, and they err on the side of no points:

- A paragraph, a quote and a list item are read whole, over their line
  breaks, clause by clause. A clause ends at a semicolon or a full stop.
- A clause that says something is absent or still to come scores nothing:
  `planned`, `pending`, `untested`, `withdrawn`, `not yet run`, `will be
  measured`, `scheduled`, `in progress`, `example only`, `no receipt`,
  `receipt: none`, and text that is struck out. When such a clause points back
  (`This is not yet run.`), the clauses before it score nothing either. One
  that goes on with a setting (`It was not evaluated on OntoNotes.`) takes
  nothing from them. A denial counts within its part of the clause, between
  commas, colons and brackets: `without batching, measured on CPU` is a
  measurement.
- A line that only gives a status is about the text beside it. One that ends
  in a colon (`Not shipped:`) sets the paragraph, list or table after it
  aside. The first text of a section (`Planned, not yet run.`) sets the
  section aside, or, under the card's title, the text up to the next heading.
  Any other sets aside the text before it, or, when that names no evidence,
  the text after it.
- `Hardware: none`, `Receipts: none` or `No hardware records` says so for the
  rest of its section: a number for the base model after it scores nothing.
  Such a line names the evidence and nothing else: a measured number scores
  after `No special hardware needed.`
- A receipt or a benchmark record that is said to be `removed`, `deleted`,
  `missing`, `absent`, `unavailable`, `dropped`, `lost`, `withheld`, `omitted`,
  `excluded`, `left out`, `private`, `internal`, `purged`, `reverted`, `coming`
  or `no longer` there is none.
- A target, an estimate or a limit is no measurement (`Target: under 5 ms on
  CPU`, `estimated 5 ms`, `a timeout of 5 ms`), unless it stands behind a
  measured number and has its own (`5 ms, down from an estimated 8 ms`).
  Neither is a table column headed `Target` or `Planned`. The number has to
  stand with its unit, before it (`5 ms`, `1,200 rows/s`) or behind its name
  (`p50: 1.8`): `the p50 on a Xeon Gold 6338 is in section 4` gives none. In a
  table, the unit may stand in the column's header (`CPU p50`) or in the line
  before the table, when that ends in a colon (`p50 in ms, 32 rows:`). A
  target that a model is compiled for is one (`the CPU target runs at 5 ms`).
- A table row with such a cell (`planned`, `not shipped`) scores nothing.
- A section under a heading like `## Planned hardware`, `## Roadmap`, `##
  Future work` or `## Next steps` scores nothing, down to the next heading of
  its level or above. The card's title is a name and sets nothing aside.

### Scoring parts and weights

The five parts sum to `100` points (`SCORE_MAX`):

| Part | Weight | Rule |
|---|---:|---|
| `metrics` (metrics against a named eval) | `25` | `25` points when at least one quantitative evaluation metric (`accuracy`, `acc`, `f1`, `f1-score`, `f_measure`, `span_f1`, `entity_f1`, `token_f1`, `conll_f1`, `macro_f1`, `micro_f1`, `las`, `uas`, `ndcg`, `mrr`, `map`, `recall`, `precision`, `average_precision`, `spearman`, `pearson`, `roc_auc`, `auroc`, `pr_auc`, `brier`, `exact_match`, `gate_score`, `wer`, `cer`, `bleu`, `rouge_l`, or with a cutoff `ndcg@k`, `mrr@k`, `recall@k`, `precision@k`, `map@k`, `hit@k`, `hits@k`, `p@k`, `r@k`) with a finite numeric score is paired with a named evaluation dataset, benchmark, or held-out split (from `manifest.json` `head_provenance`, `gate.json`, `card.json`, YAML `model-index`, a card evaluation table, or a structured metric clause in `attribution`, `description`, or card prose). `0` points when absent or unpaired with a named evaluation. |
| `licence_and_data` (licence and training data named) | `25` | `10` points when the artifact's own `license` is a non-refused SPDX identifier, `license_terms` is present, and `attribution` is non-empty whenever `Licence::requires_attribution` holds, plus up to `15` points for data provenance. For `KIND_MODEL`, `KIND_HEAD`, and `KIND_CENTROIDS`: `15` points when at least one concrete training dataset is named in `trained_on` (with non-refused `license` and `license_terms` distinct from a Hugging Face model repository or self-referential `LicenseRef-RestrictedPublic` model card) or in YAML `datasets:` / a `## Training Data` card section, with no incomplete-disclosure caveat (`does not enumerate`, `source is unconfirmed`, `states no source`); `8` points when `trained_on` names only a base checkpoint or restricted-card notice, or carries an incomplete-disclosure caveat; `0` points when no training data is named. For `KIND_DATASET` and hand-written `KIND_LEXICON` (`trained_on` empty): `15` points when `attribution` or the card names source provenance without an unconfirmed-source caveat (`8` points with a caveat, `0` points when absent). Derived `KIND_LEXICON` entries with `trained_on` follow the `trained_on` rule. |
| `eval_receipts` (eval receipts linked) | `20` | `10` points for a pinned verification or parity file in the artifact (`reference/reference.safetensors`, `gate.json`, `receipt.json`, or `card.json` in `files[]` with SHA-256 and SHA-512 digests, or verified `manifest.json` `reference`), plus `10` points for a linked or embedded evaluation receipt (`manifest.json` `head_provenance` with commit and corpus SHA-256 digests, verified `gate.json`/`card.json`, or a card reference to `<dir>/receipt.json`, `gate.json`, `summary.json`, `trainer/recipes/records/<dir>/<file>.json`, or `analysis/eval/records/<dir>/<file>.json`). A card that links an evaluation receipt together with the SHA-256 or git commit that pins it earns the full `20` points; a digest belongs to the file it stands behind in the clause or table row, or to the first file when it stands before every name. `0` points otherwise. |
| `hardware_records` (hardware records present) | `20` | `20` points when the card documents measured hardware execution on a named device or backend (`CPU`, `CUDA`, `Metal`, `Level Zero`, `NPU`, `Hailo`, or named processor/accelerator) paired with latency (`ms`, `p50`, `p99`, `mean_ms`), throughput (`rows/s`, `words/s`, `tokens/s`, `tok/s`, `docs/s`, `samples/s`, `sentences/s`, `qps`), device conformance (`min_cosine`, `max_abs_diff`), or a link to `benchmarks/records/<record>.json` or `benchmarks/ranges/<record>.json`. `10` points when target hardware is declared or compiled without benchmark measurements (compiled `.hef` or OpenVINO IR `.xml` in `files[]`, explicit `device_tier` on the entry, or verified `manifest.json` `artifacts[].backends` that name `cpu`, `cuda`, `metal`, `levelzero`, `npu` or `hailo`). `0` points otherwise. |
| `revision_notes` (revision notes) | `10` | `10` points when the artifact has non-empty chronological `revisions` (each with a validated `YYYY-MM-DD` `date` and non-empty `reason`), or the card contains a `Revision Notes` (`Revisions`, `Revision History`, `Changelog`, `Release Notes`, `Version History`) section with at least one note that names its revision by a date (`2026-05-01`), a version number (`v1.2`, `version 2`), or a commit or SHA-256, and does not say that nothing changed. `0` points otherwise. |

### Viewing scores, rendering Hugging Face cards, and CI reporting

- `turbo-zoo [--index <zoo.json>] show <ref> [--card <README.md>]`:
  prints `quality score: <total>/100 (source: <source>)` followed by all
  five `part: <earned>/<weight>` lines and their explanations. When
  `--card` is omitted and verified `README.md`, `manifest.json`,
  `card.json`, or `gate.json` files for `<ref>` already sit in
  `$TURBO_ZOO_HOME/artifacts/`, `show` incorporates them automatically
  (`source: index+cache`) without network access; otherwise it scores
  the index entry (`source: index`). Passing `--card <README.md>`
  previews the score with a local Markdown card (`source: index+card`).
- `turbo-zoo [--index <zoo.json>] card <ref> [--card <README.md>]`:
  renders a Hugging Face `README.md` model card (YAML frontmatter
  including `license`, `language`, `library_name`, `pipeline_tag`, and
  `model-index` when metrics are present, plus `## Card Quality Score`,
  verified cached bundle metadata when present in
  `$TURBO_ZOO_HOME/artifacts/`, and the entry's pinned file digests), or
  updates an existing `--card <README.md>` in place with a freshly
  computed `## Card Quality Score` table using the same verified cached
  bundle files as `show` (`turbo_zoo::render_hugging_face_card`,
  `turbo_zoo::upsert_score_section`,
  `turbo_zoo::upsert_score_section_with`). When assembling a head bundle,
  `turbo-train-head assemble --zoo-id <id> ... --card-out <README.md>`
  (`trainer/recipes/src/assemble_zoo.rs`) writes the Hugging Face card
  directly from the verified receipts and bundle manifest.
- `turbo-zoo [--index <zoo.json>] scores [--json]`: computes and prints
  the per-entry quality score table and aggregate distribution across
  every active entry in the index (`Index::card_scores`), or serializes
  `CatalogScoreReport` as pretty JSON with `--json`. The `lint` job in
  `.github/workflows/ci.yml` runs `turbo-zoo scores` and
  `analysis/zoo/tests/card_scores.rs` on every pull request, merge queue
  group, and scheduled run.

## Reading the index from external clients

The index is structured so external tools can query it without scraping HTML
directories:

- The JSON uses only objects, arrays, strings and non-negative
  integers: no floats, no booleans, no nulls, no maps keyed by data.
  Any JSON reader, or a small hand-written one, reads it.
- `component` names component constants with a `COMPONENT_` prefix,
  and `language` is the ISO code the index keys its map by, so
  `(language, component)` resolves the matching models directly. `Index::find`
  is that lookup here; `Index::find_within` keeps the models of a class or less
  restrictive ones, the least restrictive first.
- `sha512` is the digest in the form the published `.sha512` files hold, so a
  client checks a file against the index without fetching a separate checksum
  file.
- `class` is written out, so a reader that does not map licences itself
  can still refuse `CLASS_REFUSED`, keep `CLASS_LOCAL_ONLY` to the
  user's machine, and ask before the other non-permissive classes.

## Decisions taken with the design

- The training data's licences are recorded beside the artifact's own,
  not folded into it, so the reason for a class is visible and a change
  in policy for one licence re-classifies every artifact trained under
  it.
- Acceptance is per licence, not per artifact: accepting CC-BY-SA-4.0
  once covers every artifact whose only restrictive licence it is. An
  artifact with two restrictive licences needs both. The exception is
  `LicenseRef-RestrictedPublic`, accepted per host's terms page.
- Restricted data is a class of its own rather than share-alike or
  refused because it differs from both: it may be fetched (unlike
  refused data), but nothing made from it may leave the user's machine
  (unlike share-alike data, whose derived models may be shared under
  the same licence), save a model made over another publisher's model
  that the maintainer decides on by name (Publishing, above).
- Non-commercial data shares that class rather than having one of its
  own because this project applies the same rules to it: requested only
  at addresses under its origin, after acceptance, and nothing made from
  it leaves the user's machine, with the same exception.
  `LocalOnlyReason` says which kind of
  terms put a licence there, which decides what the user accepts and is
  told.
- Both digests are required. SHA-256 is what the bundle tool and the
  repository's model READMEs use; SHA-512 is what upstream Apache
  distributions publish.
- The HTTP transport is a cargo feature (`http`, on by default). Without
  it the library still parses, checks licences and verifies files a
  caller's own transport fetched; `Offline` serves the cache alone.

## Left out

- Signatures. Hashes catch corruption; signing belongs to distribution.
- Further locations for anything but a permissive artifact. A file of
  any other class has one address (`.files[].also[]`); a whole-index
  mirror rewrites every address to one host with `Mirror`
  ("Self-hosted mirrors", above).
