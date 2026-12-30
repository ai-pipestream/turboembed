# Licences of datasets and checkpoints

The datasets and published checkpoints the analysis add-ons may use, with
their licences, their class under the licence policy and where the terms
are stated. The classes and what the zoo does with each are in
docs/zoo.md. The zoo's built-in index (`analysis/zoo/index/zoo.json`)
is the current downloadable catalogue. The classical model tables below
are historical licence records: their archive entries are removed and
loading is disabled. A permissive licence does not make an unsupported format
usable. Refused and local-only checkpoints remain documented here.
Restricted but public data and non-commercial data, requested only at
addresses under their original sources and never shipped by this
project, have sections of their own at the end.

A checkpoint's class is the most restrictive of its own licence and the
licences of the data it was trained on. The OpenNLP UD models are
published under Apache-2.0, but each is trained on one Universal
Dependencies treebank, and the treebank decides the class.

This project's code is Apache-2.0; weights under any other class stay
the user's own choice. The zoo fetches them only after acceptance (or
never, for the refused class), and `turbo-kserve` loads a model a user
brings under such terms only after a person accepts them, at start or
for one load (docs/kserve.md, Licences at load).

"Checked" says how the row was verified:

- **here**: the licence was read at the source linked, on 2026-10-14,
  for this table. For a UD treebank that is the `License:` line of its
  README at the release tag the models were trained on (r2.16).
- **plan**: the licence was verified on 2026-10-14 for the retraining
  plan (its section 6, "Candidate corpora per model") against the
  dataset's own site, licence file or card. The link is the dataset's
  home page as this table names it; it could not be opened from the
  machine this table was written on, and should be opened before the
  dataset is used.

## OpenNLP UD models 1.3 (historical, unsupported)

Published at <https://archive.apache.org/dist/opennlp/models/ud-models-1.3/>
under Apache-2.0 (its README), trained by OpenNLP 2.5.4 on UD 2.16.
Each treebank has four models: `sentence`, `tokens`, `pos` and `lemmas`,
named `opennlp-<lang>-ud-<treebank>-<model>-1.3-2.5.4.bin`; that name
without `.bin` is the zoo id. Every file's size, SHA-256 and SHA-512 in
the index were computed from the file fetched on 2026-10-14 and matched
against the `.sha256` and `.sha512` files published beside it.

| Language | Treebank | Treebank licence | Class | Checked |
|---|---|---|---|---|
| Catalan (`ca`) | [AnCora](https://github.com/UniversalDependencies/UD_Catalan-AnCora/blob/r2.16/README.md) | CC BY 4.0 | permissive | here |
| Afrikaans (`af`) | [AfriBooms](https://github.com/UniversalDependencies/UD_Afrikaans-AfriBooms/blob/r2.16/README.txt) | CC BY-SA 4.0 | share-alike | here |
| Armenian (`hy`) | [BSUT](https://github.com/UniversalDependencies/UD_Armenian-BSUT/blob/r2.16/README.md) | CC BY-SA 4.0 | share-alike | here |
| Croatian (`hr`) | [SET](https://github.com/UniversalDependencies/UD_Croatian-SET/blob/r2.16/README.md) | CC BY-SA 4.0 | share-alike | here |
| Danish (`da`) | [DDT](https://github.com/UniversalDependencies/UD_Danish-DDT/blob/r2.16/README.md) | CC BY-SA 4.0 | share-alike | here |
| Dutch (`nl`) | [Alpino](https://github.com/UniversalDependencies/UD_Dutch-Alpino/blob/r2.16/README.txt) | CC BY-SA 4.0 | share-alike | here |
| English (`en`) | [EWT](https://github.com/UniversalDependencies/UD_English-EWT/blob/r2.16/README.md) | CC BY-SA 4.0 | share-alike | here |
| Finnish (`fi`) | [TDT](https://github.com/UniversalDependencies/UD_Finnish-TDT/blob/r2.16/README.txt) | CC BY-SA 4.0 | share-alike | here |
| French (`fr`) | [GSD](https://github.com/UniversalDependencies/UD_French-GSD/blob/r2.16/README.md) | CC BY-SA 4.0 | share-alike | here |
| Georgian (`ka`) | [GLC](https://github.com/UniversalDependencies/UD_Georgian-GLC/blob/r2.16/README.md) | CC BY-SA 4.0 | share-alike | here |
| German (`de`) | [GSD](https://github.com/UniversalDependencies/UD_German-GSD/blob/r2.16/README.md) | CC BY-SA 4.0 | share-alike | here |
| Icelandic (`is`) | [IcePaHC](https://github.com/UniversalDependencies/UD_Icelandic-IcePaHC/blob/r2.16/README.md) | CC BY-SA 4.0 | share-alike | here |
| Indonesian (`id`) | [GSD](https://github.com/UniversalDependencies/UD_Indonesian-GSD/blob/r2.16/README.md) | CC BY-SA 4.0 | share-alike | here |
| Irish (`ga`) | [IDT](https://github.com/UniversalDependencies/UD_Irish-IDT/blob/r2.16/README.txt) | CC BY-SA 3.0 | share-alike | here |
| Kazakh (`kk`) | [KTB](https://github.com/UniversalDependencies/UD_Kazakh-KTB/blob/r2.16/README.md) | CC BY-SA 4.0 | share-alike | here |
| Korean (`ko`) | [Kaist](https://github.com/UniversalDependencies/UD_Korean-Kaist/blob/r2.16/README.md) | CC BY-SA 4.0 | share-alike | here |
| Latvian (`lv`) | [LVTB](https://github.com/UniversalDependencies/UD_Latvian-LVTB/blob/r2.16/README.md) | CC BY-SA 4.0 | share-alike | here |
| Norwegian Bokmål (`no`) | [Bokmaal](https://github.com/UniversalDependencies/UD_Norwegian-Bokmaal/blob/r2.16/README.md) | CC BY-SA 4.0 | share-alike | here |
| Persian (`fa`) | [PerDT](https://github.com/UniversalDependencies/UD_Persian-PerDT/blob/r2.16/README.md) | CC BY-SA 4.0 | share-alike | here |
| Portuguese (`pt`) | [GSD](https://github.com/UniversalDependencies/UD_Portuguese-GSD/blob/r2.16/README.md) | CC BY-SA 4.0 | share-alike | here |
| Romanian (`ro`) | [RRT](https://github.com/UniversalDependencies/UD_Romanian-RRT/blob/r2.16/README.md) | CC BY-SA 4.0 | share-alike | here |
| Russian (`ru`) | [GSD](https://github.com/UniversalDependencies/UD_Russian-GSD/blob/r2.16/README.md) | CC BY-SA 4.0 | share-alike | here |
| Serbian (`sr`) | [SET](https://github.com/UniversalDependencies/UD_Serbian-SET/blob/r2.16/README.md) | CC BY-SA 4.0 | share-alike | here |
| Slovak (`sk`) | [SNK](https://github.com/UniversalDependencies/UD_Slovak-SNK/blob/r2.16/README.md) | CC BY-SA 4.0 | share-alike | here |
| Slovenian (`sl`) | [SSJ](https://github.com/UniversalDependencies/UD_Slovenian-SSJ/blob/r2.16/README.md) | CC BY-SA 4.0 | share-alike | here |
| Spanish (`es`) | [GSD](https://github.com/UniversalDependencies/UD_Spanish-GSD/blob/r2.16/README.md) | CC BY-SA 4.0 | share-alike | here |
| Swedish (`sv`) | [Talbanken](https://github.com/UniversalDependencies/UD_Swedish-Talbanken/blob/r2.16/README.md) | CC BY-SA 4.0 | share-alike | here |
| Turkish (`tr`) | [BOUN](https://github.com/UniversalDependencies/UD_Turkish-BOUN/blob/r2.16/README.md) | CC BY-SA 4.0 | share-alike | here |

The Spanish and Portuguese models are trained on GSD, not on the CC BY
AnCora and Porttinari treebanks, so they are share-alike; only Catalan
uses AnCora.

Our replacements are share-alike heads trained by `turbo-train-head` on
the same r2.16 treebanks (pinned in `trainer/recipes/src/ud_banks*.rs`),
offered for download once a user accepts the treebank's licence, never
in a default bundle. Kazakh KTB is the exception: its r2.16 release has
31 training sentences and no dev split, too small to train a head on,
so Kazakh keeps the no-model tier (rule sentences, UAX#29 tokens, SaT)
and has no UPOS, feature or lemma model. Afrikaans AfriBooms has a UPOS head but
no lemma head yet: the trained one does not clear its majority row
(0.9460 against 0.9450, interval across zero;
`trainer/recipes/records/ud-1651/README.md`), so Afrikaans lemmas stay on
the no-model tier.

Current acceptance tests do not download or read these models. The old model
fetch steps and archive comparisons are removed. Retained licence
and hash records are historical provenance, not a fetch or runtime contract.

## Classical models previously trained by this project

The following table preserves data licensing and attribution for historical
MASC, UD, Tatoeba and FineWeb model releases. Their archive entries are no
longer in the built-in zoo index, and the model publication workflows have
been removed. Existing release files are not supported runtime
models. Dataset download helpers remain subject to the same licence policy.

| Model | Trained on | Licence of the data | Class | Checked |
|---|---|---|---|---|
| `turbo-en-masc-3.0.0-sentence-1` | [MASC](https://anc.org/data/masc/) 3.0.0, its Twitter genre left out | CC BY 3.0 US | permissive | as MASC's row under Datasets |
| `turbo-en-masc-3.0.0-tokens-1` | [MASC](https://anc.org/data/masc/) 3.0.0, its Twitter genre left out | CC BY 3.0 US | permissive | as MASC's row under Datasets |
| `turbo-en-masc-3.0.0-pos-1` | [MASC](https://anc.org/data/masc/) 3.0.0, its Twitter genre left out | CC BY 3.0 US | permissive | as MASC's row under Datasets |
| `turbo-en-masc-3.0.0-chunks-1` | [MASC](https://anc.org/data/masc/) 3.0.0, its Twitter genre left out | CC BY 3.0 US | permissive | as MASC's row under Datasets |
| `turbo-es-ud-ancora-2.16-sentence-1` | [UD_Spanish-AnCora r2.16](https://github.com/UniversalDependencies/UD_Spanish-AnCora/blob/r2.16/README.md) | CC BY 4.0 | permissive | as UD_Spanish-AnCora's row under Datasets |
| `turbo-es-ud-ancora-2.16-tokens-1` | [UD_Spanish-AnCora r2.16](https://github.com/UniversalDependencies/UD_Spanish-AnCora/blob/r2.16/README.md) | CC BY 4.0 | permissive | as UD_Spanish-AnCora's row under Datasets |
| `turbo-es-ud-ancora-2.16-pos-1` | [UD_Spanish-AnCora r2.16](https://github.com/UniversalDependencies/UD_Spanish-AnCora/blob/r2.16/README.md) | CC BY 4.0 | permissive | as UD_Spanish-AnCora's row under Datasets |
| `turbo-es-ud-ancora-2.16-lemmas-1` | [UD_Spanish-AnCora r2.16](https://github.com/UniversalDependencies/UD_Spanish-AnCora/blob/r2.16/README.md) | CC BY 4.0 | permissive | as UD_Spanish-AnCora's row under Datasets |
| `turbo-ca-ud-ancora-2.16-sentence-1` | [UD_Catalan-AnCora r2.16](https://github.com/UniversalDependencies/UD_Catalan-AnCora/blob/r2.16/README.md) | CC BY 4.0 | permissive | as UD_Catalan-AnCora's row under Datasets |
| `turbo-ca-ud-ancora-2.16-tokens-1` | [UD_Catalan-AnCora r2.16](https://github.com/UniversalDependencies/UD_Catalan-AnCora/blob/r2.16/README.md) | CC BY 4.0 | permissive | as UD_Catalan-AnCora's row under Datasets |
| `turbo-ca-ud-ancora-2.16-pos-1` | [UD_Catalan-AnCora r2.16](https://github.com/UniversalDependencies/UD_Catalan-AnCora/blob/r2.16/README.md) | CC BY 4.0 | permissive | as UD_Catalan-AnCora's row under Datasets |
| `turbo-ca-ud-ancora-2.16-lemmas-1` | [UD_Catalan-AnCora r2.16](https://github.com/UniversalDependencies/UD_Catalan-AnCora/blob/r2.16/README.md) | CC BY 4.0 | permissive | as UD_Catalan-AnCora's row under Datasets |
| `turbo-fi-ud-ftb-2.16-pos-1` | [UD_Finnish-FTB r2.16](https://github.com/UniversalDependencies/UD_Finnish-FTB/blob/r2.16/README.md) | CC BY 4.0 | permissive | as UD_Finnish-FTB's row under Datasets |
| `turbo-fi-ud-ftb-2.16-lemmas-1` | [UD_Finnish-FTB r2.16](https://github.com/UniversalDependencies/UD_Finnish-FTB/blob/r2.16/README.md) | CC BY 4.0 | permissive | as UD_Finnish-FTB's row under Datasets |
| `turbo-mul-tatoeba-langdetect-1` | the CC BY 2.0 FR sentences of [Tatoeba](https://tatoeba.org)'s export of 2026-10-10, in the 71 languages with at least 1,500 of them after the licence check and de-duplication | CC BY 2.0 FR | permissive | as Tatoeba's row under Datasets |
| `turbo-mul-tatoeba-fineweb-langdetect-1` | the same Tatoeba sentences, and windows of [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) and [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb) documents at the revisions `fineweb-files.txt` records, in 107 languages | CC BY 2.0 FR; ODC-By 1.0 | permissive | as Tatoeba's, FineWeb-2's and FineWeb's rows under Datasets |

## OpenNLP models (refused)

| Model | Trained on | Licence of the data | Reason | Checked |
|---|---|---|---|---|
| `langdetect-183.bin` | Leipzig corpora ([model README](https://archive.apache.org/dist/opennlp/models/langdetect/1.8.3/README.txt), [corpora](https://wortschatz.uni-leipzig.de/en/download)) | conflicting: one source says CC BY, another CC BY-NC | terms not confirmed (`LicenseRef-Unconfirmed`) | plan; README here |
| 1.5 `en-chunker` | CoNLL-2000 (Wall Street Journal, LDC) ([1.5 models](http://opennlp.sourceforge.net/models-1.5/)) | LDC | proprietary: refused for shipping, bundling, training and scoring (below) | plan |
| 1.5 `en-pos-maxent` | not published (the OpenNLP 1.5.1 test plan heads its regression-training section "(private) English data", which may not describe these models) | none stated | proprietary: refused for shipping, bundling, training and scoring (below) | plan |
| 1.5 `en-pos-perceptron` | not published (as `en-pos-maxent`) | none stated | proprietary | plan |
| 1.5 English NER, sentence and token models | no corpus named | none stated | no licence | plan |

Earlier MASC evaluation used `en-pos-maxent.bin` and `en-chunker.bin` as
restricted comparison inputs. That score-only exception was revoked on
2026-10-28: no OpenNLP 1.5 model is fetched, pinned, scored or run,
the goldens generator no longer runs them, and MASC gates compare with gold
labels, majority baselines and spaCy or Stanza only. The retained
`analysis/train-recipes/masc-references.txt` lists none of them; it is not
permission to fetch, redistribute or execute any OpenNLP model.
The former language detector comparison input, `langdetect-183.bin`, is also
unsupported and absent from the zoo. Historical evaluation permission does
not authorize bundling, mirroring or training on any of these inputs.

## Neural annotator checkpoints

The SaT and GLiNER checkpoints docs/neural-annotators.md considers,
the GLiNER2 and GLiREL checkpoints the relation scorer considers
(docs/gliner2-relations.md, docs/glirel-relations.md), the NLI
checkpoint zero-shot categorization considers (docs/doccat.md), and the
SQuAD 2.0 checkpoint the extractive QA benchmarks run
(docs/extractive-qa.md), and the learned-sparse and late-interaction
checkpoints the SPLATE study runs (docs/splate.md), and the BGE
v1.5 dense encoders the bundle recipes make. Fifteen are
in the zoo's index:
`deepset/roberta-base-squad2` (`deepset-roberta-base-squad2`,
share-alike through its training data, fetched only after the user
accepts CC BY-SA 4.0), `urchade/gliner_small-v2.1`
(`urchade-gliner-small-v2.1`, local-only by its training data since
2026-10-28, fetched after the user accepts the terms below) and its base tokenizer
`microsoft/deberta-v3-small`'s `spm.model` and `config.json`
(`microsoft-deberta-v3-small-tokenizer`, permissive), `urchade/gliner_multi-v2.1`
(`urchade-gliner-multi-v2.1`, local-only the same way),
`gliner-community/gliner_small-v2.5` (`gliner-community-gliner-small-v2.5`,
local-only the same way, with its own `spm.model`) and its base tokenizer
`microsoft/mdeberta-v3-base`'s `spm.model` and `config.json`
(`microsoft-mdeberta-v3-base-tokenizer`, permissive), `fastino/gliner2-base-v1` (`fastino-gliner2-base-v1`,
local-only the same way), `jackboyla/glirel-large-v0` (`jackboyla-glirel-large-v0`,
local-only, fetched from its publisher only after the user accepts CC
BY-NC-SA 4.0), GLiREL's tokenizer, `microsoft/deberta-v3-large`'s
`spm.model` and `config.json` (`microsoft-deberta-v3-large-tokenizer`,
permissive), and `cross-encoder/nli-MiniLM2-L6-H768`
(`cross-encoder-nli-minilm2-l6-h768`, share-alike, fetched from its
publisher after the user accepts CC BY-SA 4.0 and CC BY-SA 3.0),
`opensearch-project/opensearch-neural-sparse-encoding-v1`
(`opensearch-neural-sparse-encoding-v1`, local-only through its
training data, fetched from its publisher only after the user
accepts MS MARCO's terms), `colbert-ir/colbertv2.0`
(`colbert-ir-colbertv2.0`, local-only the same way), and the dense
encoders `BAAI/bge-small-en-v1.5`, `BAAI/bge-base-en-v1.5` and
`BAAI/bge-large-en-v1.5` (`baai-bge-small-en-v1.5`,
`baai-bge-base-en-v1.5`, `baai-bge-large-en-v1.5`,
`COMPONENT_DENSE_ENCODER`, local-only the same way through MS MARCO in
their fine-tuning lineage; sizes and digests from the downloaded files),
and the reranker `cross-encoder/ms-marco-MiniLM-L6-v2`
(`cross-encoder-ms-marco-minilm-l6-v2`, `COMPONENT_RERANKER`, local-only
the same way; files fetched and digested on 2026-12-09).
The others were not fetched, so no entry has the SHA-512s an entry
needs. "Checked" is **here**: the
`license` of the model card's metadata at the revision named, read on
2026-10-15 from the hub's model API. GLiNER2 and GLiREL were checked on
2026-10-21; GLiNER v2.1 tokenizers and NLI on 2026-10-23. The pinned SaT
checkpoints and retrieval models were checked on 2026-10-24. Retrieval
files were downloaded then, with SHA-512 digests recorded in their entries.

| Checkpoint | Revision | Licence | Base and data | Class | Checked |
|---|---|---|---|---|---|
| [segment-any-text/sat-1l-sm](https://huggingface.co/segment-any-text/sat-1l-sm) | `00a783439c201b20ee91ee1624dc817f1bf0e578` | MIT | XLM-R (MIT); trained on mC4, then a mixture that includes Universal Dependencies training sets | refused: the published training mixture includes OPUS-100 with unconfirmed terms (`LicenseRef-Unconfirmed`); the UD part alone is local-only | here, 2026-10-24 |
| [segment-any-text/sat-12l-sm](https://huggingface.co/segment-any-text/sat-12l-sm) | `d70c72a9331b2d5a9e82baad00c64964a23a09bb` | MIT | as `sat-1l-sm` | refused, as `sat-1l-sm` | here, 2026-10-24 |
| [segment-any-text/sat-3l](https://huggingface.co/segment-any-text/sat-3l) | `a3b7ba6b61881d619989757aea971cde7d3d6a98` | MIT | XLM-R (MIT); mC4 (ODC-BY) | permissive; in the index (`segment-any-text-sat-3l`); limited lookahead runs on the CPU, CUDA, Level Zero and Metal | here, 2026-10-24 |
| [urchade/gliner_small-v2.1](https://huggingface.co/urchade/gliner_small-v2.1) | `4e091416cf7c3481db542c2a3d26156916f3a47f` | Apache-2.0 | deberta-v3-small (MIT); `urchade/pile-mistral-v0.1` (Apache-2.0, labels Mistral wrote for text from The Pile, whose source texts carry mixed and partly unknown rights) | local-only by its training data (decision 2026-10-28 below): in the index (`urchade-gliner-small-v2.1`, docs/gliner.md), fetched from its publisher after the user accepts the dataset card's terms; never bundled or shipped | here; data rechecked 2026-10-28 |
| [microsoft/deberta-v3-small](https://huggingface.co/microsoft/deberta-v3-small) (`spm.model`, `config.json`) | `a36c739020e01763fe789b4b85e2df55d6180012` | MIT | | permissive; in the index (`microsoft-deberta-v3-small-tokenizer`) | here, 2026-10-23 |
| [urchade/gliner_multi-v2.1](https://huggingface.co/urchade/gliner_multi-v2.1) | `443d26d654e0324125a96bebd8e796c14ff2efe6` | Apache-2.0 | mdeberta-v3-base (MIT); as `gliner_small-v2.1` | local-only, as `gliner_small-v2.1` | here; data rechecked 2026-10-28 |
| [microsoft/mdeberta-v3-base](https://huggingface.co/microsoft/mdeberta-v3-base) (`spm.model`, `config.json`) | `a0484667b22365f84929a935b5e50a51f71f159d` | MIT | | permissive; in the index (`microsoft-mdeberta-v3-base-tokenizer`) | here, 2026-10-23 |
| [FacebookAI/xlm-roberta-base](https://huggingface.co/FacebookAI/xlm-roberta-base) | `e73636d4f797dec63c3081bb6ed5c7b0bb3f2089` | MIT | pretrained on CC-100, filtered CommonCrawl in 100 languages (arXiv 1911.02116), as mdeberta-v3-base above | permissive; `bundle/recipes/xlm-roberta-base.json` makes a local bundle from it (manifest `4c5a35e4`), the frozen encoder under the multilingual UD heads; not shipped by itself | here, 2026-10-28 |
| [urchade/gliner_small](https://huggingface.co/urchade/gliner_small) (v1) | `0f0f4e7d3f10e48844110162d6b5c6072ddd5a4e` | CC BY-NC 4.0 | | local-only; not used | here |
| [fastino/gliner2-base-v1](https://huggingface.co/fastino/gliner2-base-v1) | `f9634218e53580c56edf0de97ca1a7d3f1c2354e` | Apache-2.0 | deberta-v3-base (MIT); training data not named on the card; the GLiNER2 paper (arXiv 2507.18546) describes 254k examples of news, Wikipedia, legal, PubMed and arXiv text labelled by GPT-4o plus GPT-4o synthetic examples, not released | local-only by its training data (decision 2026-10-28 below): in the index, fetched from its publisher after the user accepts the card's terms; the relation scorer and schema extraction (docs/schema-extract.md) | here; data rechecked 2026-10-28 |
| [microsoft/deberta-v3-large](https://huggingface.co/microsoft/deberta-v3-large) (`spm.model`, `config.json`) | `64a8c8eab3e352a784c658aef62be1662607476f` | MIT | | permissive; in the index | here |
| [jackboyla/glirel-large-v0](https://huggingface.co/jackboyla/glirel-large-v0) | `40a523e12a8432d6da364cf2a195a28755ff04d3` | CC BY-NC-SA 4.0 (the card and the GLiREL repository) | deberta-v3-large (MIT); training data not named on the card | local-only; in the index, fetched after acceptance | here |
| [cross-encoder/nli-MiniLM2-L6-H768](https://huggingface.co/cross-encoder/nli-MiniLM2-L6-H768) | `b95119ce93d3e065de6214e38cd4a97b0f2f2c6d` | Apache-2.0 | [nreimers/MiniLMv2-L6-H768-distilled-from-RoBERTa-Large](https://huggingface.co/nreimers/MiniLMv2-L6-H768-distilled-from-RoBERTa-Large) (Apache-2.0); [SNLI](https://huggingface.co/datasets/stanfordnlp/snli) (CC BY-SA 4.0) and [MultiNLI](https://huggingface.co/datasets/nyu-mll/multi_nli) (CC BY-SA 3.0; majority of OANC genres) | share-alike; in the index, fetched after acceptance; zero-shot categorization (docs/doccat.md) | here |
| [dslim/bert-base-NER](https://huggingface.co/dslim/bert-base-NER) | `d1a3e8f13f8c3566299d95fcfc9a8d2382a9affc` | MIT | [google-bert/bert-base-cased](https://huggingface.co/google-bert/bert-base-cased) (Apache-2.0); CoNLL-2003 (Reuters RCV1, research only; under Datasets) | download after acceptance, bring your own data (2026-10-28): the user fetches the checkpoint after accepting its terms and supplies CoNLL-2003 under Reuters' agreement; not shipped, bundled, a default, or trained into a shipped model | here |
| [deepset/roberta-base-squad2](https://huggingface.co/deepset/roberta-base-squad2) | `adc3b06f79f797d1c575d5479d6f5efe54a9e3b4` | CC BY 4.0 | [FacebookAI/roberta-base](https://huggingface.co/FacebookAI/roberta-base) (MIT); SQuAD 2.0 (CC BY-SA 4.0, under Datasets) | share-alike, by its training data: in the index, fetched after acceptance; not shipped or bundled; `bundle/recipes/roberta-base-squad2.json` makes a local bundle from it | here, 2026-10-23 |
| [opensearch-project/opensearch-neural-sparse-encoding-v1](https://huggingface.co/opensearch-project/opensearch-neural-sparse-encoding-v1) | `708f7e68f4aada15c2d59144a5187c521da6d8db` | Apache-2.0 | [google-bert/bert-base-uncased](https://huggingface.co/google-bert/bert-base-uncased) (Apache-2.0); [MS MARCO](https://microsoft.github.io/msmarco/) (Microsoft's terms: non-commercial research only, no intellectual property rights extended; under Datasets) | local-only, by its training data: in the index, fetched from its publisher only after the user accepts MS MARCO's terms; not shipped or bundled; the learned-sparse arm of the SPLATE study (docs/splate.md) | here, 2026-10-24 |
| [colbert-ir/colbertv2.0](https://huggingface.co/colbert-ir/colbertv2.0) | `c1e84128e85ef755c096a95bdb06b47793b13acf` | MIT | [google-bert/bert-base-uncased](https://huggingface.co/google-bert/bert-base-uncased) (Apache-2.0); [MS MARCO](https://microsoft.github.io/msmarco/) (as above) | local-only, by its training data: in the index, fetched after acceptance the same way; the MaxSim arm of the SPLATE study | here, 2026-10-24 |
| [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | `c9745ed1d9f207416be6d2e6f8de32d1f16199bf` | Apache-2.0 | nreimers/MiniLM-L6-H384-uncased (Apache-2.0); the card's training list (21 datasets) includes MS MARCO (as above), SNLI/MultiNLI (CC BY-SA, as `nli-MiniLM2`) and 726M Reddit comment pairs from PolyAI, whose repository ships generation scripts over BigQuery comment tables and no text grant: that input is unconfirmed (`LicenseRef-Unconfirmed`, refused) pending evidence of a corpus-text grant and a project approval (the GoEmotions approval below does not cover it, and the decision of 2026-12-24 for four heads made over this encoder, below, does not change it) | never shipped, and not a permissive distillation teacher: MS MARCO makes it local-only and the unconfirmed Reddit input keeps it refused as a shippable model (refused data mixed into a local-only artifact keeps it refused, docs/zoo.md); it stays a local reference that is scored, the reference embedder of the historic eval records, fetched by recipe (`bundle/recipes/all-minilm-l6-v2.json`) | here, 2026-10-26 |
| [cross-encoder/ms-marco-MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) | `233902d25c440f23af6f7d6e94d2946bac0bee0a` | Apache-2.0 | MiniLMv2-L6 (Apache-2.0 lineage; the card at this revision names `cross-encoder/ms-marco-MiniLM-L12-v2` as its base model); MS MARCO (`sentence-transformers/msmarco`) | local-only, by its training data: in the index (`cross-encoder-ms-marco-minilm-l6-v2`, `COMPONENT_RERANKER`), fetched from its publisher only after the user accepts MS MARCO's terms; its bundle recipe carries the MS MARCO notice with `notice_terms`, so `fetch` requires `--accept-terms` or that acceptance, as `potion-retrieval-32M` already did; the reranker arm of the SPLATE study | here, 2026-10-26; index entry 2026-12-09 |
| [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) | `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a` | MIT | BERT lineage (12 layers, 384 wide); the card does not enumerate fine-tuning data, and the family's report (C-Pack, arXiv 2309.07597) lists MS MARCO, SQuAD and NLI among the fine-tuning corpora | local-only, by its training data: in the index (`baai-bge-small-en-v1.5`, `COMPONENT_DENSE_ENCODER`), fetched from its publisher only after the user accepts MS MARCO's terms; `bundle/recipes/bge-small-en-v1.5.json` makes a local bundle from it; not shipped; its recipes carry the MS MARCO notice with `notice_terms` (2026-12-09), so `fetch` asks first | here, 2026-11-01 |
| [BAAI/bge-base-en-v1.5](https://huggingface.co/BAAI/bge-base-en-v1.5) | `a5beb1e3e68b9ab74eb54cfd186867f64f240e1a` | MIT | BERT-base lineage; the card does not enumerate fine-tuning data, and the family's reports (C-Pack, arXiv 2309.07597; BGE-M3, arXiv 2402.03216) list MS MARCO, SQuAD and NLI among the fine-tuning corpora | not proven permissive: no per-model data list exists to audit, so it cannot ground a permissive default or teacher until BAAI's per-model mixture is pinned (the maintainer's one exception is `minishlab/potion-base-8M`, below, a decision for that model alone); local-only, by its training data: in the index (`baai-bge-base-en-v1.5`, `COMPONENT_DENSE_ENCODER`), fetched from its publisher only after the user accepts MS MARCO's terms; also fetched by recipe, not shipped; its recipes carry the MS MARCO notice with `notice_terms` (2026-12-09), so `fetch` asks first | here, 2026-10-26; index entry 2026-11-01 |
| [BAAI/bge-large-en-v1.5](https://huggingface.co/BAAI/bge-large-en-v1.5) | `d4aa6901d3a41ba39fb536a557fa166f842b0e09` | MIT | BERT-large lineage (24 layers, 1024 wide); fine-tuning data as bge-base above | local-only, by its training data: in the index (`baai-bge-large-en-v1.5`, `COMPONENT_DENSE_ENCODER`), fetched from its publisher only after the user accepts MS MARCO's terms; `bundle/recipes/bge-large-en-v1.5.json` makes a local bundle from it; not shipped; its recipes carry the MS MARCO notice with `notice_terms` (2026-12-09), so `fetch` asks first | here, 2026-11-01 |
| [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3) | `5617a9f61b028005a4858fdac845db406aefb181` | MIT | XLM-RoBERTa lineage, further pretrained with RetroMAE; the paper (arXiv 2402.03216, section 3.1) lists the fine-tuning data: HotpotQA, TriviaQA, NQ, MS MARCO, COLIEE, PubMedQA, SQuAD and SimCSE's NLI in English, DuReader, mMARCO-ZH, T2-Ranking, LawGPT, cMedQA2, NLI-zh and LeCaRDv2 in Chinese, Mr. TyDi and MIRACL, and GPT-3.5 questions over sampled paragraphs (MultiLongDoc) | local-only at least, by its training data: MS MARCO (as above) and cMedQA2, whose README makes it available for non-commercial research (its repository's LICENSE file is GPL-3.0); the rest of the mixture is not audited, so it has no index entry; `bundle/recipes/bge-m3.json` and `bge-m3-8192.json` carry a notice for both with no single terms address, so each `fetch` takes `--accept-terms`; not shipped | here, 2026-12-09 |
| [BAAI/bge-reranker-base](https://huggingface.co/BAAI/bge-reranker-base) | `2cfc18c9415c912f9d8155881c133215df768a70` | MIT | initialized from xlm-roberta-base (MIT); [FlagEmbedding's reranker README](https://github.com/FlagOpen/FlagEmbedding/blob/897baa67c0ffddbfccf4e6776ff55310d67809d4/research/reranker/README.md) lists 788,491 Chinese pairs from T2Ranking, mMARCO, DuReader, cMedQA2 and nli-zh, 933,090 English pairs from MS MARCO, NQ, HotpotQA and SimCSE's NLI, and 97,458 pairs from Mr. TyDi | local-only at least, as `BAAI/bge-m3` (MS MARCO and cMedQA2); no index entry until the rest of the mixture is audited; `bundle/recipes/bge-reranker-base.json` carries the notice, so each `fetch` takes `--accept-terms`; the RoBERTa arm of docs/reranking.md, not shipped | here, 2026-12-09 |
| [minishlab/potion-base-8M](https://huggingface.co/minishlab/potion-base-8M) | `bf8b056651a2c21b8d2565580b8569da283cab23` | MIT | Model2Vec distillation with teacher `BAAI/bge-base-en-v1.5` (above) over `minishlab/tokenlearn-c4-en-bge-base-v1.5` (C4 English) | permissive, by the maintainer's decision of 2026-12-18: the table is MIT and the corpus it was distilled over is C4 English (ODC-By-1.0); the teacher's fine-tuning data (above: no per-model list, with MS MARCO, SQuAD and NLI among the family's reported corpora, which make the teacher local-only) reaches it only through the teacher's outputs, and that lineage was weighed and accepted for this model alone (docs/static.md keeps the teacher's class for what `turbo-bundle distill` makes); in the index as the sealed bundle `minishlab-potion-base-8m` (`TYPE_ENCODER_BUNDLE`), published in this repository's releases, the manual's teaching model; also fetched by recipe; static tier of the cascade and SPLATE records | here, 2026-10-26; index entry 2026-12-18 |
| [minishlab/potion-retrieval-32M](https://huggingface.co/minishlab/potion-retrieval-32M) | `6fc8051fab2a1e0ee76689cf08c853792ac285e7` | MIT | `minishlab/potion-base-32M`; fine-tuned on a retrieval mixture the card lists, including MS MARCO derivatives (`sentence-transformers/msmarco-co-condenser-margin-mse-sym-mnrl-mean-v1`, `bclavie/msmarco-10m-triplets`) | local-only, by its training data; its recipe has carried the MS MARCO notice and `--accept-terms` fetch all along (docs/static.md) | here, 2026-10-26 |
| [ibm-granite/granite-embedding-30m-english](https://huggingface.co/ibm-granite/granite-embedding-30m-english) | `9b5b096411652ec1189c68fcfb90d0a82c5b45af` | Apache-2.0 | IBM's RoBERTa encoder (retrieval-oriented pretraining, contrastive fine-tuning, distillation and merging, arXiv 2502.20204); the card enumerates the mixture and no entry is under non-commercial terms (IBM excluded MS MARCO for its license): title-body web pairs, S2ORC, WikiAnswers, arXiv, PubMed and DBpedia pairs, IBM-internal and IBM synthetic pairs, and the CC BY-SA sets Stack Exchange, Natural Questions, SQuAD 2.0, HotpotQA, FEVER, SPECTER, SearchQA, MIRACL, Wikipedia pairs and PAQ (CC BY-SA 3.0, per the facebookresearch/PAQ README) | CC BY-SA training-data class, as roberta-base-squad2 above; optional local download after user acceptance under docs/zoo.md ("Granite requires an explicit download decision"). No weights or generated bundles are included in TurboEmbed releases. The recipe notice discloses the web-scraped and IBM-internal inputs and requires `--accept-terms`. The catalogue recipe converts BF16 to F32 locally; evaluation is in docs/analysis.md | here, 2026-10-27 |
| [ibm-granite/granite-embedding-small-english-r2](https://huggingface.co/ibm-granite/granite-embedding-small-english-r2) | `2ab6fa8ea2d674564defd37171ae19079b864b33` | Apache-2.0 | IBM's ModernBERT encoder (12 layers, 384 wide; arXiv 2508.21085). The card names four sources without listing datasets (web title-body pairs, public pairs under permissive licences, IBM-internal pairs, IBM synthetic data), says MS MARCO is excluded for its non-commercial licence and that the encoder was pretrained on GneissWeb (open, commercial-friendly sources); the R2 paper (section 3.1) says R2 reuses the R1 training data, whose card lists the CC BY-SA sets of `granite-embedding-30m-english` above, and its pretraining names Wikipedia and Stack Exchange | CC BY-SA training-data class, as `granite-embedding-30m-english`: optional local download after user acceptance under docs/zoo.md ("Granite requires an explicit download decision"); no weights or generated bundles in TurboEmbed releases. The recipe notice quotes IBM's exclusion of MS MARCO and discloses the R1 lineage and the web-scraped and IBM-internal inputs, and requires `--accept-terms`. The recipe widens BF16 to F32 locally; evaluation in docs/analysis.md | here, 2026-12-24 |
| [ibm-granite/granite-embedding-97m-multilingual-r2](https://huggingface.co/ibm-granite/granite-embedding-97m-multilingual-r2) | `d0638e6c9b1f30388df3fd3187951b547c422883` | Apache-2.0 (the card and the repository's LICENSE) | IBM's ModernBERT encoder with a SiLU gate (12 layers, 384 wide, pruned from the 311M model); tokenizer cut from GPT-OSS's (openai/gpt-oss-120b, Apache-2.0) to 180,000 tokens. The card says all training data is under permissive, commercial-friendly licences (web title-body pairs, permissive public pairs, IBM-internal pairs, IBM multilingual synthetic data); the multilingual R2 paper (arXiv 2605.13521, sections 2.3 and 3.1) excludes MS MARCO, pretrains on FineWeb2, GneissWeb, multilingual Wikipedia and Stack Exchange, and reuses and extends the English R2 training data | CC BY-SA training-data class, as `granite-embedding-small-english-r2` above, under the same Granite download decision; no weights or generated bundles in TurboEmbed releases. The recipe notice carries the same disclosures plus the GPT-OSS tokenizer attribution, and requires `--accept-terms`. Evaluation in docs/analysis.md | here, 2026-12-24 |
| [answerdotai/ModernBERT-base](https://huggingface.co/answerdotai/ModernBERT-base) | `8949b909ec900327062f0ebf497f51aef5e6f0c8` | Apache-2.0 | pretrained on 2 trillion tokens of English web documents, code and scientific literature (arXiv 2412.13663); the card and the paper do not enumerate the sources | default tier from 2026-10-29 until an encoder that beats it replaces it; pretraining data not enumerated, so no per-source audit backs that tier. `bundle/recipes/modernbert-base.json` makes a local bundle from it (manifest `65a07202`), the CPU, CUDA and Metal conformance target of the rotary families and the frozen encoder of the trained heads, so a head trained on it on permissive data (the MASC POS head; the Nemotron-PII PII head) is default tier too | here, 2026-10-29 |
| [nomic-ai/nomic-embed-text-v1.5](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5) | `e9b6763023c676ca8431644204f50c2b100d9aab` | Apache-2.0 | nomic-bert pretraining, weakly supervised contrastive pairs, then supervised fine-tuning whose data (arXiv 2402.01613, section 4.2.4, table 3) includes MS MARCO (484,864 pairs) and PolyAI's Reddit conversational set, whose repository ships generation scripts and no text grant | local-only, by its training data, as `cross-encoder/ms-marco-MiniLM-L6-v2`; the unconfirmed Reddit input keeps it refused as a shippable model, as `all-MiniLM-L6-v2`. `bundle/recipes/nomic-embed-text-v1.5.json` carries the notice, so `fetch` requires `--accept-terms`; a conformance target of the rotary families, not shipped | here, 2026-10-29 |

Not in the index, classified for when an entry is made (cards read on
2026-10-28; their files were not fetched, so no SHA-512s exist):

| Checkpoint | Licence | Base and data | Class once entered |
|---|---|---|---|
| [urchade/gliner_multi_pii-v1](https://huggingface.co/urchade/gliner_multi_pii-v1) | Apache-2.0 | `urchade/gliner_multi-v2.1` (above); `urchade/synthetic-pii-ner-mistral-v1` (Apache-2.0) | local-only, inherited from `gliner_multi-v2.1` |
| [cis-lmu/glotlid](https://huggingface.co/cis-lmu/glotlid) | Apache-2.0 plus notices (LICENSE: no training data distributed, its licensing not warranted) | fastText; GlotSparse, GlotStoryBook, glotlid-corpus, licences not stated | local-only by its training data; also needs a fastText reader the core lacks |

### Apache weights on unreleased or LLM-labelled data (since 2026-10-28)

A checkpoint whose weights are Apache-2.0 or MIT but whose training data is
unreleased, or is web text of mixed rights labelled by an LLM, is
accept-first rather than default: we cannot show the data's licence.

In the index this is `LicenseRef-RestrictedPublic` on the training-data
entry, with the card or dataset page that describes the data as its terms,
which puts the checkpoint in `CLASS_LOCAL_ONLY`: fetched only from its
publisher (`origin`), after the user accepts that page, never bundled,
checked in or shipped, and any model trained from it stays local unless
the maintainer decides otherwise for it (docs/zoo.md, Publishing). It
applies to `fastino-gliner2-base-v1`, `urchade-gliner-small-v2.1`,
`urchade-gliner-multi-v2.1`, `gliner-community-gliner-small-v2.5`, and to `gliner_multi_pii-v1` and GlotLID
when they are entered. Should the rule change, only the
training-data entries and the class move back. GoEmotions is not refused: its data is CC BY 4.0 and its
Reddit text was already classified in the complex sentiment audit, so that approval stands.

Checked-in weights count as included, so the reduced fixtures that were
sliced from these checkpoints (`analysis/gliner/tests/fixtures`,
`analysis/relation/tests/fixtures/gliner2`,
`analysis/schema-extract/tests/fixtures`, `core/tests/fixtures/deberta`)
are now seeded random weights in the same shapes and tensor names, with
reference outputs regenerated by the pinned reference code, as the GLiREL
fixture already was. No fixture value comes from a checkpoint; the tests
run offline as before. Files holding only outputs of a full checkpoint
(`real.json`, `full-reference.json`, `multi-reference.json`) carry no
weights and stay.

The `-sm` class was checked on 2026-10-23 against wtpsplit (MIT) at
commit `3ef928c8e163d11dc6f6336ad610bff2ffe0bda4`.
`wtpsplit/data_acquisition/extract_all_data.py` reads UD 2.13
(`ud-treebanks-v2.13`) and keeps the first 10,000 sentences of each
language's `*-ud-train.conllu`, with `include_train_data` on by default.
The treebank for each language is the `ud` column of
`wtpsplit/data/language_info.csv`. `wtpsplit/train/train_SM.py` trains
on those sentences, and on the same sentences corrupted, for every
language that has them. The `-sm` configurations (`configs/SM/`) change
only the layer count and schedule. The README of each named treebank at
tag `r2.13` gives these licences:

- CC BY-NC-SA, with a training file the glob matches (16): Arabic PADT,
  Basque BDT, Bulgarian BTB, English GUM, Estonian EDT, Greek GDT, Hindi
  HDTB, Hungarian Szeged, Italian ISDT, Latin ITTB, Polish PDB, Swedish
  LinES, Tamil TTB, Turkish IMST, Ukrainian IU and Urdu UDTB.
- Czech PDT (CC BY-NC-SA 4.0) is not read: its training set is split
  into several files (`cs_pdt-ud-train-ca.conllu` and others), which the
  glob does not match.
- Galician TreeGal is under LGPL-LR.
- The other 39 are CC BY or CC BY-SA, or have no training file.

The released checkpoints name no training commit, so this is the
published recipe rather than a record of the run. The SaT paper
(section 4.2) also says the mixture includes UD training sets. The UD part alone would make the two `-sm` checkpoints local-only.
The complete source audit below supersedes that earlier classification.

### SaT supervised-mixture source audit (2026-10-24)

The pinned [sat-1l-sm card](https://huggingface.co/segment-any-text/sat-1l-sm/blob/00a783439c201b20ee91ee1624dc817f1bf0e578/README.md)
and [sat-12l-sm card](https://huggingface.co/segment-any-text/sat-12l-sm/blob/d70c72a9331b2d5a9e82baad00c64964a23a09bb/README.md)
still declare `license: mit`, confirmed from the model API on this date.
That declaration does not replace the project's training-source checks.

The [published training code](https://github.com/segment-any-text/wtpsplit/blob/3ef928c8e163d11dc6f6336ad610bff2ffe0bda4/wtpsplit/train/train_SM.py)
selects UD training text when present, otherwise OPUS-100 when present,
otherwise NLLB. Clean and corrupted versions of each selected source are used.
The [acquisition code](https://github.com/segment-any-text/wtpsplit/blob/3ef928c8e163d11dc6f6336ad610bff2ffe0bda4/wtpsplit/data_acquisition/extract_all_data.py)
uses UD 2.13 and up to 10,000 UD or OPUS-100 training sentences per language.
Its NLLB source is the OPUS v1 monolingual export for Cebuano, Javanese,
Mongolian and Yoruba, shuffled and split into training and test halves.

- **OPUS-100: `LicenseRef-Unconfirmed`, refused.** The
  [publisher page](https://opus.nlpl.eu/opus-100.php) describes sampling from
  many OPUS corpora but supplies no corpus-wide licence grant. The
  [Helsinki-NLP card at 805090dc28bf78897da9641cdf08b61287580df9](https://huggingface.co/datasets/Helsinki-NLP/opus-100/blob/805090dc28bf78897da9641cdf08b61287580df9/README.md)
  records an unknown licence and leaves its licensing section unfilled.
  No licence covering the exact mixture was confirmed. A collection of
  downloadable sentences does not by itself meet the zoo's terms gate.
- **NLLB OPUS v1: ODC-By-1.0 database grant confirmed.** The
  [OPUS v1 README](https://github.com/Helsinki-NLP/OPUS/blob/42d4fbe382245487a68e853ca53bea832a41a02a/corpus/NLLB/v1/README)
  and [licence](https://github.com/Helsinki-NLP/OPUS/blob/42d4fbe382245487a68e853ca53bea832a41a02a/corpus/NLLB/v1/LICENSE)
  agree with the [allenai card at c36967abb45f06ff7659849372ab41e01838193e](https://huggingface.co/datasets/allenai/nllb/blob/c36967abb45f06ff7659849372ab41e01838193e/README.md).
  The card also retains original-source terms. This is the mined-text
  dataset, not a licence for NLLB translation model weights. The database
  grant is permissive under the class rule; it does not settle individual
  source-text rights.
- **UD 2.13: non-commercial sources confirmed.** The Datasets rows below
  record the actual release, README and matching training filename.
  Czech PDT is listed for completeness but its split training filenames do
  not match the recipe's glob. This audit fetched metadata and licence text,
  not the training corpus.

**Decision:** `sat-1l-sm` and `sat-12l-sm` are `CLASS_REFUSED` under the
repository's current policy because the OPUS-100 terms remain unconfirmed.
No `segment-any-text-sat-1l-sm` or `segment-any-text-sat-12l-sm` zoo entry is
added, and no weight or tokenizer file is fetched for indexing. A local
CC BY-NC-SA acceptance cannot override the unconfirmed-source refusal.
Digest measurement and acceptance/download tests are therefore inapplicable
for these refused entries. This follows the refusal branch of the SaT licence review.

The [sat-3l card](https://huggingface.co/segment-any-text/sat-3l/blob/a3b7ba6b61881d619989757aea971cde7d3d6a98/README.md)
also retains MIT. Its mC4-only training leaves it the permissive SaT option
under the existing class rule; runtime use requires limited lookahead, which
runs on the CPU, CUDA, Level Zero and Metal. The older `-sm` parity measurements below remain historical evidence,
not approval to distribute the checkpoint or a bundle built from it.

`bundle/recipes/sat-1l-sm.json` seals `sat-1l-sm` with
FacebookAI/xlm-roberta-base's `tokenizer.json` at revision
`e73636d4f797dec63c3081bb6ed5c7b0bb3f2089` (SHA-256
`a898ea75433890f6610f4e470b8ebeb0c21dce5c8dd61f892eb09eb5919d2e2c`), the
file wtpsplit loads for the checkpoint. xlm-roberta-base is MIT, as the
zoo index already records it for the `sat-3l` entry's `derived_from`;
the file was fetched at that revision and its digest checked by two
reviewers on 2026-10-26. Before that the recipe sealed BAAI/bge-m3's
`tokenizer.json` at revision `5617a9f61b028005a4858fdac845db406aefb181`
(MIT, checked on 2026-10-23), which `sat-3l.json` still uses.

`dslim/bert-base-NER` is the checkpoint OpenNLP's `NameFinderDL` documents
and the native token classifier in `turbo-namefind-dl` is compared with.
It was fetched on 2026-10-22 from the hub at the revision above, by hand,
into a directory the user names. The SHA-256 of `model.safetensors`
(433,292,294 bytes) is
`b04492186cfb45a64908487a17a9f8d6ddec3a403ef39db5bca688f0fa702a34`, and
that of `onnx/model.onnx` (431,172,619 bytes) is
`963039b81eec5b33e23d84826ccdf1e8f8ada776f320e692113034cfae384617`; both
match the hub's LFS object ids at that revision.

## Frequency lexicons

The word frequency lists spell correction loads (docs on the
normalize spell checker). Both are in the zoo's index as
permissive `KIND_LEXICON` entries, fetched from their publisher
with nothing to accept: `wolfgarbe/SymSpell`'s
`frequency_dictionary_en_82_765.txt`
(`symspell-frequency-dictionary-en-82-765`, 1,332,881 bytes,
SHA-256 `c604e1121e398ae7c7fbf777f11e0a0f2fa66eda932cb9fba1321466cf3acd7b`)
and `frequency_bigramdictionary_en_243_342.txt`
(`symspell-frequency-bigramdictionary-en-243-342`, 5,137,213
bytes, SHA-256
`fd892a160184101dd7ae807ac5a302d01fcea1c47304181a8ed7ed9c94545bcd`),
both at revision `c239062ae02961df18ab7da1671d01b4388204e0` under the
repository's MIT licence (Wolf Garbe). The project's README states
that the unigram list was compiled as the intersection of Google
Books Ngram data (CC BY 3.0) with SCOWL, Kevin Atkinson's
permissively licensed spell-checker word lists
(http://wordlist.aspell.net/). For the bigram list the README says
only that it is included and gives no source; its counts look like
Ngram counts, so the index records the Ngram data as its training
source too, but that origin is inferred and unconfirmed, and the
bigram entry's attribution says so. The attribution, which names
the Ngram data and SCOWL, must travel with either list. Other frequency sources can join
later as further lexicon entries behind the same
`FrequencyDictionary` text loader.

## Datasets

| Dataset | Use | Licence | Class | Notes | Checked |
|---|---|---|---|---|---|
| [UD_Arabic-PADT r2.13](https://github.com/UniversalDependencies/UD_Arabic-PADT/blob/r2.13/README.md) | SaT supervised-mixture audit | CC BY-NC-SA 3.0 | local-only | recipe reads `ar_padt-ud-train.conllu` | here, 2026-10-24 |
| [UD_Basque-BDT r2.13](https://github.com/UniversalDependencies/UD_Basque-BDT/blob/r2.13/README.md) | SaT supervised-mixture audit | CC BY-NC-SA 3.0 | local-only | recipe reads `eu_bdt-ud-train.conllu` | here, 2026-10-24 |
| [UD_Bulgarian-BTB r2.13](https://github.com/UniversalDependencies/UD_Bulgarian-BTB/blob/r2.13/README.txt) | SaT supervised-mixture audit | CC BY-NC-SA 3.0 | local-only | recipe reads `bg_btb-ud-train.conllu` | here, 2026-10-24 |
| [UD_English-GUM r2.13](https://github.com/UniversalDependencies/UD_English-GUM/blob/r2.13/README.md) | SaT supervised-mixture audit | CC BY-NC-SA 4.0 | local-only | recipe reads `en_gum-ud-train.conllu` | here, 2026-10-24 |
| [UD_Estonian-EDT r2.13](https://github.com/UniversalDependencies/UD_Estonian-EDT/blob/r2.13/README.md) | SaT supervised-mixture audit | CC BY-NC-SA 4.0 | local-only | recipe reads `et_edt-ud-train.conllu` | here, 2026-10-24 |
| [UD_Greek-GDT r2.13](https://github.com/UniversalDependencies/UD_Greek-GDT/blob/r2.13/README.md) | SaT supervised-mixture audit | CC BY-NC-SA 3.0 | local-only | recipe reads `el_gdt-ud-train.conllu` | here, 2026-10-24 |
| [UD_Hindi-HDTB r2.13](https://github.com/UniversalDependencies/UD_Hindi-HDTB/blob/r2.13/README.md) | SaT supervised-mixture audit | CC BY-NC-SA 4.0 | local-only | recipe reads `hi_hdtb-ud-train.conllu` | here, 2026-10-24 |
| [UD_Hungarian-Szeged r2.13](https://github.com/UniversalDependencies/UD_Hungarian-Szeged/blob/r2.13/README.md) | SaT supervised-mixture audit | CC BY-NC-SA 3.0 | local-only | recipe reads `hu_szeged-ud-train.conllu` | here, 2026-10-24 |
| [UD_Italian-ISDT r2.13](https://github.com/UniversalDependencies/UD_Italian-ISDT/blob/r2.13/README.md) | SaT supervised-mixture audit | CC BY-NC-SA 3.0 | local-only | recipe reads `it_isdt-ud-train.conllu` | here, 2026-10-24 |
| [UD_Latin-ITTB r2.13](https://github.com/UniversalDependencies/UD_Latin-ITTB/blob/r2.13/README.md) | SaT supervised-mixture audit | CC BY-NC-SA 3.0 | local-only | recipe reads `la_ittb-ud-train.conllu` | here, 2026-10-24 |
| [UD_Polish-PDB r2.13](https://github.com/UniversalDependencies/UD_Polish-PDB/blob/r2.13/README.md) | SaT supervised-mixture audit | CC BY-NC-SA 4.0 | local-only | recipe reads `pl_pdb-ud-train.conllu` | here, 2026-10-24 |
| [UD_Swedish-LinES r2.13](https://github.com/UniversalDependencies/UD_Swedish-LinES/blob/r2.13/README.txt) | SaT supervised-mixture audit | CC BY-NC-SA 4.0 | local-only | recipe reads `sv_lines-ud-train.conllu` | here, 2026-10-24 |
| [UD_Tamil-TTB r2.13](https://github.com/UniversalDependencies/UD_Tamil-TTB/blob/r2.13/README.md) | SaT supervised-mixture audit | CC BY-NC-SA 3.0 | local-only | recipe reads `ta_ttb-ud-train.conllu` | here, 2026-10-24 |
| [UD_Turkish-IMST r2.13](https://github.com/UniversalDependencies/UD_Turkish-IMST/blob/r2.13/README.md) | SaT supervised-mixture audit | CC BY-NC-SA 4.0 | local-only | recipe reads `tr_imst-ud-train.conllu` | here, 2026-10-24 |
| [UD_Ukrainian-IU r2.13](https://github.com/UniversalDependencies/UD_Ukrainian-IU/blob/r2.13/README.md) | SaT supervised-mixture audit | CC BY-NC-SA 4.0 | local-only | recipe reads `uk_iu-ud-train.conllu` | here, 2026-10-24 |
| [UD_Urdu-UDTB r2.13](https://github.com/UniversalDependencies/UD_Urdu-UDTB/blob/r2.13/README.md) | SaT supervised-mixture audit | CC BY-NC-SA 4.0 | local-only | recipe reads `ur_udtb-ud-train.conllu` | here, 2026-10-24 |
| [UD_Czech-PDT r2.13](https://github.com/UniversalDependencies/UD_Czech-PDT/blob/r2.13/README.md) | SaT supervised-mixture audit | CC BY-NC-SA 4.0 | local-only | not selected: split training filenames miss `*-ud-train.conllu` | here, 2026-10-24 |
| [UD_Galician-TreeGal r2.13](https://github.com/UniversalDependencies/UD_Galician-TreeGal/blob/r2.13/README.md) | SaT supervised-mixture audit | LGPL-LR | LGPL-LR; separate terms | recipe reads `gl_treegal-ud-train.conllu` | here, 2026-10-24 |
| [OPUS-100 v1.0](https://opus.nlpl.eu/opus-100.php) | SaT supervised mixture | `LicenseRef-Unconfirmed` | refused | publisher card licence unknown; see source audit above | here, 2026-10-24 |
| [NLLB OPUS v1](https://github.com/Helsinki-NLP/OPUS/blob/42d4fbe382245487a68e853ca53bea832a41a02a/corpus/NLLB/v1/README) | SaT supervised mixture | ODC-By-1.0 | permissive database grant | original-source terms retained; not NLLB model weights | here, 2026-10-24 |
| [UD_Spanish-AnCora r2.16](https://github.com/UniversalDependencies/UD_Spanish-AnCora/blob/r2.16/README.md) | sentence, token, POS, lemma | CC BY 4.0 | permissive | the recipes in `analysis/train-recipes` train on it; `LICENSE.txt` and the README's metadata say CC BY 4.0, while a README paragraph still says "The GNU license is inherited from the original dataset"; the README's changelog entry "2021-11-15 v2.9" says "The license changed to CC BY 4.0 (https://doi.org/10.5281/zenodo.4762030)." Its token split trains the Spanish word splitter `turbo-es-ancora-split-xlm-roberta-base-1` (`KIND_HEAD`, `COMPONENT_TOKENIZER`, `CLASS_PERMISSIVE`), a head over `FacebookAI/xlm-roberta-base` assembled with the encoder, published in this repository's releases and carrying the AnCora attribution | here; bundle listed 2026-12-24 |
| [UD_Catalan-AnCora r2.16](https://github.com/UniversalDependencies/UD_Catalan-AnCora/blob/r2.16/README.md) | sentence, token, POS, lemma | CC BY 4.0 | permissive | the recipes train on it; the same README paragraph and changelog entry as Spanish AnCora. Its token split trains the Catalan word splitter `turbo-ca-ancora-split-xlm-roberta-base-1` (`KIND_HEAD`, `COMPONENT_TOKENIZER`, `CLASS_PERMISSIVE`), assembled and published as the Spanish one is | here; bundle listed 2026-12-24 |
| [UD_Portuguese-Porttinari r2.16](https://github.com/UniversalDependencies/UD_Portuguese-Porttinari/blob/r2.16/README.md) | sentence, token, POS, lemma | CC BY 4.0 | permissive, recipe only | the CC BY 4.0 grant is the treebank authors', for their annotations; its README says "The texts in the treebank are from Folha de São Paulo newspaper, which are publicly available at Kaggle website." No licence from Folha for the articles' text is shown (the Kaggle dataset's own terms were not read), so the rights to the text are not settled: the recipes stay, so a user can train the models locally, and no model trained on it is shipped (`treebank::TextRights::NotSettled`; `UdModelCard::artifact` refuses one whatever its gate says) | here |
| [UD_Finnish-FTB r2.16](https://github.com/UniversalDependencies/UD_Finnish-FTB/blob/r2.16/README.md) | POS, lemma | CC BY 4.0 | permissive | `LICENSE.txt` says "FTB1U is Copyright 2014 FIN-CLARIN" and offers LGPLv3 or later or, at the user's option, CC BY 4.0; the recipes take CC BY 4.0, and a model's attribution keeps the copyright notice. Its text is grammar examples from VISK with a space between every two tokens, so it has no sentence or token recipe | here |
| [UD_Italian-MarkIT r2.16](https://github.com/UniversalDependencies/UD_Italian-MarkIT/blob/r2.16/README.md) | POS, lemma | CC BY 4.0 | permissive | the recipes train on it, gated against OpenNLP's Italian UD models, which are local-only (below) and only scored. Its text has a space between almost every two tokens (its files have 9 `SpaceAfter=No`, 2 in `train` and 7 in `dev`), so it has no sentence or token recipe | here |
| [MASC](https://anc.org/data/masc/) | English sentences, tokens, Penn POS, noun and verb chunks, named entities, PII evaluation | CC BY 3.0 US | permissive | 500K words, manually validated; the recipes in `analysis/train-recipes` train on it, from the 3.0.0 archive published as a release asset of github.com/nancyide/anc-website (tag `datasets-2026-09-25`), recorded by size and digest (`masc::RELEASE`); five non-Twitter documents are also checked in under `analysis/pii/tests/data/human-eval` (`analysis/pii/tests/data/human-eval/README.md`) for the partial mixed PII evaluation set (docs/pii.md); that anc.org's download page links to it was reported but not checked, as anc.org could not be reached from the machine the recipes were run on. Its Twitter genre (`data/written/twitter`, two documents, 24,180 words, from 2008, source given as "unknown" in their headers) has no terms of its own: the 3.0.0 release's README has no licence text, and anc.org states CC BY 3.0 US for MASC with no exception. Whether Twitter's terms reach the tweets' text is not settled here, and the policy refuses platform-terms data, so the recipes leave the genre out of training and of the held-out set (`masc::Exclusion::TwitterGenre`) (since 2026-10-15) | here |
| [EIP-55](https://eips.ethereum.org/EIPS/eip-55) and [BIP-173](https://github.com/bitcoin/bips/blob/master/bip-0173.mediawiki) / [BIP-350](https://github.com/bitcoin/bips/blob/master/bip-0350.mediawiki) whole specification texts (`analysis/pii/tests/data/human-eval/erc-55.md` at ethereum/EIPs `8dd085d159cb123f545c272c0d871a5339550e79`, `analysis/pii/tests/data/human-eval/bip-0173.mediawiki` and `analysis/pii/tests/data/human-eval/bip-0350.mediawiki` at bitcoin/bips `24e96e870fffaa257b465ce1f0370c14aac588e8`), plus adapted specification summaries of the same sources (`analysis/pii/tests/data/human-eval/eip-55.txt`, `analysis/pii/tests/data/human-eval/bip-173-350.txt`) | PII evaluation (`eth-address`, `btc-address`) | CC0-1.0 (EIP-55 text and test vectors); BSD-2-Clause (BIP-173 and BIP-350 texts, stated in their headers); Apache-2.0 (project-adapted prose) | permissive | canonical published specification texts and checksum test vectors by Vitalik Buterin and Alex Van de Sande (EIP-55) and Pieter Wuille and Greg Maxwell (BIP-173, BIP-350), whole texts committed byte for byte in the external partition and vectors embedded in project-adapted prose for the mixed set, paired with project-authored operational memos (`analysis/pii/tests/data/human-eval/operational-memos.txt`, Apache-2.0) and five MASC 3.0.0 documents in `analysis/pii/tests/data/human-eval/README.md` (docs/pii.md) | here, 2026-10-28 |
| [RFC 7519](https://www.rfc-editor.org/rfc/rfc7519.txt), [RFC 5737](https://www.rfc-editor.org/rfc/rfc5737.txt) and [RFC 7042](https://www.rfc-editor.org/rfc/rfc7042.txt) full texts (`analysis/pii/tests/data/human-eval/rfc7519.txt`, `rfc5737.txt`, `rfc7042.txt`) | PII evaluation, external prose partition (`email`, `ipv4`, `ipv6`, `jwt`, `mac`, `phone`) | IETF Trust copyright, BCP 78 (RFC text may be copied and furnished; code components under the Simplified BSD License) | permissive | whole RFC texts committed byte for byte as retrieved from the RFC Editor, SHA-256 pinned per document in `analysis/pii/tests/data/human-eval/README.md`; gold spans in `labels-external.tsv` | here, 2026-10-26 |
| [RFC 3849](https://www.rfc-editor.org/rfc/rfc3849.txt), full text in `analysis/pii/tests/data/human-eval/rfc3849.txt` | PII evaluation, external prose (`ipv6`, `email`) | Copyright The Internet Society (2004); publication-era BCP 78 / [RFC 3667](https://www.rfc-editor.org/rfc/rfc3667.html), original notice retained | fixture redistribution under the retained notice | unmodified RFC text, SHA-256 pinned in the data README; no code-component licence claim | here, 2026-10-26 |
| Wikipedia article wikitexts at pinned revisions: ["International Bank Account Number"](https://en.wikipedia.org/wiki/International_Bank_Account_Number) 1376647818, ["Social Security number"](https://en.wikipedia.org/wiki/Social_Security_number) 1379210528, ["Social insurance number"](https://en.wikipedia.org/wiki/Social_insurance_number) 1370583551, ["NHS number"](https://en.wikipedia.org/wiki/NHS_number) 1331543281, ["International Mobile Equipment Identity"](https://en.wikipedia.org/wiki/International_Mobile_Equipment_Identity) 1378684149, ["Routing transit number"](https://en.wikipedia.org/wiki/Routing_transit_number) 1376931544, ["Individual Taxpayer Identification Number"](https://en.wikipedia.org/wiki/Individual_Taxpayer_Identification_Number) 1356638247, ["Steuerliche Identifikationsnummer"](https://de.wikipedia.org/wiki/Steuerliche_Identifikationsnummer) 270826794, ["Payment card number"](https://en.wikipedia.org/wiki/Payment_card_number) 1380242769 (`analysis/pii/tests/data/human-eval/wikipedia-*.wikitext`) | PII evaluation, external prose partition (`iban`, `us-ssn`, `ca-sin`, `uk-nhs`, `imei`, `aba-routing`; zero-gold precision documents for `us-itin`, `de-steuer-id`, `card`) | CC BY-SA 4.0 | copyleft, test fixture only | article wikitexts committed byte for byte at the pinned revisions (SHA-256 per file in `analysis/pii/tests/data/human-eval/README.md`); attribution to Wikipedia contributors, share-alike applies to the fixture files; no code derives from them | here, 2026-10-28 |
| [Everything curl](https://everything.curl.dev/) URL authentication chapter (the cmdline/urls/auth.md file at bagder/everything-curl `d857700386035dffc3d5a4259e310512b2cb0454`, `analysis/pii/tests/data/human-eval/everything-curl-urls-auth.md`) | PII evaluation, external prose partition (`url-credential`) | CC BY 4.0 | permissive | chapter committed byte for byte at the pinned commit (763 bytes, SHA-256 `a41c44bf531e319c86a35370c28b2628d6dba9179b37c7ee7f265907ea84d373`); attribution to Daniel Stenberg and contributors | here, 2026-10-28 |
| [Test Payment Cards](https://github.com/drmonkeyninja/test-payment-cards) gateway test-card list (the readme.md file at `323dc3096578ea156cd872641e7aea98f5ec65ca`, `analysis/pii/tests/data/human-eval/test-payment-cards.md`) | PII evaluation, external prose partition (`card`) | CC BY-SA 4.0 | copyleft, test fixture only | file committed byte for byte at the pinned commit (33,961 bytes, SHA-256 `abaec7984e9e161615ff93bf3db98e826cab1f281f0c239b333a2d7b2b12825f`); attribution to the list's contributors, share-alike applies to the fixture file; every number in it is a published gateway test number, not a live card | here, 2026-10-28 |
| [GitHub Docs](https://docs.github.com/) REST API data for the credentials-revoke endpoint (the src/rest/data/fpt-2022-11-28/credentials.json file at github/docs `e6d6a89c2a7f36382ac7a99d6b3f5e44fd312781`, `analysis/pii/tests/data/human-eval/github-docs-credentials.json`) | PII evaluation, external prose partition (`github-token`) | CC BY 4.0 | permissive | file committed byte for byte at the pinned commit (3,852 bytes, SHA-256 `6264abec023c7028ad236ff545a802aeea01653e83cfcc3990fc480ab6797102`); attribution to GitHub and contributors; the tokens in it are documentation example values published for revocation examples, not live credentials | here, 2026-10-28 |
| AWS documentation chapters: [Amazon EKS User Guide](https://docs.aws.amazon.com/eks/latest/userguide/) install-AWS-CLI chapter (the latest/ug/getting-started/install-awscli.adoc file at awsdocs/amazon-eks-user-guide `4553d6483b1e7fc781b633106bcf80f1a4782ce5`, `analysis/pii/tests/data/human-eval/awsdocs-eks-install-awscli.adoc`) and [Amazon Rekognition Developer Guide](https://docs.aws.amazon.com/rekognition/latest/dg/) CloudTrail logging chapter (the doc_source/logging-using-cloudtrail.md file at awsdocs/amazon-rekognition-developer-guide `8ca760f370aebf48c0f852617188c6181fb7c556`, `analysis/pii/tests/data/human-eval/awsdocs-rekognition-cloudtrail.md`) | PII evaluation, external prose partition (`aws-access-key`, `ipv4`) | CC BY-SA 4.0 | copyleft, test fixture only | chapters committed byte for byte at the pinned commits (SHA-256 per file in `analysis/pii/tests/data/human-eval/README.md`); attribution to Amazon Web Services and contributors, share-alike applies to the fixture files; the key in them is the canonical AWS documentation example key, not a live credential | here, 2026-10-28 |
| [Uphold itin-validator](https://github.com/uphold/itin-validator) README at `43b8dd9bce125adb64f5acc85a2ae255c0b1da7c` (`analysis/pii/tests/data/human-eval/uphold-itin-validator.md`) and [Kontist validate-steuerid](https://github.com/kontist/validate-steuerid) README at `b22c90029c9c63229de714b7da3eececfd6dc13f` (`analysis/pii/tests/data/human-eval/kontist-validate-steuerid.md`) | PII evaluation, external prose partition (`us-itin`, `de-steuer-id`) | MIT | permissive | READMEs committed byte for byte at the pinned commits (SHA-256 per file in `analysis/pii/tests/data/human-eval/README.md`, MIT notices retained beside them as `LICENSE.uphold-itin-validator` and `LICENSE.kontist-validate-steuerid`); attribution to Uphold and Kontist GmbH; the identifiers are documentation example values published as valid and invalid validator inputs, not records of an identified person | here, 2026-10-29 |
| [USPS Publication 28](https://pe.usps.com/text/pub28/28apc_002.htm), Appendix C1, street suffix abbreviations (`analysis/pii/src/tables/street_suffixes.rs`) | the `street-address` scanner's street suffixes | table of facts, not copyrightable | permissive, default | each primary street suffix name and its standard abbreviation, upper case; the commonly used variants are left out (docs/pii.md) | here, 2026-11-09 |
| [US Census Bureau 2020 county list](https://www2.census.gov/geo/docs/reference/codes2020/national_county2020.txt), `national_county2020.txt`, SHA-256 `9f6e5f6eb6ac2f5e9a36d5fd01dec77991bddc75118f748a069441a4782970d6` (`analysis/pii/src/tables/us_counties.txt`) | the `county` scanner's names | public domain (US federal government work) | permissive, default | the 1,918 distinct county and county-equivalent names ending in `County`, `Parish`, `Borough`, `Census Area`, `Municipality` or `Municipio`; the state and FIPS columns and the independent cities are left out (docs/pii.md) | here, 2026-11-10 |
| [Natural Earth](https://www.naturalearthdata.com/) 1:10m populated places, `analysis/geo/data/naturalearth-populated-places.txt`, SHA-256 `28a9f66db71b281eb652e701eb837f73a1e012a98f4cf5942afcbf6f0c6e717a` | the `city` scanner's names, read through `turbo_geo::BundledGazetteer` | public domain | permissive, default | the 7,342 places the geo crate already bundles; the PII crate adds no copy (docs/pii.md) | here, 2026-11-10 |
| [Natural Earth](https://www.naturalearthdata.com/) first-level region names, `analysis/geo/src/country/regions.txt`, out of the region field of the table in the row above | the regions that `turbo_geo::find_countries` takes for their country's name | public domain | permissive, default | 284 names of 23 countries, picked by hand. The nationality words beside them (`analysis/geo/src/country/nationalities.txt`) and the other names of countries and ten English names of regions (`analysis/geo/src/country/words.rs`) were written for this project and are from no list | here, 2026-12-25 |
| [SCOWL](http://wordlist.aspell.net/) 2020.12.07, `scowl-2020.12.07.tar.gz`, SHA-256 `5587667caa20c4891390c2d42dbb4d5c4c3f41bee77af1457ece3ba23fb859cc` | the common words of the place-name step and of the bare `city` reading (`analysis/geo/src/names/common_words.txt`) | SCOWL notice (permissive, keep the copyright and permission notice, reproduced in NOTICE) | permissive, default | the lower-case entries of `english-words` and `american-words` at sizes 10 to 50, intersected once with the gazetteer's one-word names; only the 266 shared words are checked in, together with the Census names below (docs/pii.md). The 166 names of more words in `analysis/geo/src/names/prose/ordinary.rs` were picked with the same lists: names of the gazetteer each word of which SCOWL has | here, 2026-11-11 |
| [US Census Bureau 1990 name files](https://www2.census.gov/topics/genealogy/1990surnames/), `dist.female.first` SHA-256 `bd2f310fc4e5d5e5ea122c9d4342c9821145823118eb20db1647f305ec77b358`, `dist.male.first` SHA-256 `0a5078ef6effe3b483d15b0f7f95047662126c9bfb624ecd5e5b978fc0f2470b`, `dist.all.last` SHA-256 `b0e2b3743ccbad641ca48b344c24cdebcd1d9a1f76dc6dbf05986f2919f0b4e1` | the bare `city` reading's given and family names (same file) | public domain (US federal government work) | permissive, default | the 1,000 most frequent names of each file, intersected with the gazetteer's one-word names as above | here, 2026-11-11 |
| [US Social Security Administration baby names](https://www.ssa.gov/oact/babynames/), the yearly top-1000 tables for 1920 to 2008, as OpenNLP's `first-names-en.txt` aggregates them (`analysis/coref/src/lexicon/first-names-en.txt`) | the genders of coreference, and the first names that the place-name step and the country names take for a person's (`analysis/geo/src/names/prose/person.rs`, `analysis/geo/src/country/person.rs`) | public domain (US federal government work) | permissive, default | the 4,031 first names given to one gender at least 90% of the time. `analysis/geo/src/names/prose/not_first_names.txt` holds those that the place-name step leaves out: the ones in the stop-word lists of `turbo-stopword` (BSD, `analysis/stopword/data/LICENSE`), read out once, and others picked by hand | here, 2026-12-25 |
| US Census Bureau ZCTA data: the [2024 ZCTA Gazetteer](https://www2.census.gov/geo/docs/maps-data/data/gazetteer/2024_Gazetteer/2024_Gaz_zcta_national.zip), the 2020 [ZCTA to county](https://www2.census.gov/geo/docs/maps-data/data/rel2020/zcta520/tab20_zcta520_county20_natl.txt) and [ZCTA to place](https://www2.census.gov/geo/docs/maps-data/data/rel2020/zcta520/tab20_zcta520_place20_natl.txt) relationship files, the [2020 place Gazetteer](https://www2.census.gov/geo/docs/maps-data/data/gazetteer/2020_Gazetteer/2020_Gaz_place_national.zip), the [2020 county list](https://www2.census.gov/geo/docs/reference/codes2020/national_county2020.txt) and the [2020 1:500,000 ZCTA shapes](https://www2.census.gov/geo/tiger/GENZ2020/shp/cb_2020_us_zcta520_500k.zip) (`analysis/us-zip/data/`), SHA-256 of the files read: `2024_Gaz_zcta_national.txt` `9c2630c5b2415a2e4e6b0a86acdd16612ee89e1091f51bc6003f80498c82c43b`, `tab20_zcta520_county20_natl.txt` `3ed41278d637dc249e0323306f68be8a6c234e3090f4de88ef328dee71aeaaaf`, `tab20_zcta520_place20_natl.txt` `698a5dad71ed419411677d0ffd8ecd9331067f59c472cdd239b92c12f698285d`, `2020_Gaz_place_national.txt` `aba21bc4138ae2d45f79bf4fd2cb8f969f4cd21a7ca79163447265cab9b8c7b3`, `national_county2020.txt` `9f6e5f6eb6ac2f5e9a36d5fd01dec77991bddc75118f748a069441a4782970d6`, `cb_2020_us_zcta520_500k.shp` `95e3395a492f39ebabc638f1c114309b1dd72223282d95f2a2f83977d4c58acf`, `cb_2020_us_zcta520_500k.dbf` `8a327454efc033cbc28e87ffaea8a6c9ffd22950a74b62e03256877c0bfb3452` (also in each table's header) | `turbo_us_zip::UsZipTable`: a ZIP Code's state, counties, places, point and bounding box, and each three-digit prefix's states | public domain (US federal government work) | permissive, default | 33,791 ZCTAs, 32,188 places and 3,235 counties, built by the crate's `census_tables` example; no shape is bundled, only each shape's box (analysis/us-zip/data/README.md) | here, 2026-11-11 |
| Three-digit ZIP prefixes with no ZCTA (`analysis/us-zip/data/zip3-extra.txt`) | `turbo_us_zip::zip3_in_state`, read by the `state` scanner (`analysis/pii/src/scan/state.rs`) | table of facts, not copyrightable | permissive, default | 70 prefix assignments the Census tables cannot give: armed forces (AA, AE, AP), the freely associated states, the minor outlying islands, and prefixes of post office boxes, single organizations or mail processing only. They are the pairs of the state scanner's earlier hand table that no ZCTA holds; that table was written by hand, the commit that added it names no USPS document or version, and they are not checked against a pinned list. Nothing in them was taken from a USPS database product (ZIP+4, City State, AIS). Every other prefix comes from the ZCTA table above | here, 2026-11-11 |
| [USPS PostalPro](https://postalpro.usps.com/ZIP_Locale_Detail) "ZIP Codes by Area and District codes" (`Zip_Locale_Detail.xlsx`, its `ZIP_Locale` sheet saved as tab separated text) | `turbo_us_zip::UspsLocales`: postal locale names added to a detected ZIP Code's record | USPS terms of use: site material is USPS copyright and may not be reproduced, republished or distributed without written permission | caller's file, never bundled | the crate reads a copy the caller downloads; no row of it is in the repository, its tests use made-up rows in the sheet's layout | here, 2026-11-11 |
| [Open English WordNet](https://github.com/globalwordnet/english-wordnet/blob/main/LICENSE.md) | English lemmas | CC BY 4.0 | permissive | derived from Princeton WordNet; attribute both | here |
| [Princeton WordNet](https://wordnet.princeton.edu/license-and-commercial-use) | English lemmas | WordNet licence (BSD-like) | permissive | | plan |
| [PoliMorf / Morfologik](https://github.com/morfologik/polimorf) | Polish lemmas | BSD-2-Clause | permissive | | plan |
| [GermEval 2014](https://sites.google.com/site/germeval2014ner/data) | German NER | CC BY 4.0 | permissive | the data page says "This data set is distributed under the CC-BY license" and links CC BY 4.0. Two inputs of the `ner` goldens hold its sentences, each crediting D. Benikova, C. Biemann and M. Reznicek (NoSta-D Named Entity Annotation for German: Guidelines and Dataset, LREC 2014) in its comment lines: `germeval-opennlp.txt`, the 4 sentences of OpenNLP's test sample, and `germeval-excerpt.txt`, 105 sentences of `NER-de-train.tsv`, whose line ranges and SHA-512 are in `analysis/goldens-tool/src/recipe/excerpts.rs`. Native `germeval2014-outer` and `germeval2014-inner` recipes also use the corrected 2022-04-28 train, dev and test files for default-tier training. Those files are fetched into caller-owned storage, never committed or shipped; the reader pins their sizes and SHA-256 and trained heads retain the publisher and companion-paper attribution documented in `trainer/recipes/germeval.md` | here |
| [UD_English-EWT r2.18](https://github.com/UniversalDependencies/UD_English-EWT/blob/r2.18/README.md) | English UPOS, XPOS, features, lemmas, dependencies | CC BY-SA 4.0 | share-alike | 16,622 sentences, 254,820 words (`train` 204,578, `dev` 25,148, `test` 25,094); genre `blog social reviews email web`. The README states `License: CC BY-SA 4.0` for the annotations (Stanford); the texts come from the LDC English Web Treebank. A head trained on it is offered for download once the user accepts, never shipped in a default bundle. `trainer/recipes` reads the train, dev and test files at tag r2.18 (commit `b7711cce01cdd4f5fcc0a8199b8a50d951b16c0c`), recorded by size and SHA-256 (`ud::EN_EWT`); the test file is the one the peer records in `analysis/eval/records/peer-analysis-1521` score. Nothing is checked in, and a model trained on it carries `ud::EN_EWT.attribution`. It trains two share-alike bundles on `answerdotai/ModernBERT-base`, each fetched from this repository's releases only after the user accepts CC BY-SA 4.0 and carrying that attribution: `turbo-en-ewt-deps-modernbert-base-lora16-1` (`KIND_HEAD`, `COMPONENT_DEPENDENCY_PARSER`, `CLASS_SHARE_ALIKE`), a dependency parser over the encoder tuned with LoRA rank 16, and `turbo-en-ewt-syntax-modernbert-base-1` (`KIND_MODEL`, `COMPONENT_LEMMATIZER`, `CLASS_SHARE_ALIKE`), UPOS, XPOS, features, lemma and dependency heads over the frozen encoder | here, 2026-10-28; bundles listed 2026-12-16 |
| [UD_English-Atis r2.18](https://github.com/UniversalDependencies/UD_English-Atis/blob/r2.18/README.md) | English UD treebank audit | CC BY-SA 4.0 | share-alike | 5,432 sentences, 61,879 words (`train` 48,655, `dev` 6,644, `test` 6,580), commit `dce409dd`; genre `spoken`; `Includes text: yes`; README states `License: CC BY-SA 4.0` | here, 2026-10-31 |
| [UD_English-CHILDES r2.18](https://github.com/UniversalDependencies/UD_English-CHILDES/blob/r2.18/README.md) | English UD treebank audit | CC BY-SA 4.0 | share-alike | 48,183 sentences, 302,740 words (`train` 221,030, `dev` 24,310, `test` 57,400), commit `41596ed7`; genre `spoken`; `Includes text: yes`; README states `License: CC BY-SA 4.0` | here, 2026-10-31 |
| [UD_English-CTeTex r2.18](https://github.com/UniversalDependencies/UD_English-CTeTex/blob/r2.18/README.md) | English UD treebank audit | CC BY-SA 4.0 | share-alike | 276 sentences, 9,273 words (`test` only), commit `3208ccc0`; genre `nonfiction`; `Includes text: yes`; README states `License: CC BY-SA 4.0` | here, 2026-10-31 |
| [UD_English-ESL r2.11](https://github.com/UniversalDependencies/UD_English-ESL/blob/r2.11/README.md) | English UD treebank audit | CC BY-SA 4.0 | share-alike | 5,124 sentences, 97,681 words (`train` 78,541, `dev` 9,549, `test` 9,591), commit `c543e7fc` (last release r2.11); genre `learner-essays`; `Includes text: no`, `Lemmas: not available`; README states `License: CC BY-SA 4.0` | here, 2026-10-31 |
| [UD_English-ESLSpok r2.18](https://github.com/UniversalDependencies/UD_English-ESLSpok/blob/r2.18/README.md) | English UD treebank audit | CC BY-SA 4.0 | share-alike | 2,320 sentences, 21,312 words (`train` 16,879, `dev` 2,167, `test` 2,266), commit `f4d0ebe5`; genre `spoken`; `Includes text: yes`, `Lemmas: not available`; README states `License: CC BY-SA 4.0` | here, 2026-10-31 |
| [UD_English-LittlePrince r2.18](https://github.com/UniversalDependencies/UD_English-LittlePrince/blob/r2.18/README.md) | English UD treebank audit | CC BY-SA 4.0 | share-alike | 500 sentences, 6,852 words (`test` only), commit `a1936378`; genre `fiction`; `Includes text: yes`; README states `License: CC BY-SA 4.0` | here, 2026-10-31 |
| [UD_English-Pronouns r2.18](https://github.com/UniversalDependencies/UD_English-Pronouns/blob/r2.18/README.md) | English UD treebank audit | CC BY-SA 4.0 | share-alike | 285 sentences, 1,705 words (`test` only), commit `9c330df0`; genre `grammar-examples`; `Includes text: yes`; README states `License: CC BY-SA 4.0` | here, 2026-10-31 |
| [UD_English-PUD r2.18](https://github.com/UniversalDependencies/UD_English-PUD/blob/r2.18/README.md) | English UD treebank audit | CC BY-SA 3.0 | share-alike | 1,000 sentences, 21,180 words (`test` only), commit `e173a1be`; genre `news wiki`; `Includes text: yes`; README states `License: CC BY-SA 3.0` | here, 2026-10-31 |
| [UD_English-UniDive](https://github.com/UniversalDependencies/UD_English-UniDive/blob/8e1a9c13/README.md) | English UD treebank audit | CC BY-SA 4.0 | share-alike | unreleased repository (`dev` commit `8e1a9c13`, no release tag or CoNLL-U splits); genre `grammar-examples`; README states `License: CC BY-SA 4.0` | here, 2026-10-31 |
| [MultiCoNER v2](https://registry.opendata.aws/multiconer/) | NER, 12 languages | CC BY-SA 4.0 (the registry entry states CC BY 4.0; the dataset paper, [arXiv 2310.13213](https://arxiv.org/abs/2310.13213) appendix B.5, states CC BY-SA 4.0) | share-alike | taken as CC BY-SA 4.0, the stricter statement and the licence of its Wikipedia text: a head trained on it is offered for download once the user accepts, never shipped in a default bundle. Its sentences are Wikipedia only (the v2 paper and the SemEval-2023 task paper, [arXiv 2305.06586](https://arxiv.org/abs/2305.06586), name Wikipedia and Wikidata and no MS MARCO or ORCAS text; v1's search-query and question sentences are not in v2). `trainer/recipes` reads the English train, dev and test files, downloaded from `s3://multiconer/multiconer2023/` on 2026-10-28 and recorded by size and SHA-256 (`multiconer::TRAIN`, `DEV`, `TEST`); nothing is checked in, and a model trained on it carries `multiconer::ATTRIBUTION`. The text is lowercased; the test file adds keyboard-typo noise to 30% of sentences | English, here, 2026-10-28; other languages plan |
| [CrossNER](https://github.com/zliucr/CrossNER) | NER, five domains | CC BY-SA 4.0 (the repository's `LICENSE` at commit `2e7ba2a7798c961e3f29fbc51252c5a8d40224bf` is MIT; the paper, [arXiv 2012.04373](https://arxiv.org/abs/2012.04373), builds every domain from Wikipedia) | share-alike | taken as CC BY-SA 4.0, the licence of its Wikipedia text, as Re-DocRED: a head trained on it is offered for download once the user accepts, never shipped in a default bundle. `trainer/recipes` reads the `train.txt` of the `ai`, `literature`, `music`, `politics` and `science` folders under `ner_data` at that commit, recorded by size and SHA-256 (`crossner::DOMAINS`); the `conll2003` folder, Reuters text with no licence stated, is not read. Nothing is checked in, and a model trained on it carries `crossner::ATTRIBUTION` | here, 2026-12-24 |
| [Re-DocRED](https://github.com/tonytan48/Re-DocRED) | document-level relations (`HEAD_RELATION_CLASSIFIER`) | CC BY-SA 4.0 (the repository's `LICENSE` at commit `ccfb54f5ddf5836027c87badda10f6dfc56efaac` is MIT; the documents are Wikipedia lead sections, as DocRED's) | share-alike | taken as CC BY-SA 4.0, the licence of its Wikipedia text, as MultiCoNER: a head trained on it is offered for download once the user accepts, never shipped in a default bundle. `trainer/recipes` reads the three `*_revised.json` split files under `data` and `LICENSE` at that commit, recorded by size and SHA-256 (`redocred::TRAIN`, `DEV`, `TEST`, `LICENSE`); nothing is checked in, and a model trained on it carries `redocred::ATTRIBUTION`. Labels are Wikidata property ids | here, 2026-10-31 |
| [DocRED](https://github.com/thunlp/DocRED) | document-level relations | none stated for the data | refused | the repository (commit `64622e60`) links its data on Google Drive with no licence there; Re-DocRED, under a stated licence, takes its place | here, 2026-10-31 |
| [FewRel](https://github.com/thunlp/FewRel) | few-shot relations | MIT (commit `278a2315`), Wikipedia text | share-alike | its splits are few-shot episodes, not a supervised relation set, so no recipe reads it; `val_nyt` is New York Times text from the LDC corpus and is refused | here, 2026-10-31 |
| [CrossRE](https://github.com/mainlp/CrossRE) | relations, six domains | GPL-3.0 (commit `a58885fa`) | refused | GPL annotations, and its news domain is CoNLL-2003 Reuters text | here, 2026-10-31 |
| [BioRED](https://ftp.ncbi.nlm.nih.gov/pub/lu/BioRED/) | biomedical relations | public-domain notice on the annotations (NCBI README); PubMed abstracts under their publishers' copyright | local-only | the text is not covered by the annotations' notice | here, 2026-10-31 |
| [SemEval-2010 Task 8](https://huggingface.co/datasets/SemEvalWorkshop/sem_eval_2010_task_8) | sentence relations | none found | refused | no licence on the dataset card (revision `d5832590`) or the task pages | here, 2026-10-31 |
| [TACRED](https://catalog.ldc.upenn.edu/LDC2018T24) | sentence relations | LDC | refused | an LDC user agreement | here, 2026-10-31 |
| [Caselaw Access Project](https://case.law/terms/) bulk case JSON and metadata | legal document readers and vocabulary | CC0-1.0 | permissive, default | Harvard requests attribution to Harvard University and the Caselaw Access Project under its community norms; the small reader fixture keeps that attribution and does not redistribute a bulk corpus | here, 2026-10-29 |
| [Bouvier's Law Dictionary, 1856 edition](https://constitution.org/1-Constitution/bouv/bouvier.htm) | legal dictionary reader and vocabulary | public domain in the United States | permissive, default | the 1856 text is public domain; small Constitution Society-format fixtures credit John Bouvier and the source transcription, with no third-party scripts or advertising markup copied | here, 2026-10-29 |
| [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) | language detection | ODC-By 1.0 | permissive | also subject to Common Crawl's terms of use; read by the web language detector recipe on GitHub's runners, as Hugging Face could not be reached from the machine it was written on; the windows trained on are listed by document id in `training-documents.txt` | here |
| [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb) | language detection (English) | ODC-By 1.0 | permissive | as FineWeb-2's row | here |
| [Tatoeba](https://tatoeba.org/en/downloads) | language detection | CC BY 2.0 FR | permissive | by default; a sentence is CC BY 2.0 FR, CC0 1.0 or has no licence (tatoeba2 at commit 0fbb4506: `docs/database/tables/sentences.sql`, `src/Lib/Licenses.php`). `sentences_detailed.csv` holds the sentences with a licence and `sentences_CC0.csv` the CC0 1.0 ones, so each sentence's licence is read from the two, which relies on Tatoeba having exactly these two sentence licences (recording a run re-checks it); the language detector recipe (`analysis/train-recipes`) keeps the CC BY 2.0 FR ones only and leaves out the CC0 ones. CC BY 2.0 FR asks for the authors to be credited, and Tatoeba's terms accept the addresses of the sentences used: the model ships with `training-sentences.txt`, the ids of the sentences it was trained on, each at `https://tatoeba.org/sentences/show/<id>`. The zoo names the licence `LicenseRef-CC-BY-2.0-FR` (SPDX has no identifier for it). The export of 2026-10-10 was read on GitHub's runners (downloads.tatoeba.org refused the machine the recipe was written on); on 2026-10-15 the three tatoeba2 files had not changed since 2025-10-28 at the latest, so the export was written with the two sentence licences. It is kept unchanged as release `data-tatoeba-2026-10-10` of this repository, as Tatoeba replaces its export each week | here, the licence rules; the export of 2026-10-10 (`analysis/train-recipes` README, "Full run") |
| [WNUT-17](https://noisy-text.github.io/2017/emerging-rare-entities.html) | NER | CC BY 4.0 | permissive | the README at `leondz/emerging_entities_17` commit `e52a2d2a71ac1a051ca2d532eef28653c5c02603` states "This data is distributed under the CC-BY 4.0 license"; text from Twitter, Reddit, YouTube and Stack Overflow. Evaluation gold and default-tier native NER training; retain publisher attribution with trained heads. The trainer recipe pins the publisher single-label emerging.test.annotated, with the original train/dev splits (trainer/recipes/wnut17.md). Corpus text is fetched into caller storage, never committed or shipped. Existing peer records retain their own recorded test-file digests | here, 2026-10-28 |
| [LitBank](https://github.com/dbamman/litbank) | NER, coreference | CC BY 4.0 | permissive | the README at commit `3e50db0ffc033d7ccbb94f4d88f6b99210328ed8` carries the CC BY 4.0 badge and states LitBank is licensed under CC BY 4.0; texts are public-domain works from Project Gutenberg. The 100 `coref/conll` files train the default-tier coreference head `turbo-en-litbank-modernbert-base-coref-2` (`KIND_HEAD`, `COMPONENT_COREFERENCE_RESOLVER`, `CLASS_PERMISSIVE`, since retrained), which carries the LitBank attribution | here, 2026-10-28; head listed 2026-11-01 |
| [Nemotron-PII](https://huggingface.co/datasets/nvidia/Nemotron-PII) (`nvidia/Nemotron-PII` at revision `b70ffaf5ff39e079776134c5bf4381f00a9fd1ed`) | PII token classification (`HEAD_TOKEN_TAGGER`) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/legalcode) | permissive, default | synthetic data generated by NVIDIA Corporation with NVIDIA NeMo Data Designer grounded on Nemotron-Personas (CC BY 4.0), covering 55 PII and PHI span types across 100,000 train and 100,000 test records (`us` and `intl` locales); default tier from 2026-11-06, covering this dataset at this revision. Credit NVIDIA Corporation: Amy Steier, Andre Manoel, Alexa Haushalter and Maarten Van Segbroeck, "Nemotron-PII: Synthesized Data for Privacy-Preserving AI", NVIDIA, 2025. `trainer/recipes` pins `README.md` (4,969 bytes, SHA-256 `18c6215fb72c66e5c9fc833130f589e407cae906760f8977409deba0f1f5af4e`), `data/train-00000-of-00001.parquet` (156,334,329 bytes, SHA-256 `9cb1a88c339ab84ddbc35ccdde4f6bb713300f5585881f9e02b8db1e0dfdbece`) and `data/test-00000-of-00001.parquet` (150,968,398 bytes, SHA-256 `1a4b0512ecb5370f0992d29d0f9c07351e6de13f0d7ea33bb18cecb984780247`); corpus files are read from caller storage, never committed or shipped. The splits train the default-tier PII head `turbo-en-nemotron-pii-modernbert-base-1` (`KIND_HEAD`, `COMPONENT_PII_DETECTOR`, `CLASS_PERMISSIVE`), which retains `nemotron_pii::ATTRIBUTION` | here, 2026-11-10; head listed 2026-11-11 |
| Other UD treebanks (the plan counts 280 of 359 in UD 2.18; not recounted here), including English EWT, German GSD and HDT, French GSD, Dutch Alpino | sentence, token, POS, lemma | CC BY-SA (3.0 or 4.0) | share-alike | check each treebank's README at the release used | plan; the ones above here |
| [UniMorph](https://unimorph.github.io/) | lemmas | mostly CC BY-SA 3.0, some LGPL-LR | share-alike | check per language | plan |
| [Few-NERD](https://github.com/thunlp/Few-NERD) | NER, 66 fine types | CC BY-SA 4.0 (the publisher README at commit `fe45e008d62981e14bd2d41bceca21c0025f02da`; repository code Apache-2.0) | share-alike | a head trained on it is offered for download once the user accepts, never shipped in a default bundle. The publisher download links no longer answer (thunlp/Few-NERD issues 47 to 49), so `trainer/recipes` reads the supervised train file of the Hugging Face mirror [`DFKI-SLT/few-nerd`](https://huggingface.co/datasets/DFKI-SLT/few-nerd) at revision `205f3e9c9f3577ea2561d43f2f62dc249ab92d5b` (licence tag cc-by-sa-4.0), recorded by size and SHA-256 (`fewnerd::TRAIN`); nothing is checked in, and a model trained on it carries `fewnerd::ATTRIBUTION` | here, 2026-12-24 |
| [Universal NER](https://www.universalner.org/) | NER | CC BY-SA 4.0 | share-alike | except its Tagalog-Ugnayan subset, which is non-commercial (local-only) | plan |
| [DaNE](https://github.com/alexandrainst/danlp) | Danish NER | CC BY-SA 4.0 | share-alike | | plan |
| [Wikipedia](https://dumps.wikimedia.org/) | language detection | CC BY-SA 4.0 | share-alike | | plan |
| [DBpedia-14](https://huggingface.co/datasets/fancyzhx/dbpedia_14) | document categorizer | CC BY-SA 3.0 and GFDL | share-alike | | plan |
| [SNLI](https://huggingface.co/datasets/stanfordnlp/snli) | natural language inference | CC BY-SA 4.0 | share-alike | training data of `cross-encoder/nli-MiniLM2-L6-H768` | here |
| [MultiNLI](https://huggingface.co/datasets/nyu-mll/multi_nli) | natural language inference | CC BY-SA 3.0 (majority of OANC genres; remaining genres OANC, public domain, or CC BY) | share-alike | training data of `cross-encoder/nli-MiniLM2-L6-H768` | here |
| [SymSpell benchmark queries](https://github.com/wolfgarbe/SymSpell/blob/c239062ae02961df18ab7da1671d01b4388204e0/SymSpell.Benchmark/test_data/noisy_query_en_1000.txt) | spelling correction evaluation | MIT | permissive | `symspell-noisy-query-en-1000` in the zoo index: 1,000 generated misspellings with the word meant (15,935 bytes, SHA-256 `d634d552d174ab34e32ecfb614a122873c75629083ab520b66f32d114ff2ecfe`), fetched at test time for the accuracy record in docs/normalizers.md; it is not in the repository | here, 2026-10-26 |
| [codespell dictionary.txt](https://github.com/codespell-project/codespell/blob/f185580744421e1d44e30ce795bc27f9f0ad5584/codespell_lib/data/dictionary.txt) | spelling correction evaluation | CC BY-SA 3.0 (derivative of English Wikipedia; codespell's code is GPL-2.0 and is not used) | share-alike | `codespell-dictionary-en` in the zoo index: human misspellings with their corrections (1,499,549 bytes, SHA-256 `4a37bed1c51be41af3f52042a6b8e6cfcbe462c9d81242ee46cb55b26a68a8f5`), fetched only after the user accepts CC BY-SA 3.0, for the accuracy record in docs/normalizers.md; it is not in the repository | here, 2026-10-26 |
| [Google Books Ngram data](https://storage.googleapis.com/books/ngrams/books/datasetsv2.html) | word frequencies | CC BY 3.0 | permissive | one of the two sources the SymSpell unigram list above was compiled from (intersected with SCOWL), and the inferred, unconfirmed source of its bigram list; the data itself is not fetched or used here, only named as what the lists derive from | here, 2026-10-24 |
| [SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/) | extractive QA | CC BY-SA 4.0 | share-alike | the dev set `dev-v2.0.json` (4,370,528 bytes, SHA-256 `80a5225e94905956a6446d296ca1093975c4d3b3260f1d6c8f68bc2ab77182d8`) is used for evaluation only (docs/extractive-qa.md); it is not in the repository | here, 2026-10-23 |
| [MS MARCO](https://microsoft.github.io/msmarco/) | passage retrieval training | Microsoft's terms: non-commercial research only, free of charge without extending any license or other intellectual property rights (named `LicenseRef-RestrictedPublic` in the zoo) | local-only | training data of `opensearch-project/opensearch-neural-sparse-encoding-v1` and `colbert-ir/colbertv2.0` above; the dataset itself is not fetched or used here, only named as what puts those checkpoints in their class | here, 2026-10-24 |
| [UD_English-GUM r2.18](https://github.com/UniversalDependencies/UD_English-GUM/blob/r2.18/README.md) | English UD treebank audit | CC BY-NC-SA 4.0 | local-only | 14,353 sentences, 256,739 words (`train` 200,223, `dev` 28,119, `test` 28,397), commit `b58e74bc` (also checked at r2.16); genre `academic blog email fiction government legal news nonfiction social spoken web wiki`; `Includes text: yes`; README states `License: CC BY-NC-SA 4.0` (wikiHow and fiction texts are CC BY-NC-SA 4.0) | here, 2026-10-31 |
| [UD_English-GENTLE r2.18](https://github.com/UniversalDependencies/UD_English-GENTLE/blob/r2.18/README.md) | English UD treebank audit | CC BY-NC-SA 4.0 | local-only | 1,334 sentences, 17,799 words (`test` only), commit `93a5069d`; genre `academic grammar-examples legal medical nonfiction poetry social spoken`; `Includes text: yes`; README states `License: CC BY-NC-SA 4.0` | here, 2026-10-31 |
| [UD_English-LinES r2.18](https://github.com/UniversalDependencies/UD_English-LinES/blob/r2.18/README.txt) | English UD treebank audit | CC BY-NC-SA 4.0 | local-only | 5,696 sentences, 106,307 words (`train` 64,684, `dev` 21,639, `test` 19,984), commit `07a998d3` (also checked at r2.16); genre `fiction nonfiction spoken`; `Includes text: yes`, `Features: not available`; README states `License: CC BY-NC-SA 4.0` | here, 2026-10-31 |
| [UD_English-ParTUT r2.18](https://github.com/UniversalDependencies/UD_English-ParTUT/blob/r2.18/README.md) | English UD treebank audit | CC BY-NC-SA 4.0 | local-only | 2,090 sentences, 49,478 words (`train` 43,359, `dev` 2,716, `test` 3,403), commit `9cb91499`; genre `legal news wiki`; `Includes text: yes`; README states `License: CC BY-NC-SA 4.0` | here, 2026-10-31 |
| [UD_English-PCEDT](https://github.com/UniversalDependencies/UD_English-PCEDT/blob/6de15a76/README.md) | English UD treebank audit | CC BY-NC-SA 3.0 | local-only | unreleased repository (`dev` commit `6de15a76`, no release tag or CoNLL-U splits); genre `nonfiction news reviews`; `Includes text: no` (LDC Penn Treebank WSJ text); README states `License: CC BY-NC-SA 3.0` | here, 2026-10-31 |
| [UD_Swedish-LinES r2.16](https://github.com/UniversalDependencies/UD_Swedish-LinES/blob/r2.16/README.txt) | | CC BY-NC-SA 4.0 | local-only | non-commercial | here |
| [UD_Italian-ISDT r2.16](https://github.com/UniversalDependencies/UD_Italian-ISDT/blob/r2.16/README.md) | | CC BY-NC-SA 3.0 | local-only | non-commercial | here |
| [UD_Italian-ParTUT r2.16](https://github.com/UniversalDependencies/UD_Italian-ParTUT/blob/r2.16/README.md) | | CC BY-NC-SA 4.0 | local-only | non-commercial | here |
| [UD_Czech-PDT r2.16](https://github.com/UniversalDependencies/UD_Czech-PDT/blob/r2.16/README.md) | | CC BY-NC-SA 4.0 | local-only | non-commercial (the plan counts about 62 non-commercial UD treebanks; not recounted here) | here |
| [UD_English-GUMReddit r2.18](https://github.com/UniversalDependencies/UD_English-GUMReddit/blob/r2.18/README.md) | English UD treebank audit | CC BY 4.0 annotations | refused | 895 sentences, 16,364 words (`train` 12,751, `dev` 1,755, `test` 1,858), commit `cec04ae9` (also checked at r2.16); genre `blog social`; README states `License: CC BY 4.0` and `Includes text: no` (`LICENSE.txt`: "Annotations are licensed under the Creative Commons License Attribution 4.0 International... For the underlying texts from Reddit, see the documentation on the main GUM website"): every `FORM` and `LEMMA` in the distributed CoNLL-U files is `_`, and the text is rebuilt from Reddit under Reddit's platform terms | here, 2026-10-31 |
| [UD_Portuguese-DANTEStocks r2.16](https://github.com/UniversalDependencies/UD_Portuguese-DANTEStocks/blob/r2.16/README.md) | | CC BY 4.0 | refused | its text is tweets (the README: "a collection of Brazilian Portuguese tweets"), and the policy refuses platform-terms data, as it does MASC's Twitter genre, so no recipe trains on it | here |
| [CoNLL-2003](https://www.clips.uantwerpen.be/conll2003/ner/) | NER | Reuters RCV1, research only | bring your own data (2026-10-28) | the reader and parity test are ours; the user obtains the text under Reuters' agreement; never committed, bundled or trained into a shipped model; evaluation numbers recorded, files not kept | plan |
| [OntoNotes 5.0](https://catalog.ldc.upenn.edu/LDC2013T19) | NER | LDC, non-commercial | refused | not a CC licence: an LDC user agreement, outside the 2026-10-14 decision on non-commercial data | plan |
| [MultiNERD](https://github.com/Babelscape/multinerd) | NER | CC BY-NC-SA 4.0 | local-only | non-commercial | plan |
| [WikiNEuRal](https://github.com/Babelscape/wikineural) | NER | CC BY-NC-SA 4.0 | local-only | non-commercial | plan |
| [CoNLL-2002](https://www.clips.uantwerpen.be/conll2002/ner/) | NER | none stated | refused | no licence | plan |
| [NorNE](https://github.com/ltgoslo/norne) | NER | annotations CC0, text restricted | refused | | plan |
| [OpenLID, GlotLID corpora](https://github.com/cisnlp/GlotLID) | language detection | mixed, parts non-commercial | refused | as a whole | plan |
| [FLORES+](https://huggingface.co/datasets/openlanguagedata/flores_plus) | language detection | CC BY-SA 4.0 on its card (checked 2026-10-28); download is gated on accepting the dataset terms | refused for training; evaluation only, never a default download | evaluation runs may use the devtest split at revision `1147e2dc59f37fbb5c22fd8478770de02cd399f9` after the terms are accepted on the downloader's own account; numbers recorded, files not kept, nothing of it committed or shipped | here |
| [Leipzig corpora](https://wortschatz.uni-leipzig.de/en/download) | language detection | conflicting (CC BY or CC BY-NC) | refused | stays refused as unconfirmed terms (`LicenseRef-Unconfirmed`) until the terms are confirmed; confirmed as CC BY it would be permissive, as CC BY-NC local-only | plan |
| [AG News](http://groups.di.unipi.it/~gulli/AG_corpus_of_news_articles.html) | document categorizer | non-commercial | refused | not a CC licence: the host's own non-commercial terms, outside the 2026-10-14 decision on non-commercial data | plan |
| [20 Newsgroups](http://qwone.com/~jason/20Newsgroups/) | document categorizer | none stated | refused | no licence | plan |
| [Europarl](https://www.statmt.org/europarl/) | | none stated; its makers know of no restrictions | refused | no licence, unless decided otherwise | plan |
| Project Gutenberg eBooks [1342](https://www.gutenberg.org/ebooks/1342) (Jane Austen, *Pride and Prejudice*, with George Saintsbury's 1894 preface), [11](https://www.gutenberg.org/ebooks/11) (Lewis Carroll, *Alice's Adventures in Wonderland*) and [5](https://www.gutenberg.org/ebooks/5) (*The United States Constitution*) | workbench sample texts, compiled into the demo binary and a `turbo-kserve` built with the `workbench` feature, its default (`turbo-web/build.rs`) | public domain in the USA, as each eBook page states; the Project Gutenberg License is kept in each file | permissive | each file keeps Project Gutenberg's header and its full licence at the end, which the Project Gutenberg trademark terms require of a copy that keeps the Project Gutenberg name; the authors died in 1817, 1898 and, for the preface, 1933. The files are the editions their headers date, most recently updated 2024-10-29, 2025-06-26 and 2021-01-01; gutenberg.org has since revised two of them and its boilerplate, so the committed bytes are pinned here: `demo/static/samples/texts/pride_and_prejudice.txt` 757,484 bytes, SHA-256 `e9cb034b4c90d599e4002a41135f458fab7bf863bc9174efb0ac0633ec317179`; `demo/static/samples/texts/alice_in_wonderland.txt` 170,569 bytes, SHA-256 `00dafdb54ac444486a35709d3fa4a5377007be8dfd752e21b14c34451c7adefa`; `demo/static/samples/texts/constitution.txt` 47,513 bytes, SHA-256 `06e4a12e6e71ab93e45fd190f3082155df95473e8ca047c3521a238af47c496c` | here, 2026-12-08 |
| Workbench sample sentence | workbench sample text, compiled into the same two binaries | Apache-2.0 | permissive | existing TurboEmbed relation example, reused by the workbench: `demo/static/samples/texts/company.txt` 65 bytes, SHA-256 `f7438436254b68be4e66eefc05dd46b415a5eadaced2bacfe9134db74dd23315` | here, 2026-12-08 |
| Workbench sample page | workbench sample text, compiled into the same two binaries | Apache-2.0 | permissive | written for the manual's lesson on document structure: the route, the wager and the luggage of Jules Verne's *Around the World in Eighty Days* as a short Markdown page, in sentences of its own with a few words of the public-domain English translation: `demo/static/samples/texts/around_the_world.md` 646 bytes, SHA-256 `cde012bc8f8420119e382bc83cd891c5e37b07d99a40f98cb0d64604ce24c443` | here, 2026-12-24 |
| Wikinews, ["Australia announces levy bill to offset cost of Queensland floods"](https://en.wikinews.org/wiki/Australia_announces_levy_bill_to_offset_cost_of_Queensland_floods), 27 January 2011 | workbench sample text for one lesson of the manual, compiled into the same two binaries | [CC BY 2.5](https://creativecommons.org/licenses/by/2.5/), as the page states for the text of the article | permissive | the body of the article, from its date line to its last sentence, without the "Sources" section, the picture and the page's notices. Its words are unchanged; blank lines separate the paragraphs. Read on page 240875 at [revision 4813783](https://en.wikinews.org/w/index.php?oldid=4813783) of 18 December 2024. Credit: "Australia announces levy bill to offset cost of Queensland floods", Wikinews, 27 January 2011, CC BY 2.5; what shows the text names these and links both. `demo/static/samples/texts/flood_levy.txt` 2,237 bytes, SHA-256 `d23cceee68fbb497f144afb5dc5138d9e1d6be277b6e407429e84194fc1489fc` | here, 2026-12-25 |

## Complex sentiment licence audit

Checked on 2026-10-22 for the polarity, pragmatics, incivility,
aspect, emotion, and boundary-signal stack. This
section replaces the earlier blanket description of these candidates as
unverified. Approval applies to the named release and material, not to
every dataset from its publisher or every model with the same task.
No external dataset or checkpoint is added by this audit.

### Approved material and attribution

| Material and provenance | Licence | Project disposition and obligations |
|---|---|---|
| [Civil Comments / Jigsaw Unintended Bias in Toxicity Classification (2019)](https://www.tensorflow.org/datasets/catalog/civil_comments), comments from Civil Comments and crowd-labelled toxicity/identity annotations | CC0-1.0, including the underlying comment text according to the publisher's dataset catalogue | `CLASS_PERMISSIVE`: listed in the zoo as `civil-comments` (`KIND_DATASET`, `FORMAT_PARQUET`) from Google's [`google/civil_comments`](https://huggingface.co/datasets/google/civil_comments/tree/f2970eb3a55777454c94069077cc8d9b5866312d) repository at revision `f2970eb3a55777454c94069077cc8d9b5866312d` (`README.md`, `train-00000-of-00002.parquet`, `train-00001-of-00002.parquet`, `validation-00000-of-00001.parquet`, and `test-00000-of-00001.parquet`; checked on 2026-10-25). May train redistributable models and be included in bundles. Record the release, source and digest even though CC0 requires no attribution. This approval does not cover the 2018 Wikipedia challenge or the multilingual challenge. |
| Civil Comments WILDS subset, `all_data_with_identities.csv` with parent and identity annotations | CC0-1.0 per the [pinned mirror dataset card](https://huggingface.co/datasets/shlomihod/civil-comments-wilds/blob/3fbfeca80bad0f3aec37e72fa07eff222b6e752f/README.md) | `civil-comments-wilds`, `KIND_DATASET`, `FORMAT_CSV`, revision `3fbfeca80bad0f3aec37e72fa07eff222b6e752f`. CSV size 272,542,670 bytes, SHA-256 `403e638c83a225d738a937ff98b61fd0631e30f710d57928c7766d413526b77f`; size, SHA-256 and SHA-512 verified from the downloaded file. This is the source used by the two default-tier `ModernBERT-base` Civil Comments heads (`CLASS_PERMISSIVE`) and the four legacy `all-MiniLM-L6-v2` / `bge-small-en-v1.5` Civil Comments heads (`CLASS_PERMISSIVE` by the decision of 2026-12-24, below), separate from Google Parquet. |
| [GoEmotions](https://github.com/google-research/google-research/tree/7de3624754e2b0f2f505ae496db3ba194bb40be9/goemotions), Google's released Reddit comments with 27 emotion labels plus neutral | **CC-BY-4.0 for data**, Apache-2.0 for source code: the [root README](https://github.com/google-research/google-research/blob/7de3624754e2b0f2f505ae496db3ba194bb40be9/README.md) states the distinction | `CLASS_PERMISSIVE` for this published dataset under the complex sentiment audit approval: listed in the zoo at revision `7de3624754e2b0f2f505ae496db3ba194bb40be9` as `goemotions` (`KIND_DATASET`, `FORMAT_TSV`, the filtered train/dev/test split `train.tsv`, `dev.tsv`, and `test.tsv` with `README.md`, `emotions.txt`, `ekman_mapping.json`, and `sentiment_mapping.json`) and `goemotions-raw` (`KIND_DATASET`, `FORMAT_CSV`, the raw rater annotations `goemotions_1.csv`, `goemotions_2.csv`, and `goemotions_3.csv` at `storage.googleapis.com/gresearch/goemotions/data/full_dataset/`; checked on 2026-10-25). Used to train the default-tier `turbo-en-goemotions-modernbert-base-head-1` (`CLASS_PERMISSIVE`) and the legacy `all-MiniLM-L6-v2` / `bge-small-en-v1.5` emotion heads (`CLASS_PERMISSIVE` by the decision of 2026-12-24, below). Preserve Google Research/Demszky et al. attribution, source and licence links, and describe changes. Record whether raw annotations or the filtered train/dev/test split was used. This does not approve new Reddit collection or unrelated Reddit datasets. |
| [Jigsaw sentence templates ("bias madlibs")](https://github.com/conversationai/unintended-ml-bias-analysis/tree/1244018d92bed14bd0a2b0197292add67dbac97f), `sentence_templates/en_sentence_templates.csv` and the identity terms of `archive/unintended_ml_bias/new_madlibber/input_data/en/en-us/words.csv`, synthetic sentences built from templates | **CC-BY-4.0 for data**, Apache-2.0 for code: the [README at that commit](https://github.com/conversationai/unintended-ml-bias-analysis/blob/1244018d92bed14bd0a2b0197292add67dbac97f/README.md) states both | `CLASS_PERMISSIVE`: evaluation only for the incivility bias metrics; the files are not in the repository. Credit Jigsaw / Conversation AI with the source link, as `docs/sentiment.md` does where it reports numbers. |
| [Toxic Spans](https://github.com/ipavlopoulos/toxic_spans/tree/beaf170538df8275c3447b2e26070f2f82e55272) (Pavlopoulos et al., SemEval-2021 Task 5 / ACL 2022), `ACL2022/data/toxic_spans.csv` and `data/comments.csv`, `data/annotations.csv`, `data/spans.csv` over Civil Comments posts | **CC0-1.0**: [`LICENSE` at `beaf170538df8275c3447b2e26070f2f82e55272`](https://github.com/ipavlopoulos/toxic_spans/blob/beaf170538df8275c3447b2e26070f2f82e55272/LICENSE) dedicates the dataset and character-span annotations to the public domain, over CC0-1.0 Civil Comments text | `CLASS_PERMISSIVE`: listed in the zoo as `toxic-spans` (`KIND_DATASET`, `FORMAT_CSV`) at revision `beaf170538df8275c3447b2e26070f2f82e55272` (`LICENSE`, `README.md`, `ACL2022/data/toxic_spans.csv`, `data/comments.csv`, `data/spans.csv`, and `data/annotations.csv`; checked on 2026-10-26). Record the commit (`beaf170538df8275c3447b2e26070f2f82e55272`), file SHA-256 digests, and citation in `docs/sentiment.md`. |
| Project-authored English incivility vocabulary and phrase rules in `analysis/doccat/src/sentiment/incivility/tables.rs` and `analysis/doccat/src/sentiment/incivility/vocabulary.rs` | Apache-2.0, repository licence | `CLASS_PERMISSIVE`: already in-tree; retain repository notices. The six-label taxonomy is a design reference, not permission to copy an external incivility corpus. |
| Project-authored aspect seeds and rules in `analysis/doccat/src/sentiment/aspect/tables/`, and pragmatics cues in `analysis/doccat/src/sentiment/pragmatics/tables.rs` | Apache-2.0, repository licence | `CLASS_PERMISSIVE`: may be compiled and shipped, including project-authored regression fixtures. There is no separate reporting lexicon in the current sentiment tree; a future one needs its own provenance entry. Imported VADER scores retain their separate MIT provenance. |
| VADER vocabulary in `analysis/doccat/src/sentiment/vader_lexicon.txt`, C. J. Hutto; OpenNLP emoji annotations used by the fallback | MIT for VADER; Apache-2.0 for OpenNLP annotations | `CLASS_PERMISSIVE`: already used; retain the VADER copyright and MIT text in `NOTICE`, plus OpenNLP notices. See [sentiment's lexicon description](sentiment.md). |
| MASC 3.0.0 polarity annotations, including the MPQA annotation layer on MASC text | CC-BY-3.0-US under the MASC release policy above | Existing MASC approval and Twitter-genre exclusion remain in force. An annotation layer called MPQA in MASC does not grant rights to the separate MPQA Opinion Corpus below. The aspect and polarity heads use linked target, attitude, and direct-subjective annotations on 71 documents to train and evaluate the default-tier `turbo-en-masc-3.0.0-modernbert-base-polarity-head-1` (`CLASS_PERMISSIVE`) and `ClassifierHead` aspect-polarity head on `answerdotai/ModernBERT-base` alongside the legacy `turbo-en-masc-3.0.0-aspect-sentiment-1` (`CLASS_PERMISSIVE` by the decision of 2026-12-24, below); retain MASC and MPQA attribution with the head. |
| [Conversational Sarcasm Corpus (CSC)](https://github.com/CoPsyN/CSC), response texts and evaluator sarcasm ratings by Hyewon Jang, Bettina Braun, and Diego Frassinelli | MIT at commit `f11c92b8d54686f64cf1d92766cef07201efb986` | `CLASS_PERMISSIVE`: listed as `csc-conversational-sarcasm-2024` with `data_full.csv` and `LICENSE` pinned by size and both digests. Preserve the MIT notice and cite the authors. Its evaluation aggregates evaluator ratings per response and splits by scenario group; it does not use demographic columns. No head trained on it is registered. |

### Conditional and excluded datasets

A repository's code licence or a dataset-hosting site's label is not
sufficient evidence of rights in third-party text. A CC-BY-4.0 subset
can be approved when its exact text and annotations are covered by that
grant and no conflicting source terms apply. No TweetEval subset has
passed that check in this audit.

| Candidate | Source evidence and remaining limits | Project disposition |
|---|---|---|
| TweetEval sentiment (SemEval-2017 Task 4), emotion (2018 Task 1), emoji (2018 Task 2), irony (2018 Task 3), hate (2019 Hateval), offensive (2019 OffensEval), stance (2016 Task 6) | [Publisher README at 4fbd22cd](https://github.com/cardiffnlp/tweeteval/blob/4fbd22cd78421f05b1ecdb4fc5725bc7a7bd8f66/README.md) identifies the seven sources and explicitly defers to each original task's and Twitter's terms. Its release statement is not an unconditional CC-BY-4.0 grant over all tweet text. | No shipped text, goldens, lexicons mined from it, or trained bundles. `CLASS_REFUSED` while source permissions remain unconfirmed. A later approved subset must name its task, split, release and text/label grants separately. |
| SemEval-2014 Task 4 restaurant/laptop ABSA | The [organisers' data page](https://alt.qcri.org/semeval2014/task4/index.php?id=data-and-tools) describes collection under fair use and data-provider terms; it does not grant commercial redistribution. | Local evaluation only, as this audit classes it, with a lawfully obtained copy and its applicable terms. No redistribution, bundle training or zoo entry. The zoo retains `CLASS_REFUSED` for research-only terms. |
| SemEval-2015/2016 ABSA and ASTE derivatives | [2015 task](https://alt.qcri.org/semeval2015/task12/) and [2016 task](https://alt.qcri.org/semeval2016/task5/). No complete commercial text/annotation grant verified here. Reformatting ABSA into triplets does not supply missing source rights. | Refused for shipped material; local evaluation only after the exact release's terms are checked. A derivative repository's MIT code licence alone cannot clear the underlying reviews. |
| MPQA Opinion Corpus, separate from MASC | [Publisher corpus page](https://mpqa.cs.pitt.edu/corpora/mpqa_corpus/). Treated as research/evaluation-only by the complex sentiment audit; the publisher endpoint could not be reached during this audit, so its full agreement was not independently re-read. | No shipped text, derived lexicon or checkpoint. Local evaluation requires the user's lawful copy and the corpus agreement; no zoo download approval. Do not substitute the licence of an MPQA processing library or assume it also covers separate MPQA lexicons. |
| Jigsaw Toxic Comment Classification (2018 Wikipedia) and Multilingual Toxic Comment Classification (2020) | [2018 source](https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge/data), [2020 source](https://www.kaggle.com/c/jigsaw-multilingual-toxic-comment-classification/data). Different text sources and translated inputs from the CC0 Civil Comments release; full release-specific permissions not verified. | `CLASS_REFUSED` pending those terms. Civil Comments approval does not clear a mixed training set. |
| SST / SST-2 | [Stanford publisher](https://nlp.stanford.edu/sentiment/); endpoint unavailable during this audit, so no dataset grant verified. | `LicenseRef-Unconfirmed`, refused. Neither a GLUE wrapper nor a permissive fine-tuned model card proves the source review text's licence. |
| IMDB / Large Movie Review Dataset | [Stanford publisher](https://ai.stanford.edu/~amaas/data/sentiment/); endpoint unavailable, no text grant verified. | Remains unapproved for distribution and automated download. The restricted-public mechanism below is conditional on reading and accepting the original terms. |
| Sentiment140 and other SemEval Twitter sentiment releases | [Sentiment140 publisher](http://help.sentiment140.com/for-students/), plus each task's release terms; no unconditional commercial text grant verified here. | No redistribution or trained bundle. Do not treat access to tweet IDs as permission to redistribute rehydrated text. |
| iSarcasm and SARC | iSarcasm's [original repository](https://github.com/silviu-oprea/iSarcasm) is unavailable. [SARC's repository](https://github.com/NLPrinceton/SARC) carries MIT for its software; that does not establish a licence for its separately hosted Reddit corpus. | `LicenseRef-Unconfirmed`, refused for shipped data and trained bundles; local use requires checking the corpus-specific terms. |
| Social Bias Frames / SBIC | [Publisher page](https://maartensap.com/social-bias-frames/) describes social-media posts with structured annotations, but supplies no complete commercial text grant on the page checked. | Refused pending the exact release and source-text terms; no automatic download or bundle inclusion. |
| Emoji Sentiment Ranking | CC-BY-SA-4.0, as recorded in [sentiment's lexicon description](sentiment.md) | `CLASS_SHARE_ALIKE`: not included in the compiled lexicon. Any separate download follows the zoo's acceptance policy. |

The unavailable or incomplete sources above are recorded as unresolved
permissions, not asserted to be non-commercial licences. They stay
excluded without blocking the approved Civil Comments, GoEmotions and
in-tree rule work. Local evaluation eligibility never overrides an
upstream prohibition or supplies a missing licence.

### Checkpoints and hosted services

| Candidate | Code, weights and training provenance | Bundle decision |
|---|---|---|
| Detoxify `original`, `unbiased`, `multilingual`; `unitary/toxic-bert`, `unitary/unbiased-toxic-roberta` | [Detoxify at 9dcc0edf](https://github.com/unitaryai/detoxify/tree/9dcc0edf0f4f1a1d4c6320fa5c1e696064c356d5) has Apache-2.0 code. The [toxic-bert](https://huggingface.co/unitary/toxic-bert/blob/main/README.md) and [unbiased-toxic-roberta](https://huggingface.co/unitary/unbiased-toxic-roberta/blob/main/README.md) cards declare Apache-2.0. They are not blanket non-commercial models. The repository documents Wikipedia, Civil Comments and translated training inputs; its updated `unbiased` model uses both first challenges. Hugging Face exports and library release weights are not interchangeable versions. | No approved redistributable checkpoint in this audit: pin the exact weights, base model and complete training lineage first. Unconfirmed mixed-source rights remain refused; any established restricted or non-commercial lineage stays local-only under project policy. A newly trained head using only approved Civil Comments and an approved backbone can be assessed separately. |
| `lvwerra/distilbert-imdb` | [Model card](https://huggingface.co/lvwerra/distilbert-imdb/blob/main/README.md) declares Apache-2.0; fine-tuning uses IMDB, whose source permissions remain unresolved above. | Not shippable under the project's most-restrictive-input rule. No new zoo entry or download approval. |
| Other SST, TweetEval, ABSA, emotion or toxicity fine-tunes | Each needs its own revision, weight licence, base-model licence and training-data inventory. A task name, permissive inference library or inherited card tag is insufficient. | Unlisted checkpoints remain refused until audited; this section does not approve every public sentiment model. |
| Perspective API | [Publisher](https://www.perspectiveapi.com/) offers a hosted service, not a redistributable checkpoint. API access is governed by its service terms; no weight-distribution grant was verified. | No weights or API credentials in bundles. Any authorised service evaluation must follow the API terms and source-text permissions; service access is not training-data or checkpoint approval. |

### Release gate

Only `CLASS_PERMISSIVE` material whose text, annotations, lexicon entries,
weights and training inputs are all cleared may be compiled into shipped
bundles. Record the source URL, immutable release or revision, file
SHA-256, licence text and attribution beside each model; retain notices
and describe preprocessing changes. These are requirements for a future
artifact, not claims that any external corpus was downloaded or hashed
for this documentation audit.

Use the existing [zoo policy](zoo.md) for share-alike, GPL, LGPL and
local-only artifacts. Restricted or non-commercial sentiment corpora and
checkpoints never enter redistributable bundles under this project
policy. Refused candidates get no fetchable index entry. Research-only
evaluation reads an authorised local copy and records aggregate results
and digests, without committing source text, raw span-bearing outputs or
machine-specific locations. This is a project distribution rule, not a
claim that every dataset licence legally propagates to trained weights.

### Heads made over MiniLM and BGE (decision 2026-12-24)

By the maintainer's decision of 2026-12-24 the seven heads below are
`CLASS_PERMISSIVE` and stay published in this repository's releases.
They were `CLASS_LOCAL_ONLY` before, through their encoders alone. Each
is a small head under Apache-2.0 that this project trained on permissive
data, over the outputs of an encoder its publisher released under a
permissive licence. The files hold no encoder weights and no text or
other data the encoders were trained on.

What the encoders were trained on, which the decision weighed:

- `all-MiniLM-L6-v2` and the BGE family list MS MARCO among their
  training data, whose terms allow non-commercial research use only (the
  encoder rows above).
- `all-MiniLM-L6-v2`, the encoder of four of the seven, also lists
  PolyAI's Reddit conversational pairs, whose text terms are unconfirmed
  (`LicenseRef-Unconfirmed`, its row above). They stay unconfirmed: the
  decision does not find that they allow anything.

Whether such terms reach a model trained on the data, or a head over
that model, is not settled, and this record does not claim it is. The
maintainer accepted that lineage for these seven heads, as for
`minishlab/potion-base-8M` above, on the rule in docs/zoo.md
(Publishing). So the entries list the head's own data and its encoder in
`trained_on`, and name MS MARCO, and for the four MiniLM heads the
Reddit pairs, with their terms in `attribution`, which `turbo-zoo show`
prints. `analysis/zoo/tests/sentiment_heads.rs` holds the class, the
empty acceptance list and that text for each head.

A user accepts nothing before fetching one, and a store or an image may
hold them. The encoders are not covered: `BAAI/bge-small-en-v1.5` stays
local-only, `all-MiniLM-L6-v2` stays unlisted, and any other artifact
made over either needs its own decision. The default tier still uses the
`answerdotai/ModernBERT-base` heads (`models-sentiment-1732-1`), which
the index lists first, and the aspect head is experimental and not the
default extractor.

| Head (zoo id) | Release | File, size (bytes), SHA-256 | Encoder (licence) | Head trained on (licence) |
|---|---|---|---|---|
| `turbo-en-masc-3.0.0-aspect-sentiment-1` | `models-sentiment-924-1` | `aspect-sentiment-1.zip` (BIO and polarity heads with their configuration and evaluation), 25,106, `109c0eea8f2f0d5aa979b9f819820504456d236b372222a9ad9e34362d241be3` | `sentence-transformers/all-MiniLM-L6-v2` (Apache-2.0) | MASC 3.0.0 MPQA aspect, attitude and opinion annotations (CC-BY-3.0-US) |
| `turbo-en-goemotions-minilm-l6-v2-head-1` | `models-goemotions-1` | `.tevh`, 43,251, `9b280043bff1293280808a38d35d0cf0489cde4c6f92c08423d5c88fc5021723` | `sentence-transformers/all-MiniLM-L6-v2` (Apache-2.0) | GoEmotions at `7de3624754e2b0f2` (CC-BY-4.0) |
| `turbo-en-goemotions-bge-small-en-v1.5-head-1` | `models-goemotions-1` | `.tevh`, 43,235, `f82b1beb02642576d12e8932b6f3cf0b8487d3f150c0066b576c50011665123a` | `BAAI/bge-small-en-v1.5` (MIT) | GoEmotions at `7de3624754e2b0f2` (CC-BY-4.0) |
| `turbo-en-civil-comments-minilm-l6-v2-head-1` | `models-civil-comments-1` | `.tivh`, 9,371, `26c1147d5431901e41ca6847ee482d0534c63b0ddcf63e9e99f2b22e472997ba` | `sentence-transformers/all-MiniLM-L6-v2` (Apache-2.0) | Civil Comments WILDS at `3fbfeca80bad0f3a` (CC0-1.0) |
| `turbo-en-civil-comments-minilm-l6-v2-context-head-1` | `models-civil-comments-1` | `.tivh`, 18,587, `43f80c1aee79f005cbd058905c73649dfed5536708657172966032dbe36e9b4d` | `sentence-transformers/all-MiniLM-L6-v2` (Apache-2.0) | Civil Comments WILDS at `3fbfeca80bad0f3a` (CC0-1.0) |
| `turbo-en-civil-comments-bge-small-en-v1.5-head-1` | `models-civil-comments-1` | `.tivh`, 9,355, `378ccd113df231a0db4cdb6e3dbe634a094151f8a4f0c02e71a596d172742fa3` | `BAAI/bge-small-en-v1.5` (MIT) | Civil Comments WILDS at `3fbfeca80bad0f3a` (CC0-1.0) |
| `turbo-en-civil-comments-bge-small-en-v1.5-context-head-1` | `models-civil-comments-1` | `.tivh`, 18,571, `dfd34e2cca4cbe81d53ee6015ede61621950a10938c5e8f2c4a90d606bc6a5f7` | `BAAI/bge-small-en-v1.5` (MIT) | Civil Comments WILDS at `3fbfeca80bad0f3a` (CC0-1.0) |

## Unverified

Not classified until someone reads their terms at the source; nothing
here is used.

- GMB: texts are public domain; the annotation licence is unverified.
- WikiANN: listed as ODC-By by one source and "unknown" on its card.

Sentiment candidates, including unresolved source permissions, are
classified in the [complex sentiment audit](#complex-sentiment-licence-audit).

## Restricted but public data (local only)

Data anyone can download from its publisher, under the publisher's own
terms rather than an open licence. Under the licence policy of 2026-10-12
it is `CLASS_LOCAL_ONLY` (docs/zoo.md, "Restricted but public
data"): requested only at addresses on the original host after the user
accepts that host's terms, used for local training and evaluation only,
and never carried, mirrored or checked in. Any model trained on it is
local-only too and is never shipped; evaluation numbers on it may be
recorded, the files not. A model made over another publisher's model that
learned from such data is local-only as well, unless the maintainer
decides otherwise for it by name (docs/zoo.md, Publishing; the seven
heads under "Heads made over MiniLM and BGE").

An index entry for one of these names `LicenseRef-RestrictedPublic`,
the host's terms page as `license_terms`, and the publisher's own
location on its host as `origin`, which every file must lie under. The
built-in index has none of them: the host and terms page of each must
be read at the source first.

| Dataset or checkpoint | Use | Terms as the complex sentiment audit records them | Class once entered | Checked |
|---|---|---|---|---|
| IMDB (Large Movie Review Dataset) | polarity, evaluation | no stated licence | local-only | listed only; host and terms page not opened |
| Sentiment140 | polarity | Twitter's terms | local-only | listed only; host and terms page not opened |
| SemEval Twitter sentiment sets | polarity | Twitter's terms | local-only | listed only; host and terms page not opened |
| `lvwerra/distilbert-imdb` | the checkpoint OpenNLP's DL doccat eval downloads | Apache-2.0 card; IMDB permissions unresolved | not approved; local-only only after source terms are cleared | card read 2026-10-22; see sentiment audit |

Research-only data stays refused (the tables above) unless an entry
here places it in this class, with the reason.

## Non-commercial data (local only)

Data under CC BY-NC or CC BY-NC-SA. Under the policy of 2026-10-14
it is `CLASS_LOCAL_ONLY` (docs/zoo.md, "Non-commercial data"), the way
OpenNLP handles data it cannot distribute: our code reads it from files
the user supplies, with nothing to accept; the zoo requests it only at
addresses under its original source, after the user accepts the
licence; and neither the data nor any model trained on it is shipped,
bundled, mirrored or checked in. By accepting, the user agrees to treat
a model they train on it as non-commercial and keep it on their machine.
These rules are this project's policy; the licences themselves allow
sharing the data and adapted material for non-commercial purposes. The
maintainer's decision for a model made over another publisher's model
(docs/zoo.md, Publishing) is the only exception.

Data that is also no-derivatives (CC BY-NC-ND 4.0) stays refused, as
CC BY-ND 4.0 data does. That is this project's default (2026-10-14), not
what the licences require: version 4.0 of each allows producing adapted
material (CC BY-NC-ND 4.0 for non-commercial purposes) and forbids only
sharing it, so they would allow a model trained on the data and kept on
the user's machine. Earlier versions differ: CC BY-ND 3.0 grants no
right to make adaptations (its section 3).

The non-commercial datasets are in the datasets table above, marked
local-only. The built-in index lists none of them, and none of the
models below. An entry for one records the CC licence (for a model,
under `trained_on`) with the address where the publisher states it, and
the publisher's own location as `origin`, which every file must lie
under: for a UD treebank its repository path on
`raw.githubusercontent.com`
(`https://raw.githubusercontent.com/UniversalDependencies/UD_English-GUM/`),
not the whole host, and for a model the model publisher's.

The 32 OpenNLP UD 1.3 models trained on the eight non-commercial
treebanks below, four per treebank (sentence, tokens, POS and lemmas),
are local-only by the class rule (Apache-2.0 models, non-commercial
data):

| Model | Trained on | Licence of the data | Checked |
|---|---|---|---|
| UD 1.3 `bg-ud-btb-*` | [UD_Bulgarian-BTB r2.16](https://github.com/UniversalDependencies/UD_Bulgarian-BTB/blob/r2.16/README.txt) | CC BY-NC-SA 3.0 | here |
| UD 1.3 `cs-ud-pdtc-*` | [UD_Czech-PDTC r2.16](https://github.com/UniversalDependencies/UD_Czech-PDTC/blob/r2.16/README.md) | CC BY-NC-SA 4.0 | here |
| UD 1.3 `el-ud-gdt-*` | [UD_Greek-GDT r2.16](https://github.com/UniversalDependencies/UD_Greek-GDT/blob/r2.16/README.md) | CC BY-NC-SA 3.0 | here |
| UD 1.3 `et-ud-edt-*` | [UD_Estonian-EDT r2.16](https://github.com/UniversalDependencies/UD_Estonian-EDT/blob/r2.16/README.md) | CC BY-NC-SA 4.0 | here |
| UD 1.3 `eu-ud-bdt-*` | [UD_Basque-BDT r2.16](https://github.com/UniversalDependencies/UD_Basque-BDT/blob/r2.16/README.md) | CC BY-NC-SA 3.0 | here |
| UD 1.3 `it-ud-vit-*` | [UD_Italian-VIT r2.16](https://github.com/UniversalDependencies/UD_Italian-VIT/blob/r2.16/README.md) | CC BY-NC-SA 3.0 | here |
| UD 1.3 `pl-ud-pdb-*` | [UD_Polish-PDB r2.16](https://github.com/UniversalDependencies/UD_Polish-PDB/blob/r2.16/README.md) | CC BY-NC-SA 4.0 | here |
| UD 1.3 `uk-ud-iu-*` | [UD_Ukrainian-IU r2.16](https://github.com/UniversalDependencies/UD_Ukrainian-IU/blob/r2.16/README.md) | CC BY-NC-SA 4.0 | here |

`opennlp-it-ud-vit-pos-1.3-2.5.4.bin` and
`opennlp-it-ud-vit-lemmas-1.3-2.5.4.bin` were used only as the references
of the Italian UD recipes' gates in `turbo-train-recipes`. They
were read from a directory the user named and scored on
UD_Italian-MarkIT's `test` file beside the model trained on MarkIT. As
OpenNLP 2.5 artifacts they are no longer fetched or pinned: the
recipes name them by id alone, and the gates that used them are removed. Nothing ships, bundles, mirrors or trains on them, the zoo does
not list them, and CI does not fetch them.

## GLiNER small-v2.1 numerical fixtures

`urchade/gliner_small-v2.1` revision
`4e091416cf7c3481db542c2a3d26156916f3a47f` declares Apache-2.0 in its
[model card](https://huggingface.co/urchade/gliner_small-v2.1/blob/4e091416cf7c3481db542c2a3d26156916f3a47f/README.md).
The underlying `microsoft/deberta-v3-small` encoder and SentencePiece tokenizer
declare MIT in their [pinned model card](https://huggingface.co/microsoft/deberta-v3-small/blob/a36c739020e01763fe789b4b85e2df55d6180012/README.md). GLiNER 0.2.21 reference code is Apache-2.0.
The head fixture in `analysis/gliner/tests/fixtures` held reduced slices of
those trained weights until 2026-10-28; it now holds seeded random weights in
their shapes (the 2026-10-28 rule above), and its provenance gives the seed. Full-width reference outputs and source
SHA-256 values are in `analysis/gliner/tests/fixtures/full-reference.json`.
No full model is added to the zoo by this change. The exact checkpoint above
was checked; this is not a licence decision for other GLiNER checkpoints.

### Extracted PDF artifact evaluation

The three ACL paper excerpts, the JMLR excerpt and the two Leodar dataset
excerpts under `analysis/normalize/data/extracted-pdf` are CC-BY-4.0
material, with authors, titles, page ranges, source URLs, licence links and
transformation notices in that directory's README. The files are
`P19-1423.escaped`, `2020.acl-main.1.escaped`,
`2022.acl-long.14-mupdf.escaped` (ACL), `jmlr-25-0035.escaped` (JMLR),
`leodar-111.escaped` and `leodar-116.escaped` (Leodar). The ACL
[copyright policy](https://aclanthology.org/faq/copyright/) places ACL materials
from 2016 onward under CC-BY-4.0. The paper text is evaluation data, not
repository-licensed source code; retain attribution when redistributing it.
The JMLR excerpt is from Justin Bunker, Mark Girolami, Hefin Lambley,
Andrew M. Stuart and T. J. Sullivan, 2025, *Autoencoders in Function Space*,
JMLR 26(165):1-54, pages 2-7. Its PDF explicitly states CC-BY 4.0 and
requires attribution linking to the
[original publication](https://jmlr.org/papers/v26/25-0035.html).
The Leodar excerpts are from Leonard Ng, 2024, *Dataset for "Harnessing
GenAI for Higher Education": A Mixed-Methods Study of Prof. Leodar, a Custom
RAG Chatbot*, version 1, Mendeley Data,
doi:[10.17632/9mrxwtfh6w.1](https://data.mendeley.com/datasets/9mrxwtfh6w/1),
file `SI_Annex_C-List_of_questions_asked_by_learners.pdf`, PDF pages 111 and
116. The dataset record states
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); credit Leonard Ng
and link the dataset when redistributing them. Changes are page selection,
text extraction and reversible escaping only; no endorsement is implied.
The Rust reproduction helper verifies original PDF and extracted-text hashes.

## Sentence abbreviation inventories

The non-English tables in `analysis/sentdetect/data/inventory/` may be
compiled and distributed under `CLASS_PERMISSIVE`. They include only
abbreviation data and project-authored context classifications.

| Source | Pinned revision and terms | Use |
|---|---|---|
| [Unicode CLDR 48.2](https://github.com/unicode-org/cldr/tree/11299982335beb974c1c63c45265184e759c0f41/common/segments) | Commit `11299982335beb974c1c63c45265184e759c0f41`; Unicode License v3, retained in `analysis/sentdetect/data/rules/cldr/LICENSE` | German, Spanish, French, Italian, Portuguese and Russian sentence suppressions |
| [Pragmatic Segmenter](https://github.com/diasks2/pragmatic_segmenter/tree/358fe97e62902cd86fa6b85063c3bf91aa6c156a/lib/pragmatic_segmenter/languages) | Commit `358fe97e62902cd86fa6b85063c3bf91aa6c156a`; MIT, Copyright (c) 2015 Kevin S. Dias; notice retained beside the tables | Language-specific literal abbreviation, prepositive and number lists; matching code is not copied |
| [pySBD Slovak](https://github.com/nipunsadvilkar/pySBD/blob/5905f13be4fc95f407b98392e0ec303617a33d86/pysbd/lang/slovak.py) | Commit `5905f13be4fc95f407b98392e0ec303617a33d86`; MIT, Copyright (c) 2019 Nipun Sadvilkar; notice retained beside the tables | Slovak literal lists, including multiword abbreviations |

The inventory README records normalization, deduplication, context
classification and regeneration. English's existing inventory is unchanged.

## National and banking identifier checksum specifications

The validators in `analysis/pii/src/checksum/` (`es.rs`, `icao9303.rs`,
`fr.rs`, `mod11.rs`, `persons.rs`, `bic.rs`) implement published statutory and standards
algorithms using synthetic or official specimen test vectors only:

- **Spain (`es-dni`, `es-nie`, `es-cif`)**: Ministerio del Interior modulus-23
  control letter table (`TRWAGMYFPDXBNJZSQVHLCKE`) and Agencia Tributaria NIF
  composition rules under Real Decreto 1065/2007 and Orden EHA/451/2008.
- **Germany (`de-personalausweis`)**: ICAO Doc 9303 Part 3 (`7-3-1` modulus-10
  check digit) and Bundesministerium des Innern Personalausweisgesetz
  alphanumeric character set (`0123456789CFGHJKLMNPRTVWXY`), tested with the
  published Erika Mustermann specimen numbers (`T220001293`, `L01X00T471`).
- **France (`fr-nir`, `fr-siren`, `fr-siret`)**: INSEE NIR modulus-97 control
  key (`97 - (n % 97)` with Corsica `2A -> 19` and `2B -> 18` substitution) and
  Répertoire SIRENE Luhn check digits (including the La Poste `356000000`
  sum-of-digits modulus-5 rule).
- **Brazil (`br-cpf`, `br-cnpj`)**: Receita Federal do Brasil double modulus-11
  check digit specifications for CPF (Instrução Normativa RFB 1.548/2015) and
  numeric/alphanumeric CNPJ (Instrução Normativa RFB 2.229/2024, Nota Técnica
  COCAD 2024.001).
- **Numbers of persons (`pl-pesel`, `se-personnummer`, `dk-cpr`,
  `no-fodselsnummer`, `fi-henkilotunnus`, `nl-bsn`, `it-codice-fiscale`,
  `cz-rodne-cislo`)**: the public rules of the registers in Poland (weights
  1, 3, 7, 9 modulo 10), Sweden (Luhn), Denmark (a date, no check since
  2007), Norway (two check digits modulo 11), Finland (31 check characters),
  the Netherlands (the test modulo 11), Italy (a letter modulo 26) and the
  Czech Republic and Slovakia (divisible by 11). They are tested with the
  examples that descriptions of the schemes print and with made up numbers.
- **BIC / SWIFT (`bic`)**: ISO 9362 structure (4-letter institution code,
  ISO 3166-1 alpha-2 country code, 2-character location code, optional
  3-character branch code).

## HIPAA Safe Harbor restricted ZIP prefixes

`ZipSafeHarbor` (`analysis/pii/src/rewrite/zip_safe_harbor.rs`) bundles
the 17 three-digit ZIP areas of 20,000 or fewer people (036, 059, 063,
102, 203, 556, 692, 790, 821, 823, 830, 831, 878, 879, 884, 890, 893).
Source: U.S. Department of Health and Human Services, Office for Civil
Rights, "Guidance Regarding Methods for De-identification of Protected
Health Information in Accordance with the Health Insurance Portability
and Accountability Act (HIPAA) Privacy Rule" (2012), section 3.1, derived
from the 2000 U.S. Census. A work of the United States government, in the
public domain. Callers needing a table from a later Census pass their own
prefixes (`ZipSafeHarbor::with_restricted`, or
`PiiZipSafeHarborStrategy.restricted_prefixes` over gRPC).

## ECB euro foreign exchange reference rates

`examples/manual/ecb-rates.csv` (490 bytes, SHA-256
`763c348cd976ed7afbdea3dd21f9f20c5c75c6767c4cdfd3359c858ed805c494`) has
the rates that one lesson of the manual converts with, for six days (22
to 24 December 2026 and 26 to 28 January 2011) and nine currencies: USD,
JPY, GBP, AUD, CAD, HKD, KRW, NZD and SGD. Source: the European Central
Bank,
[euro foreign exchange reference rates](https://www.ecb.europa.eu/stats/policy_and_exchange_rates/euro_reference_exchange_rates/html/index.en.html),
their
[history since 1999](https://www.ecb.europa.eu/stats/eurofxref/eurofxref-hist.zip)
as it was on 25 December 2026. The change is that the other days and
currencies are left out. The rates are as published.

Terms: the ECB's
[disclaimer and copyright](https://www.ecb.europa.eu/services/using-our-site/disclaimer/html/index.en.html),
read on 25 December 2026. Information taken from its site may be used
when it is reproduced accurately, the ECB is cited as the source and a
change is stated. Who sells a document with it has to tell the buyers
that it is free of charge on the ECB's site. The rates are published for
information only, and the ECB advises against using them for
transactions.

No program has the file compiled in. The manual's lesson on the currency
of a dollar sign names the ECB as the source. An operator who converts
money gives the server a file of their own (docs/grpc.md,
`--exchange-rates`).
