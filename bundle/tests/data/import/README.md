# Checkpoint files for the import tests

`bundle/tests/import.rs` derives a manifest from each directory here and
holds it to the hand-written recipe of the same name in
`bundle/recipes/`, field by field.

Each registered encoder's directory holds the small files of its
upstream repository at the commit its recipe pins (`model.source`),
unchanged, except:

- `tokenizer.json`: `model.vocab` is emptied (Unigram keeps the pieces
  up to `unk_id`), `model.merges` is emptied and a `Precompiled`
  normalizer's `precompiled_charsmap` is the empty string. The import
  reads none of them; the seal checks them against the full file.
- `config.json` of the three BGE v1.5 models: `_name_or_path`, a cache
  path on the machine that saved them, is the empty string.
- `tensors.json` stands in for the weights: each tensor's name, dtype
  and shape, read from the upstream weights file's header (for bge-m3,
  `pytorch_model.bin`'s pickle).

| Directory | Repository | Licence |
|---|---|---|
| `all-minilm-l6-v2` | sentence-transformers/all-MiniLM-L6-v2 | Apache-2.0 |
| `bge-small-en-v1.5`, `bge-base-en-v1.5`, `bge-large-en-v1.5` | BAAI/bge-*-en-v1.5 | MIT |
| `bge-m3` | BAAI/bge-m3 (both bge-m3 recipes) | MIT |
| `granite-embedding-30m-english` | ibm-granite/granite-embedding-30m-english | Apache-2.0 |
| `granite-embedding-small-english-r2` | ibm-granite/granite-embedding-small-english-r2 | Apache-2.0 |
| `granite-embedding-97m-multilingual-r2` | ibm-granite/granite-embedding-97m-multilingual-r2 | Apache-2.0 |
| `modernbert-base` | answerdotai/ModernBERT-base | Apache-2.0 |
| `nomic-embed-text-v1.5` | nomic-ai/nomic-embed-text-v1.5 | Apache-2.0 |
| `xlm-roberta-base` | FacebookAI/xlm-roberta-base | MIT |

`tiny-bert` holds the config and sentence-transformers files of the
small BERT that `bundle/reference/tiny_bert.py` writes; the tests add
the tokenizer and weights of `testdata/tiny-bert-bundle`. Its prompts
(`query: `) and model card licence are the hand-sealed bundle's.

`tiny-deberta` holds the config and sentence-transformers files of the
small DeBERTa-v2 that `bundle/reference/tiny_deberta.py` writes, written
out from the script's arguments (`config.json` as transformers 5.17.0
saves `DebertaV2Config`); the tests add the tokenizer and weights of
`testdata/tiny-deberta-bundle`. Its empty prompts, batch of 8 and model
card licence are the hand-sealed bundle's.
