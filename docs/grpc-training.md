# Training over gRPC

`turbo-kserve` serves `turbo.training.v1.TurboTrainingService` on its port:
static models distilled from an encoder the server already serves
(docs/static.md), sealed into a training directory, and served under
their own name as soon as they are sealed; classical components
trained from samples the client streams, their model files sent back;
and streamed trainings: a corpus made into a vocabulary, a static model
and a search index as one transaction, and a neural component trained
from samples. `server/proto/turbo_training.proto`
is the crate's own file; generate a client from it in any language with
gRPC.

`--training-dir PATH` names the training directory, made when it does
not exist. Each static model is one child directory, a sealed bundle
named as the model is served. A training works in a `.staging-` child
and moves the sealed bundle into place whole; a server removes any
`.staging-` child it finds when it starts.

## The service

| RPC | Admin | Answer |
|---|---|---|
| `ListTeachers` | no | The served, loaded encoders a static model can be distilled from. |
| `TrainStaticModel` | yes | Distils, seals and serves a static model, streaming its progress. |
| `ListStaticModels` | no | The static models in the training directory, each file checked. |
| `DeleteStaticModel` | yes | Stops serving a static model and removes its directory. |
| `TrainComponent` | yes | Trains a classical component from streamed samples and streams its model file back. |
| `StreamingTraining` | yes | Runs a corpus job (vocabulary, static model and index, all kept or none) or a neural component job over one stream. |

The admin calls are served only when the server is started with
`--admin`; without it they refuse with `UNIMPLEMENTED` and touch no
file. Without `--training-dir` every call but `ListTeachers`,
`TrainComponent` and a `StreamingTraining` component job refuses with
`UNIMPLEMENTED`.

## Teachers

A teacher is a served model that is loaded, embeds text, has an
architecture (an encoder the library runs), and is not itself a static
model. `ListTeachers` gives each one's served name, model id and
revision, the SHA-256 of its `manifest.json`, its `hidden` width (the
most `pca_dims` can be) and its vocabulary size.

## Training

`TrainStaticModel` takes the new model's `name`, the `teacher`'s served
name, and the distillation's settings:

| Field | Meaning | 0 or empty |
|---|---|---|
| `pca_dims` | The static vectors' width, at most the teacher's `hidden` and under its vocabulary size. | 256, or `hidden` when that is less. |
| `sif_coefficient` | Model2Vec's SIF coefficient, in (0, 1). | 1e-4. |
| `dtype` | `STATIC_DTYPE_F32` or `STATIC_DTYPE_F16`, how the table is stored. | F32. |
| `max_length` | The tokens a text is cut to, at most 8192. | 512. |
| `vocabulary_artifact_id` | A learned vocabulary in the vocabulary store (docs/grpc-vocabulary.md): its single terms, in its order, are learned terms. | None. |
| `terms` | More learned terms, after the vocabulary's. | None. |
| `revision` | The model's revision. | `1`. |
| `sessions` | Sessions the served model pools. | 1. |

The name is ASCII letters, digits, `.`, `_` and `-`, not starting with
`.`, at most 128 bytes, and no served model or static model may have
it. Every check is made before anything is written, and a refusal is
the call's own status, with `turbo-field` naming the request field. One
training runs at a time; another that passes its checks is refused with `UNAVAILABLE`
(`TURBO_E_BUSY`), which a client may retry. A training adds at most
262,144 learned terms; more is `TURBO_E_CAPACITY`.

The distillation is the bundle tool's (docs/static.md, "Learned terms
and a recipe made from the base"): the teacher's vocabulary entries and each learned term that is
one WordPiece word new to the vocabulary are embedded by the loaded
teacher on its serving device, then reduced by PCA and weighted by
Zipf's law on the host. The quality texts also use that teacher. An
accelerator teacher must report device execution for every encoder
batch; a refused or host encoder run fails training without a CPU
retry. Training opens exact-precision sessions on the loaded model,
separate from its serving session pool. A teacher served on a device
that reports `PRECISION_EXACT` unsupported (an NPU, whose compiled
graph computes in the dtype its IR fixed) is instead distilled from its
bundle on the CPU; that choice is made when the request is admitted,
never as a retry after a device refusal. The bundle is then sealed: its
reference is written, and every reference case and quality text is
checked on the library's CPU device.

The stream is progress, then one `trained` message last. Each progress
message has a `stage`:

| Stage | Meaning |
|---|---|
| `TRAIN_STAGE_ADMITTED` | The checks passed and the training holds the slot. |
| `TRAIN_STAGE_KEPT` | `completed_items` entries of the teacher's `total_items` are kept, with `added_terms` learned terms added and `refused_terms` refused. |
| `TRAIN_STAGE_EMBEDDING` | `completed_items` rows of `total_items` are through the teacher. Repeated. |
| `TRAIN_STAGE_REDUCED` | Reduced to `completed_items` dimensions, keeping `explained_variance`. |
| `TRAIN_STAGE_MEASURED` | The quality texts' `quality`, with the teacher and the static model. |
| `TRAIN_STAGE_SEALED` | The bundle is sealed and verified. |
| `TRAIN_STAGE_LOADED` | The bundle is in the training directory and served under its name on the CPU. |

`trained` describes the model as `ListStaticModels` does, with the
learned terms that became entries (in id order, from the teacher's
vocabulary size up), each refused term with its reason (`EMPTY`,
`UNKNOWN`, `PRESENT`, `WORDS`, `LONG` or `DUPLICATE`, docs/static.md),
and the vocabulary artifact's id and SHA-256 when one was named. From
`TRAIN_STAGE_LOADED` on, `ModelInfer` and `Capabilities` serve the
model.

A training that fails after admission ends the stream with
`TURBO_E_RUNTIME` and leaves no file and no served model. When the client
disconnects or the server starts shutting down, the current teacher
batch can finish. Training checks for cancellation before each batch,
before and after PCA, before sealing and before publication. The worker
removes the staging directory even if the stream has already closed.
Publishing is one step under a lock that `DeleteStaticModel` also
takes: the bundle is moved, registered, loaded and checked again, and if
any of it fails the registration and the directory are removed. Once it
is published the model stays; delete it to remove it. A panic in the
training ends the stream with `TURBO_E_INTERNAL`, its staging removed.
The slot is given back after the staging is removed, before the last
message.

## Listing and deleting

`ListStaticModels` lists every child of the training directory in name
order: its model id and revision, the SHA-256 of its manifest, its
width, rows, learned terms and dtype, the teacher it was distilled from
(`TeacherProvenance`: the teacher's model id, revision and manifest
SHA-256), the quality measured, every file its manifest lists with its
size and SHA-256, and whether the server serves this directory under
the name. Every listed file is read again and checked against its size
and SHA-256; `verified` is false when one does not match, and `problem`
names it. A child that is not a static model bundle is listed
unverified, with why. A symbolic link in the directory is not a model:
it is not listed, and `DeleteStaticModel` does not follow it.

`DeleteStaticModel` removes the registration serving the directory, if
any (requests in flight finish), then the directory. `unloaded` says
whether it was served. A model served under the same name from another
directory is not touched. An unknown name is `NOT_FOUND`
(`TURBO_E_BUNDLE_NOT_FOUND`).

## Component training

`TrainComponent` trains one classical component from samples in its
native format and sends the model file back; the server keeps nothing.
The client streams a `TrainComponentStart` first, then the samples as
UTF-8 in any number of `samples` chunks, cut anywhere (inside a
character too), and ends its stream to start the training. It shares
the one training slot with `TrainStaticModel`.

| `component` | Samples, as `turbo-formats` reads them |
|---|---|
| `SENTENCE_DETECTOR` | One sentence a line, a blank line between documents. |
| `TOKENIZER` | One sentence a line, tokens split by whitespace or `<SPLIT>`. |
| `POS_TAGGER` | One sentence a line of `word_TAG` tokens. |
| `LEMMATIZER` | Word, tag and lemma, tab separated, a line a token, a blank line between sentences. |
| `CHUNKER` | Word, tag and chunk tag, space separated, a line a token, a blank line between sentences. |
| `NAME_FINDER` | One sentence a line, `<START:type> ... <END>` around each name. |
| `DOCUMENT_CATEGORIZER` | A category then the document's tokens, whitespace separated, a line each. |
| `LANGUAGE_DETECTOR` | A language code, a tab, then the text, a line each. |

`language` is the code the model records, required for every component
but the language detector, which learns its languages from the
samples. `parameters` are the training parameters a parameters file
names (`Algorithm`, `Iterations`, `Cutoff`, `Tolerance`, ...), each
value a string; unset keys take the trainer's defaults (`MAXENT`, 100
iterations, cutoff 5; the name finder's own). The sentence detector,
tokenizer, POS tagger and lemmatizer train `MAXENT` (GIS) only and
refuse any other `Algorithm`; every trainer but `NAIVEBAYES` needs
`Iterations` of at least 1. `name_type` gives the
name finder's untyped names a type (`default` when empty).

The answer streams `TrainComponentProgress`: `ADMITTED`, `READ` with the
sample count, an `ITERATION` for each finished iteration (with the
events classified correctly, the event count and the trainer's measure,
`Log Likelihood` for GIS and `Training Accuracy` for the perceptron),
then `PACKAGED`. The model file follows as `model` chunks of at most
1 MiB, and `TrainedComponent` ends the stream with the component, the
sample count and the file's size and SHA-256 so the client can check
what it put together. The file loads where a trained model of that
component does: the annotators' `from_trained_archive` (and
`from_trained_archive_with_format`).

Refusals: a first message that is not the start, a second start, an
unnamed component, a missing or longer than 64 byte language,
parameters the trainer refuses, samples that are not UTF-8 (naming the
byte), a refused sample line, or no samples are `INVALID_ARGUMENT`;
more than 256 MiB of samples, or an upload that sends no message for a
minute (`Serve::upload_idle`), is `OUT_OF_RANGE` (`TURBO_E_CAPACITY`);
a call while another training runs is `UNAVAILABLE` (`TURBO_E_BUSY`).
A client that goes away stops the training at its next iteration, the
quasi-Newton trainer's included, and frees the slot; naive Bayes counts
in one pass and is not stopped. A client
that drops the answer but keeps its upload open looks to the server
like a slow one, so the upload idle limit is what frees the slot then.

## Streamed training

`StreamingTraining` is one stream in each direction. The client sends a
`StreamingTrainingStart` first, naming one job, then the job's input,
and ends its stream to say the input is whole. The answer is
`StreamingTrainingProgress` for each stage, then the job's own last
message. A job shares the one training slot with `TrainStaticModel` and
`TrainComponent`: a start that passes its checks while another training
runs is `UNAVAILABLE` (`TURBO_E_BUSY`).

Every refusal carries `turbo-field`: the field of the job message
(`CorpusTraining` or `NeuralComponentTraining`) the refusal is about, or
0 when it is about the stream itself, its documents or its samples. A
first message that is not the start, a start that names no job, a second
start, and input of the other job's kind are `INVALID_ARGUMENT`. An
upload that sends no message for a minute (`Serve::upload_idle`) is
`OUT_OF_RANGE` (`TURBO_E_CAPACITY`) and frees the slot.

### A corpus job

A corpus job makes three things from the documents the client streams,
in this order, and keeps all of them or none:

1. a vocabulary learned from the documents, as `LearnVocabulary` learns
   it, kept in the vocabulary store (docs/grpc-vocabulary.md) when the
   job completes;
2. a static model distilled with the vocabulary's single terms, sealed
   into the training directory and served, as `TrainStaticModel` makes
   it;
3. a search index of the documents, each chunk embedded by that model
   (docs/grpc-search.md), as `CreateIndex` and `IndexDocuments` make it.

It needs `--training-dir` and `--vocabulary-dir`. `CorpusTraining` names
the three parts:

| Field | Meaning |
|---|---|
| `vocabulary` (1) | `CorpusVocabulary`: `LearnVocabularyHeader`'s settings, field for field. Unset is every default. |
| `model` (2) | A `TrainStaticModelRequest`, checked as `TrainStaticModel` checks it. `vocabulary_artifact_id` must be empty: the vocabulary is the one the job learns. `terms` are added after the vocabulary's. |
| `index` (3) | `CorpusIndex`: `index_name`, which no index or alias may have, when the job starts or when it publishes; `storage` (`FLAT_F32` or `TURBO_QUANT`, with `quant_bits` and `quant_calibrate`); `collection_name`, empty for the index's own name; `chunk_budget_tokens`. |

The index's space is the new model's: its id, revision and manifest
SHA-256, its width (`pca_dims`), unit vectors, compared by cosine.
TurboQuant storage needs a width that is a multiple of 8. Every check is
made before the job is admitted, and nothing is written by a start that
is refused.

Each document is a `CorpusDocument`: a `doc_id` of 1 to 1,024 bytes that
no other document of the stream has, and a text that is not empty. One
job reads at most 256 MiB of text and 1,048,576 documents
(`TURBO_E_CAPACITY` past either); they are held in memory until the
index has them. A job with no documents is `INVALID_ARGUMENT`.

| Stage | Meaning |
|---|---|
| `STREAMING_STAGE_ADMITTED` | The checks passed and the job holds the slot. |
| `STREAMING_STAGE_ANALYZING` | `completed_items` documents are read and counted. Sent now and then while the upload runs, when the client is reading; the last one has `total_items`, every document of the stream. |
| `STREAMING_STAGE_LEARNING_VOCABULARY` | The vocabulary is learned, with `completed_items` single terms. It is not in the store yet. |
| `STREAMING_STAGE_DISTILLING_MODEL` | A step of the distillation in `distillation`, a `TrainStaticModelProgress` with its own `TRAIN_STAGE_KEPT` to `TRAIN_STAGE_LOADED`. The model is served from `LOADED` on. |
| `STREAMING_STAGE_INDEXING` | `completed_items` of `total_items` documents are chunked and embedded. |
| `STREAMING_STAGE_COMPLETED` | The vocabulary is stored, the index is published and the job is kept. |

`CorpusTrained` ends the stream: the vocabulary's id, SHA-256, term and
n-gram counts, and `vocabulary_created`; the model as `TrainStaticModel`
ends with it (`TrainedStaticModel`); and the index's name with the
documents and chunks it holds.

The job is kept in one last step. The index is filled before then, so
no search sees part of it, and the vocabulary is held by the job, so no
listing, download or training sees one a failed job would take back.
The step checks that no index and no alias has the index's name, stores
the vocabulary, and publishes the index, while the search service's
index and alias writers wait: a name taken since the start
(`FAILED_PRECONDITION`, field 3) or a store that cannot be written
fails the job with nothing stored or published.

The server checks for disconnects during upload, between stages and
documents, while waiting for a publication turn and registry locks, and
immediately before storing the vocabulary. A disconnect detected before
storage removes the provisional model and frees the training slot without
storing a vocabulary or publishing an index. A job that fails at any
step, publication included, also removes the provisional model it made
and releases the slot before reporting the error. An existing vocabulary
stays in the store. A successful job that reuses it reports
`vocabulary_created` as false.

Once vocabulary storage starts, a successful store is followed by index
publication even if the client disconnects. The artifacts can therefore
exist without the client receiving `COMPLETED` or `CorpusTrained`. Check
whether the requested model and index names are already in use before
retrying after losing the response. Remove the artifacts with `DeleteIndex`,
`DeleteStaticModel` and `DeleteVocabularyArtifact`.

### A component job

A component job trains a neural component from samples and sends the
model file back; the server keeps nothing, and the job needs neither
directory. After the start the client streams the samples as UTF-8 in
any number of `samples` chunks, cut anywhere.

| `component` | Samples | Model file |
|---|---|---|
| `NEURAL_COMPONENT_KIND_DEPENDENCY_PARSER` | CoNLL-U sentences, a blank line between them. | The feed-forward dependency parser's `TURBO-DEPPARSE-FF-V1` file (docs/feedforward-dependency-parser.md), which `FeedforwardDependencyModel::from_bytes` reads. |

`NeuralComponentTraining` carries the trainer's settings; a field left 0
or unset takes the trainer's default:

| Field | Meaning | Default |
|---|---|---|
| `tagset` | The column the tags are read from: `UPOS` or `XPOS`. | `UPOS`. |
| `embedding_size` | The embedding width, at most 4,096. | 50. |
| `hidden_size` | The hidden layer's width, at most 65,536. | 200. |
| `epochs` | Passes over the examples, at most 10,000. | 10. |
| `batch_size` | Examples in a minibatch. | 256. |
| `learning_rate` | AdaGrad's learning rate, over 0. | 0.02. |
| `l2` | The L2 penalty on the dense matrices, at least 0. Optional, so 0 is a setting. | 1e-8. |
| `dropout` | Hidden dropout, in [0, 1). Optional. | 0.5. |
| `word_cutoff` | A word seen fewer times is unknown. Optional. | 2. |
| `seed` | The seed of the initial weights and the shuffles. Optional. | 17. |
| `layout` | `CHEN_MANNING_18` or `COMPACT_14` feature slots. | `CHEN_MANNING_18`. |
| `activation` | `CUBE` or `RELU`. | `CUBE`. |

The same samples and settings give the same file, byte for byte. The
answer streams `ADMITTED`, `READ` with the sentence count in
`completed_items`, an `EPOCH` for each finished epoch (`completed_items`
of `total_items`, with the mean cross-entropy of its examples in
`loss`), then `PACKAGED`. The model file follows as `model` chunks of at
most 1 MiB, and `TrainedNeuralComponent` ends the stream with the
sentence count and the file's size and SHA-256.

An unnamed component, an enum value the server does not know, more than
10,000 epochs, settings the trainer refuses, samples that are not UTF-8
(naming the byte), a sentence the reader refuses (naming its number) or
no samples are `INVALID_ARGUMENT`; more than 256 MiB of samples is
`TURBO_E_CAPACITY`. A client that goes away stops the training at its
next epoch and frees the slot.
