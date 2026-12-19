/* SPDX-License-Identifier: Apache-2.0
 *
 * The boundary between libturbo's core and a backend. Not part of the
 * public interface: callers use turbo.h. A backend is written in whatever
 * language suits its vendor's API (C++ for CUDA, Objective-C++ for Metal,
 * Rust for the CPU) and is linked into libturbo at build time; the core
 * reaches it only through this table.
 *
 * Rules
 *   - Every function follows turbo.h's conventions: it returns a status,
 *     fills the caller's turbo_error when it is not NULL, and never panics
 *     or throws across the boundary.
 *   - A backend lists only devices that are present and answered a probe.
 *     A driver that is missing lists nothing; it is not an error.
 *   - A backend says what it has built for a (task, precision) on a device:
 *     TURBO_CAP_EXPERIMENTAL or TURBO_CAP_UNSUPPORTED, with a reason. Only
 *     the core says SUPPORTED, and only when a benchmark record for that
 *     cell exists; a backend cannot claim it.
 *   - Every function in the table may be called from any thread, at the
 *     same time as any other. A backend that needs a lock takes its own.
 *   - The core checks ordinal against device_count, and task and precision
 *     against the TURBO_* values, before it calls. A backend need not, and
 *     answers only for the ordinals it listed.
 *   - A backend keeps no per-runtime state and has no init or shutdown.
 *     What it owns hangs off the handles later functions return, a context
 *     first. It has no log function of its own: its warnings reach the
 *     caller through the log function the core hands it with a context.
 *   - The table grows only at the end, and struct_size says how much of it
 *     a backend fills. The core knows ten sizes: through capability,
 *     through buffer_export, through model_release, through session_run,
 *     through buffer_read, through reserved2, through
 *     session_create_tuned, through embed_write_ranges, through reserved3, and through
 *     buffer_quantize, which is sizeof(turbo_backend). It refuses any other.
 *     A function added after the first three may be NULL, and the core
 *     calls it only when struct_size covers it; formats and token_head it
 *     reads only when struct_size covers them, and a table that ends
 *     before formats loads FORMAT_SAFETENSORS alone.
 *   - A backend that offers context_create offers context_release, one
 *     that offers buffer_alloc or buffer_import offers buffer_release, one
 *     that offers model_load offers model_release, one that offers
 *     session_create, session_create_tuned or session_open offers
 *     session_release and session_run, and one that offers
 *     embed_write_ranges offers session_open. The core refuses a table
 *     that does not.
 *   - The core checks every struct's struct_size, every enumeration and
 *     every shape before it calls, and fills in turbo_buffer_desc.bytes.
 *     It releases every buffer and model before the context it was made
 *     on, every session before the model it was made on, and each handle
 *     once. Release functions return nothing, as turbo.h's do.
 */

#ifndef TURBO_BACKEND_H
#define TURBO_BACKEND_H

#include <turbo/turbo.h>

#ifdef __cplusplus
extern "C" {
#endif

/* A model's weights, as model_load receives them. */

/* Where each tensor of a BERT encoder sits in turbo_backend_model.tensors:
 * the embedding tensors first, then each layer's, layer 0 first. Layer l's
 * tensor r is at TURBO_BERT_EMBEDDING_TENSORS + l * TURBO_BERT_LAYER_TENSORS + r.
 * Linear weights are [out, in]; biases and LayerNorm tensors are [hidden],
 * or [intermediate] for ffn_in's bias. */
#define TURBO_BERT_WORD_EMBEDDINGS        0   /* [vocab_size, hidden] */
#define TURBO_BERT_POSITION_EMBEDDINGS    1   /* [max_positions, hidden] */
#define TURBO_BERT_TOKEN_TYPE_EMBEDDINGS  2   /* [token_types, hidden] */
#define TURBO_BERT_EMBEDDINGS_LN_WEIGHT   3
#define TURBO_BERT_EMBEDDINGS_LN_BIAS     4
#define TURBO_BERT_EMBEDDING_TENSORS      5

#define TURBO_BERT_Q_WEIGHT        0   /* [hidden, hidden] */
#define TURBO_BERT_Q_BIAS          1
#define TURBO_BERT_K_WEIGHT        2   /* [hidden, hidden] */
#define TURBO_BERT_K_BIAS          3
#define TURBO_BERT_V_WEIGHT        4   /* [hidden, hidden] */
#define TURBO_BERT_V_BIAS          5
#define TURBO_BERT_ATTN_OUT_WEIGHT 6   /* [hidden, hidden] */
#define TURBO_BERT_ATTN_OUT_BIAS   7
#define TURBO_BERT_ATTN_LN_WEIGHT  8
#define TURBO_BERT_ATTN_LN_BIAS    9
#define TURBO_BERT_FFN_IN_WEIGHT  10   /* [intermediate, hidden] */
#define TURBO_BERT_FFN_IN_BIAS    11   /* [intermediate] */
#define TURBO_BERT_FFN_OUT_WEIGHT 12   /* [hidden, intermediate] */
#define TURBO_BERT_FFN_OUT_BIAS   13
#define TURBO_BERT_FFN_LN_WEIGHT  14
#define TURBO_BERT_FFN_LN_BIAS    15
#define TURBO_BERT_LAYER_TENSORS  16

/* Where each tensor of a DeBERTa-v2 encoder (TURBO_FAMILY_DEBERTA_V2) sits
 * in turbo_backend_model.tensors: these embedding tensors first, then each
 * layer's in the TURBO_BERT_* layer order, so layer l's tensor r is at
 * TURBO_DEBERTA_EMBEDDING_TENSORS + l * TURBO_BERT_LAYER_TENSORS + r. The
 * relative table is normalized by its own LayerNorm, and every layer's
 * query and key projections also project its rows (shared keys). */
#define TURBO_DEBERTA_WORD_EMBEDDINGS        0   /* [vocab_size, hidden] */
#define TURBO_DEBERTA_EMBEDDINGS_LN_WEIGHT   1
#define TURBO_DEBERTA_EMBEDDINGS_LN_BIAS     2
#define TURBO_DEBERTA_RELATIVE_EMBEDDINGS    3   /* [2 * position_buckets, hidden] */
#define TURBO_DEBERTA_RELATIVE_LN_WEIGHT     4
#define TURBO_DEBERTA_RELATIVE_LN_BIAS       5
#define TURBO_DEBERTA_EMBEDDING_TENSORS      6

/* Where each tensor of a ModernBERT encoder (TURBO_FAMILY_MODERNBERT) sits
 * in turbo_backend_model.tensors: these embedding tensors first, then each
 * layer's, so layer l's tensor r is at TURBO_MODERNBERT_EMBEDDING_TENSORS
 * + l * TURBO_MODERNBERT_LAYER_TENSORS + r. No tensor has a bias, and every
 * norm is LayerNorm with a weight alone. Each layer is pre-norm:
 * x += attn_out(attention(qkv(attn_ln(x)))), then
 * x += ffn_out(act(y[0..i]) * y[i..2i]) for y = ffn_in(ffn_ln(x)) and i
 * intermediate (upstream's `input, gate = Wi(x).chunk(2)`); final_norm follows
 * the last layer. Layer 0 has no attn_ln: its entry's data is NULL and
 * bytes 0, and its attention reads x. */
#define TURBO_MODERNBERT_WORD_EMBEDDINGS        0   /* [vocab_size, hidden] */
#define TURBO_MODERNBERT_EMBEDDINGS_LN_WEIGHT   1
#define TURBO_MODERNBERT_FINAL_NORM_WEIGHT      2
#define TURBO_MODERNBERT_EMBEDDING_TENSORS      3

#define TURBO_MODERNBERT_ATTN_LN_WEIGHT   0   /* layer 0: absent */
#define TURBO_MODERNBERT_QKV_WEIGHT       1   /* [3 * hidden, hidden]: Q's rows, K's, V's */
#define TURBO_MODERNBERT_ATTN_OUT_WEIGHT  2   /* [hidden, hidden] */
#define TURBO_MODERNBERT_FFN_LN_WEIGHT    3
#define TURBO_MODERNBERT_FFN_IN_WEIGHT    4   /* [2 * intermediate, hidden]: the activated half's
                                                 rows, then the linear half's */
#define TURBO_MODERNBERT_FFN_OUT_WEIGHT   5   /* [hidden, intermediate] */
#define TURBO_MODERNBERT_LAYER_TENSORS    6

/* Where each tensor of a nomic-bert encoder (TURBO_FAMILY_NOMIC_BERT) sits:
 * these embedding tensors first (word plus token type, then LayerNorm; no
 * position table), then each layer's, so layer l's tensor r is at
 * TURBO_NOMIC_EMBEDDING_TENSORS + l * TURBO_NOMIC_LAYER_TENSORS + r. Each
 * layer is post-norm, as BERT's: x = attn_ln(x + attn_out(attention(qkv(x)))),
 * then x = ffn_ln(x + ffn_out(act(ffn_gate(x)) * ffn_up(x))). The
 * projections have no bias; the LayerNorms have one. */
#define TURBO_NOMIC_WORD_EMBEDDINGS        0   /* [vocab_size, hidden] */
#define TURBO_NOMIC_TOKEN_TYPE_EMBEDDINGS  1   /* [token_types, hidden] */
#define TURBO_NOMIC_EMBEDDINGS_LN_WEIGHT   2
#define TURBO_NOMIC_EMBEDDINGS_LN_BIAS     3
#define TURBO_NOMIC_EMBEDDING_TENSORS      4

#define TURBO_NOMIC_QKV_WEIGHT       0   /* [3 * hidden, hidden]: Q's rows, K's, V's */
#define TURBO_NOMIC_ATTN_OUT_WEIGHT  1   /* [hidden, hidden] */
#define TURBO_NOMIC_ATTN_LN_WEIGHT   2
#define TURBO_NOMIC_ATTN_LN_BIAS     3
#define TURBO_NOMIC_FFN_GATE_WEIGHT  4   /* [intermediate, hidden]: fc12, the activated half */
#define TURBO_NOMIC_FFN_UP_WEIGHT    5   /* [intermediate, hidden]: fc11, the linear half */
#define TURBO_NOMIC_FFN_OUT_WEIGHT   6   /* [hidden, intermediate] */
#define TURBO_NOMIC_FFN_LN_WEIGHT    7
#define TURBO_NOMIC_FFN_LN_BIAS      8
#define TURBO_NOMIC_LAYER_TENSORS    9

/* The rotary families' encoder parts, in turbo_backend_model's mlp,
 * activation and norm. A gated MLP is out(act(gate x) * up x), GeGLU
 * with GELU (erf) and SwiGLU with SiLU (x * sigmoid(x)). */
#define TURBO_MLP_DENSE            1
#define TURBO_MLP_GATED            2
#define TURBO_ACTIVATION_GELU_ERF  1
#define TURBO_ACTIVATION_SILU      2
#define TURBO_NORM_LAYER           1   /* LayerNorm, weight and bias */
#define TURBO_NORM_LAYER_NO_BIAS   2   /* LayerNorm, weight alone */
#define TURBO_NORM_RMS             3

/* Where each tensor of a static model sits in turbo_backend_model.tensors.
 * A row's vector is computed from its tokens alone, with no encoder
 * (docs/static.md): each live token's table row (the
 * row its mapping names, when there is a mapping) times the token's weight
 * (1 when there are no weights), the mean of those over the live tokens
 * (the zero vector when there are none), then the row's output_dim cut
 * and normalize. CLS pooling takes the row's first column and LAST its
 * last live token instead of the mean. The embeddings are F32, F16, BF16,
 * F64 or I8 (an I8 value is the number it holds); the weights F32, F16 or
 * F64; the mapping I32 or I64, each value under the table's rows, checked
 * by the core. Each tensor's dtype is its own. A model without weights or
 * a mapping has that entry's data NULL and bytes 0. hidden is the table's
 * width; layers, heads, intermediate and max_positions are 0, token_types
 * is 1. */
#define TURBO_STATIC_EMBEDDINGS    0   /* [rows, hidden]: rows is vocab_size without a mapping */
#define TURBO_STATIC_WEIGHTS       1   /* [vocab_size], or absent */
#define TURBO_STATIC_MAPPING       2   /* [vocab_size], token id to table row, or absent */
#define TURBO_STATIC_TENSORS       3

/* The model families a model may be. */
#define TURBO_FAMILY_BERT    1   /* GELU (erf), absolute positions, post-LayerNorm */
#define TURBO_FAMILY_ROBERTA 2   /* as BERT, the positions counted from position_offset */
#define TURBO_FAMILY_STATIC  3   /* one vector per vocabulary entry, no encoder: TURBO_STATIC_* */
#define TURBO_FAMILY_DEBERTA_V2 4 /* DeBERTa-v2/v3 shared-key disentangled attention over
                                     log-bucketed relative positions, no absolute positions
                                     or token types: TURBO_DEBERTA_* */
#define TURBO_FAMILY_MODERNBERT 5 /* rotary positions, alternating sliding-window and full
                                     attention, gated MLP, pre-norm: TURBO_MODERNBERT_* */
#define TURBO_FAMILY_NOMIC_BERT 6 /* rotary positions, gated MLP, post-norm, token types:
                                     TURBO_NOMIC_* */

/* An artifact's format, as docs/bundle.md's artifacts[].format names it.
 * turbo_backend.formats has bit TURBO_FORMAT_BIT(f) set for each format f
 * the backend's model_load takes. The core hands a backend
 * FORMAT_SAFETENSORS, FORMAT_OPENVINO_IR and FORMAT_HEF; it never chooses
 * an artifact of the other formats for any backend. */
#define TURBO_FORMAT_SAFETENSORS 1   /* raw weights: tensors, no artifact bytes */
#define TURBO_FORMAT_OPENVINO_IR 2
#define TURBO_FORMAT_HEF         3   /* a Hailo compiled graph: one file, as artifact */
#define TURBO_FORMAT_GGUF        4
#define TURBO_FORMAT_ONNX        5
#define TURBO_FORMAT_HEF_PAIR    6   /* two ordered Hailo-8 DeBERTa encoder stages */
#define TURBO_FORMAT_BIT(f) (1u << ((f) - 1u))

/* Where an artifact's graph starts and stops (docs/bundle.md,
 * artifacts[].graph_input and graph_output). */
#define TURBO_INPUT_TOKEN_IDS       1   /* ids, mask and types as the rows give them */
#define TURBO_INPUT_EMBEDDINGS      2   /* the word-embedding rows gathered by id, before the
                                           position and token type embeddings are added and
                                           before the embeddings LayerNorm; the graph owns
                                           everything after, and computes token type 0 only */
#define TURBO_OUTPUT_HIDDEN_STATES  1   /* the last layer's hidden states, [batch, seq, hidden];
                                           pooling and normalize are the backend's to add */
#define TURBO_OUTPUT_EMBEDDINGS     2   /* the pooled, normalized vectors, [batch, dim]: the graph
                                           carries the embed block's pooling and normalization.
                                           Only graphs no backend runs (an ONNX export) stop here */

/* What a kernel computes in: the classes a precision may run, as bits. A
 * backend's kernel variant computes in exactly one; the core allows a
 * session's precision a set (turbo_backend_tuning.numerics_allowed), and
 * a variant outside the set is never launched, timed or forced. */
#define TURBO_NUMERIC_F32_FMA        1   /* F32 operands, F32 FMAs */
#define TURBO_NUMERIC_TF32           2   /* F32 operands rounded to TF32 on tensor cores, F32 sums */
#define TURBO_NUMERIC_F16_F32ACC     4   /* F16 operands, F32 sums */
#define TURBO_NUMERIC_F16_CHUNKACC   8   /* F16 operands, F16 sums within a k chunk, F32 across chunks */

/* The core's tuning policy and cache for a session, and what the backend
 * chose: passed to session_create_tuned, in and out. Grows at its end
 * under struct_size. */
typedef struct turbo_backend_tuning {
    uint32_t    struct_size;
    /* In. */
    uint32_t    mode;              /* TURBO_AUTOTUNE_OFF, ON or RETUNE; never RUNTIME */
    uint32_t    budget_ms;         /* the time the backend may spend measuring; 0 when OFF */
    uint32_t    numerics_allowed;  /* TURBO_NUMERIC_* bits the precision allows: the core's
                                      table, which only a decision widens */
    const char *cached;            /* the choices string an earlier session reported for this
                                      key, NUL-terminated, or NULL: the incumbent every
                                      candidate must beat by the backend's margin */
    /* Out: filled by the backend before it returns TURBO_OK. */
    uint32_t    tuned;             /* TURBO_TUNED_* */
    uint32_t    tune_ms;
    char        choices[TURBO_CHOICES_LEN];   /* NUL-terminated session choices or execution mode,
                                                empty when the backend reports neither */
    /* Out, may be NULL: the timings the choice was made on, for the cache
     * and the record, as "<bin>/<knob>/<variant>=<min ms>" lines separated
     * by "\n", at most timings_len bytes with the NUL; the backend writes
     * what fits and never fails for want of room. */
    char       *timings;
    uint32_t    timings_len;
    uint32_t    numerics_used;     /* numerics_allowed as the backend's own experiment variables
                                      widened it, for the record and the log. A session where it
                                      differs from numerics_allowed is never cached */
} turbo_backend_tuning;

/* One tensor, in the bytes the core read from the weights file and checked
 * against the manifest's hash. Packed row-major, little-endian. */
typedef struct turbo_backend_tensor {
    const char *name;       /* its name in the weights file, for messages */
    const void *data;       /* aligned to at least the dtype's element size */
    uint64_t    shape[2];   /* entries past ndim are 0 */
    uint32_t    ndim;       /* 1 or 2 */
    uint32_t    dtype;      /* TURBO_DTYPE_*: the model's dtype; a static model's
                               tensors each have their own */
    uint64_t    bytes;
} turbo_backend_tensor;

/* The artifact rule 6 of docs/bundle.md chose, as model_load receives it.
 * layers through layer_norm_eps are the manifest's architecture, whatever
 * the format; for a static model, its static_embedding block, as
 * TURBO_STATIC_* says.
 *
 *   FORMAT_SAFETENSORS  graph_input TOKEN_IDS; tensors holds every tensor
 *                       of the family, in its TURBO_BERT_* or
 *                       TURBO_STATIC_* order; artifact NULL,
 *                       artifact_bytes 0.
 *   FORMAT_HEF          artifact is the one file's bytes, as hashed. With
 *                       graph_input EMBEDDINGS, tensors holds the
 *                       host_weights artifact's embedding tensors,
 *                       tensor_count TURBO_BERT_EMBEDDING_TENSORS in the
 *                       usual order, for the lookup the backend does on
 *                       the host; with TOKEN_IDS, tensors is NULL and
 *                       tensor_count 0.
 *   FORMAT_HEF_PAIR     artifact holds blocks 1 through 6, artifact2 holds
 *                       blocks 7 through 12; both take embedding rows.
 *                       The second receives the first stage's hidden states.
 *   FORMAT_OPENVINO_IR  artifact is the first file's bytes (the IR's xml)
 *                       and artifact2 the second's (its weights, the
 *                       .bin), both as hashed. tensors is as for a HEF:
 *                       the host_weights artifact's embedding tensors
 *                       with graph_input EMBEDDINGS, NULL with TOKEN_IDS.
 *
 * artifact and artifact2, like each tensor's data, stay where they are,
 * unchanged, until model_release returns.
 *
 * Like the table, this struct grows only at its end, and struct_size says
 * how much of it the core filled. A backend reads a field appended after
 * the first release (artifact2 and artifact2_bytes) only when struct_size
 * covers it, and one that needs it refuses a load whose struct ends
 * before. */
typedef struct turbo_backend_model {
    uint32_t    struct_size;
    uint32_t    family;           /* TURBO_FAMILY_*, which says how tensors is laid out */
    uint32_t    dtype;            /* every tensor's: TURBO_DTYPE_F32, F16 or BF16; 0 when
                                     tensor_count is 0 */
    uint32_t    layers;
    uint32_t    hidden;
    uint32_t    heads;
    uint32_t    intermediate;
    uint32_t    vocab_size;
    uint32_t    max_positions;
    uint32_t    token_types;
    double      layer_norm_eps;
    uint32_t    tensor_count;     /* BERT: TURBO_BERT_EMBEDDING_TENSORS + layers * TURBO_BERT_LAYER_TENSORS
                                     for raw weights; as above for a HEF */
    uint32_t    position_offset;  /* the position table row a row's first token reads: 0 for
                                     BERT, the padding id plus one for RoBERTa */
    const turbo_backend_tensor *tensors;
    uint32_t    format;           /* TURBO_FORMAT_*, one turbo_backend.formats lists */
    uint32_t    graph_input;      /* TURBO_INPUT_* */
    uint32_t    graph_output;     /* TURBO_OUTPUT_* */
    uint32_t    compute_dtype;    /* TURBO_DTYPE_* the compilation fixed; 0 where the manifest
                                     fixes none, as for raw weights */
    uint32_t    fixed_seq;        /* the shape compiled in; 0 is dynamic */
    uint32_t    fixed_batch;      /* rows a frame holds; 0 is dynamic. Not a session limit:
                                     the backend runs as many frames as a batch needs */
    const void *artifact;         /* the compiled artifact's bytes; NULL for raw weights */
    uint64_t    artifact_bytes;
    const void *artifact2;        /* a second file's bytes: IR weights or the second HEF;
                                     NULL for every one-file format */
    uint64_t    artifact2_bytes;
    /* A token head, which only a backend whose table sets token_head is
     * given: on a TASK_EXTRACTIVE_QA model, the span head, a linear layer
     * whose weight is head[0], [head_out, hidden] F32, and bias head[1],
     * [head_out] F32. NULL, with head_out 0, on every other model. */
    const turbo_backend_tensor *head;
    uint32_t    head_out;         /* 2 for the span head: start, then end */
    uint32_t    lookahead;        /* keys a query attends to past itself, 0 for the whole
                                     row; the core loads a banded model on the CPU, CUDA,
                                     Level Zero and Metal only */
    uint32_t    position_buckets;       /* TURBO_FAMILY_DEBERTA_V2: half the relative table's
                                           rows; 0 for every other family */
    uint32_t    max_relative_positions; /* TURBO_FAMILY_DEBERTA_V2: the distance the log buckets
                                           reach; 0 for every other family */
    /* The SHA-256 the manifest records for artifact's and artifact2's
     * file, which the core checked the bytes against before this call;
     * all zero for raw weights and for a file that is absent. A backend
     * reads them only when struct_size covers them. */
    uint8_t     artifact_sha256[32];
    uint8_t     artifact2_sha256[32];
    /* The rotary families' (TURBO_FAMILY_MODERNBERT, TURBO_FAMILY_NOMIC_BERT)
     * fields, 0 and NULL for every other family. A backend reads them only
     * when struct_size covers them, and refuses a rotary family when it
     * does not. Positions are each row's own column indices. */
    double      rope_global_theta;  /* the rotary base on full-attention layers */
    double      rope_local_theta;   /* on sliding-window layers; the global one without them */
    const float *rope_table;        /* the core's cos/sin table, [2 (global, local)]
                                       [2 (cos, sin)][max_positions][rope_pairs] F32: entry
                                       (p, i) is cos or sin of p * theta^(-2i / head width)
                                       as transformers computes it: the exponent, the inverse
                                       frequency and the angle each rounded to F32, then cos
                                       and sin of that angle, within 2 ULP of upstream's (an
                                       F64 angle would differ from upstream's by up to 4e-4 at
                                       position 8192). Column i of a head rotates with column
                                       i + rope_pairs (rotate_half) */
    uint32_t    rope_pairs;         /* half a head's width */
    uint32_t    mlp;                /* TURBO_MLP_* */
    uint32_t    activation;         /* TURBO_ACTIVATION_* */
    uint32_t    norm;               /* TURBO_NORM_* */
    uint32_t    attention_window;   /* a sliding-window layer's total width: query i reads
                                       keys j with |i - j| <= attention_window / 2; 0 for
                                       every layer full */
    uint32_t    global_every;       /* layer l is full iff l % global_every == 0; 0 with
                                       attention_window 0 */
} turbo_backend_model;

/* A session as session_open receives it: turbo_session_desc's fields with
 * every 0 resolved, and the task. Like the table, this struct grows only
 * at its end under struct_size. */
typedef struct turbo_backend_session_desc {
    uint32_t struct_size;
    uint32_t task;         /* TURBO_TASK_* */
    uint32_t max_batch;    /* within the model's, never 0 */
    uint32_t max_seq;      /* within the model's, never 0 */
    uint32_t precision;    /* TURBO_PRECISION_* */
    uint32_t cpu_threads;  /* turbo_session_desc.cpu_threads as given: 0 leaves the count
                              to the backend (TURBO_CPU_THREADS, else one per processor).
                              A backend whose device is not a CPU refuses any other value
                              with TURBO_E_UNSUPPORTED_OPTION and turbo_error.field 6 */
    uint32_t max_ranges;   /* the most ranges one embed_write_ranges holds, 1 to
                              max_batch * max_seq: the session's output holds
                              max(max_batch, max_ranges) rows of hidden F32 */
    uint32_t reserved;
} turbo_backend_session_desc;

/* Rows for an embed run, as the core hands them to embed_write, [batch,
 * seq] int32 with row_stride elements between row starts. The core has
 * checked every value: each id is below vocab_size, each type below
 * token_types, each mask entry 0 or 1 with at least one 1 per row (on a
 * TURBO_FAMILY_STATIC model a row written as text may have none: its text
 * gave no tokens, and its vector is the zero vector), batch
 * and seq within the session's, and the options resolved from
 * turbo_embed_options against the bundle, so none of them is a MODEL
 * value. A backend on a TURBO_INPUT_EMBEDDINGS artifact refuses rows with
 * a type other than 0 with TURBO_E_UNSUPPORTED_OPTION (docs/bundle.md,
 * "Graph inputs"). */
typedef struct turbo_backend_embed_rows {
    uint32_t       struct_size;
    uint32_t       batch;
    uint32_t       seq;
    uint32_t       row_stride;   /* at least seq */
    const int32_t *ids;
    const int32_t *mask;
    const int32_t *types;        /* NULL for all zero */
    uint32_t       pooling;      /* TURBO_POOLING_MEAN, CLS or LAST */
    uint32_t       normalize;    /* TURBO_NORMALIZE_NONE or L2 */
    uint32_t       output_dim;   /* the first output_dim values of each vector, 1 to hidden */
    uint32_t       head;         /* 1 on a range write to a model loaded with a head: each
                                    range's vector, the mean of all hidden values with no
                                    normalization, goes through the head, its sums in F64,
                                    and the run's output is [count, head_out]; output_dim is
                                    then head_out and normalize NONE. 0 everywhere else */
    uint32_t       taps;         /* 0 or 1: the final layer's states. T > 1 on a range write
                                    (turbo_embed_write_layer_ranges): each range pooled from
                                    each of the last T layers, the run's output [T, count,
                                    output_dim], the last block the final layer's. The core
                                    passes T > 1 only to a backend whose cell sets field
                                    9's bit, on a family that takes it;
                                    head is then 0 and T * count at most max_ranges */
    uint32_t       tap_alone;    /* 0, or 1 with T > 1: the first of those T layers alone,
                                    layer L - T + 1, the run's output [count, output_dim],
                                    what a model cut after that layer writes; the backend
                                    need not run the layers after it. The core passes 1
                                    only to a backend whose cell sets field 10's bit, and
                                    count is then at most max_ranges */
} turbo_backend_embed_rows;

/* What a run produced and what it cost: turbo_result_info's fields that
 * only the backend knows. */
typedef struct turbo_backend_run {
    uint32_t struct_size;
    uint32_t placement;       /* TURBO_PLACE_* of output */
    void    *output;          /* the session's buffer, as buffer_alloc gives one, holding [batch,
                                 output_dim] F32 packed; handed to buffer_export, never to
                                 buffer_release. It holds the vectors until the next embed_write,
                                 and the core writes nothing to the session while a result is held */
    void    *host;            /* output's host address; NULL for TURBO_PLACE_DEVICE */
    uint64_t h2d_bytes;       /* bytes sent to the device for this run, by embed_write too */
    uint64_t d2h_bytes;       /* bytes brought back by the run */
    uint64_t host_allocs;     /* heap allocations the backend made in session_run */
    uint64_t device_allocs;   /* device allocations it made in session_run */
    uint32_t stage[TURBO_STAGE_MAX];   /* TURBO_STAGE_* by the task's stage index */
} turbo_backend_run;

typedef struct turbo_backend {
    uint32_t    struct_size;
    uint32_t    reserved;
    const char *name;              /* turbo_device_info.backend and the manifest's backends[] */
    const char *runtime_version;   /* the vendor runtime this build linked; "" where there is none */

    int32_t (*device_count)(uint32_t *out, turbo_error *err);
    /* ordinal < device_count. Fills every field but struct_size and
     * backend, which the core writes from name. Called again on every
     * turbo_runtime_device_info, so memory_free is current. */
    int32_t (*device_info)(uint32_t ordinal, turbo_device_info *out, turbo_error *err);
    /* What this backend has built for (task, precision) on the device.
     * status is TURBO_CAP_EXPERIMENTAL or TURBO_CAP_UNSUPPORTED; dtype is
     * the compute dtype the precision resolves to and options_honored is
     * as in turbo_capability, both read only when status is EXPERIMENTAL.
     * The core honors the options it applies before the backend sees the
     * rows (for embed: truncate, max_tokens and prompt_role) and sets
     * their bits itself; the backend sets the bits of those its run takes,
     * embed's layers (field 9) where its range writes take taps above 1,
     * and layer_alone (field 10) where they take tap_alone;
     * reason (NUL-terminated, reason_len bytes) says why it is not
     * EXPERIMENTAL, else is empty. */
    int32_t (*capability)(uint32_t ordinal, uint32_t task, uint32_t precision,
                          uint32_t *status, uint32_t *dtype, uint32_t *options_honored,
                          char *reason, uint32_t reason_len, turbo_error *err);

    /* Contexts and buffers. NULL where the backend has none. */

    /* A context on the device. log (which may be NULL) and log_user_data
     * are the runtime's, for the warnings of this context and its buffers.
     * *out is the backend's own, handed back to buffer_alloc and
     * buffer_import. */
    int32_t (*context_create)(uint32_t ordinal, turbo_log_fn log, void *log_user_data,
                              void **out, turbo_error *err);
    void    (*context_release)(void *ctx);
    /* host receives the memory's host address for HOST, PINNED and SHARED
     * placements, and NULL for DEVICE. *out is the backend's own, handed
     * back to buffer_export and buffer_release. */
    int32_t (*buffer_alloc)(void *ctx, const turbo_buffer_desc *desc,
                            void **out, void **host, turbo_error *err);
    /* As buffer_alloc, over memory the caller owns: nothing is copied and
     * nothing of the caller's is freed on release. */
    int32_t (*buffer_import)(void *ctx, const turbo_buffer_desc *desc, const turbo_native_handle *handle,
                             void **out, void **host, turbo_error *err);
    void    (*buffer_release)(void *buf);
    /* Fills every field of out but struct_size. */
    int32_t (*buffer_export)(void *buf, uint32_t kind, turbo_native_handle *out, turbo_error *err);

    /* Models. NULL where the backend has none. */

    /* A model's weights on the context's device. The core has checked every
     * tensor's name, dtype and shape against the manifest. desc and its
     * tensors array are valid for the call; the bytes each tensor's data
     * points to stay where they are, unchanged, until model_release
     * returns, so a backend on host memory reads them in place rather than
     * copying them. A backend whose device has its own memory copies them
     * there: that copy is the load. A vendor failure is TURBO_E_RUNTIME with
     * the vendor's text. *out is the backend's own, handed back to
     * model_release. */
    int32_t (*model_load)(void *ctx, const turbo_backend_model *desc, void **out, turbo_error *err);
    void    (*model_release)(void *model);

    /* Sessions. NULL where the backend runs no task. */

    /* A session of task on a model: every byte it needs to run max_batch
     * rows of max_seq tokens, allocated here, so that a run allocates
     * nothing. The core has resolved 0 in turbo_session_desc to the
     * model's values, and checked they are within the model's. precision
     * is TURBO_PRECISION_*; *compute_dtype receives the TURBO_DTYPE_* it
     * resolves to on this model. Weights converted to another dtype are
     * the model's, as turbo.h says, made here on first need and shared. A
     * precision the backend cannot compute this model in is
     * TURBO_E_UNSUPPORTED_OPTION with turbo_error.field 3. *out is the
     * backend's own, handed back to the functions below. */
    int32_t (*session_create)(void *model, uint32_t task, uint32_t max_batch, uint32_t max_seq,
                              uint32_t precision, uint32_t *compute_dtype, void **out, turbo_error *err);
    void    (*session_release)(void *session);
    /* The rows and options of the next run, which replace any written
     * before. rows and the arrays it points to are valid for the call: a
     * backend keeps what it needs, sending it to its device if it has one.
     * NULL where the backend does not embed. */
    int32_t (*embed_write)(void *session, const turbo_backend_embed_rows *rows, turbo_error *err);
    /* Run what was last written; the core calls it once per write. out's
     * struct_size is set and stage[TURBO_EMBED_STAGE_TOKENIZE] is filled
     * in; the backend fills in the rest. */
    int32_t (*session_run)(void *session, turbo_backend_run *out, turbo_error *err);

    /* Reads. NULL where every buffer the backend gives has a host address. */

    /* Copy the first bytes of a buffer with no host address (a
     * TURBO_PLACE_DEVICE one: a session's output, say) to dst, host memory
     * the caller owns, and return once they are there. The core calls it
     * for turbo_result_read, after the run that wrote the buffer returned,
     * and counts the bytes in d2h_bytes. */
    int32_t (*buffer_read)(void *buf, void *dst, uint64_t bytes, turbo_error *err);

    /* Formats. */

    /* TURBO_FORMAT_BIT of each TURBO_FORMAT_* model_load takes. 0 is
     * FORMAT_SAFETENSORS alone, as for a table that ends before this. Rule
     * 6 of docs/bundle.md chooses only an artifact whose format is here. */
    uint32_t formats;
    uint32_t reserved2;

    /* Tuned sessions. NULL where the backend has one path. */

    /* session_create with the core's tuning: a backend that offers it is
     * called through it, and session_create is then never called. With
     * tuning->mode ON or RETUNE the backend may spend about budget_ms
     * timing its kernel variants for this session, using the context's
     * log function, and takes the fastest whose numeric class is in
     * numerics_allowed; OFF, it takes its built-in choices. Its own
     * environment variables force choices in every mode, and a forced
     * variant outside numerics_allowed is TURBO_E_UNSUPPORTED_OPTION with
     * turbo_error.field 3. It fills the out fields whatever the mode.
     * tuning is valid for the call. */
    int32_t (*session_create_tuned)(void *model, uint32_t task, uint32_t max_batch, uint32_t max_seq,
                                    uint32_t precision, turbo_backend_tuning *tuning,
                                    uint32_t *compute_dtype, void **out, turbo_error *err);

    /* Sessions with every field of turbo_session_desc, and late pooling.
     * NULL where the backend has neither. */

    /* session_create_tuned with the session's whole description: a backend
     * that offers it is called through it, and session_create and
     * session_create_tuned are then never called. tuning is as for
     * session_create_tuned, and comes in with its out fields set to the
     * one-path values (TURBO_TUNED_DEFAULT, 0 and an empty choices), so a
     * backend with one path leaves them alone. The session's output holds
     * max(max_batch, max_ranges) rows, for the vectors of the one write
     * or the other. desc is valid for the call. */
    int32_t (*session_open)(void *model, const turbo_backend_session_desc *desc, turbo_backend_tuning *tuning,
                            uint32_t *compute_dtype, void **out, turbo_error *err);
    /* embed_write with count ranges of the rows' tokens, 1 to the
     * session's max_ranges, each checked by the core as turbo.h says (row
     * under batch, start < end <= seq, a live token inside), with pooling
     * TURBO_POOLING_MEAN: the run then writes one vector per range, in
     * range order, the mean over the range's live tokens' final hidden
     * states, cut to output_dim and normalized as rows says, and its
     * output is [count, output_dim]. ranges is valid for the call. NULL
     * where the backend pools no ranges, and the core then refuses the
     * write with TURBO_E_UNSUPPORTED naming the backend. */
    int32_t (*embed_write_ranges)(void *session, const turbo_backend_embed_rows *rows,
                                  const turbo_token_range *ranges, uint32_t count, turbo_error *err);

    /* Token heads. */

    /* 1 when model_load takes turbo_backend_model.head and
     * embed_write_ranges applies it to the vectors it pools when
     * rows.head is 1; 0 where the core applies a head on the host, from
     * the range vectors the backend writes. Only a backend that offers
     * embed_write_ranges sets it. */
    uint32_t token_head;
    uint32_t reserved3;

    /* On-device int8 and ubinary codes of the first rows * dim F32 values
     * of buf (a DEVICE or SHARED buffer), matching core/src/quantize.rs
     * bit for bit. Quantization is TURBO_QUANTIZE_INT8 or
     * TURBO_QUANTIZE_UBINARY. int8_ranges is host [2, dim] f32 (mins then
     * maxes) for INT8 and ignored for UBINARY. The codes replace the
     * leading bytes of buf (rows * dim bytes for INT8, rows *
     * ((dim + 7) / 8) for UBINARY); a temporary device buffer holds the
     * codes while the kernel runs so the write never races the read.
     * NULL where the backend has no such kernels. The core calls it
     * after session_run for a quantized write whose vectors sit in
     * device or shared memory, then buffer_read (or a host copy of a
     * shared buffer) of only the codes. A backend whose buf is DEVICE
     * memory refuses TURBO_E_INTERNAL, naming the row and dimension, when
     * any of the values is NaN or infinite, since the core cannot see them
     * (cuda and levelzero do); the core checks SHARED values on the host
     * before it calls. When run is not NULL the call adds its own
     * allocations to its host_allocs and device_allocs, the bytes it
     * sends to the device (the int8 ranges, where the device has memory
     * of its own) to its h2d_bytes, and any bytes it reads back to its
     * d2h_bytes. */
    int32_t (*buffer_quantize)(void *buf, uint32_t quantization, const float *int8_ranges,
                               uint32_t rows, uint32_t dim, turbo_backend_run *run, turbo_error *err);
} turbo_backend;

#ifdef __cplusplus
}
#endif

#endif /* TURBO_BACKEND_H */
