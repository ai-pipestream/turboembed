/* SPDX-License-Identifier: Apache-2.0
 *
 * TurboEmbed C interface. Hand-written. This file is the design; the code
 * follows it.
 *
 * First cut: text embedding, tokens in and vectors out, on one device. The
 * other tasks and chunking are added here when they are built, not before,
 * by the rule under "Tasks" below.
 *
 * Conventions
 *   - Every struct the caller fills or receives starts with
 *     uint32_t struct_size = sizeof(struct). The library reads and writes
 *     only fields below that size. A size it does not know is
 *     TURBO_E_INVALID_STRUCT_SIZE. A struct grows only at its end, and a
 *     size an earlier version of this file had stays known.
 *   - Enumerations are uint32_t constants. An unknown value is
 *     TURBO_E_INVALID_ENUM. Nothing is mapped to a default.
 *   - Strings are UTF-8 views (turbo_text), valid for the call. Bad UTF-8 is
 *     TURBO_E_INVALID_UTF8.
 *   - Every function returns a status code. Details go to the caller-owned
 *     turbo_error, which may be NULL. There is no error state shared between
 *     threads; turbo_last_error_message is a separate per-thread diagnostic.
 *   - Handles are opaque and reference counted. A child keeps its parent
 *     alive. Release functions accept NULL.
 *   - Runtime, context, model, tokenizer, analyzer and analysis_result may be
 *     used from any thread. A session and its results have one owner at a
 *     time; a second call on a busy session returns TURBO_E_BUSY.
 *   - An option the backend cannot honor for this model on this device
 *     fails the call with TURBO_E_UNSUPPORTED_OPTION and turbo_error.field
 *     naming the field (1-based). Nothing is ignored, clamped or replaced.
 *   - There is no fake device. Every device listed is real hardware.
 *
 * Tasks
 *   - A bundle has one task. turbo_model_load reads it from the manifest and
 *     turbo_model_info.task reports it. A session and its results belong to
 *     that task. Calling another task's function on it is
 *     TURBO_E_UNSUPPORTED_TASK.
 *   - A task is added by a change to this file alone, made before any of its
 *     code. It adds exactly these, named after the task, and changes nothing
 *     an earlier task uses:
 *
 *       what                 name                        rule
 *       task number          TURBO_TASK_<TASK>           next free number, never reused
 *       options              turbo_<task>_options        struct_size first, then fields
 *                                                        numbered from 1; 0 in every field
 *                                                        is what the bundle says
 *       write                turbo_<task>_write_<input>  one per input shape, each taking
 *                                                        the session and the task's options
 *       read                 turbo_<task>_read_<what>    only when the output is not one
 *                                                        [batch, dim] block, which
 *                                                        turbo_result_read and
 *                                                        turbo_result_buffer already give
 *       stages               TURBO_<TASK>_STAGE_*        in pipeline order from 0, and
 *                                                        TURBO_<TASK>_STAGE_COUNT, at most
 *                                                        TURBO_STAGE_MAX
 *       manifest block       "<task>" in docs/bundle.md  the model facts the task needs
 *       model facts          fields at the end of        0 or empty for a model of
 *                            turbo_model_info            another task; that 0 is not an
 *                                                        option value
 *       tokenizer            turbo_tokenizer_encode_     only when the input is not one
 *                            <input>                     text per row (pairs, say); the
 *                                                        manifest template gets the
 *                                                        matching form
 *
 *   - turbo_session_run, turbo_result_get_info, turbo_result_read and
 *     turbo_result_buffer serve every task. turbo_result_info.stage_count
 *     says how many entries of stage[] the task uses; the rest are
 *     TURBO_STAGE_UNUSED.
 *   - turbo_capability.options_honored and turbo_error.field count the
 *     fields of the task's own options struct.
 *   - A task whose output is not a finished block per run (generation, with
 *     state kept across calls) gets its own handle, designed with it.
 */

#ifndef TURBO_H
#define TURBO_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---- Handles ----------------------------------------------------------- */

typedef struct turbo_runtime   turbo_runtime;   /* the library, its devices */
typedef struct turbo_context   turbo_context;   /* one device, its memory   */
typedef struct turbo_buffer    turbo_buffer;    /* memory on host or device */
typedef struct turbo_model     turbo_model;     /* a bundle loaded on a context */
typedef struct turbo_session         turbo_session;         /* inputs, one run at a time */
typedef struct turbo_result          turbo_result;          /* outputs of one run       */
typedef struct turbo_tokenizer       turbo_tokenizer;       /* the bundle's tokenizer   */
typedef struct turbo_analyzer        turbo_analyzer;        /* in-process text analysis */
typedef struct turbo_analysis_result turbo_analysis_result; /* analysis spans and graph */

/* ---- Status codes ------------------------------------------------------ */

#define TURBO_OK                      0

#define TURBO_E_INVALID_ARGUMENT      256  /* turbo_error.field may name it */
#define TURBO_E_INVALID_STRUCT_SIZE   257
#define TURBO_E_INVALID_UTF8          258
#define TURBO_E_INVALID_HANDLE        259
#define TURBO_E_INVALID_SHAPE         260
#define TURBO_E_INVALID_STATE         261  /* e.g. run before write */
#define TURBO_E_INVALID_ENUM          262

#define TURBO_E_UNSUPPORTED           512  /* this device cannot; message says what */
#define TURBO_E_UNSUPPORTED_OPTION    513  /* turbo_error.field names the option */
#define TURBO_E_UNSUPPORTED_TASK      514  /* the model or device does not offer it */

#define TURBO_E_OUT_OF_MEMORY         768
#define TURBO_E_BUSY                  769
#define TURBO_E_CAPACITY              771  /* over the session's batch or sequence */

#define TURBO_E_DEVICE_NOT_FOUND     1024
#define TURBO_E_DEVICE_UNAVAILABLE   1025  /* present, but driver or probe failed */
#define TURBO_E_RUNTIME              1026  /* the vendor runtime failed; message has its text */

#define TURBO_E_BUNDLE_NOT_FOUND     1280
#define TURBO_E_BUNDLE_INVALID       1281
#define TURBO_E_BUNDLE_INTEGRITY     1282  /* a file does not match its hash */
#define TURBO_E_BUNDLE_NO_ARTIFACT   1283  /* nothing in it this device can load */

#define TURBO_E_INTERNAL             1536  /* a bug in the library */
#define TURBO_E_PANIC                1537  /* caught at the language boundary */

/* ---- Constants --------------------------------------------------------- */

#define TURBO_DEVICE_CPU   1
#define TURBO_DEVICE_GPU   2   /* discrete */
#define TURBO_DEVICE_IGPU  3   /* integrated, shares memory with the host */
#define TURBO_DEVICE_NPU   4

#define TURBO_TASK_EMBED   1
#define TURBO_TASK_RERANK  2
#define TURBO_PAIR_BERT    1
#define TURBO_PAIR_ROBERTA 2
#define TURBO_TASK_EXTRACTIVE_QA 3

/* turbo_model_info.license_class: the model zoo's licence classes, least
 * to most restrictive (docs/zoo.md). LOCAL_ONLY is fetched only after the
 * user accepts the licence and is never redistributed. */
#define TURBO_LICENSE_CLASS_UNSTATED    0   /* the manifest names no class */
#define TURBO_LICENSE_CLASS_PERMISSIVE  1
#define TURBO_LICENSE_CLASS_LGPL        2
#define TURBO_LICENSE_CLASS_SHARE_ALIKE 3
#define TURBO_LICENSE_CLASS_GPL         4
#define TURBO_LICENSE_CLASS_LOCAL_ONLY  5

/* What a (device, task) cell may say. There is no "planned": a thing that
 * does not run is unsupported. */
#define TURBO_CAP_UNSUPPORTED  0
#define TURBO_CAP_EXPERIMENTAL 1   /* runs; not yet measured against the vendor's best */
#define TURBO_CAP_SUPPORTED    2   /* runs, matches the reference numerically, and the
                                      benchmark record named in the cell exists; the rule
                                      is in docs/benchmarks.md */

#define TURBO_DTYPE_I8    6   /* a compute dtype (a session's or a capability's), a static
                                  model's stored table, or an embed result's int8 codes
                                  (TURBO_QUANTIZE_INT8) */
#define TURBO_DTYPE_U8    7   /* an embed result's packed sign bits (TURBO_QUANTIZE_UBINARY) */
#define TURBO_DTYPE_I32   8
#define TURBO_DTYPE_I64   9   /* a static model's stored token mapping, never a buffer's */
#define TURBO_DTYPE_F16  10
#define TURBO_DTYPE_BF16 11
#define TURBO_DTYPE_F32  12
#define TURBO_DTYPE_F64  13   /* a static model's stored table or weights, never a buffer's */

#define TURBO_PLACE_HOST    1   /* pageable host memory */
#define TURBO_PLACE_PINNED  2   /* page-locked host memory the device can read */
#define TURBO_PLACE_DEVICE  3   /* device memory */
#define TURBO_PLACE_SHARED  4   /* one allocation both can address */
/* A CPU has no memory apart from the host's: on a CPU device HOST, PINNED
 * and SHARED are all host memory, and DEVICE is TURBO_E_UNSUPPORTED. */

/* Entries in turbo_result_info.stage; no task has more stages. */
#define TURBO_STAGE_MAX 16

/* Pipeline stages of an embed run, in order. */
#define TURBO_EMBED_STAGE_TOKENIZE  0
#define TURBO_EMBED_STAGE_UPLOAD    1
#define TURBO_EMBED_STAGE_LOOKUP    2   /* word, position and type embedding lookup */
#define TURBO_EMBED_STAGE_ENCODE    3
#define TURBO_EMBED_STAGE_POOL      4
#define TURBO_EMBED_STAGE_NORMALIZE 5
#define TURBO_EMBED_STAGE_DOWNLOAD  6
#define TURBO_EMBED_STAGE_COUNT     7

/* Where a stage ran. */
#define TURBO_STAGE_UNUSED 0   /* the run had no such stage (rows written as tokens are
                                  not tokenized; a CPU uploads nothing), or the index is
                                  at or past stage_count */
#define TURBO_STAGE_HOST   1
#define TURBO_STAGE_DEVICE 2   /* its own kernel or graph node */
#define TURBO_STAGE_FUSED  3   /* inside the neighbouring stage's kernel */

/* Option values. 0 always means "what the bundle says". */

#define TURBO_TRUNCATE_MODEL 0
#define TURBO_TRUNCATE_NONE  1   /* too long is TURBO_E_CAPACITY */
#define TURBO_TRUNCATE_RIGHT 2
#define TURBO_TRUNCATE_LEFT  3

#define TURBO_PROMPT_NONE     0
#define TURBO_PROMPT_QUERY    1  /* the bundle's query prefix */
#define TURBO_PROMPT_DOCUMENT 2  /* the bundle's document prefix */

#define TURBO_NORMALIZE_MODEL 0
#define TURBO_NORMALIZE_NONE  1
#define TURBO_NORMALIZE_L2    2

#define TURBO_POOLING_MODEL 0
#define TURBO_POOLING_MEAN  1   /* the mean over the tokens whose mask is 1 */
#define TURBO_POOLING_CLS   2   /* the row's first column, whatever its mask */
#define TURBO_POOLING_LAST  3   /* the last token whose mask is 1 */

/* What an embed result's vectors are returned as. The codes are
 * sentence-transformers' quantize_embeddings layout (docs/embeddings.md),
 * made by the core on the host from the cut, normalized f32 vectors. */
#define TURBO_QUANTIZE_MODEL   0   /* the bundle's: F32 */
#define TURBO_QUANTIZE_NONE    1   /* F32 */
#define TURBO_QUANTIZE_INT8    2   /* I8, a byte a dimension: with step = (max - min) / 255,
                                      or 1 where that is 0, a value's code is
                                      clamp(floor((x - min) / step), 0, 255) - 128 */
#define TURBO_QUANTIZE_UBINARY 3   /* U8, (dim + 7) / 8 bytes a row: bit x > 0, eight to a
                                      byte, the first dimension in the top bit, a last
                                      byte padded with 0 bits */

/* How a session computes. The artifact is chosen at load, in manifest
 * order; precision chooses how that artifact computes, never another one. */
#define TURBO_PRECISION_MODEL   0   /* the artifact's compute_dtype if the manifest fixes one,
                                       else the dtype its weights are stored in */
#define TURBO_PRECISION_FASTEST 1   /* the fastest compute dtype this backend has for the
                                       artifact, which may be below the weights' dtype */
#define TURBO_PRECISION_EXACT   2   /* F32 throughout */
/* When a precision computes in a dtype other than the one the weights are
 * stored in, the model keeps one resident copy of its weights per such
 * dtype. The copy is made by the first turbo_session_create that needs it,
 * is shared by every session of that model at that dtype, is released with
 * the model, and is never counted in a result's allocations. A backend may
 * also keep the weights laid out for its kernels (the CPU keeps its linear
 * layers packed, about half the weights' size again); that copy too is made
 * by the first turbo_session_create, shared by every session of the model,
 * released with the model, and never counted in a result's allocations.
 * The session's compute dtype is fixed at turbo_session_create;
 * turbo_session_get_info reports it before any run. */

/* Native memory handle kinds, for import and export. */
#define TURBO_HANDLE_HOST_PTR   1   /* aux unused */
#define TURBO_HANDLE_CUDA_PTR   2   /* aux = device ordinal */
#define TURBO_HANDLE_CL_MEM     3   /* aux = cl_context */
#define TURBO_HANDLE_ZE_USM     4   /* aux = ze_context_handle_t */
#define TURBO_HANDLE_MTL_BUFFER 5   /* aux = MTLDevice */
#define TURBO_HANDLE_DMABUF_FD  6   /* aux unused */

#define TURBO_ERROR_MESSAGE_LEN 496

/* ---- Small types ------------------------------------------------------- */

/* UTF-8 view. ptr may be NULL only when len is 0. Not NUL-terminated. */
typedef struct turbo_text {
    const char *ptr;
    uint64_t    len;
} turbo_text;

/* Caller-owned. On success code is 0 and message[0] is 0. */
typedef struct turbo_error {
    uint32_t struct_size;
    int32_t  code;
    uint32_t field;     /* 1-based field index for the two errors that name one, else 0 */
    char     message[TURBO_ERROR_MESSAGE_LEN];   /* NUL-terminated UTF-8 */
} turbo_error;

/* level: 0 error, 1 warning, 2 info, 3 debug. message is valid for the call. */
typedef void (*turbo_log_fn)(void *user_data, uint32_t level, turbo_text message);

/* ---- Runtime and devices ----------------------------------------------- */

typedef struct turbo_runtime_desc {
    uint32_t     struct_size;
    uint32_t     reserved;
    turbo_log_fn log;             /* may be NULL */
    void        *log_user_data;
} turbo_runtime_desc;

typedef struct turbo_device_info {
    uint32_t struct_size;
    uint32_t kind;               /* TURBO_DEVICE_* */
    uint32_t ordinal;            /* index within its backend */
    uint32_t unified_memory;     /* 1 if host and device share one memory */
    uint64_t memory_total;       /* bytes, 0 if unknown */
    uint64_t memory_free;        /* bytes at query time, 0 if unknown */
    char     arch[32];           /* the label benchmarks are filed under: rtx4080, b70, m2, ...;
                                  * for a CPU the instruction set, and a CPU record is
                                  * filed under arch and name together */
    char     name[128];          /* what the driver calls it */
    char     vendor[64];
    char     backend[32];        /* cuda, levelzero, metal, hailo, npu or cpu */
    char     runtime_version[64];   /* the vendor runtime this build linked */
    char     driver_version[64];    /* empty where there is none */
} turbo_device_info;

/* One cell of the matrix: what (device, task, precision) can do, and the
 * proof. Each precision is its own cell with its own record, so the caller
 * who asks for FASTEST can read what it costs before asking. The numbers are
 * for the bundle the record names; for another bundle, the dtype a precision
 * resolves to is what turbo_session_get_info reports. */
typedef struct turbo_capability {
    uint32_t struct_size;
    uint32_t status;              /* TURBO_CAP_* */
    uint32_t dtype;               /* compute dtype used, TURBO_DTYPE_*; 0 when UNSUPPORTED */
    uint32_t options_honored;     /* bit (i-1) set: field i of the task's options struct is
                                   * honored; 0 when UNSUPPORTED. For embed's field 9
                                   * (layers), whose 0 and 1 every device takes, the bit
                                   * says the device reads the earlier layers of the
                                   * encoder families turbo_embed_write_layer_ranges
                                   * names; a static model has its table alone there.
                                   * Field 10's bit (layer_alone) says the device reads
                                   * one of them alone */
    float    cosine_floor;        /* lowest cosine against the fp32 reference in the record, 0 if none */
    float    speed_ratio;         /* our p50 latency over the fastest reference program's, from the
                                   * record, 0 if none */
    char     benchmark[96];       /* file name of the record that backs SUPPORTED, else empty */
    char     reason[160];         /* why it is not SUPPORTED, else empty */
} turbo_capability;

/* With the levelzero backend, the first call that finds a Level Zero
 * loader may set NEOReadDebugKeys=1 and EnableRecoverablePageFaults=0 in
 * the process's environment, before the drivers start (docs/levelzero.md,
 * page faults). setenv is not safe while another thread is in getenv or
 * setenv, so that call must not race one; to have nothing written, set
 * EnableRecoverablePageFaults yourself, or NEOReadDebugKeys to anything
 * but 1. With the hailo backend on HailoRT 4, the first call that finds a
 * device may set HAILO_DISABLE_IDLE_OPT=1 in the same way (docs/hailo.md,
 * sessions), unless you have set it, to 0 for HailoRT's own behaviour. */
int32_t turbo_runtime_create(const turbo_runtime_desc *desc, turbo_runtime **out, turbo_error *err);
void    turbo_runtime_release(turbo_runtime *rt);

/* The library version and the backends compiled into this build, as a
 * static string, accelerators first and the CPU last: "0.1.0 cuda cpu". */
const char *turbo_version(void);
/* The status constant's name as this file spells it: "TURBO_OK" for 0,
 * "TURBO_E_CAPACITY" for 771, and "TURBO_E_UNKNOWN" for a code this file
 * does not define. The string is static. */
const char *turbo_status_name(int32_t code);
/* The message written by the most recent failing C ABI call on the calling
 * thread, or "" when the most recent call on this thread succeeded. Valid
 * until the next C ABI call on the same thread. */
const char *turbo_last_error_message(void);

int32_t turbo_runtime_device_count(turbo_runtime *rt, uint32_t *out, turbo_error *err);
int32_t turbo_runtime_device_info(turbo_runtime *rt, uint32_t index, turbo_device_info *out, turbo_error *err);
/* precision is TURBO_PRECISION_*. */
int32_t turbo_runtime_capability(turbo_runtime *rt, uint32_t index, uint32_t task, uint32_t precision,
                                 turbo_capability *out, turbo_error *err);

/* The device that will run task fastest here: the highest capability status
 * at TURBO_PRECISION_MODEL, then the best speed_ratio among equals. A CPU is
 * never selected, for any task; name its index explicitly to run on it. Among
 * devices that still tie, the first in device order. reason
 * receives one line saying why, if non-NULL and reason_len is not 0.
 * TURBO_E_DEVICE_NOT_FOUND when nothing offers the task. */
int32_t turbo_runtime_select(turbo_runtime *rt, uint32_t task, uint32_t *out,
                             char *reason, uint32_t reason_len, turbo_error *err);

/* ---- Context and buffers ----------------------------------------------- */

int32_t turbo_context_create(turbo_runtime *rt, uint32_t device, turbo_context **out, turbo_error *err);
void    turbo_context_release(turbo_context *ctx);
int32_t turbo_context_device(turbo_context *ctx, uint32_t *out, turbo_error *err);

typedef struct turbo_native_handle {
    uint32_t struct_size;
    uint32_t kind;        /* TURBO_HANDLE_* */
    uint64_t handle;      /* pointer, cl_mem, fd or object as an integer */
    uint64_t aux;
    uint64_t offset;      /* bytes into the allocation */
} turbo_native_handle;

/* Packed row-major. */
typedef struct turbo_buffer_desc {
    uint32_t struct_size;
    uint32_t placement;   /* TURBO_PLACE_* */
    uint32_t dtype;       /* TURBO_DTYPE_* */
    uint32_t ndim;        /* 1 or 2 */
    uint64_t shape[2];
    uint64_t bytes;       /* 0 = from shape and dtype */
} turbo_buffer_desc;

int32_t turbo_buffer_alloc(turbo_context *ctx, const turbo_buffer_desc *desc, turbo_buffer **out, turbo_error *err);

/* Wrap memory the caller owns. No copy. The caller keeps it alive and
 * unchanged while the buffer is in use. */
int32_t turbo_buffer_import(turbo_context *ctx, const turbo_buffer_desc *desc,
                            const turbo_native_handle *handle, turbo_buffer **out, turbo_error *err);
void    turbo_buffer_release(turbo_buffer *buf);
int32_t turbo_buffer_get_desc(turbo_buffer *buf, turbo_buffer_desc *out, turbo_error *err);

/* A host pointer for HOST, PINNED and SHARED placements; TURBO_E_UNSUPPORTED for DEVICE. */
int32_t turbo_buffer_host_ptr(turbo_buffer *buf, void **out, turbo_error *err);

/* The device's own handle, for a caller that continues on the device. */
int32_t turbo_buffer_export(turbo_buffer *buf, uint32_t kind, turbo_native_handle *out, turbo_error *err);

/* ---- Model ------------------------------------------------------------- */

/* Entries in turbo_model_info.output_dims. */
#define TURBO_OUTPUT_DIMS_MAX 16

typedef struct turbo_model_info {
    uint32_t struct_size;
    uint32_t task;              /* TURBO_TASK_* */
    uint32_t dim;               /* values per output row */
    uint32_t pooling;           /* embed: TURBO_POOLING_* as the bundle says */
    uint32_t normalize;         /* embed: TURBO_NORMALIZE_* as the bundle says */
    uint32_t max_seq;           /* tokens */
    uint32_t max_batch;         /* rows a session may take */
    uint32_t dtype;             /* the artifact's: its compute_dtype if the manifest fixes one,
                                   else its weights' storage dtype */
    char     model_id[128];
    char     revision[64];
    char     manifest_sha256[72];    /* hex, of manifest.json: the contract this load was made against */
    char     artifact_sha256[72];    /* hex, of the artifact file this device loaded */
    char     tokenizer_sha256[72];   /* hex, of the tokenizer file */
    char     prefix_query[128];      /* embed */
    char     prefix_document[128];   /* embed */
    uint32_t output_dims_count;      /* embed: entries of output_dims in use */
    uint32_t output_dims[TURBO_OUTPUT_DIMS_MAX];   /* embed: the widths besides dim that
                                                      turbo_embed_options.output_dim may
                                                      name, ascending; 0 past the count */
    uint32_t rerank_query_tokens;    /* rerank: default query truncation budget */
    uint32_t rerank_pair_template;   /* rerank: TURBO_PAIR_BERT or TURBO_PAIR_ROBERTA */
    char     license[128];           /* manifest model.license, an SPDX expression */
    uint32_t license_class;          /* TURBO_LICENSE_CLASS_*: the most restrictive of
                                        model.license_class and every head's corpora */
    /* Fields marked embed are 0 or empty for a model of another task. The
     * library also accepts a struct_size that ends before output_dims_count,
     * before rerank_query_tokens or before license, writing only the
     * caller's prefix. */
} turbo_model_info;

/* Load a bundle directory on the context's device. Every file is checked
 * against the manifest's hash before use. A device whose backend loads no
 * models is TURBO_E_UNSUPPORTED before the bundle is read. A bundle with
 * no artifact the backend loads and runs, by its format, the model's
 * family and a limited-lookahead model's band (docs/bundle.md, loader rule
 * 6), is TURBO_E_BUNDLE_NO_ARTIFACT, saying why each was skipped, before
 * any artifact's file is read. */
int32_t turbo_model_load(turbo_context *ctx, turbo_text bundle_path, turbo_model **out, turbo_error *err);

/* turbo_model_desc.graph_input: where the graph of the artifact to load
 * starts, by the manifest's graph_input. */
#define TURBO_GRAPH_INPUT_DEFAULT    0   /* on an npu device the TURBO_NPU_GRAPH_INPUT variable,
                                            INPUT_TOKEN_IDS or INPUT_EMBEDDINGS, when it is set;
                                            else the first artifact the device can load */
#define TURBO_GRAPH_INPUT_TOKEN_IDS  1   /* INPUT_TOKEN_IDS: the device looks the tokens up */
#define TURBO_GRAPH_INPUT_EMBEDDINGS 2   /* INPUT_EMBEDDINGS: the host gathers the word rows */

/* Fields are numbered from 1 for turbo_error.field. 0 in every field, or
 * desc NULL, is what turbo_model_load does. */
typedef struct turbo_model_desc {
    uint32_t struct_size;
    uint32_t graph_input;   /* 1: TURBO_GRAPH_INPUT_*. A bundle whose artifacts for this
                               device all start elsewhere is TURBO_E_BUNDLE_NO_ARTIFACT,
                               naming each; none is loaded in its place. Any other value
                               is TURBO_E_INVALID_ARGUMENT naming this field */
} turbo_model_desc;

/* turbo_model_load, with a choice among the bundle's artifacts for this
 * device. */
int32_t turbo_model_load_desc(turbo_context *ctx, turbo_text bundle_path, const turbo_model_desc *desc,
                              turbo_model **out, turbo_error *err);
void    turbo_model_release(turbo_model *m);
int32_t turbo_model_get_info(turbo_model *m, turbo_model_info *out, turbo_error *err);

/* ---- Tokenizer --------------------------------------------------------- */

typedef struct turbo_tokenizer_info {
    uint32_t struct_size;
    uint32_t vocab_size;
    uint32_t max_seq;   /* tokens a text keeps under TURBO_TRUNCATE_MODEL */
    uint32_t specials_per_sequence;
    int32_t  pad_id;    /* or -1 */
    int32_t  bos_id;
    int32_t  eos_id;
    int32_t  unk_id;    /* or -1: a bpe tokenizer may have none */
    char     kind[32];  /* wordpiece, bpe, unigram, sentencepiece */
    char     sha256[72];            /* hex, of the tokenizer file */
    char     manifest_sha256[72];   /* hex, of manifest.json */
} turbo_tokenizer_info;

/* Fields are numbered from 1 for turbo_error.field. 0 in every field, or
 * opts NULL, is what the bundle says. */
typedef struct turbo_encode_options {
    uint32_t struct_size;
    uint32_t omit_special_tokens;  /* 1: 0 = the bundle's template, 1 = the text's ids alone */
    uint32_t truncate;             /* 2: TURBO_TRUNCATE_* */
    uint32_t max_tokens;           /* 3: including specials; 0 = turbo_tokenizer_info.max_seq.
                                      No session limit applies here: rows are cut where told */
    uint32_t prompt_role;          /* 4: TURBO_PROMPT_* */
} turbo_encode_options;

/* The tokenizer the bundle names. Thread-safe. The same ids on every machine. */
int32_t turbo_tokenizer_create(turbo_runtime *rt, turbo_text bundle_path, turbo_tokenizer **out, turbo_error *err);
void    turbo_tokenizer_release(turbo_tokenizer *t);
int32_t turbo_tokenizer_get_info(turbo_tokenizer *t, turbo_tokenizer_info *out, turbo_error *err);

/* Encode count texts into caller-owned [count, row_stride] int32 arrays.
 * Rows are padded with pad_id and mask 0 to row_stride. types may be NULL.
 * lengths, if non-NULL, receives each row's live token count. */
int32_t turbo_tokenizer_encode(turbo_tokenizer *t, const turbo_text *texts, uint32_t count,
                               const turbo_encode_options *opts,
                               int32_t *ids, int32_t *mask, int32_t *types,
                               uint32_t row_stride, uint32_t *lengths, turbo_error *err);

/* turbo_tokenizer_encode, and where each token came from: spans is a
 * caller-owned [count, row_stride, 2] uint32 array, each token's bytes
 * [start, end) of its text, whitespace at either end left out unless the
 * token is nothing else. A special token the template adds, a token of
 * the prompt role's prefix, and padding are [0, 0]; a special token
 * written in the text is where it is written. The other arrays are what
 * turbo_tokenizer_encode writes. */
int32_t turbo_tokenizer_encode_spans(turbo_tokenizer *t, const turbo_text *texts, uint32_t count,
                                     const turbo_encode_options *opts,
                                     int32_t *ids, int32_t *mask, int32_t *types, uint32_t *spans,
                                     uint32_t row_stride, uint32_t *lengths, turbo_error *err);

/* The text count ids stand for, as the tokenizer file's decoder writes
 * it; special tokens are left out when skip_special_tokens is 1. Written
 * to out, capacity bytes, with a NUL after it; *written receives its
 * length without the NUL. A capacity too small for both is
 * TURBO_E_CAPACITY with *written the length, and out as it was. A
 * decoder the library does not run is TURBO_E_UNSUPPORTED. */
int32_t turbo_tokenizer_decode(turbo_tokenizer *t, const int32_t *ids, uint32_t count,
                               uint32_t skip_special_tokens, char *out, uint64_t capacity,
                               uint64_t *written, turbo_error *err);

/* Tokens text produces with the prompt role's prefix (TURBO_PROMPT_*), with
 * special tokens and no truncation. */
int32_t turbo_tokenizer_count(turbo_tokenizer *t, turbo_text text, uint32_t prompt_role,
                              uint32_t *out, turbo_error *err);

/* ---- Session and run --------------------------------------------------- */

/* turbo_session_desc.tuning: whether the backend times its kernel
 * variants for the session and takes the fastest (docs/autotune.md). */
#define TURBO_AUTOTUNE_RUNTIME 0   /* what the TURBO_AUTOTUNE variable says; unset is OFF */
#define TURBO_AUTOTUNE_OFF     1   /* the backend's built-in choices, and what the environment forces */
#define TURBO_AUTOTUNE_ON      2   /* the cached choice for this device, driver, build, bundle,
                                      precision and shape; else measured now and cached */
#define TURBO_AUTOTUNE_RETUNE  3   /* measured now; replaces the cached choice only when faster */

/* turbo_session_info.tuned: where the session's kernel choices came from. */
#define TURBO_TUNED_DEFAULT  0   /* the backend's built-in */
#define TURBO_TUNED_FORCED   1   /* every choice named by the environment */
#define TURBO_TUNED_MEASURED 2   /* timed when this session was made */
#define TURBO_TUNED_CACHE    3   /* timed for an earlier session with the same key, reused */

#define TURBO_CHOICES_LEN 1024

/* Fields are numbered from 1 for turbo_error.field. A precision the
 * artifact cannot compute in (EXACT on one compiled to a lower dtype, say)
 * fails with TURBO_E_UNSUPPORTED_OPTION naming field 3. */
typedef struct turbo_session_desc {
    uint32_t struct_size;
    uint32_t max_batch;          /* 1: 0 = the model's */
    uint32_t max_seq;            /* 2: 0 = the model's */
    uint32_t precision;          /* 3: TURBO_PRECISION_* */
    /* A struct_size of 16 ends here; the fields below are then RUNTIME and 0. */
    uint32_t tuning;             /* 4: TURBO_AUTOTUNE_* */
    uint32_t tuning_budget_ms;   /* 5: the time the backend may spend measuring; 0 = the
                                    TURBO_AUTOTUNE_BUDGET_MS variable, else 750 with a disk
                                    cache directory (TURBO_AUTOTUNE_CACHE), 150 without */
    /* A struct_size of 24 ends here; the fields below are then 0. */
    uint32_t cpu_threads;        /* 6: the threads a CPU session computes on, 1 to 1024; 0 =
                                    the TURBO_CPU_THREADS variable, else one per processor
                                    the process may run on (docs/cpu.md). A device other
                                    than a CPU takes 0 alone: any other value is
                                    TURBO_E_UNSUPPORTED_OPTION naming this field */
    uint32_t max_ranges;         /* 7: the most ranges one turbo_embed_write_ranges may
                                    write, 1 to max_batch * max_seq; the memory their
                                    vectors are written to is made with the session. 0 =
                                    max_batch, which costs nothing beyond the session's
                                    own vectors */
} turbo_session_desc;

/* Fields are numbered from 1 for turbo_error.field and options_honored.
 * 0 in any field means "what the bundle says". */
typedef struct turbo_embed_options {
    uint32_t struct_size;
    uint32_t truncate;      /* 1: TURBO_TRUNCATE_* */
    uint32_t max_tokens;    /* 2: token budget per row, specials included; 0 = the
                               bundle's own length, turbo_tokenizer_info.max_seq
                               (static_embedding.max_length for a static model,
                               else embed.max_seq), not the session's. A row longer
                               than the session's max_seq is TURBO_E_CAPACITY */
    uint32_t prompt_role;   /* 3: TURBO_PROMPT_* */
    uint32_t normalize;     /* 4: TURBO_NORMALIZE_* */
    uint32_t pooling;       /* 5: TURBO_POOLING_* */
    uint32_t output_dim;    /* 6: keep only the first output_dim values of each vector, cut
                               before normalize: an L2-normalized vector is unit length at
                               output_dim. Above turbo_model_info.dim is
                               TURBO_E_INVALID_ARGUMENT; neither dim nor one of
                               turbo_model_info.output_dims is TURBO_E_UNSUPPORTED_OPTION */
    /* A struct_size of 28 ends here; the fields below are then 0. */
    uint32_t quantization;  /* 7: TURBO_QUANTIZE_*, applied after the cut and normalize */
    const float *int8_ranges;  /* 8: for TURBO_QUANTIZE_INT8 alone, and then required:
                               [2, output_dim] f32, each dimension's minimum, then each
                               one's maximum, over the caller's calibration vectors at
                               the same model, output_dim and normalize; read during the
                               write call only. NULL with INT8, a value that is not
                               finite, a minimum over its maximum, or ranges given with
                               another quantization is TURBO_E_INVALID_ARGUMENT */
    /* A struct_size of 40 ends here; the fields below are then 0. */
    uint32_t layers;        /* 9: on range writes (turbo_embed_write_ranges), 0 or 1 for
                               the final layer alone, or K to pool each range from each of
                               the encoder's last K layers in one pass ([K, count, dim],
                               see turbo_embed_write_layer_ranges, which says what is
                               refused and in what order); refused above 1 on row
                               writes */
    uint32_t layer_alone;   /* 10: 0, or 1 with layers K above 1 on a range write to pool
                               each range from the first of those K layers alone, layer
                               L - K + 1 of the model's L: the run's rows are [count,
                               dim], block 0 of the K-layer write bit for bit, and what
                               the model cut after that layer writes; the device may
                               stop its encoder there. 1 with layers 0 or 1 is the
                               final layer, as 0. Over 1, or 1 on a row write, is
                               TURBO_E_INVALID_ARGUMENT naming field 10; 1 with layers
                               above 1 on a device whose options_honored lacks field
                               10's bit is TURBO_E_UNSUPPORTED_OPTION naming it, after
                               everything layers is refused for */
} turbo_embed_options;

/* Caller-prepared rows, [batch, seq] int32, row_stride elements between row
 * starts (0 = seq). types may be NULL for all zero. The memory may be a
 * buffer the caller imported, in which case nothing is copied on the host
 * on its way to a device with its own memory; a CPU session copies the
 * rows into its own. On a device with its own memory, page-locked or
 * managed rows go straight to the device, and pageable rows are staged
 * through the session's page-locked memory first. Every row has at least one mask entry of 1. The rows
 * are already cut: truncate and prompt_role are for text, and a value
 * other than 0 in either is TURBO_E_INVALID_ARGUMENT naming it. max_tokens
 * is checked, not applied: a row whose tokens through its last mask entry
 * of 1 are more than a max_tokens other than 0 is TURBO_E_CAPACITY. */
typedef struct turbo_token_batch {
    uint32_t       struct_size;
    uint32_t       batch;
    uint32_t       seq;
    uint32_t       row_stride;
    const int32_t *ids;
    const int32_t *mask;
    const int32_t *types;
} turbo_token_batch;

/* A range of one row's tokens, for turbo_embed_write_ranges: the columns
 * [start, end) of row row of the batch written with it, with row under
 * batch and start < end <= seq. The range's vector is pooled over the
 * tokens in it whose mask is 1, so it may cover padding. A range holding
 * no live token is pooled over all its columns instead: those columns'
 * states are computed, attending only to the row's live tokens, which is
 * what a caller that reads mask-0 positions' vectors (ColBERT's query
 * augmentation) needs. Only the cpu backend's BERT and RoBERTa encoders
 * compute mask-0 columns; on another backend or family such a range is
 * TURBO_E_UNSUPPORTED_OPTION naming the range by its index. Ranges may
 * overlap, come in any order, and leave rows out, and the same range may
 * appear twice. */
typedef struct turbo_token_range {
    uint32_t row;
    uint32_t start;
    uint32_t end;
} turbo_token_range;

typedef struct turbo_session_info {
    uint32_t struct_size;
    uint32_t max_batch;       /* in effect, after 0 was resolved */
    uint32_t max_seq;
    uint32_t precision;       /* TURBO_PRECISION_* asked for */
    uint32_t compute_dtype;   /* TURBO_DTYPE_* it resolved to */
    uint32_t reserved;
    /* A struct_size of 24 ends here. */
    uint32_t tuned;                       /* TURBO_TUNED_* */
    uint32_t tune_ms;                     /* time spent measuring; 0 unless MEASURED */
    char     choices[TURBO_CHOICES_LEN];  /* NUL-terminated backend choices or execution mode */
} turbo_session_info;

/* Hailo-10H choices reports the mode of the opened session.
 * TURBO_HAILO10H_SCHEDULER_BURST unset or 32 selects verified-burst-32,
 * 1 selects verified-burst-1, and direct selects verified-direct.
 * Hailo-8 leaves choices empty. Backends with configurable kernel choices
 * use the form accepted by their TURBO_<BACKEND>_CHOICES setting. */
int32_t turbo_session_create(turbo_model *m, const turbo_session_desc *desc, turbo_session **out, turbo_error *err);
void    turbo_session_release(turbo_session *s);
int32_t turbo_session_get_info(turbo_session *s, turbo_session_info *out, turbo_error *err);

/* Tokenize with the bundle's tokenizer, then write the rows. opts may be NULL. */
int32_t turbo_embed_write_text(turbo_session *s, const turbo_text *texts, uint32_t count,
                               const turbo_embed_options *opts, turbo_error *err);

/* What turbo_embed_write_text made of one text against max_tokens, or
 * what turbo_rerank_write_pairs made of one pair's query. A row that was
 * cut says so here: under TURBO_TRUNCATE_MODEL, RIGHT or LEFT a text
 * longer than the limit is embedded from the tokens kept alone, and the
 * vector or score by itself does not show it. Rerank query counts are
 * the query's content tokens alone: the query is encoded without special
 * tokens, and the pair template's specials are counted in neither kept
 * nor seen. */
typedef struct turbo_row_tokens {
    uint32_t kept;         /* tokens kept in the embedding row (special tokens included)
                              or in the rerank query (content tokens only) */
    uint32_t seen;         /* tokens in the full embedding text (special tokens included)
                              or the full rerank query (content tokens only), when seen_known is 1 */
    uint32_t seen_known;   /* 0 when the text was cut by characters before it was
                              tokenized, as a static model does under
                              TURBO_TRUNCATE_RIGHT: the count was never made */
    uint32_t truncated;    /* 1 when part of the text is not in the row */
} turbo_row_tokens;

/* One entry per row of the session's last turbo_embed_write_text or
 * turbo_rerank_write_pairs, in the order of its texts or pairs; for
 * rerank these are the query counts. *count is the rows written.
 * TURBO_E_INVALID_STATE when the last write was neither of those,
 * TURBO_E_CAPACITY when capacity is under the rows written. Valid until
 * the next write, across turbo_session_run and the result's release;
 * TURBO_E_BUSY while a result holds the session, like every session call. */
int32_t turbo_session_row_tokens(turbo_session *s, turbo_row_tokens *out, uint32_t capacity,
                                 uint32_t *count, turbo_error *err);

/* One entry per pair of the session's last turbo_rerank_write_pairs, in
 * the order of its pairs: the tokens the pair gave the encoder, the sum
 * of the tokens of every window its passage was cut into. Each window
 * holds the pair template's special tokens and the kept query, so a pair
 * cut into three windows counts them three times, and tokens that
 * overlapping windows share (stride under the window) are counted in
 * each. These are the positions the encoder runs, as an embedding row's
 * kept count is. *count is the pairs written. TURBO_E_INVALID_STATE when
 * the last write was not a turbo_rerank_write_pairs that succeeded,
 * TURBO_E_CAPACITY when capacity is under the pairs written. Valid as
 * turbo_session_row_tokens is. */
int32_t turbo_session_pair_tokens(turbo_session *s, uint64_t *out, uint32_t capacity,
                                  uint32_t *count, turbo_error *err);

/* Write rows the caller tokenized. opts may be NULL. */
int32_t turbo_embed_write_tokens(turbo_session *s, const turbo_token_batch *batch,
                                 const turbo_embed_options *opts, turbo_error *err);

/* Late pooling: write rows the caller tokenized, as turbo_embed_write_tokens
 * takes them, and count ranges of their tokens. The run encodes every row
 * once, whether or not a range names it, and its result is one vector per
 * range, in the order the ranges are given: [count, dim], with
 * turbo_result_info.batch equal to count. A range's vector is the mean of
 * the encoder's final hidden states over the range's tokens whose mask is
 * 1, cut to output_dim and normalized as opts say, like a row's under
 * TURBO_POOLING_MEAN. That is the one pooling here: opts->pooling may be
 * 0 or TURBO_POOLING_MEAN, another TURBO_POOLING_* value is
 * TURBO_E_UNSUPPORTED_OPTION naming field 5, and a value that is no
 * TURBO_POOLING_* is TURBO_E_INVALID_ENUM, as everywhere. A bundle pooled another way (turbo_model_info.pooling)
 * is still pooled by the mean here; whether that suits its model is the
 * caller's to judge. Everything else in opts is as for
 * turbo_embed_write_tokens, which checks the rows the same way. A
 * special token is pooled when a range covers it, so a caller that wants
 * the text alone leaves it out. count of 0 is TURBO_E_INVALID_ARGUMENT;
 * count over the session's max_ranges is TURBO_E_CAPACITY; a range whose
 * row is not under batch, whose start is not under its end, or whose end
 * is over seq is TURBO_E_INVALID_ARGUMENT naming the range by its index,
 * and a range holding no token with mask 1 is as turbo_token_range says.
 * opts may be NULL.
 *
 * On an extractive QA model (TURBO_TASK_EXTRACTIVE_QA) whose device applies
 * the span head (the cuda, levelzero and metal backends), each range's
 * vector goes through the head on the device and its row is the head's
 * [start, end] logits: dim is 2, and a read copies 8 bytes a range. The
 * head reads the whole vector, so there a normalization that resolves to
 * other than TURBO_NORMALIZE_NONE (the bundle's included, with opts NULL) is
 * TURBO_E_UNSUPPORTED_OPTION naming field 4, and an output_dim that
 * resolves to other than the model's dim the same naming field 6.
 * A quantization other than F32 is TURBO_E_UNSUPPORTED_OPTION naming
 * field 7 there: the rows are logits.
 * Elsewhere a QA model's range rows are the vectors, as for any model,
 * and the caller applies the head. */
int32_t turbo_embed_write_ranges(turbo_session *s, const turbo_token_batch *batch,
                                 const turbo_token_range *ranges, uint32_t count,
                                 const turbo_embed_options *opts, turbo_error *err);

/* turbo_embed_write_ranges, each range pooled from each of the encoder's
 * last `layers` layers in one pass (equivalent to turbo_embed_write_ranges
 * with opts->layers = layers): the run's rows are [layers, count,
 * dim], block k from layer L - layers + k + 1 of the model's L, so the
 * last block is what turbo_embed_write_ranges writes, bit for bit. A
 * ModernBERT's final_norm is applied to every layer read, as to the
 * last, so each block is on the scale of the final states. layers of 1
 * is turbo_embed_write_ranges. 0, or over an encoder's layers, is
 * TURBO_E_INVALID_ARGUMENT naming field 9 on every device: the count is
 * checked against the model before the device. Only then is above 1 on a
 * device whose turbo_capability.options_honored lacks field 9's bit, on a
 * static model (its table is its one layer), or on a model whose device
 * applies a span head, TURBO_E_UNSUPPORTED_OPTION naming field 9. The cpu,
 * cuda, levelzero and metal backends set the bit and read the earlier layers of
 * their BERT, RoBERTa, ModernBERT, nomic-bert and DeBERTa-v2 encoders.
 * count times layers over the session's max_ranges is TURBO_E_CAPACITY.
 * With opts->layer_alone 1 (field 10) the rows are the first of those
 * layers' alone, [count, dim], and count alone is held to max_ranges; the
 * cpu and cuda backends set that field's bit.
 * Everything else is as
 * for turbo_embed_write_ranges, each row cut and normalized as there. */
int32_t turbo_embed_write_layer_ranges(turbo_session *s, const turbo_token_batch *batch,
                                       const turbo_token_range *ranges, uint32_t count,
                                       uint32_t layers, const turbo_embed_options *opts,
                                       turbo_error *err);

/* Run what was written. A write replaces what an earlier write left, and
 * a run takes it, even when the run fails: a run with nothing written
 * since the last run, or after a failed write, is TURBO_E_INVALID_STATE.
 * The result holds the session until it and every buffer from
 * turbo_result_buffer are released; until then a write or run on the
 * session is TURBO_E_BUSY. An embed run whose F32 vectors are in host
 * memory, or are copied back to be quantized on the host, and hold a NaN
 * or an infinity is TURBO_E_INTERNAL naming the first such row: a vector
 * that is not finite is a broken run, never an answer. Vectors left in
 * device memory are checked by turbo_result_read; neither
 * turbo_result_buffer nor codes made on the device are checked. */
int32_t turbo_session_run(turbo_session *s, turbo_result **out, turbo_error *err);

/* Cross-encoder reranking, on the CPU or through the CUDA, Level Zero or
 * Metal embedding encoder. Output is [pair_count, 1] F32 raw relevance
 * logits, max-pooled over passage windows. Model and artifact identity are
 * in turbo_result_info. No sigmoid is applied. */
typedef struct turbo_rerank_options {
    uint32_t struct_size;
    uint32_t query_tokens; /* 1: query budget excluding specials; 0 uses bundle */
    uint32_t max_tokens;   /* 2: pair length including specials. In
                              turbo_rerank_write_pairs: 0 = the session's max_seq,
                              above it is TURBO_E_CAPACITY. In
                              turbo_tokenizer_encode_pair: 0 = the bundle's rerank
                              max_seq, above it is TURBO_E_INVALID_ARGUMENT on field 2 */
    uint32_t stride;       /* 3: passage window advance; 0 uses full window */
} turbo_rerank_options;

typedef struct turbo_text_pair {
    turbo_text query;
    turbo_text passage;
} turbo_text_pair;

/* Query is right-truncated first to query_tokens, leaving at least one
 * passage token beside the pair template. Passage windows cover all tokens.
 * Stride must not exceed passage capacity. count must fit max_batch.
 * Errors clear a previous write. The shared run/result lifetime rules apply. */
int32_t turbo_rerank_write_pairs(turbo_session *s, const turbo_text_pair *pairs,
                               uint32_t count, const turbo_rerank_options *opts,
                               turbo_error *err);

/* Encode the first pair window, returning ids and segment types. opts.stride
 * must be 0. capacity is the number of i32 entries in each output array. */
int32_t turbo_tokenizer_encode_pair(turbo_tokenizer *tok, turbo_text_pair pair,
                                   const turbo_rerank_options *opts,
                                   int32_t *ids, int32_t *types, uint32_t capacity,
                                   uint32_t *written, turbo_error *err);

#define TURBO_RERANK_STAGE_TOKENIZE 0
#define TURBO_RERANK_STAGE_ENCODE   1
#define TURBO_RERANK_STAGE_HEAD     2
#define TURBO_RERANK_STAGE_POOL     3
#define TURBO_RERANK_STAGE_COUNT    4

/* ---- Result ------------------------------------------------------------ */

/* One summary per run: what produced it and what it cost. */
typedef struct turbo_result_info {
    uint32_t struct_size;
    uint32_t task;                             /* TURBO_TASK_* */
    uint32_t batch;
    uint32_t dim;                              /* values per row: the vector width for embed */
    uint32_t dtype;                            /* TURBO_DTYPE_* of the output: F32 whatever the
                                                  compute dtype, or I8 or U8 as the write's
                                                  quantization says */
    uint32_t compute_dtype;                    /* TURBO_DTYPE_* the session's precision ran in */
    uint32_t placement;                        /* TURBO_PLACE_* where they are now */
    uint32_t device;                           /* runtime device index */
    uint64_t bytes;
    uint64_t h2d_bytes;                        /* every byte that crossed to the device in this run */
    uint64_t d2h_bytes;                        /* every byte that crossed back, including reads */
    uint64_t host_allocs;                      /* heap allocations in turbo_session_run */
    uint64_t device_allocs;                    /* device allocations in turbo_session_run */
    uint32_t stage_count;                      /* the task's TURBO_<TASK>_STAGE_COUNT */
    uint32_t reserved;
    uint32_t stage[TURBO_STAGE_MAX];           /* by TURBO_<TASK>_STAGE_*: TURBO_STAGE_HOST / DEVICE /
                                                  FUSED / UNUSED */
    char     backend[32];
    char     arch[32];
    char     runtime_version[64];
    char     manifest_sha256[72];
    char     artifact_sha256[72];
    char     tokenizer_sha256[72];
} turbo_result_info;

int32_t turbo_result_get_info(turbo_result *r, turbo_result_info *out, turbo_error *err);

/* The output of a run is one block, the vectors: [batch, dim] values of
 * turbo_result_info.dtype, packed row-major, turbo_result_info.bytes long.
 * Packed bits (U8) are [batch, (dim + 7) / 8] bytes, and dim still counts
 * dimensions. A quantized result is in host memory. When the backend
 * offers buffer_quantize, the codes are made on the device and only those
 * bytes are counted in d2h_bytes, the device memory that takes in
 * device_allocs, and the int8 ranges sent to a device with its own memory
 * in h2d_bytes; otherwise the core copies the vectors
 * back as F32 first (counted in d2h_bytes, and the first such run's
 * host_allocs) and quantizes them on the host.
 * After turbo_embed_write_ranges, batch is the count of ranges written and
 * a row is a range's vector. */

/* Copy the vectors into dst (capacity bytes). Counted in d2h_bytes.
 * F32 embed vectors copied from device memory that hold a NaN or an
 * infinity are TURBO_E_INTERNAL naming the first such row, as for
 * turbo_session_run; dst then holds what was copied. */
int32_t turbo_result_read(turbo_result *r, void *dst, uint64_t capacity, uint64_t *written, turbo_error *err);

/* The vectors where they are, without a copy. The buffer keeps the result alive. */
int32_t turbo_result_buffer(turbo_result *r, turbo_buffer **out, turbo_error *err);

void    turbo_result_release(turbo_result *r);

/* ---- Analysis ---------------------------------------------------------- */

#define TURBO_ANALYSIS_LAYER_SENTENCES 1
#define TURBO_ANALYSIS_LAYER_TOKENS    2
#define TURBO_ANALYSIS_LAYER_POS       3
#define TURBO_ANALYSIS_LAYER_LEMMAS    4
#define TURBO_ANALYSIS_LAYER_ENTITIES  5
#define TURBO_ANALYSIS_LAYER_PII       6
#define TURBO_ANALYSIS_LAYER_DEPENDENCIES 7
#define TURBO_ANALYSIS_LAYER_MORPHOLOGY 8
#define TURBO_ANALYSIS_LAYER_WORDS     9

#define TURBO_SPAN_VIEW_RANGE   (1u << 0)
#define TURBO_SPAN_SOURCE_RANGE (1u << 1)
#define TURBO_SPAN_TOKEN_RANGE  (1u << 2)
#define TURBO_SPAN_LABEL        (1u << 3)
#define TURBO_SPAN_VALUE        (1u << 4)
#define TURBO_SPAN_PROBABILITY  (1u << 5)
/* A PII row's numeric kind is in token_start, and token_end is 0: a
 * TURBO_PII_KIND_* id for a built-in kind, or TURBO_PII_KIND_CUSTOM_BASE
 * plus the index of a custom kind in its layer's custom-kind table. Set on
 * every PII row of an analyzer created with TURBO_ANALYZER_PII_KIND_IDS and
 * on no other row. TURBO_SPAN_TOKEN_RANGE is then clear: a PII row has no
 * token range, so the two never share token_start. */
#define TURBO_SPAN_PII_KIND     (1u << 6)

/* turbo_analyzer_desc.flags. TURBO_ANALYZER_PII_VALUES: a PII row carries
 * the mention's normalized value (TURBO_SPAN_VALUE and the pool bytes it
 * names). Off by default: detection identifies PII, and its value is an
 * output the caller asks for (#1904). Without the bit a PII row has its
 * kind (label), tier (classification) and ranges, TURBO_SPAN_VALUE is
 * clear, value_offset and value_len are zero, and no byte of the value is
 * in the string pool. The result's graph is the document as analyzed: it
 * holds the caller's own text and the PII layer in full, so it never
 * leaves the process unless the caller sends it. Any other bit is
 * TURBO_E_INVALID_ARGUMENT. */
#define TURBO_ANALYZER_PII_VALUES (1u << 0)

/* turbo_analyzer_desc.flags. TURBO_ANALYZER_PII_KIND_IDS: every PII row
 * carries its numeric kind under TURBO_SPAN_PII_KIND, so a caller tells
 * kinds apart without comparing label strings. Off by default, so a caller
 * that does not know TURBO_SPAN_PII_KIND sees the rows it always saw. The
 * label still holds the kind's name and classification its tier. */
#define TURBO_ANALYZER_PII_KIND_IDS (1u << 1)

/* turbo_analyzer_desc.flags. TURBO_ANALYZER_PII_DETAIL: populate PII
 * candidate rows (turbo_analysis_result_pii_candidates) in detect_pii,
 * analyze_graph and inspect_graph, and include the turbo:pii-candidates
 * layer in the graph turbo_analyzer_analyze_graph writes. Off by default:
 * candidate rows are omitted unless asked for (#1941). */
#define TURBO_ANALYZER_PII_DETAIL (1u << 2)

/* Discrete PII evidence tier codes (not a monotonic numeric scale:
 * 3 = LABELLED_CHECKSUM is stronger than 4 = LABELLED). */
#define TURBO_PII_CONFIDENCE_FORMAT            1
#define TURBO_PII_CONFIDENCE_CHECKSUM          2
#define TURBO_PII_CONFIDENCE_LABELLED_CHECKSUM 3
#define TURBO_PII_CONFIDENCE_LABELLED          4

/* Structured PII evidence fact kind tags (turbo_pii_fact.kind), matching
 * the binary layer codec. 0 is no fact. */
#define TURBO_PII_EVIDENCE_SHAPE    1
#define TURBO_PII_EVIDENCE_CHECKSUM 2
#define TURBO_PII_EVIDENCE_LABEL    3
#define TURBO_PII_EVIDENCE_DENY_HIT 4
#define TURBO_PII_EVIDENCE_RULE     5

/* Stable checksum algorithm ids for TURBO_PII_EVIDENCE_CHECKSUM
 * (turbo_pii_fact.a), matching ChecksumAlgorithm::id in the layer codec. */
#define TURBO_PII_CHECKSUM_LUHN            1
#define TURBO_PII_CHECKSUM_MOD97           2
#define TURBO_PII_CHECKSUM_MOD11           3
#define TURBO_PII_CHECKSUM_MOD23           4
#define TURBO_PII_CHECKSUM_ES_CIF          5
#define TURBO_PII_CHECKSUM_ISO7064_MOD11_10 6
#define TURBO_PII_CHECKSUM_ICAO9303        7
#define TURBO_PII_CHECKSUM_BASE58CHECK     8
#define TURBO_PII_CHECKSUM_BECH32          9
#define TURBO_PII_CHECKSUM_EIP55           10
#define TURBO_PII_CHECKSUM_ABA_WEIGHTS     11
#define TURBO_PII_CHECKSUM_OTHER           12
#define TURBO_PII_CHECKSUM_LA_POSTE_MOD5   13
#define TURBO_PII_CHECKSUM_VIN             14
#define TURBO_PII_CHECKSUM_UPS_MOD10       15
#define TURBO_PII_CHECKSUM_FEDEX_MOD11     16
#define TURBO_PII_CHECKSUM_GS1_MOD10       17

/* PII model score kinds (turbo_pii_span.score_kind and
 * turbo_pii_candidate.score_kind), matching PiiScoreKind::id. 0 means no
 * score is present (score_value is NaN). */
#define TURBO_PII_SCORE_PROBABILITY 1
#define TURBO_PII_SCORE_LOGIT       2
#define TURBO_PII_SCORE_HEURISTIC   3

/* PII candidate disposition tags (turbo_pii_candidate.disposition), plus
 * allow-rule scope, allow-rule kind and reject-reason codes, matching the
 * binary turbo:pii-candidates layer codec. */
#define TURBO_PII_DISPOSITION_KEPT             1
#define TURBO_PII_DISPOSITION_ALLOWED_BY_RULE  2
#define TURBO_PII_DISPOSITION_NESTED_IN        3
#define TURBO_PII_DISPOSITION_REJECTED_BY_RULE 4
#define TURBO_PII_DISPOSITION_REPEATS          5

#define TURBO_PII_ALLOW_SCOPE_GLOBAL 1
#define TURBO_PII_ALLOW_SCOPE_KIND   2
/* A person's name strictly inside a span an allow rule suppressed: its
 * rule is always TURBO_PII_ALLOW_RULE_OWNER, naming that enclosing row. */
#define TURBO_PII_ALLOW_SCOPE_ENCLOSING 3

#define TURBO_PII_ALLOW_RULE_TERM    1
#define TURBO_PII_ALLOW_RULE_PATTERN 2
/* Only with TURBO_PII_ALLOW_SCOPE_ENCLOSING: the rule index is the row of
 * the same candidates layer whose allow rule it was (its owner). */
#define TURBO_PII_ALLOW_RULE_OWNER   3

#define TURBO_PII_REJECT_LABEL_REQUIRED 1
#define TURBO_PII_REJECT_THRESHOLD      2
/* A candidate that yielded to the other side's reading of its span.
 * Four uses share this reason: the third and the fourth are told apart
 * from the others by their rule detector and missing score, and from
 * each other by their kind. The first two are both scored model
 * candidates, and the answer does not always separate them: the
 * first overlapped a rule mention when it was decided, but that
 * mention can itself end allow-suppressed, leaving no overlapping
 * mention in the result. First, a model's scored candidate that
 * overlaps a mention a rule found, other than as its repeat, or
 * strictly inside it when nested mentions are not kept. Second, a
 * model's scored city candidate on a name the city scanner's person
 * rules refuse as a bare city (a person word around it, and not one
 * the scanner reads as a city before a state or after a city
 * label), though no rule mention overlaps it. Third, a bare city a
 * rule found (an unscored rule row that no following state or
 * preceding city label anchors) that lies inside a person span of
 * the model: the city yields to that person candidate, which can
 * itself end allow-suppressed. Fourth, a phone whose digits are those of
 * a person's number that a rule found, and a payment card, a passport
 * number or a street of the second pass where the first has its own
 * reading of that kind. */
#define TURBO_PII_REJECT_RULE_PRECEDENCE 3

/* Stable PII kind ids, the same numbers as the Rust kind registry, the
 * proto PiiKindId enum, Java TurboPiiKind and the binary layer codec. An
 * id is identity only and says nothing of order; ids are append-only and
 * never reused. 0 is no kind. A PII row's label is the kind's name
 * (`email`, `de-steuer-id`) or a caller's custom kind name. */
#define TURBO_PII_KIND_JWT                1
#define TURBO_PII_KIND_AWS_ACCESS_KEY     2
#define TURBO_PII_KIND_GITHUB_TOKEN       3
#define TURBO_PII_KIND_URL_CREDENTIAL     4
#define TURBO_PII_KIND_EMAIL              5
#define TURBO_PII_KIND_IBAN               6
#define TURBO_PII_KIND_IMEI               7
#define TURBO_PII_KIND_CARD               8
#define TURBO_PII_KIND_BTC_ADDRESS        9
#define TURBO_PII_KIND_ETH_ADDRESS        10
#define TURBO_PII_KIND_MAC                11
#define TURBO_PII_KIND_IPV6               12
#define TURBO_PII_KIND_IPV4               13
#define TURBO_PII_KIND_US_SSN             14
#define TURBO_PII_KIND_US_ITIN            15
#define TURBO_PII_KIND_UK_NHS             16
#define TURBO_PII_KIND_DE_STEUER_ID       17
#define TURBO_PII_KIND_ES_DNI             18
#define TURBO_PII_KIND_ES_NIE             19
#define TURBO_PII_KIND_ES_CIF             20
#define TURBO_PII_KIND_DE_PERSONALAUSWEIS 21
#define TURBO_PII_KIND_FR_NIR             22
#define TURBO_PII_KIND_FR_SIREN           23
#define TURBO_PII_KIND_FR_SIRET           24
#define TURBO_PII_KIND_BR_CPF             25
#define TURBO_PII_KIND_BR_CNPJ            26
#define TURBO_PII_KIND_BIC                27
#define TURBO_PII_KIND_CA_SIN             28
#define TURBO_PII_KIND_ABA_ROUTING        29
#define TURBO_PII_KIND_PHONE              30
#define TURBO_PII_KIND_VIN                31
#define TURBO_PII_KIND_TRACKING_NUMBER    32
#define TURBO_PII_KIND_US_EIN             33
#define TURBO_PII_KIND_URL                34
#define TURBO_PII_KIND_US_PASSPORT        35
#define TURBO_PII_KIND_US_DRIVERS_LICENCE 36
#define TURBO_PII_KIND_US_ZIP             37
#define TURBO_PII_KIND_PHONE_EXTENSION    38
#define TURBO_PII_KIND_AGE                39
#define TURBO_PII_KIND_STREET_ADDRESS     40
#define TURBO_PII_KIND_DATE               41
#define TURBO_PII_KIND_CURRENCY           42
#define TURBO_PII_KIND_STATE              43
#define TURBO_PII_KIND_COUNTY             44
#define TURBO_PII_KIND_CITY               45
#define TURBO_PII_KIND_PASSPORT_NUMBER    46
#define TURBO_PII_KIND_PL_PESEL           47
#define TURBO_PII_KIND_SE_PERSONNUMMER    48
#define TURBO_PII_KIND_DK_CPR             49
#define TURBO_PII_KIND_NO_FODSELSNUMMER   50
#define TURBO_PII_KIND_FI_HENKILOTUNNUS   51
#define TURBO_PII_KIND_NL_BSN             52
#define TURBO_PII_KIND_IT_CODICE_FISCALE  53
#define TURBO_PII_KIND_CZ_RODNE_CISLO     54

/* The numeric kind of a custom PII kind is TURBO_PII_KIND_CUSTOM_BASE + i
 * for entry i of its layer's custom-kind table, the binary layer codec's
 * own kind code. Every built-in id is below it, so the two never collide. */
#define TURBO_PII_KIND_CUSTOM_BASE (1u << 16)

/* Configuration of an in-process analysis pipeline. desc may be NULL for
 * English with the rule sentence splitter and rule tokenizer only. The
 * learned components come from a bundle (docs/bundle.md) named by
 * bundle_path: its heads write the part-of-speech, morphology, lemma,
 * dependency, entity and syntactic word layers, each from the one head of
 * the bundle whose layer it is, in one encoder pass a sentence on the cpu
 * backend. An entity head is a token tagger over BIO or BILOU labels or a
 * span classifier (HEAD_SPAN_CLASSIFIER); the word layer's is a token
 * split head (HEAD_TOKEN_SPLIT). A bundle with a sentence boundary head
 * (HEAD_SENTENCE_BOUNDARY) finds the sentences of every task with it, over
 * the rule tokenizer's tokens of the whole text, in place of the rule
 * splitter; a head of another kind on the sentence layer fails
 * turbo_analyzer_create with TURBO_E_UNSUPPORTED_TASK naming field 7, so
 * no rule splitter stands in for it. Without a
 * bundle, or with a bundle lacking a layer's head, that layer's tasks fail
 * with TURBO_E_UNSUPPORTED_TASK naming what is missing, except on no
 * input: a task given empty text or a token count of 0 returns TURBO_OK
 * and a result of no rows, whatever the bundle. The rule sentence and
 * tokenizer paths report no probability.
 *
 * Fields are numbered from 1 for turbo_error.field. flags holds
 * TURBO_ANALYZER_* bits (TURBO_ANALYZER_PII_VALUES and
 * TURBO_ANALYZER_PII_KIND_IDS, each off by default); an
 * unknown bit is TURBO_E_INVALID_ARGUMENT naming no field. A bundle_path
 * turbo_analyzer_create cannot open fails it with the status of what is
 * wrong (TURBO_E_BUNDLE_NOT_FOUND, say) naming field 7. The five model path
 * fields are retired: they keep their place so a program built against an
 * earlier header still runs, and a non-empty value fails with
 * TURBO_E_INVALID_ARGUMENT naming its field. */
typedef struct turbo_analyzer_desc {
    uint32_t   struct_size;
    uint32_t   flags;             /* TURBO_ANALYZER_* bits; 0 by default */
    turbo_text language;          /*1: BCP-47 language tag; empty defaults to "en" */
    turbo_text sent_model_path;   /*2: retired; must be empty */
    turbo_text tok_model_path;    /*3: retired; must be empty */
    turbo_text pos_model_path;    /*4: retired; must be empty */
    turbo_text lemma_model_path;  /*5: retired; must be empty */
    turbo_text ner_model_path;    /*6: retired; must be empty */
    /* A struct_size of 104 ends here; no bundle is then named. */
    turbo_text bundle_path;       /*7: a bundle directory; empty names no bundle */
} turbo_analyzer_desc;

/* One typed row in an analysis result. The row identifies its layer kind,
 * full layer id and instance (pool slices), item and fragment. Its view
 * range is in view_id's coordinate space; its source range is the checked
 * projection to the source view. Ranges carry UTF-8 byte, UTF-16 code-unit
 * and Unicode scalar bounds. Fields are meaningful only under their
 * TURBO_SPAN_* flag: token-only rows have no text range, absent numeric
 * fields are zero, and prob is NaN when TURBO_SPAN_PROBABILITY is clear.
 * token_start also carries a PII row's numeric kind under
 * TURBO_SPAN_PII_KIND, which never comes with TURBO_SPAN_TOKEN_RANGE.
 * Discontinuous items emit one row per fragment. A word row
 * (TURBO_ANALYSIS_LAYER_WORDS) is one syntactic word: its token range is
 * the tokens it belongs to, its text range the bytes of its token it is
 * (a "ca" of "can't") or else the whole token, and it has a label, its
 * form, only when that form is not the text of its range (a "del" read as
 * "de" and "el"). A mark, a word outside every token such as a full stop
 * the tokenizer wrote no token for, has its own bytes as its text range
 * and an empty token range, token_start == token_end, at the token it
 * comes before. For a morphology row,
 * there is one row per token and label is the feature string as the
 * MorphFeatures layer writes it. classification is layer-specific:
 * TURBO_PII_CONFIDENCE_* for PII; for a dependency row, whose label is the
 * relation, the head token's index plus one, 0 under the root; otherwise
 * zero.
 *
 * A task that would write more rows, or more string pool bytes, than a
 * uint32_t counts fails with TURBO_E_CAPACITY, and so does one whose row
 * would break these rules: a span outside its text, a token range that
 * ends before it starts, or a probability outside 0..=1. Such a row in a
 * caller's graph is turbo_analyzer_inspect_graph's
 * TURBO_E_INVALID_ARGUMENT instead. */
typedef struct turbo_span {
    uint32_t layer_kind;
    uint32_t flags;
    uint32_t item_index;
    uint32_t fragment_index;
    uint32_t view_id;
    uint32_t classification;
    uint32_t view_byte_start;
    uint32_t view_byte_end;
    uint32_t view_utf16_start;
    uint32_t view_utf16_end;
    uint32_t view_codepoint_start;
    uint32_t view_codepoint_end;
    uint32_t source_byte_start;
    uint32_t source_byte_end;
    uint32_t source_utf16_start;
    uint32_t source_utf16_end;
    uint32_t source_codepoint_start;
    uint32_t source_codepoint_end;
    uint32_t token_start;
    uint32_t token_end;
    uint32_t layer_offset;
    uint32_t layer_len;
    uint32_t instance_offset;
    uint32_t instance_len;
    uint32_t label_offset;
    uint32_t label_len;
    uint32_t value_offset;
    uint32_t value_len;
    double   prob;
} turbo_span;

/* One structured evidence fact supporting a PII mention or candidate.
 *
 * A fact holds small integers only, never matched text or label text:
 * - TURBO_PII_EVIDENCE_SHAPE (1): a = 0, b = 0, c = 0.
 * - TURBO_PII_EVIDENCE_CHECKSUM (2): a is TURBO_PII_CHECKSUM_*, b is 1 when
 *   the check passed and 0 when it failed, c = 0.
 * - TURBO_PII_EVIDENCE_LABEL (3): a and b are [byte_start, byte_end) of the
 *   context label in the layer's view, and c is the phrase index in the
 *   kind's phrase list (built-in phrases first, then extra labels).
 * - TURBO_PII_EVIDENCE_DENY_HIT (4): a is the deny-list index and b is the
 *   term index within that list, c = 0.
 * - TURBO_PII_EVIDENCE_RULE (5): a is the extractor rule number, b = 0,
 *   c = 0. */
typedef struct turbo_pii_fact {
    uint32_t kind;
    uint32_t a;
    uint32_t b;
    uint32_t c;
} turbo_pii_fact;

/* Per-row PII detector identity, evidence slice and optional model score
 * for one TURBO_ANALYSIS_LAYER_PII row in turbo_analysis_result_spans.
 *
 * Every field is a 32-bit word (uint32_t or float), giving 14 words
 * (56 bytes) at 4-byte alignment with no padding. String offsets and byte
 * lengths slice turbo_analysis_result_strings. Facts lie at
 * [fact_start, fact_end) in turbo_analysis_result_pii_facts. When
 * score_kind is 0, the mention has no score (score_value is NaN and the
 * score model slice is empty). */
typedef struct turbo_pii_span {
    uint32_t span_index;
    uint32_t detector_id_offset;
    uint32_t detector_id_len;
    uint32_t detector_version_offset;
    uint32_t detector_version_len;
    uint32_t fact_start;
    uint32_t fact_end;
    uint32_t score_kind;
    uint32_t score_calibrated;
    uint32_t score_model_id_offset;
    uint32_t score_model_id_len;
    uint32_t score_model_version_offset;
    uint32_t score_model_version_len;
    float    score_value;
} turbo_pii_span;

/* One PII candidate row emitted when the analyzer is created with
 * TURBO_ANALYZER_PII_DETAIL.
 *
 * Every field is a 32-bit word (uint32_t or float), giving 39 words
 * (156 bytes) at 4-byte alignment with no padding. Candidates never carry
 * matched text or a normalized value. String slices index
 * turbo_analysis_result_strings; facts lie at [fact_start, fact_end) in
 * turbo_analysis_result_pii_facts. instance_offset and instance_len name
 * the turbo:pii-candidates layer instance; pii_instance_offset and
 * pii_instance_len name the bound turbo:pii layer instance its mention
 * references point into.
 *
 * Disposition fields (disposition is TURBO_PII_DISPOSITION_*):
 * - KEPT (1), NESTED_IN (3), REPEATS (5): disposition_a is the index of the
 *   kept mention in the bound turbo:pii layer (pii_instance_offset,
 *   pii_instance_len); disposition_b = 0, disposition_c = 0.
 * - ALLOWED_BY_RULE (2): disposition_a is TURBO_PII_ALLOW_SCOPE_*,
 *   disposition_b is TURBO_PII_ALLOW_RULE_*, and disposition_c is the rule
 *   index.
 * - REJECTED_BY_RULE (4): disposition_a is TURBO_PII_REJECT_*;
 *   disposition_b = 0, disposition_c = 0. */
typedef struct turbo_pii_candidate {
    uint32_t item_index;
    uint32_t fragment_index;
    uint32_t view_id;
    uint32_t kind_code;
    uint32_t view_byte_start;
    uint32_t view_byte_end;
    uint32_t view_utf16_start;
    uint32_t view_utf16_end;
    uint32_t view_codepoint_start;
    uint32_t view_codepoint_end;
    uint32_t source_byte_start;
    uint32_t source_byte_end;
    uint32_t source_utf16_start;
    uint32_t source_utf16_end;
    uint32_t source_codepoint_start;
    uint32_t source_codepoint_end;
    uint32_t instance_offset;
    uint32_t instance_len;
    uint32_t pii_instance_offset;
    uint32_t pii_instance_len;
    uint32_t label_offset;
    uint32_t label_len;
    uint32_t detector_id_offset;
    uint32_t detector_id_len;
    uint32_t detector_version_offset;
    uint32_t detector_version_len;
    uint32_t fact_start;
    uint32_t fact_end;
    uint32_t disposition;
    uint32_t disposition_a;
    uint32_t disposition_b;
    uint32_t disposition_c;
    uint32_t score_kind;
    uint32_t score_calibrated;
    uint32_t score_model_id_offset;
    uint32_t score_model_id_len;
    uint32_t score_model_version_offset;
    uint32_t score_model_version_len;
    float    score_value;
} turbo_pii_candidate;

/* Create, retain or release an analyzer handle. Both turbo_analyzer and
 * turbo_analysis_result are thread-safe (Send + Sync): an analyzer may be
 * called concurrently from multiple threads, and a result may be read or
 * retained/released across threads while at least one reference remains.
 * Unless its turbo_error's struct_size is refused, an analyzer call sets
 * *out to NULL before anything else, so a call that fails leaves it NULL.
 * Retain returns its argument, and NULL for NULL. */
int32_t turbo_analyzer_create(const turbo_analyzer_desc *desc, turbo_analyzer **out, turbo_error *err);
turbo_analyzer *turbo_analyzer_retain(turbo_analyzer *a);
void    turbo_analyzer_release(turbo_analyzer *a);

/* Detect sentence spans in UTF-8 text, with the bundle's sentence
 * boundary head when it has one and the rule splitter otherwise. A head's
 * sentence runs from its first token's start to its last token's end.
 * Sentence text is read from the row's source range; no covered-text copy
 * is put in the string pool. */
int32_t turbo_analyzer_detect_sentences(turbo_analyzer *a, turbo_text text,
                                        turbo_analysis_result **out, turbo_error *err);

/* Tokenize UTF-8 text with the rule tokenizer. Token text is read from
 * each row's source range; its token range is the one-token range at its
 * item index. With a bundle's token split head the result also holds a
 * word row (TURBO_ANALYSIS_LAYER_WORDS) for each syntactic word of the
 * tokens, read a sentence at a time. */
int32_t turbo_analyzer_tokenize(turbo_analyzer *a, turbo_text text,
                                turbo_analysis_result **out, turbo_error *err);

/* Tag one independent, pre-tokenized sequence with the bundle's
 * part-of-speech head. Rows are token-only: one row per token, with the
 * tag as the label and its probability. Without a part-of-speech head this
 * is unsupported. */
int32_t turbo_analyzer_pos_tag(turbo_analyzer *a, const turbo_text *tokens, uint32_t count,
                               turbo_analysis_result **out, turbo_error *err);

/* Tag one independent, pre-tokenized sequence with the bundle's morphology
 * head. Rows are token-only: one row per token, with the feature string as
 * the label and no probability. Without a morphology head this is
 * unsupported. */
int32_t turbo_analyzer_morphology(turbo_analyzer *a, const turbo_text *tokens, uint32_t count,
                                  turbo_analysis_result **out, turbo_error *err);

/* Lemmatize count (token, tag) pairs with the bundle's lemma head. A head
 * that reads tags reads these, which must be labels of its tag head:
 * another is TURBO_E_INVALID_ARGUMENT. A head that reads none ignores
 * them, though tags still holds count texts. Rows are token-only: one row
 * per token, with the lemma as the label and no probability. Without a
 * lemma head this is unsupported. */
int32_t turbo_analyzer_lemmatize(turbo_analyzer *a, const turbo_text *tokens,
                                 const turbo_text *tags, uint32_t count,
                                 turbo_analysis_result **out, turbo_error *err);

/* Find named entities over one independent, pre-tokenized sequence with
 * the bundle's entity head only. No dictionary, pattern or other
 * recognizer is merged in, and nothing is kept between calls. Rows are
 * token-only: one row per entity, with its token range, its kind as the
 * label, and its probability: the mean of its tokens' for a tagger head,
 * its kind's softmax among the span's own scores for a span classifier.
 * Without an entity head this is unsupported. */
int32_t turbo_analyzer_find_tokens(turbo_analyzer *a, const turbo_text *tokens, uint32_t count,
                                   turbo_analysis_result **out, turbo_error *err);

/* Find named entities directly in UTF-8 text with the bundle's entity
 * head, over the rule tokenizer's tokens a sentence at a time (the
 * sentences turbo_analyzer_detect_sentences finds). Rows are as
 * turbo_analyzer_find_tokens writes them, with the entity's view and
 * source ranges, and a token range into the tokens of the whole text.
 * Without an entity head this is unsupported. */
int32_t turbo_analyzer_find_text(turbo_analyzer *a, turbo_text text,
                                 turbo_analysis_result **out, turbo_error *err);

/* Detect structured PII directly in UTF-8 text. This is a separate task
 * from named-entity recognition; its rows carry the kind as label, the
 * normalized value as value (under TURBO_ANALYZER_PII_VALUES), the numeric
 * kind in token_start (under TURBO_ANALYZER_PII_KIND_IDS), and
 * TURBO_PII_CONFIDENCE_* as classification. */
int32_t turbo_analyzer_detect_pii(turbo_analyzer *a, turbo_text text,
                                  turbo_analysis_result **out, turbo_error *err);

/* Find the sentences as turbo_analyzer_detect_sentences does, run the
 * rule tokenizer, every head of the bundle (one encoder pass a sentence)
 * and the PII task over UTF-8 text,
 * serialize the binary DocumentGraph ("TGRF" wire format) into the
 * result's graph buffer, and expose every supported layer instance as
 * typed rows. A layer whose head the bundle lacks is absent, never
 * replaced by a fallback layer: with no bundle the graph holds the
 * sentence, token and PII layers alone. Each layer's provenance names
 * what wrote it: turbo:sentdetect or turbo-tagger-sentences for the
 * sentences, turbo-tagger-entities or turbo-tagger-spans for the entities,
 * turbo-tagger-words for the words. */
int32_t turbo_analyzer_analyze_graph(turbo_analyzer *a, turbo_text text,
                                     turbo_analysis_result **out, turbo_error *err);

/* Validate a binary DocumentGraph ("TGRF") buffer using the source text
 * stored in the graph itself, and decode every supported layer instance.
 * View coordinates and their checked source projections are both reported.
 * No bundle is needed. A NULL graph_bytes or a graph_len of 0 is
 * TURBO_E_INVALID_ARGUMENT, and so is a graph that does not decode or
 * import, or that holds a row turbo_span does not allow. */
int32_t turbo_analyzer_inspect_graph(turbo_analyzer *a,
                                     const uint8_t *graph_bytes, uint64_t graph_len,
                                     turbo_analysis_result **out, turbo_error *err);

/* Borrow the result's span array (*spans may be NULL when *count is 0). */
int32_t turbo_analysis_result_spans(const turbo_analysis_result *r,
                                    const turbo_span **spans, uint32_t *count,
                                    turbo_error *err);

/* Borrow the result's per-row PII metadata array (*pii_spans may be NULL
 * when *count is 0). Each entry describes one TURBO_ANALYSIS_LAYER_PII row
 * in turbo_analysis_result_spans (matched by span_index), in ascending
 * span_index order. */
int32_t turbo_analysis_result_pii_spans(const turbo_analysis_result *r,
                                        const turbo_pii_span **pii_spans,
                                        uint32_t *count, turbo_error *err);

/* Borrow the result's contiguous PII evidence fact pool (*facts may be NULL
 * when *count is 0). Entries in turbo_analysis_result_pii_spans and
 * turbo_analysis_result_pii_candidates index this array by
 * [fact_start, fact_end). */
int32_t turbo_analysis_result_pii_facts(const turbo_analysis_result *r,
                                        const turbo_pii_fact **facts,
                                        uint32_t *count, turbo_error *err);

/* Borrow the result's PII candidate rows (*candidates may be NULL when
 * *count is 0). Populated only when the analyzer was created with
 * TURBO_ANALYZER_PII_DETAIL. */
int32_t turbo_analysis_result_pii_candidates(const turbo_analysis_result *r,
                                             const turbo_pii_candidate **candidates,
                                             uint32_t *count, turbo_error *err);

/* Borrow the result's contiguous UTF-8 string pool (*pool may be NULL when
 * *bytes is 0). Layer, instance, label and value offset/length pairs slice
 * this pool. */
int32_t turbo_analysis_result_strings(const turbo_analysis_result *r,
                                      const char **pool, uint64_t *bytes,
                                      turbo_error *err);

/* Borrow the result's serialized DocumentGraph ("TGRF") wire buffer (*data
 * may be NULL when *bytes is 0): the graph turbo_analyzer_analyze_graph
 * wrote, or the one turbo_analyzer_inspect_graph read. Other results have
 * none. */
int32_t turbo_analysis_result_graph(const turbo_analysis_result *r,
                                    const uint8_t **data, uint64_t *bytes,
                                    turbo_error *err);

turbo_analysis_result *turbo_analysis_result_retain(turbo_analysis_result *r);
void    turbo_analysis_result_release(turbo_analysis_result *r);

#ifdef __cplusplus
}
#endif

#endif /* TURBO_H */
