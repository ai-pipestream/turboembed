"""A HEF for a Hailo device from a bundle's ONNX export of a BERT encoder.
The bundle tool runs it in the Dataflow Compiler container, with no
network, on files it fetched and hashed. The library never reads the ONNX
file; it loads the HEF this writes.

The HEF takes what the hailo backend gives it (docs/bundle.md, "Graph
inputs"): the word-embedding rows the ids select, [seq, hidden], and an
additive attention bias per head, 0 for a key the mask keeps and MASKED
for one it drops: [heads, seq, seq] as the graph has it, or, for a target
and window in ROW_BIAS_MAX_SEQ, one row of keys, [heads, 1, seq], which
the device repeats over the queries. Every query sees the same keys, so
the output is the same, and a bias the size of the scores costs MiniLM at
128 tokens on a Hailo-10H 5 ms a frame (docs/hailo.md). It gives the last
layer's hidden states, [seq, hidden]. Everything between the gather and
the output is in the HEF: the position and token type add, the
embeddings LayerNorm and every layer.

The export is cut to that shape first:
  - the graph's inputs become constants of the fixed shape [1, seq]:
    input_ids and token_type_ids zeros, attention_mask ones, so the
    position and token type (type 0) lookups fold into constants;
  - the word-embedding Gather's output, the one on input_ids, becomes the
    input word_rows;
  - the tensor every attention Softmax adds to its scores becomes the
    input attn_bias, one bias per head. The scores are the query-key
    MatMul, or that MatMul divided or multiplied by a constant: MiniLM's
    export scales the query and key before the product, BGE's the
    product itself.
A token-classification export, whose output is a classifier's logits
(an Add of a bias and a MatMul by a [hidden, labels] table), gives the
classifier's input instead: the encoder's last hidden states. The
classifier stays on the host. The cut graph is checked against the export
under onnxruntime on every calibration text, on the positions the mask
keeps, before it is compiled; for such an export both give the
classifier's input.

The compiler then parses the cut graph for the target, quantizes it to
8 bits on the calibration texts (tokenized by the bundle's tokenizer,
their word rows gathered and their bias built as the backend does, each a
second time with lower attention scores: SCORE_ROOM), and compiles it.

Arguments: the ONNX file, the HEF to write, the JSON file that says what
ran, then --tokenizer, --calibration (JSON lines, one {"text": ...} each),
--target, --seq and --heads, and optionally --compiler-optimization max,
which has the compiler search for the fastest allocation of the graph on
the device instead of the first that fits: it takes longer to compile
(MiniLM at 128 tokens: about 45 minutes on 32 cores, against about 6)
and changes no weight or quantization, only where the layers run.
--outliers split takes the few neurons with by far the largest values out of
the 8-bit ranges they would spoil for the others (outliers.py); the check
above is then of the graph with them split off.

If the compiler cannot partition the graph into contexts because a
shared input reaches a layer in an earlier context than the input's own
reshape (a 12-layer BERT at 64 or 128 tokens on the Hailo-10H, whose one
attention bias feeds every layer), the compile is run once more with
CONTEXT_BUCKETS added to the model script. The report says which ran.
"""

import argparse
import hashlib
import io
import json
import os
import random
import sys
import tempfile

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper
from onnxsim import simplify
from tokenizers import Tokenizer

import outliers

# The bias for a dropped key: exp(-100) underflows to 0 in the softmax.
# The hailo backend writes the same value (core/hailo/frames.cpp).
MASKED = -100.0

# The targets whose HEF takes one row of bias a head, [heads, 1, seq],
# instead of the scores' [heads, seq, seq], and the longest window it takes
# it at. Dataflow Compiler 5.5.0 places the layer that repeats the row on
# the Hailo-10H at 128 tokens; at 256 it does not ("Titan defuse for node
# resize1 has failed"), with BGE-small at 8 or at 16 bits. 3.34.0 places it
# on the Hailo-8 at 128 tokens, where MiniLM ran 4 to 6% more frames a second
# with it and gave the same vectors.
ROW_BIAS_MAX_SEQ = {"hailo10h": 128, "hailo8": 128, "hailo8l": 128}

# The model script. equalization and matmul correction as Hailo's own
# MiniLM compile uses them, at optimization level 0 with no compression:
# on the Hailo-10H, levels 1 and 2, 16-bit layers and quantization-aware
# finetuning did not come closer to MiniLM's F32 vectors than this.
# --a16 names layer kinds the compiler keeps at 16-bit activations and
# weights: BGE-base on the Hailo-10H needs its residual adds and
# normalizations so.
MODEL_SCRIPT = [
    "model_optimization_config(calibration, batch_size=8, calibset_size={calibset})",
    "pre_quantization_optimization(equalization, policy=enabled)",
    "pre_quantization_optimization(ew_add_fusing, policy=disabled)",
    "model_optimization_flavor(optimization_level=0, compression_level=0)",
    "pre_quantization_optimization(matmul_correction, layers={{matmul*}}, correction_type=zp_comp_block)",
    "model_optimization_config(negative_exponent, layers={{*}}, rank=0)",
]

# The layer kinds --a16 takes, as the compiler names a BERT encoder's
# layers (a kind is every layer whose name starts with it).
A16_KINDS = ("ew_add", "normalization", "layer_normalization", "softmax", "matmul", "conv")

# The context partition GLiNER's DeBERTa compile uses
# (compile_deberta.py): buckets of layers, so that every consumer of a
# shared input can be placed in a context after the input's reshape.
CONTEXT_BUCKETS = (
    "context_switch_param(auto_partition_to_buckets=true, berkitizer_min_size=16, "
    "berkitizer_bucket_size=64, slotter_chances=3)"
)

# The allocator's message when it cannot order the contexts.
PARTITION_ERROR = "Context-Partition topology error"

# How far the 8-bit range of the attention scores reaches below the
# calibration texts' own. The compiler starts it 6.24 (ln 512) under the
# lowest best score any query has in calibration, so that a dropped key's
# share rounds to 0 for a query with no lower one. For a query with a lower
# one, every dropped key gets a share, and a short text in a long window has
# hundreds of them: with no room BGE-small at 256 tokens gave "login" a
# vector at a cosine of 0.85 to the CPU's. Over 899 words and short texts the
# best score fell up to 2.3 below the calibration's (BGE-small, BGE-base,
# BERT-NER).
SCORE_ROOM = 3.0

# How far the cut graph may be from the export on a kept position.
CUT_TOLERANCE = 1e-4

# The seed every random generator the compiler uses starts from.
SEED = 0


def producers(graph):
    return {o: n for n in graph.node for o in n.output}


def word_gather(graph):
    """The Gather on input_ids: its data is the word-embedding table."""
    found = [n for n in graph.node if n.op_type == "Gather" and n.input[1] == "input_ids"]
    if len(found) != 1:
        sys.exit(f"hef_compile: {len(found)} Gathers read input_ids; a BERT export has one, the word embeddings")
    return found[0]


def is_scores(made, consts, node):
    """The query-key MatMul, or that MatMul divided or multiplied by a
    constant (an initializer or a Constant node)."""
    if node.op_type == "MatMul":
        return True
    if node.op_type not in ("Div", "Mul"):
        return False
    x, k = node.input
    constant = k in consts or (k in made and made[k].op_type == "Constant")
    return x in made and made[x].op_type == "MatMul" and constant


def attention_bias(graph):
    """The tensor every attention Softmax adds to its scores."""
    made = producers(graph)
    consts = {t.name for t in graph.initializer}
    biases = set()
    for sm in (n for n in graph.node if n.op_type == "Softmax"):
        add = made.get(sm.input[0])
        if add is None or add.op_type != "Add":
            sys.exit(f"hef_compile: Softmax {sm.name} does not read an Add of the scores and a bias")
        scores = [i for i in add.input if i in made and is_scores(made, consts, made[i])]
        others = [i for i in add.input if i not in scores]
        if len(scores) != 1 or len(others) != 1:
            sys.exit(f"hef_compile: Add {add.name} before a Softmax is not scores plus one bias")
        biases.add(others[0])
    if len(biases) != 1:
        sys.exit(f"hef_compile: the Softmaxes add {len(biases)} different biases; a BERT export adds one mask")
    return biases.pop()


def classifier_input(graph, hidden):
    """For a token-classification export, the tensor its classifier reads:
    the graph's one output is Add(MatMul(x, W), b) with W a [hidden, labels]
    initializer, labels != hidden, and b an initializer. None for an
    encoder export. A classifier in another shape (a Gemm, the table as the
    MatMul's first operand, a bias that is not an initializer) is refused:
    read as an encoder export it would be compiled with its classifier and
    its logits packaged as hidden states."""
    if len(graph.output) != 1:
        sys.exit(f"hef_compile: the export has {len(graph.output)} outputs; a BERT export has one")
    made = producers(graph)
    weights = {t.name: t for t in graph.initializer}

    def table(name):
        """A 2-D initializer with one side the hidden width and the other not."""
        shape = tuple(weights[name].dims) if name in weights else ()
        return len(shape) == 2 and (shape[0] == hidden) != (shape[1] == hidden)

    last = made.get(graph.output[0].name)
    if last is not None and last.op_type == "Gemm":
        sys.exit(f"hef_compile: the export ends in Gemm {last.name}; a classifier is cut only as Add(MatMul(x, W), b)")
    if last is None or last.op_type != "Add":
        return None
    matmuls = [made[i] for i in last.input if i in made and made[i].op_type == "MatMul"]
    if len(matmuls) != 1:
        return None
    x, w = matmuls[0].input
    if table(x):
        sys.exit(
            f"hef_compile: MatMul {matmuls[0].name} has the classifier table {x} as its first operand; "
            "a classifier is cut only as Add(MatMul(x, W), b)"
        )
    if not table(w) or tuple(weights[w].dims)[0] != hidden:
        return None
    if len([i for i in last.input if i in weights]) != 1:
        sys.exit(
            f"hef_compile: the classifier bias of Add {last.name} is not an initializer; "
            "a classifier is cut only as Add(MatMul(x, W), b) with W and b initializers"
        )
    return x


def hidden_output(model, name, hidden):
    """The export with `name`, [batch, seq, hidden], as its only output."""
    g = model.graph
    del g.output[:]
    g.output.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, ["batch", "sequence", hidden]))
    used, keep = {name}, []
    for n in reversed(g.node):
        if any(o in used for o in n.output):
            keep.append(n)
            used.update(n.input)
    del g.node[:]
    g.node.extend(reversed(keep))
    live = [t for t in g.initializer if t.name in used]
    del g.initializer[:]
    g.initializer.extend(live)
    return model


def bias_queries(target, seq):
    """The bias's query axis: 1 where the device repeats one row of keys
    over the queries, else seq."""
    return 1 if seq <= ROW_BIAS_MAX_SEQ.get(target, 0) else seq


def cut(model, seq, hidden, heads, queries):
    """The export with word_rows and attn_bias as its inputs, fixed at [1, seq].
    queries is the bias's query axis: seq, or 1 for one row of keys."""
    g = model.graph
    word = word_gather(g)
    table = next(t for t in g.initializer if t.name == word.input[0])
    bias = attention_bias(g)
    for name in ["input_ids", "attention_mask", "token_type_ids"]:
        inp = [i for i in g.input if i.name == name]
        if not inp:
            if name == "token_type_ids":
                continue
            sys.exit(f"hef_compile: the export has no input {name}")
        g.input.remove(inp[0])
        value = np.ones((1, seq), np.int64) if name == "attention_mask" else np.zeros((1, seq), np.int64)
        g.initializer.append(numpy_helper.from_array(value, name))
    g.input.append(helper.make_tensor_value_info("word_rows", TensorProto.FLOAT, [1, seq, hidden]))
    g.input.append(helper.make_tensor_value_info("attn_bias", TensorProto.FLOAT, [1, heads, queries, seq]))
    for n in g.node:
        for k, i in enumerate(n.input):
            if i == word.output[0]:
                n.input[k] = "word_rows"
            elif i == bias:
                n.input[k] = "attn_bias"
    del g.value_info[:]
    simplified, ok = simplify(model)
    if not ok:
        sys.exit("hef_compile: onnxsim could not check the cut graph")
    return simplified, numpy_helper.to_array(table)


def frames(tok, table, texts, seq, heads, queries):
    """Each text's word rows, per-head bias and mask, as the backend makes
    them (core/hailo/frames.cpp): the positions past the text repeat its first
    row. A tensor's 8-bit range covers every position, so rows of padding,
    which the device never gets, would only widen it."""
    rows, bias, masks = [], [], []
    for t in texts:
        e = tok.encode(t)
        m = np.array(e.attention_mask)
        ids = np.where(m == 1, e.ids, e.ids[0])
        rows.append(table[ids][None].astype(np.float32))
        keys = np.where(m == 1, 0.0, MASKED).astype(np.float32)
        bias.append(np.broadcast_to(keys, (heads, queries, seq)).astype(np.float32))
        masks.append(m)
    return np.stack(rows), np.stack(bias), np.stack(masks)


def with_score_room(rows, bias):
    """Every frame twice, the second time with the scores of its kept keys
    SCORE_ROOM lower. A softmax of scores that are all lower by the same gives
    the same shares, so the encoder computes the same from both, and nothing
    but the range of the scores is changed by the second."""
    lower = np.where(bias == MASKED, bias, bias - np.float32(SCORE_ROOM))
    return np.concatenate([rows, rows]), np.concatenate([bias, lower])


def check_cut(export, cut_path, tok, texts, rows, bias, masks):
    """The cut graph gives the export's hidden states on every kept position.

    Both graphs are compared on their first output: the export's
    last_hidden_state and the cut graph's only output."""
    if not texts or not (len(texts) == len(rows) == len(bias) == len(masks)):
        sys.exit("hef_compile: calibration texts, rows, bias and masks must have equal nonzero counts")
    # Validation is CPU-only; do not create a host-sized pool per graph.
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    full = ort.InferenceSession(export, sess_options=options, providers=["CPUExecutionProvider"])
    part = ort.InferenceSession(cut_path, sess_options=options, providers=["CPUExecutionProvider"])
    typed = any(i.name == "token_type_ids" for i in full.get_inputs())
    worst = 0.0
    for i, t in enumerate(texts):
        e = tok.encode(t)
        ids = np.array([e.ids], np.int64)
        feed = {"input_ids": ids, "attention_mask": np.array([e.attention_mask], np.int64)}
        if typed:
            feed["token_type_ids"] = np.zeros_like(ids)
        a = full.run(None, feed)[0]
        b = part.run(None, {"word_rows": rows[i], "attn_bias": bias[i][None]})[0]
        expected = rows[i].shape
        if len(expected) != 3 or expected[0] != 1 or a.shape != expected or b.shape != expected:
            sys.exit(f"hef_compile: hidden-state shape must be {expected}, got export {a.shape}, cut {b.shape}")
        if masks[i].shape != (expected[1],):
            sys.exit("hef_compile: calibration mask shape does not match the hidden states")
        live = masks[i] == 1
        if not np.any(live):
            sys.exit("hef_compile: calibration text has no kept positions")
        a, b = a[0][live], b[0][live]
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            sys.exit("hef_compile: nonfinite hidden states on a kept position")
        worst = max(worst, float(np.abs(a.astype(np.float64) - b.astype(np.float64)).max()))
    if worst > CUT_TOLERANCE:
        sys.exit(f"hef_compile: the cut graph is {worst} from the export on a kept position, over {CUT_TOLERANCE}")
    return worst


def main():
    p = argparse.ArgumentParser()
    p.add_argument("onnx")
    p.add_argument("out")
    p.add_argument("report")
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--calibration", required=True)
    p.add_argument("--target", required=True)
    p.add_argument("--seq", type=int, required=True)
    p.add_argument("--heads", type=int, required=True)
    p.add_argument("--compiler-optimization", choices=["default", "max"], default="default")
    p.add_argument("--a16", default="", help="layer kinds kept at 16 bits, comma-separated: " + ", ".join(A16_KINDS))
    p.add_argument("--outliers", choices=["keep", "split"], default="keep")
    a = p.parse_args()
    a16 = [k for k in a.a16.split(",") if k]
    if any(k not in A16_KINDS for k in a16) or len(set(a16)) != len(a16):
        sys.exit(f"hef_compile: --a16 {a.a16!r}: distinct layer kinds of {', '.join(A16_KINDS)}")
    with tempfile.TemporaryDirectory() as scratch:
        compile_export(a, a16, scratch)


def compile_export(a, a16, scratch):
    """The HEF and its report, from the parsed arguments. The graphs the
    export is cut to are written to the scratch folder."""
    # The compiler reads USER, which a container run as the caller's uid
    # does not set.
    os.environ.setdefault("USER", "turbo")
    # Every generator the compiler draws from starts at SEED, so two runs
    # quantize alike.
    os.environ["PYTHONHASHSEED"] = str(SEED)
    os.environ["TF_DETERMINISTIC_OPS"] = "1"
    random.seed(SEED)
    np.random.seed(SEED)
    import tensorflow as tf
    import torch

    tf.random.set_seed(SEED)
    torch.manual_seed(SEED)
    from hailo_sdk_client import ClientRunner, __version__ as dfc_version
    from hailo_sdk_client.exposed_definitions import Dims

    with open(a.calibration, "rb") as source:
        calibration = source.read()
    texts = [json.loads(line)["text"] for line in io.StringIO(calibration.decode("utf-8"), newline=None) if line.strip()]
    tok = Tokenizer.from_file(a.tokenizer)
    tok.enable_truncation(a.seq)
    pad = tok.token_to_id("[PAD]")
    if pad is None:
        sys.exit(f"hef_compile: {a.tokenizer} has no [PAD] token")
    tok.enable_padding(length=a.seq, pad_id=pad)

    export = onnx.load(a.onnx)
    word = word_gather(export.graph)
    hidden = numpy_helper.to_array(next(t for t in export.graph.initializer if t.name == word.input[0])).shape[1]
    source = a.onnx
    states = classifier_input(export.graph, hidden)
    if states is not None:
        export = hidden_output(export, states, hidden)
        source = os.path.join(scratch, "hidden.onnx")
        onnx.save(export, source)
        export = onnx.load(source)
    queries = bias_queries(a.target, a.seq)
    cut_model, table = cut(export, a.seq, hidden, a.heads, queries)
    rows, bias, masks = frames(tok, table, texts, a.seq, a.heads, queries)
    if a.outliers == "split":
        cut_model, wide, _ = outliers.split(cut_model, [{"word_rows": r, "attn_bias": b[None]} for r, b in zip(rows, bias)])
    cut_path = os.path.join(scratch, "cut.onnx")
    onnx.save(cut_model, cut_path)
    worst = check_cut(source, cut_path, tok, texts, rows, bias, masks)

    fmt = {
        "word_rows": [Dims.BATCH, Dims.WIDTH, Dims.CHANNELS],
        "attn_bias": [Dims.BATCH, Dims.GROUPS, Dims.WIDTH, Dims.CHANNELS],
    }
    rows, bias = with_score_room(rows, bias)
    # The compiler's layout of the bias: [queries, heads * seq], each
    # query's keys once per head.
    hailo_bias = bias.transpose(0, 2, 1, 3).reshape(len(rows), 1, queries, a.heads * a.seq)

    def build(placement):
        """The HEF, and the model script it was compiled with."""
        runner = ClientRunner(hw_arch=a.target)
        runner.translate_onnx_model(cut_path, "encoder", net_input_format=fmt)
        script = [line.format(calibset=len(rows)) for line in MODEL_SCRIPT]
        script += [f"quantization_param({{{k}*}}, precision_mode=a16_w16)" for k in a16]
        if a.outliers == "split":
            script += outliers.a16_lines(runner.get_hn_dict()["layers"], wide)
        script += placement
        runner.load_model_script("\n".join(script) + "\n")
        runner.optimize({"encoder/input_layer1": rows, "encoder/input_layer2": hailo_bias})
        return runner.compile(), script

    placement = ["performance_param(compiler_optimization_level=max)"] if a.compiler_optimization == "max" else []
    try:
        hef, script = build(placement)
    except Exception as e:  # the SDK raises its own allocator exception types
        if PARTITION_ERROR not in str(e):
            raise
        # The SDK takes no allocation setting once the model is quantized,
        # so the second run starts again from the parse, with the same seed.
        print(f"hef_compile: {PARTITION_ERROR}; compiling again with {CONTEXT_BUCKETS}", file=sys.stderr, flush=True)
        random.seed(SEED)
        np.random.seed(SEED)
        tf.random.set_seed(SEED)
        torch.manual_seed(SEED)
        hef, script = build([*placement, CONTEXT_BUCKETS])
    with open(a.out, "wb") as f:
        f.write(hef)

    report = {
        "tool": "hailo-dataflow-compiler",
        "tool_version": dfc_version,
        "settings": [
            f"hw_arch={a.target}",
            f"seq={a.seq}",
            f"heads={a.heads}",
            f"masked={MASKED!r}",
            f"bias_queries={queries}",
            f"seed={SEED}",
            f"calibration_sha256={hashlib.sha256(calibration).hexdigest()}",
            f"compiler_optimization={a.compiler_optimization}",
            f"a16={','.join(a16)}",
            f"outliers={a.outliers}",
            f"calibration_texts={len(texts)}",
            f"score_room={SCORE_ROOM!r}",
            f"cut_max_abs_diff={worst:.3g}",
            f"output={'classifier_input' if states is not None else 'export'}",
        ]
        + script,
    }
    with open(a.report, "w") as f:
        json.dump(report, f)


if __name__ == "__main__":
    main()
