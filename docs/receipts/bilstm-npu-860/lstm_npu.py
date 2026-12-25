"""The tagger's two BiLSTMs as static OpenVINO graphs on the Intel NPU
(#860): what a call costs there, and that the graph computes the LSTM.

The shapes are the trainer's defaults, those of bilstm_random in
analysis/postag/tests: words of 100 + 2 * 50, hidden 128, 17 tags; chars of
25, hidden 50. The NPU compiles static shapes, so rows are padded to
[batch, seq]. The backward direction is a forward LSTM over the reversed
row, so the padding follows the live steps in both and no mask is needed.

    python lstm_npu.py <device> [--calls N]

prints one line per graph and batch: the compile time, then min, p50, mean
and p99 of synchronous calls in ms, and the largest difference of a live
state (the char graph's last states, the word graph's emissions) from the
same LSTM computed here in F64.
"""

import argparse
import time

import numpy as np
import openvino as ov
from openvino import opset5, opset8

WORD_IN, WORD_HIDDEN, TAGS, WORD_SEQ = 200, 128, 17, 40
CHAR_IN, CHAR_HIDDEN, CHAR_SEQ = 25, 50, 40


def weights(rng, inputs, hidden):
    scale = np.sqrt(6.0 / (inputs + hidden))
    w = rng.uniform(-scale, scale, (1, 4 * hidden, inputs)).astype(np.float32)
    r = rng.uniform(-scale, scale, (1, 4 * hidden, hidden)).astype(np.float32)
    b = np.zeros((1, 4 * hidden), np.float32)
    b[:, :hidden] = 1.0  # the forget gate, first in OpenVINO's f, i, c, o
    return w, r, b


def lstm(x, batch, seq, hidden, params):
    zero = np.zeros((batch, 1, hidden), np.float32)
    lengths = np.full((batch,), seq, np.int32)
    node = opset5.lstm_sequence(x, zero, zero, lengths, *params, hidden, "FORWARD")
    return opset8.squeeze(node.output(0), np.int64(1))


def reference(x, params, hidden):
    """[batch, seq, hidden] states in F64."""
    w, r, b = (p[0].astype(np.float64) for p in params)
    h = c = np.zeros((x.shape[0], hidden))
    out = np.zeros((x.shape[0], x.shape[1], hidden))
    for t in range(x.shape[1]):
        gates = x[:, t].astype(np.float64) @ w.T + h @ r.T + b
        f, i, g, o = np.split(gates, 4, axis=1)
        f, i, o = (1 / (1 + np.exp(-v)) for v in (f, i, o))
        c = f * c + i * np.tanh(g)
        h = o * np.tanh(c)
        out[:, t] = h
    return out


def word_graph(batch, dirs, project):
    x = [opset8.parameter([batch, WORD_SEQ, WORD_IN], np.float32, name=n) for n in ("fwd", "bwd")]
    # Each direction's emissions, the backward one's still reversed: the
    # host adds them as it unreverses.
    ends = [
        opset8.matmul(lstm(x[k], batch, WORD_SEQ, WORD_HIDDEN, dirs[k]), project[k], False, True) for k in (0, 1)
    ]
    return ov.Model(ends, x, "word_bilstm")


def char_graph(batch, dirs):
    x = [opset8.parameter([batch, CHAR_SEQ, CHAR_IN], np.float32, name=n) for n in ("fwd", "bwd")]
    ends = [lstm(x[k], batch, CHAR_SEQ, CHAR_HIDDEN, dirs[k]) for k in (0, 1)]
    return ov.Model(ends, x, "char_bilstm")


def reverse(x, lengths):
    out = np.zeros_like(x)
    for row, n in enumerate(lengths):
        out[row, :n] = x[row, :n][::-1]
    return out


def measure(core, device, model, feed, calls):
    start = time.perf_counter()
    compiled = core.compile_model(model, device, {"PERFORMANCE_HINT": "LATENCY", "INFERENCE_PRECISION_HINT": "f32"} if device == "CPU" else {"PERFORMANCE_HINT": "LATENCY"})
    compile_ms = (time.perf_counter() - start) * 1e3
    where = compiled.get_property("EXECUTION_DEVICES")
    request = compiled.create_infer_request()
    for _ in range(5):
        request.infer(feed)
    ms = []
    for _ in range(calls):
        start = time.perf_counter()
        request.infer(feed)
        ms.append((time.perf_counter() - start) * 1e3)
    outs = [np.array(request.get_output_tensor(k).data, np.float64) for k in range(len(compiled.outputs))]
    ms.sort()
    pick = lambda q: ms[round((len(ms) - 1) * q)]
    timing = f"min {ms[0]:.3f} p50 {pick(0.5):.3f} mean {np.mean(ms):.3f} p99 {pick(0.99):.3f}"
    return f"{where} compile {compile_ms:.0f} ms, {timing}", outs


def main():
    args = argparse.ArgumentParser()
    args.add_argument("device")
    args.add_argument("--calls", type=int, default=50)
    args = args.parse_args()
    core = ov.Core()
    print(f"openvino {ov.get_version()}, {args.device}: {core.get_property(args.device, 'FULL_DEVICE_NAME')}")
    rng = np.random.default_rng(860)
    word = [weights(rng, WORD_IN, WORD_HIDDEN) for _ in range(2)]
    char = [weights(rng, CHAR_IN, CHAR_HIDDEN) for _ in range(2)]
    project = [rng.uniform(-0.2, 0.2, (TAGS, WORD_HIDDEN)).astype(np.float32) for _ in range(2)]
    failed = False
    for batch in (1, 32, 64, 256):
        for name, seq, inputs in (("word", WORD_SEQ, WORD_IN), ("char", CHAR_SEQ, CHAR_IN)):
            lengths = rng.integers(1, (seq if name == "word" else 12) + 1, batch)
            x = np.zeros((batch, seq, inputs), np.float32)
            for row, n in enumerate(lengths):
                x[row, :n] = rng.uniform(-0.5, 0.5, (n, inputs))
            feed = [x, reverse(x, lengths)]
            model = word_graph(batch, word, project) if name == "word" else char_graph(batch, char)
            try:
                line, outs = measure(core, args.device, model, feed, args.calls)
            except RuntimeError as e:
                failed = True
                print(f"{name} [{batch}, {seq}]: refused: {str(e).strip()[:600]}")
                continue
            worst = 0.0
            for k in (0, 1):
                dirs, hidden = (word, WORD_HIDDEN) if name == "word" else (char, CHAR_HIDDEN)
                want = reference(feed[k], dirs[k], hidden)
                if name == "word":
                    want = want @ project[k].astype(np.float64).T
                for row, n in enumerate(lengths):
                    live = slice(0, n) if name == "word" else slice(n - 1, n)
                    worst = max(worst, float(np.abs(outs[k][row, live] - want[row, live]).max()))
            print(f"{name} [{batch}, {seq}]: {line}, max difference {worst:.2e}", flush=True)
    raise SystemExit(failed)


if __name__ == "__main__":
    main()
