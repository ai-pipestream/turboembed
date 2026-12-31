"""Fit the constants of a static DeBERTa IR to calibration frames, for the Intel NPU's F16.

python -m bundle.reference.deberta_calibrate SOURCE OUT --cpu-sha256 SHA256 --frames FRAMES

SOURCE is a `deberta_kernels` export, FRAMES is a file from
`deberta_calibration`, and OUT is what `deberta_stream` reads. The device
rounds every weight and every result to F16. Nothing here changes what the
encoder computes beyond that rounding. It changes how large the rounding
errors come out on text like the calibration frames. The sealed cases are
not read for the fit. They check the result.

* Row offsets. Softmax ignores a constant added to every score of a row.
  F16 does not: a score near zero is kept forty times finer than one near
  eight, and the keys that get the attention sit at scores of size 3 to 5
  in GLiNER small. The content score is q . k and one position score is
  q . p, so a vector taken from every key, and another from every row of
  that position table, moves a whole row by an amount linear in its
  query. Both vectors are fitted by least squares so that the scores of
  the calibration rows, weighted by their attention, come close to zero
  each time they are rounded: as content score, as position score, as
  the sum of the position scores and as the total. The keys take one
  more layer for it, a subtraction after their scale, on a tensor a
  quarter the size of the scores. The key projection's own weights and
  bias are left alone: the other position score reads the same keys
  through a table that no row offset can pay back, and folding the
  scale of 1/16 into the projection instead would push one weight in
  eighty below the smallest value F16 holds.
* Error feedback. The compiler rounds each weight of a dense layer to
  its nearest F16 value, and the errors of a row add up at random. Here
  a layer is rounded one input column at a time, and what a column lost
  is taken out of the columns not yet rounded, in proportion to how the
  calibration inputs move together (the error feedback of OBQ and GPTQ).
  Every weight ends on an F16 value, so the compiler has nothing left to
  round. Five in six are within one F16 step of their own value in
  GLiNER small and none is further than 5e-4. The row's error on inputs
  like the calibration frames is a fraction of what nearest rounding
  leaves, and the receipt records that fraction.
"""
import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
import openvino as ov
from openvino import opset8 as ops

from . import onnx_to_openvino_ir as ir
from .deberta_f16 import nearest_f16
from .deberta_kernels import SHAPING, _computed, _fixed, _is_constant, _named, _readers, _upstream
from .deberta_probe import read_export
from .deberta_rows import differences, digest, frame, precise_layers, validate_ports, within_cpu_limits

# Added to the diagonal of each least-squares problem, as a share of its mean.
OFFSET_RIDGE = 1e-3
# The same for the input moments of a dense layer. It bounds how far the
# feedback trusts a direction the calibration frames barely move in.
WEIGHT_RIDGE = 1e-2
# Columns rounded between two updates of the columns after them.
BLOCK = 128


def read_frames(path, seq):
    """The token frames, of at most `seq` ids, of a `deberta_calibration` file: a line each, comment lines apart."""
    frames = []
    for line in path.read_text(encoding="ascii").splitlines():
        if line.startswith("#"):
            continue
        ids = np.array([int(piece) for piece in line.split()], np.int32)
        if not 2 <= len(ids) <= seq or ids.min() < 0:
            raise ValueError(f"expected calibration frames of 2 to {seq} token ids")
        frames.append(ids)
    if not frames:
        raise ValueError("expected calibration frames")
    return frames


def pieces(ids, seq):
    """A frame as frames of at most `seq` tokens, which hold every token of it, each between its first and last one.

    A longer frame gives pieces of `seq`. The last one ends where the frame does, over tokens of the one before it.
    """
    if len(ids) <= seq:
        return [ids]
    last = len(ids) - seq + 1
    starts = [*range(1, last, seq - 2), last]
    return [np.concatenate((ids[:1], ids[at:at + seq - 2], ids[-1:])) for at in starts]


def _observed(core, graph, values, frames, seq):
    """Each frame's length, and `values` on the CPU in F32 for that frame."""
    model = core.compile_model(ov.Model(list(values), graph.get_parameters()), "CPU", ir.CHECK_COMPILE)
    for ids in frames:
        result = model(frame(ids, seq))
        yield len(ids), [np.asarray(result[index], np.float64) for index in range(len(values))]


def _attention(exp):
    """The layers of one rebuilt attention that the row offsets read and change."""
    name = exp.friendly_name
    select = exp.input_value(0).get_node()
    if select.get_type_name() == "Subtract":
        select = select.input_value(0).get_node()
    if select.get_type_name() != "Select":
        raise ValueError(f"expected rebuilt masked attention before {name}")
    terms, pending = [], [_upstream(select.input_value(1), ("Reshape",))[1]]
    while pending:
        node = pending.pop()
        if node.get_type_name() == "Add" and not any(_is_constant(value.get_node()) for value in node.input_values()):
            pending.extend(value.get_node() for value in node.input_values())
        else:
            terms.append(node)
    content = [node for node in terms if node.get_type_name() == "MatMul"]
    if len(terms) != 3 or len(content) != 1:
        raise ValueError(f"expected a content score and two position scores before {name}")
    queries, keys = content[0].input_value(0), content[0].input_value(1).get_node()
    if keys.get_type_name() != "Multiply":
        raise ValueError(f"expected the scaled keys before {name}")
    _fixed(keys)
    products = {}
    for term in terms:
        if term is content[0]:
            continue
        product = _upstream(term.output(0), SHAPING)[1]
        if product.get_type_name() != "MatMul" or not product.get_attributes()["transpose_b"]:
            raise ValueError(f"expected a position product under {term.friendly_name}")
        _fixed(product)
        products[_computed(product).get_node().friendly_name == queries.get_node().friendly_name] = (term, product)
    if set(products) != {True, False}:
        raise ValueError(f"expected one position product from the queries and one from the keys before {name}")
    return {"name": name, "content": content[0], "queries": queries, "keys": keys,
            "from_queries": products[True], "from_keys": products[False]}


def _attentions(graph):
    found = [_attention(node) for node in graph.get_ordered_ops() if node.get_type_name() == "Exp"]
    if not found:
        raise ValueError("expected rebuilt attention: run deberta_kernels first")
    return found


def _score_sums(core, graph, found, frames, seq):
    """For each attention, sums over the calibration rows of what the least-squares fit needs.

    Per head: the queries' second moments, then the queries weighted by the row's
    content, first position and second position score. A row's score is its mean
    over the keys, weighted by the attention the row pays them: a row offset moves
    nothing else. Last come the sum of those scores' squares at the four places they
    are rounded, and the number of rows.
    """
    values = []
    for attention in found:
        values += [attention["queries"], attention["content"].output(0),
                   attention["from_queries"][0].output(0), attention["from_keys"][0].output(0)]
    sums = [None] * len(found)
    for length, got in _observed(core, graph, values, frames, seq):
        for index in range(len(found)):
            queries = got[4 * index].reshape(-1, seq, got[4 * index].shape[-1])[:, :length]
            content, first, second = (term.reshape(len(queries), seq, seq)[:, :length, :length]
                                      for term in got[4 * index + 1:4 * index + 4])
            total = content + first + second
            share = np.exp(total - total.max(-1, keepdims=True))
            share /= share.sum(-1, keepdims=True)
            content, first, second = ((share * term).sum(-1) for term in (content, first, second))
            rounded = (content, first, first + second, content + first + second)
            parts = [np.einsum("hni,hnj->hij", queries, queries),
                     *(np.einsum("hnd,hn->hd", queries, score) for score in (content, first, second)),
                     sum(float(np.sum(score * score)) for score in rounded), content.size]
            sums[index] = parts if sums[index] is None else [old + new for old, new in zip(sums[index], parts)]
    return sums


def _fit_offsets(sums):
    """The vector to take from an attention's keys, the one to take from its position rows, and what is left.

    Four roundings see a row's score: the content score less q . u, the first position
    score less q . c, the sum of the position scores less q . c, and the total less
    q . (u + c). What is left is the sum of their squares as a share of what it was.
    """
    moments, content, first, second, size, _ = sums
    heads, width = content.shape
    solved, left = np.empty((heads, 2 * width)), size
    for head in range(heads):
        square = moments[head]
        system = np.block([[2 * square, square], [square, 3 * square]])
        target = np.concatenate([2 * content[head] + first[head] + second[head],
                                 content[head] + 3 * first[head] + 2 * second[head]])
        ridged = system + OFFSET_RIDGE * np.trace(system) / len(system) * np.eye(len(system))
        solved[head] = np.linalg.solve(ridged, target)
        left += solved[head] @ system @ solved[head] - 2 * solved[head] @ target
    return solved[:, :width], solved[:, width:], left / size


def _apply_offsets(attention, from_keys, from_rows):
    keys, name = attention["keys"], attention["name"]
    heads, width = from_keys.shape
    table_port, table = _fixed(attention["from_queries"][1])
    shape = keys.output(0).partial_shape
    if (shape.is_dynamic or list(shape.to_shape())[:2] != [heads, width] or table.data.ndim != 3
            or table.data.shape[0] != heads or table.data.shape[2] != width):
        raise ValueError(f"expected keys as heads, width, positions and a position table of that width before {name}")
    readers = _readers(keys)
    taken = _named(ops.constant(from_keys.reshape(heads, width, 1).astype(np.float32)), keys.friendly_name + "/offset")
    moved = _named(ops.subtract(keys.output(0), taken), keys.friendly_name + "/row_offset")
    for port in readers:
        port.replace_source_output(moved.output(0))
    rows = table.data.astype(np.float64) - from_rows[:, None, :]
    table_port.replace_source_output(
        _named(ops.constant(rows.astype(np.float32)), table.friendly_name + "/row_offset").output(0))


def row_offsets(core, graph, frames, seq):
    """Move each attention's scores toward zero where its calibration rows attend.

    Returns, for each attention, the mean square of its attended scores as a share of
    what it was. This and `feedback_weights` change `graph` itself. `calibrated` works
    on a copy.
    """
    found = _attentions(graph)
    shares = []
    for attention, sums in zip(found, _score_sums(core, graph, found, frames, seq)):
        from_keys, from_rows, left = _fit_offsets(sums)
        _apply_offsets(attention, from_keys, from_rows)
        shares.append(float(left))
    graph.validate_nodes_and_infer_types()
    return shares


def feedback_round(weights, moments, ridge=WEIGHT_RIDGE):
    """`weights` (outputs by inputs) on F16 values, rounded so the errors cancel on inputs with these second moments."""
    left = np.array(weights, np.float64)
    size = left.shape[1]
    moments = moments + ridge * np.trace(moments) / size * np.eye(size)
    # Round the inputs that carry the most first: the later ones absorb what they lose.
    order = np.argsort(-np.diag(moments), kind="stable")
    left, moments = left[:, order], moments[np.ix_(order, order)]
    inverse = np.linalg.inv(moments)
    upper = np.linalg.cholesky((inverse + inverse.T) / 2).T
    rounded = np.empty_like(left)
    for start in range(0, size, BLOCK):
        end = min(start + BLOCK, size)
        lost = np.empty((len(left), end - start))
        for column in range(start, end):
            rounded[:, column] = nearest_f16(left[:, column].astype(np.float32))
            lost[:, column - start] = (left[:, column] - rounded[:, column]) / upper[column, column]
            left[:, column + 1:end] -= np.outer(lost[:, column - start], upper[column, column + 1:end])
        left[:, end:] -= lost @ upper[start:end, end:]
    return rounded[:, np.argsort(order)].astype(np.float32)


def _dense_products(graph, seq):
    """Products of the frame's rows with a rank-2 F32 constant that F16 cannot hold as it is: the dense layers."""
    found = []
    for node in graph.get_ordered_ops():
        if node.get_type_name() != "MatMul" or node.get_attributes()["transpose_a"]:
            continue
        value, right = node.input_value(0), node.input_value(1).get_node()
        if (_is_constant(right) and not _is_constant(value.get_node()) and right.data.ndim == 2
                and right.data.dtype == np.float32 and len(value.partial_shape) == 3
                and list(value.shape)[:2] == [1, seq] and not np.array_equal(nearest_f16(right.data), right.data)):
            found.append(node)
    return found


def feedback_weights(core, graph, frames, seq):
    """Round every dense layer's weights with error feedback. Returns each layer's error against nearest rounding.

    The error is the mean squared error of the layer's product on the calibration
    inputs, as a share of what rounding each weight to its nearest value leaves.
    """
    found = _dense_products(graph, seq)
    if not found:
        raise ValueError("expected dense layers to round")
    sources = {}
    for node in found:
        value = node.input_value(0)
        sources.setdefault((value.get_node().friendly_name, value.get_index()), value)
    moments = dict.fromkeys(sources, 0.0)
    for length, got in _observed(core, graph, sources.values(), frames, seq):
        for key, inputs in zip(sources, got):
            live = inputs[0, :length]
            moments[key] = moments[key] + live.T @ live
    shares = {}
    for node in found:
        value = node.input_value(0)
        seen = moments[(value.get_node().friendly_name, value.get_index())]
        port, constant = _fixed(node)
        across = node.get_attributes()["transpose_b"]
        exact = constant.data.astype(np.float64) if across else constant.data.astype(np.float64).T
        fed = feedback_round(exact, seen)
        nearest = nearest_f16(exact.astype(np.float32))
        left, plain = fed - exact, nearest - exact
        shares[node.friendly_name] = float(np.sum(left @ seen * left) / np.sum(plain @ seen * plain))
        port.replace_source_output(
            _named(ops.constant(fed if across else np.ascontiguousarray(fed.T)), constant.friendly_name + "/fed").output(0))
    graph.validate_nodes_and_infer_types()
    return shares


def calibrated(core, source, frames, seq):
    """A copy of `source` fitted to `frames`, each attention's score share, and each dense layer's error share."""
    if source.is_dynamic():
        raise ValueError("expected a static encoder")
    if not frames:
        raise ValueError("expected calibration frames")
    graph = source.clone()
    scores = row_offsets(core, graph, frames, seq)
    shares = feedback_weights(core, graph, frames, seq)
    names = [node.friendly_name for node in graph.get_ordered_ops()]
    if len(set(names)) != len(names):
        raise ValueError("a fitted layer took a name the encoder already uses")
    return graph, scores, shares


def export(source, out, cpu_sha256, frames_path):
    if out.exists():
        raise FileExistsError(out)
    core = ov.Core()
    receipt = {}
    parent, cases = read_export(core, source, cpu_sha256, receipt)
    hidden = parent.output().shape[2]
    seq = receipt["fixed_seq"]
    validate_ports(parent, hidden, seq)
    if precise_layers(parent):
        raise ValueError("the source export already marks layers: calibrate before deberta_stream")
    if seq < 3:
        raise ValueError("a piece of a frame needs a token between its first and last")
    frames = [piece for ids in read_frames(frames_path, sys.maxsize) for piece in pieces(ids, seq)]
    graph, scores, shares = calibrated(core, parent, frames, seq)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        saved = Path(tmp) / "ir"
        saved.mkdir()
        xml = saved / "model.xml"
        ov.serialize(graph, str(xml))
        highest = ir.refuse_above(xml, ir.DEFAULT_MAX_OPSET)
        ir.refuse_output_precision(xml, ir.OUTPUT_PRECISION)
        loaded = core.read_model(str(xml))
        validate_ports(loaded, hidden, seq)
        cpu = core.compile_model(loaded, "CPU", ir.CHECK_COMPILE)
        checks = []
        for inputs, expected in cases:
            row = differences(expected, cpu(inputs)[0][0, :len(expected)])
            if not within_cpu_limits(row):
                raise ValueError(f"calibrated IR failed CPU preflight: {row}")
            checks.append({"length": len(expected), **row})
        del cpu, loaded
        shutil.copyfile(source / "cases.npz", saved / "cases.npz")
        if digest(saved / "cases.npz") != receipt["cases_sha256"]:
            raise ValueError("reference cases changed while exporting")
        worst = max(shares, key=shares.get)
        receipt.update(parent_cpu_sha256=cpu_sha256.lower(), parent_xml_sha256=receipt["xml_sha256"],
                       parent_bin_sha256=receipt["bin_sha256"], device="CPU", openvino=ov.get_version(),
                       highest_opset=highest, xml_sha256=digest(xml), bin_sha256=digest(xml.with_suffix(".bin")),
                       cases=checks,
                       calibration={"frames_sha256": digest(frames_path), "frames": len(frames),
                                    "tokens": int(sum(len(ids) for ids in frames)),
                                    "ridge": [OFFSET_RIDGE, WEIGHT_RIDGE], "offset_layers": len(scores),
                                    "attended_score_share": float(np.mean(scores)), "fed_layers": len(shares),
                                    "weight_error_share": float(np.mean(list(shares.values()))),
                                    "worst_weight_error_share": [worst, shares[worst]]})
        (saved / "cpu.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        saved.rename(out)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--cpu-sha256", required=True)
    parser.add_argument("--frames", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(export(args.source, args.out, args.cpu_sha256, args.frames)))
