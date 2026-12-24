"""Gives the few loudest neurons of a BERT or DeBERTa encoder layers of their
own, and changes nothing the encoder computes: --outliers split of
hef_compile.py and of compile_deberta.py.

The compiler gives an 8-bit tensor one range for all its channels, and a
dense layer's 8-bit weights one step for the whole table. In each
feed-forward block of a BERT encoder a few of the neurons between its two
dense layers are far louder than the rest. On a few tokens only ([CLS],
[SEP], a full stop) their activation is several times any other's, and the
weights that lead out of them are as large: in BGE-base's sixth block one
neuron has a weight of 8.2, where the largest weight of the median neuron is
0.15. One step of a range that holds them is larger than most of the other
values.

So the NEURONS with the largest activations over the calibration texts get a
path beside their block: a [hidden, NEURONS] and a [NEURONS, hidden] table
with the activation between them, whose output is added to the block's. In
the block itself their weights are zero. The path is at 16 bits, and so is
everything else the outliers pass through (a16_lines)."""

import sys

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

# With the compiler's rounding simulated in BGE-base, 4 neurons left the
# worst token of 40 held-out texts at a cosine of 0.936, 8 at 0.959, and
# neither 16 nor 32 did better.
NEURONS = 8


def refuse(why):
    sys.exit(f"--outliers split: {why}")


class Block:
    """A feed-forward block, from the dense layer that reads its state to
    the residual add: MatMul, Add, the activation's nodes, MatMul, Add, Add."""

    def __init__(self, graph, constants, tables, first):
        self.first, self.activation, self.second = first, [], None
        made = {first.output[0]}
        for n in graph.node:
            if made.isdisjoint(n.input):
                continue
            if n.op_type == "MatMul" and n.input[1] in tables:
                self.second = n
                break
            if not set(n.input) <= made | constants:
                refuse(f"{n.name} is inside the feed-forward block of {first.name} and reads something else")
            made.update(n.output)
            self.activation.append(n)
        if self.second is None or len(self.activation) < 2 or self.activation[0].op_type != "Add":
            refuse(f"{first.name} does not start a feed-forward block: a bias, an activation and a second dense layer")
        self.bias = self.activation.pop(0)
        self.neurons = self.second.input[0]
        self.output = self.only_add(graph, self.second.output[0])
        self.residual = self.only_add(graph, self.output.output[0])

    def only_add(self, graph, tensor):
        found = [n for n in graph.node if tensor in n.input]
        if len(found) != 1 or found[0].op_type != "Add":
            refuse(f"{tensor} is not read by one Add")
        return found[0]


def blocks(graph):
    """The feed-forward blocks, and the states between the encoder's halves.
    A dense layer is a MatMul by a table. A state is what dense layers and the
    residual add beside them read: several layers at an attention (three in a
    BERT, seven in a DeBERTa), one at a feed-forward block."""
    constants = {t.name for t in graph.initializer}
    tables = {t.name for t in graph.initializer if len(t.dims) == 2}
    dense, summed = {}, set()
    for n in graph.node:
        if n.op_type == "MatMul" and n.input[1] in tables:
            dense.setdefault(n.input[0], []).append(n)
        elif n.op_type == "Add" and constants.isdisjoint(n.input):
            summed.update(n.input)
    states = {state: readers for state, readers in dense.items() if state in summed}
    found = [Block(graph, constants, tables, readers[0]) for readers in states.values() if len(readers) == 1]
    if not found or len(states) != 2 * len(found):
        refuse(f"{len(states)} states and {len(found)} feed-forward blocks; an encoder has two states a block")
    return found, set(states)


def channel_maxima(model, tensors, frames):
    """The largest magnitude of each channel of these tensors, over the
    calibration frames: the graph's inputs by name, for each frame."""
    probe = onnx.ModelProto()
    probe.CopyFrom(model)
    probe.graph.output.extend(helper.make_tensor_value_info(t, TensorProto.FLOAT, None) for t in tensors)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(probe.SerializeToString(), sess_options=options, providers=["CPUExecutionProvider"])
    top = {}
    for frame in frames:
        for t, x in zip(tensors, session.run(tensors, frame)):
            seen = np.abs(x).reshape(-1, x.shape[-1]).max(axis=0)
            top[t] = np.maximum(top.get(t, seen), seen)
    return top


def split(model, frames, neurons=NEURONS):
    """The graph with the loudest neurons of its feed-forward blocks split
    off, and the names of the nodes whose layers a16_lines keeps at 16 bits."""
    g = model.graph
    found, states = blocks(g)
    top = channel_maxima(model, [b.neurons for b in found], frames)
    values = {t.name: numpy_helper.to_array(t) for t in g.initializer}
    before, wide = {}, []

    def table(name, value):
        g.initializer.append(numpy_helper.from_array(np.ascontiguousarray(value, np.float32), name))
        return name

    def swap(node, old, new):
        node.input[list(node.input).index(old)] = new

    for block in found:
        loudness = top[block.neurons]
        if neurons >= len(loudness):
            refuse(f"{neurons} outliers of the {len(loudness)} neurons of {block.first.name}")
        loud = np.sort(np.argsort(-loudness, kind="stable")[:neurons])
        state, at = block.first.input[0], f"{block.first.output[0]}/outliers"
        whole = {}
        for node in (block.first, block.bias, block.second):
            [name] = [i for i in node.input if i in values]
            whole[node.name] = values[name]
            quiet = values[name].copy()
            # The neurons are the last axis of the first table and its bias,
            # and the first axis of the second table.
            quiet[(loud,) if node is block.second else (..., loud)] = 0
            swap(node, name, table(f"{name}/quiet", quiet))
        path = [
            helper.make_node("MatMul", [state, table(f"{at}/in/table", whole[block.first.name][:, loud])], [f"{at}/in"], f"{at}/in/MatMul"),
            helper.make_node("Add", [f"{at}/in", table(f"{at}/in/bias", whole[block.bias.name][..., loud])], [f"{at}/sum"], f"{at}/in/Add"),
        ]
        named = {block.bias.output[0]: f"{at}/sum"}
        for n in block.activation:
            named.update({o: f"{at}{o}" for o in n.output})
            copy = onnx.NodeProto()
            copy.CopyFrom(n)
            copy.name = f"{at}{n.name}"
            copy.input[:] = [named.get(i, i) for i in n.input]
            copy.output[:] = [named[o] for o in n.output]
            path.append(copy)
        out = block.output.output[0]
        path += [
            helper.make_node("MatMul", [named[block.neurons], table(f"{at}/out/table", whole[block.second.name][loud])], [f"{at}/out"], f"{at}/out/MatMul"),
            helper.make_node("Add", [out, f"{at}/out"], [f"{at}/whole"], f"{at}/out/Add"),
        ]
        swap(block.residual, out, f"{at}/whole")
        before[block.residual.output[0]] = path
        wide += [f"{at}/in/MatMul", f"{at}/out/MatMul", f"{at}/out/Add"]

    nodes = [n for old in g.node for n in [*before.get(old.output[0], []), old]]
    used = {i for n in nodes for i in n.input}
    live = [t for t in g.initializer if t.name in used]
    del g.node[:], g.initializer[:], g.value_info[:]
    g.node.extend(nodes)
    g.initializer.extend(live)
    onnx.checker.check_model(model)

    # The adds the state passes through: the residual ones, and the word
    # rows' with the tables of positions and types. An attention's own adds
    # stay at 8 bits: they hold no outlier and end in an 8-bit softmax, and
    # with heads * seq values a token they are the largest. An Add of a number
    # or of one row is a dense layer's, a normalization's or an activation's.
    single = {t.name for t in live if len(t.dims) < 2}
    carried = {"word_rows", *states}
    for n in nodes:
        if n.op_type == "Add" and single.isdisjoint(n.input) and not carried.isdisjoint(n.input):
            carried.add(n.output[0])
            wide.append(n.name)
    return onnx.shape_inference.infer_shapes(model), wide


def a16_lines(layers, nodes):
    """The model script lines that keep the normalizations and the layers of
    these nodes at 16 bits. A parsed layer names the nodes it was made from,
    and a node that became two layers has both at 16 bits."""
    found, names = set(), ["{normalization*}"]
    for name, layer in layers.items():
        made = set(layer.get("original_names") or ()) & set(nodes)
        if made:
            found |= made
            names.append(name.rpartition("/")[2])
    if len(found) != len(nodes):
        refuse(f"the compiler's parse names {len(found)} of {len(nodes)} layers that hold outliers")
    return [f"quantization_param({name}, precision_mode=a16_w16)" for name in names]
