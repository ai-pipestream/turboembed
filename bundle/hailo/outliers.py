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
everything else the outliers pass through (a16_lines).

The states of a DeBERTa have outliers as well. In the small GLiNER encoders
one of the 768 channels reaches 65, where the median channel stays under 1.5,
and every dense layer that reads the state reads all of them with one 8-bit
step: seven in an attention, the first one in a feed-forward block.
compile_deberta.py therefore has them turned down in front of those layers,
whose weights take the factor back (turned_down)."""

import sys

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

# With the compiler's rounding simulated in BGE-base, 4 neurons left the
# worst token of 40 held-out texts at a cosine of 0.936, 8 at 0.959, and
# neither 16 nor 32 did better.
NEURONS = 8

# With down, an attention's dense layer that would still lose more than this
# share of what it computes reads the state as it is, at 16 bits. Of the
# GLiNER encoders only the multilingual one has such a layer, its last keys.
MOST_LOST = 0.25


def refuse(why):
    sys.exit(f"--outliers split: {why}")


def only_add(graph, tensor):
    found = [n for n in graph.node if tensor in n.input]
    if len(found) != 1 or found[0].op_type != "Add":
        refuse(f"{tensor} is not read by one Add")
    return found[0]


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
        self.output = only_add(graph, self.second.output[0])
        self.residual = only_add(graph, self.output.output[0])


def blocks(graph):
    """The feed-forward blocks, and by name the states between the encoder's
    halves with the dense layers that read them. A dense layer is a MatMul by
    a table. A state is what dense layers and the residual add beside them
    read: several layers at an attention (three in a BERT, seven in a
    DeBERTa), one at a feed-forward block."""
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
    return found, states


def channel_ranges(model, tensors, frames):
    """The smallest value, the largest, the mean and the mean square of each
    channel of these tensors, over the calibration frames: the graph's inputs
    by name, for each frame."""
    probe = onnx.ModelProto()
    probe.CopyFrom(model)
    probe.graph.output.extend(helper.make_tensor_value_info(t, TensorProto.FLOAT, None) for t in tensors)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(probe.SerializeToString(), sess_options=options, providers=["CPUExecutionProvider"])
    seen = {t: [] for t in tensors}
    for frame in frames:
        for t, x in zip(tensors, session.run(tensors, frame)):
            x = x.reshape(-1, x.shape[-1]).astype(np.float64)
            seen[t].append((x.min(axis=0), x.max(axis=0), x.mean(axis=0), (x**2).mean(axis=0)))
    return {t: (np.min(low, axis=0), np.max(high, axis=0), np.mean(mean, axis=0), np.mean(square, axis=0))
            for t, (low, high, mean, square) in ((t, zip(*one)) for t, one in seen.items())}


def loudness(ranges):
    """The largest magnitude of each channel."""
    low, high, _, _ = ranges
    return np.maximum(-low, high)


def without(tables, neurons):
    """A feed-forward block's first table, its bias and its second table, with
    zeros for these neurons."""
    first, bias, second = (t.copy() for t in tables)
    first[:, neurons], bias[..., neurons], second[neurons] = 0, 0, 0
    return first, bias, second


def behind(second):
    """What an error in each neuron of a feed-forward block counts: what the
    block's second table makes of it."""
    return (second.astype(np.float64) ** 2).sum(axis=1)


def turned_down(ranges, readers):
    """How far to turn each channel of a state down in front of the dense
    layers that read it, whose weights take the factor back, and the squared
    error to expect in what they compute. Of each layer: its table, and what
    an error in each of its outputs counts.

    The state has one 8-bit step for all its channels, so a loud one costs the
    others their precision. But the further it is turned down, the larger its
    weights become, and a table has one step too. So every channel louder than
    a limit is turned down to the limit, and the limit is the one with the
    least error to expect.

    The compiler's quantization_groups would give each quarter of a table's
    outputs a step of its own. Its tool aborts on that in a layer with a GELU
    (5.5.0)."""
    low, high, _, square = ranges
    loud = loudness(ranges)
    tried = []
    for limit in np.geomspace(np.median(loud), loud.max(), 32):
        down = np.maximum(1, loud / limit)
        state_step, lost = (np.max(high / down) - np.min(low / down)) / 255, 0
        for table, counts in readers:
            weights = table.astype(np.float64) * down[:, None]
            weight_step = np.abs(weights).max() / 127
            # Rounding is off by a twelfth of the squared step, for each
            # channel of the state and for each weight.
            lost += ((state_step**2 * (weights**2).sum(axis=0) + weight_step**2 * (square / down**2).sum()) * counts).sum() / 12
        tried.append((lost, len(tried), down))
    lost, _, down = min(tried, key=lambda one: one[:2])
    return down, lost


def split(model, frames, neurons=NEURONS, down=False, centred=False):
    """The graph with the loudest neurons of its feed-forward blocks split
    off, the names of the nodes whose layers a16_lines keeps at 16 bits, and
    those of the nodes in front of dense layers that change a state.

    With down the loud channels of the states are turned down in front of the
    dense layers that read them. As many neurons again are split off then,
    those with the largest weights.

    With centred an attention's dense layer that would still lose too much,
    and so reads the state at 16 bits, reads it without its average, and its
    constant takes that back. In multilingual v2.1 this layer's keys stay
    within 10, but each is what is left of a sum and a constant of up to
    1,222, and the compiler of the Hailo-8 has no format for such a constant.
    It stops with an AccelerasDecompositionError (3.34.0). Nearly all of the
    constant is what the average of the state adds up to."""
    g = model.graph
    found, states = blocks(g)
    attentions = {state: readers for state, readers in states.items() if down and len(readers) > 1}
    read = [*attentions, *(n.output[0] for readers in attentions.values() for n in readers)]
    ranges = channel_ranges(model, [*(t for b in found for t in (b.neurons, b.first.input[0])), *read], frames)
    values = {t.name: numpy_helper.to_array(t) for t in g.initializer}
    before, wide, turned = {}, [], []

    def table(name, value):
        g.initializer.append(numpy_helper.from_array(np.ascontiguousarray(value, np.float32), name))
        return name

    def swap(node, old, new):
        node.input[list(node.input).index(old)] = new

    def read_through(op, name, by, state, readers):
        """These dense layers read the state through this Mul or Add. The
        caller has their tables or constants take it back."""
        at = f"{readers[0].output[0]}/outliers/{name}"
        # The compiler works a plain one into the layers behind it, which
        # would undo this one. A slope of 1 changes nothing and keeps it.
        before[readers[0].output[0]] = [
            helper.make_node(op, [state, table(f"{at}/by", by)], [f"{at}/{op}_output"], f"{at}/{op}"),
            helper.make_node("LeakyRelu", [f"{at}/{op}_output"], [at], f"{at}/LeakyRelu", alpha=1.0)]
        for n in readers:
            swap(n, state, at)
        wide.append(f"{at}/{op}")
        turned.append(f"{at}/{op}")

    def turn_down(state, factors, readers):
        read_through("Mul", "down", 1 / factors, state, readers)

    def centre(state, reader):
        """This dense layer reads the state without its average, and its
        constant takes that back."""
        average, add = ranges[state][2], only_add(g, reader.output[0])
        constant = next(i for i in add.input if i in values)
        whole = values[constant] + average @ values[reader.input[1]].astype(np.float64)
        swap(add, constant, table(f"{constant}/centred", whole))
        read_through("Add", "centred", -average, state, [reader])

    for state, readers in attentions.items():
        # What a dense layer loses counts by what it tells the tokens apart with.
        counts = lambda low, high, mean, square: 1 / (square - mean**2).sum()
        dense = [(n, (values[n.input[1]], counts(*ranges[n.output[0]]))) for n in readers]
        wide += [n.name for n, one in dense if turned_down(ranges[state], [one])[1] > MOST_LOST**2]
        exact = [n for n, _ in dense if n.name in wide]
        dense = [(n, one) for n, one in dense if n.name not in wide]
        for n in exact if centred else ():
            centre(state, n)
        if dense:
            factors, _ = turned_down(ranges[state], [one for _, one in dense])
            for n, (weights, _) in dense:
                swap(n, n.input[1], table(f"{n.input[1]}/quiet", weights * factors[:, None]))
            turn_down(state, factors, [n for n, _ in dense])

    for block in found:
        heard = loudness(ranges[block.neurons])
        if neurons * (1 + down) >= len(heard):
            refuse(f"{neurons * (1 + down)} outliers of the {len(heard)} neurons of {block.first.name}")
        loud = np.sort(np.argsort(-heard, kind="stable")[:neurons])
        state, at = block.first.input[0], f"{block.first.output[0]}/outliers"
        nodes = block.first, block.bias, block.second
        names = [next(i for i in node.input if i in values) for node in nodes]
        whole = [values[name] for name in names]

        if down:
            first, _, second = without(whole, loud)
            factors, _ = turned_down(ranges[state], [(first, behind(second))])
            largest = np.abs(first * factors[:, None]).max(axis=0)
            loud = np.sort(np.append(loud, np.argsort(-largest, kind="stable")[:neurons]))
        quiet = first, bias, second = without(whole, loud)
        if down:
            factors, _ = turned_down(ranges[state], [(first, behind(second))])
            quiet = first * factors[:, None], bias, second
            turn_down(state, factors, [block.first])
        for node, name, value in zip(nodes, names, quiet):
            swap(node, name, table(f"{name}/quiet", value))
        path = [
            helper.make_node("MatMul", [state, table(f"{at}/in/table", whole[0][:, loud])], [f"{at}/in"], f"{at}/in/MatMul"),
            helper.make_node("Add", [f"{at}/in", table(f"{at}/in/bias", whole[1][..., loud])], [f"{at}/sum"], f"{at}/in/Add"),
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
            helper.make_node("MatMul", [named[block.neurons], table(f"{at}/out/table", whole[2][loud])], [f"{at}/out"], f"{at}/out/MatMul"),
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
    return onnx.shape_inference.infer_shapes(model), wide, turned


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


def plain_states_line(layers, turned):
    """The model script line that leaves the states as they are which these
    nodes give to the dense layers behind them, after a split with down.

    The compiler's equalization scales every channel of a tensor, by up to 16,
    until all fill its 8-bit range alike, however coarse the weights become
    that read them: in the small GLiNER encoders' feed-forward blocks up to 9
    times as coarse. It takes this setting from the layer that makes the
    tensor."""
    names = [name.rpartition("/")[2] for name, layer in layers.items()
             if layer["type"] == "normalization" and not set(turned).isdisjoint(layer.get("original_names") or ())]
    if not turned or len(names) != len(turned):
        refuse(f"the compiler's parse kept {len(names)} of the {len(turned)} layers that turn a state down")
    return f"pre_quantization_optimization(equalization, layers=[{', '.join(names)}], policy=disabled)"
