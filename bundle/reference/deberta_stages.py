"""Run a static encoder in smaller driver submissions without changing its weights."""

import re
import time

import numpy as np
import openvino as ov


def finite_mask(graph):
    """Keep fully masked attention rows finite when the driver lowers F32 to F16."""
    copy = graph.clone()
    count = 0
    for node in copy.get_ordered_ops():
        if node.get_type_name() != "Softmax":
            continue
        select = node.input_value(0).get_node()
        if select.get_type_name() != "Select":
            raise ValueError("expected masked attention before softmax")
        mask = select.input_value(1).get_node()
        if (mask.get_type_name() != "Constant" or mask.data.dtype != np.float32
                or mask.data.size != 1 or mask.data.item() != np.finfo(np.float32).min):
            raise ValueError("unexpected attention mask constant")
        # A padded query has no visible keys. With -inf in every column,
        # subtracting the row maximum produces NaNs that reach later layers.
        floor = np.full_like(mask.data, np.finfo(np.float16).min)
        select.input(1).replace_source_output(ov.opset11.constant(floor).output(0))
        count += 1
    if not count:
        raise ValueError("missing attention softmax")
    return copy


def split_encoder(graph, layers):
    """Cut only at the post-residual layer norms in the static exporter."""
    if layers < 1:
        raise ValueError("layers per stage must be positive")
    # Rewiring changes consumers. Keep the intact graph for the host comparison.
    copy = graph.clone()
    mask = copy.input("attention_mask").get_node()
    first = copy.input("input_ids").get_node()
    final = copy.get_results()[0].input_value(0)
    # The input shared by Q, K and V is the complete residual stream. An
    # identity scale or bias can cause a layer norm's final Add to disappear.
    projections = {}
    gathers = 0
    for node in copy.get_ordered_ops():
        if node.get_type_name() == "GatherElements":
            gathers += 1
        match = re.fullmatch(r"/encoder/layer\.(\d+)/attention/self/(query|key|value)_proj/MatMul",
                             node.friendly_name)
        if match and node.get_type_name() == "MatMul":
            projections.setdefault(int(match[1]), {})[match[2]] = node.input_value(0)
    count = len(projections)
    if set(projections) != set(range(count)) or gathers != 2 * count or layers >= count:
        raise ValueError("expected at least two stages of complete DeBERTa layers")

    stages = []
    for index in range(layers, count, layers):
        inputs = projections[index]
        if len(inputs) != 3 or len(set(inputs.values())) != 1:
            raise ValueError(f"layer {index} has no shared projection input")
        value = inputs["query"]
        if value.shape != final.shape or value.element_type != ov.Type.f32:
            raise ValueError(f"unexpected encoder boundary at layer {index}")
        hidden = ov.opset11.parameter(list(value.shape), np.float32, name="hidden")
        value.replace(hidden.output(0))
        hidden.output(0).tensor.set_names({"hidden"})
        stages.append(ov.Model([value], [first, mask]))
        first = hidden
    stages.append(ov.Model([final], [first, mask]))
    return stages


class StagedEncoder:
    """Pass the entire padded frame between models and preserve the original mask."""

    def __init__(self, models, receipts):
        self.models = models
        self.receipts = receipts

    def __call__(self, inputs):
        feed = inputs
        live = int(inputs["attention_mask"].sum())
        for index, (model, receipt) in enumerate(zip(self.models, self.receipts, strict=True), 1):
            start = time.perf_counter_ns()
            try:
                output = model(feed)[0]
            except Exception as error:
                raise RuntimeError(f"stage {index}: {error}") from error
            finally:
                elapsed = (time.perf_counter_ns() - start) / 1e6
                receipt["max_inference_ms"] = max(receipt.get("max_inference_ms", 0), elapsed)
            if index < len(self.models):
                rows = output[0, :live]
                if not np.isfinite(rows).all() or not np.any(rows, axis=-1).all():
                    raise ValueError(f"stage {index}: nonfinite or zero live row")
            feed = {"hidden": output, "attention_mask": inputs["attention_mask"]}
        return [output]
