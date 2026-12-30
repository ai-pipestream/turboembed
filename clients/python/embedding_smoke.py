"""Make the manual's ModelInfer call with the packaged Python stubs."""
import struct
import sys

import grpc
from turboembed_proto import open_inference_grpc_pb2 as api
from turboembed_proto.open_inference_grpc_pb2_grpc import GRPCInferenceServiceStub


def infer(stub, model, texts):
    tensor = api.ModelInferRequest.InferInputTensor(
        name="texts", datatype="BYTES", shape=[len(texts)],
        contents=api.InferTensorContents(bytes_contents=[s.encode("utf-8") for s in texts]),
    )
    request = api.ModelInferRequest(model_name=model, inputs=[tensor])
    return stub.ModelInfer(request, timeout=30)


def main(address, model, *texts):
    if not texts:
        raise ValueError("Pass a text after the address and model.")
    with grpc.insecure_channel(address) as channel:
        answer = infer(GRPCInferenceServiceStub(channel), model, texts)
    out, = answer.outputs
    raw, = answer.raw_output_contents
    rows, width = out.shape
    if (out.name != "vectors" or out.datatype != "FP32" or rows != len(texts)
            or width < 1 or len(raw) != rows * width * 4):
        raise ValueError("Expected one FP32 vector per text.")
    first, = struct.unpack_from("<f", raw)
    print(f"{model} [{rows}, {width}] first {first:.6f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
