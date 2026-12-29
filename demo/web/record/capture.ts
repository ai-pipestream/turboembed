import { createClient } from "@connectrpc/connect";
import { createConnectTransport } from "@connectrpc/connect-web";
import { GRPCInferenceService, type ModelInferRequest } from "../src/gen/open_inference_grpc_pb.js";
import { AnalysisService, DeviceBackend, DeviceKind, Dtype } from "../src/gen/turbo_analysis_pb.js";
import { pin } from "../src/learn/recording.js";

export { exercise } from "../src/learn/recording.js";

export function description(model: string) {
  const { id, source, digest } = pin(model);
  return [`model ${id}`, "revision 1", `source ${source}`, `sha256 ${digest}`, "device CPU FP32"].join("\n");
}

export async function capture(baseUrl: string) {
  let bytes: Promise<ArrayBuffer> | undefined;
  const transport = createConnectTransport({
    baseUrl, useBinaryFormat: true, useHttpGet: false,
    async fetch(input, init) {
      const reply = await globalThis.fetch(input, { ...init, redirect: "error" });
      if (reply.url.endsWith("/ModelInfer") && reply.ok) bytes = reply.clone().arrayBuffer();
      return reply;
    },
  });
  const client = createClient(GRPCInferenceService, transport);
  const analysis = createClient(AnalysisService, transport);
  const check = async (model: string) => {
    const { id, source, digest } = pin(model);
    const served = await analysis.capabilities({}, { timeoutMs: 15000 });
    const bundle = served.bundles.find((entry) => entry.name === model);
    const run = bundle?.execution;
    if (bundle?.model?.id !== id || bundle.model.revision !== "1" || bundle.model.sha256 !== digest ||
        bundle.source?.commit !== source || run?.kind !== DeviceKind.CPU ||
        run.backend !== DeviceBackend.CPU || run.computeDtype !== Dtype.F32) {
      throw new Error(`Expected the pinned ${model} CPU FP32 bundle.`);
    }
  };
  return async (request: ModelInferRequest) => {
    await check(request.modelName);
    bytes = undefined;
    await client.modelInfer(request, { timeoutMs: 15000 });
    await check(request.modelName);
    if (!bytes) throw new Error("No ModelInfer response.");
    return new Uint8Array(await bytes);
  };
}
