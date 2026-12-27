import { createClient } from "@connectrpc/connect";
import { createConnectTransport } from "@connectrpc/connect-web";
import { GRPCInferenceService, type ModelInferRequest } from "../src/gen/open_inference_grpc_pb.js";
import { AnalysisService, DeviceBackend, DeviceKind, Dtype } from "../src/gen/turbo_analysis_pb.js";
import { MODEL } from "../src/learn/recording.js";

export { exercise } from "../src/learn/recording.js";

const id = "minishlab/potion-base-8M";
const revision = "bf8b056651a2c21b8d2565580b8569da283cab23";
const digest = "246591f84bb828e2482b23f4e22a000b9f0930b96373f357771d625dea35feeb";
export const pin = [`model ${id}`, "revision 1", `source ${revision}`, `sha256 ${digest}`, "device CPU FP32"].join("\n");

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
  const check = async () => {
    const served = await analysis.capabilities({}, { timeoutMs: 15000 });
    const bundle = served.bundles.find((entry) => entry.name === MODEL);
    const run = bundle?.execution;
    if (bundle?.model?.id !== id || bundle.model.revision !== "1" || bundle.model.sha256 !== digest ||
        bundle.source?.commit !== revision || run?.kind !== DeviceKind.CPU ||
        run.backend !== DeviceBackend.CPU || run.computeDtype !== Dtype.F32) {
      throw new Error("Expected the pinned Potion CPU FP32 bundle.");
    }
  };
  await check();
  return async (request: ModelInferRequest) => {
    bytes = undefined;
    await client.modelInfer(request, { timeoutMs: 15000 });
    await check();
    if (!bytes) throw new Error("No ModelInfer response.");
    return new Uint8Array(await bytes);
  };
}
