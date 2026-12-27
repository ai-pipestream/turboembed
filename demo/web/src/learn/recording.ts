// Shared checks for the unary CPU embedding recording and its replay.
import { fromBinary, isMessage, toBinary } from "@bufbuild/protobuf";
import { ModelInferRequestSchema, ModelInferResponseSchema } from "../gen/open_inference_grpc_pb.js";
import { Sha256 } from "../sha256.js";
import { vectorsOf } from "../vectors.js";
import { settingsOf, type Clients, type Context } from "./contract.js";
import { requireDirections } from "./directions.js";
import { clients, embed } from "./runs/embed.js";
import { centroids } from "./runs/centroids.js";
import { kmeansRun } from "./runs/kmeans.js";
import { nearest } from "./runs/nearest.js";
import { cosine } from "./runs/cosine.js";

export const MODEL = "potion-base-8M";
export const DIGEST = "246591f84bb828e2482b23f4e22a000b9f0930b96373f357771d625dea35feeb";
export const LIMIT = 64 * 1024;

const recipes = { embed, clients, nearest, cosine, centroids, kmeans: kmeansRun };
export function supported(name: string): name is keyof typeof recipes {
  return Object.hasOwn(recipes, name);
}

export function exercise(name: string, values: Record<string, string[]>) {
  if (!supported(name) || !values.text?.length) throw new Error("Expected an embedding exercise.");
  const offline = new Proxy({} as Clients, { get() { throw new Error("A recording has no server."); } });
  const context: Context = {
    clients: offline, served: null, forwarded: null, signal: new AbortController().signal,
    source: { kind: "recorded", async bytes() { throw new Error("The reply is already loaded."); } },
  };
  const recipe = recipes[name];
  const request = recipe.request(settingsOf([], { ...values, model: [MODEL] }), context);
  if (!isMessage(request, ModelInferRequestSchema)) throw new Error("Expected a ModelInfer request.");
  const count = request.inputs[0]?.contents?.bytesContents.length;
  if (!count) throw new Error("No text to embed.");
  const requestId = new Sha256().update(toBinary(ModelInferRequestSchema, request)).hex();
  return {
    request,
    // Keep a valid response for a different set of sentences out of this figure.
    pair(data: Uint8Array) {
      return requestId + " " + new Sha256().update(data).hex();
    },
    decode(data: Uint8Array) {
      if (!data.length || data.length > LIMIT) throw new Error("Invalid recording size.");
      const reply = fromBinary(ModelInferResponseSchema, data);
      const parameter = (key: string) => {
        const value = reply.parameters[key]?.parameterChoice;
        return value?.case === "stringParam" ? value.value : undefined;
      };
      if (reply.modelName !== MODEL || reply.modelVersion !== "1" ||
          reply.outputs[0]?.name !== "vectors" || reply.outputs[0].datatype !== "FP32" ||
          parameter("backend") !== "cpu" || parameter("compute_dtype") !== "DTYPE_F32" ||
          parameter("dtype") !== "DTYPE_F32" || parameter("manifest_sha256") !== DIGEST) {
        throw new Error("Expected a Potion revision 1 FP32 response.");
      }
      const vectors = vectorsOf(reply, count);
      if (vectors.some((v) => v.length !== 256 || !v.every(Number.isFinite))) throw new Error("Invalid recorded vector.");
      requireDirections(vectors);
      return reply;
    },
    draw(box: HTMLElement, data: Uint8Array) {
      recipe.draw(box, this.decode(data), request, context);
    },
  };
}
