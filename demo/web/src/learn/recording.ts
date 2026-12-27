// Shared checks for the unary CPU embedding recording and its replay.
import { fromBinary } from "@bufbuild/protobuf";
import { ModelInferResponseSchema } from "../gen/open_inference_grpc_pb.js";
import { vectorsOf } from "../vectors.js";
import { settingsOf, type Clients, type Context } from "./contract.js";
import { requireDirections } from "./directions.js";
import { clients, embed } from "./runs/embed.js";

export const MODEL = "potion-base-8M";
export const DIGEST = "246591f84bb828e2482b23f4e22a000b9f0930b96373f357771d625dea35feeb";
export const LIMIT = 64 * 1024;

export function exercise(name: string, texts: string[]) {
  const recipe = name === "embed" ? embed : name === "clients" ? clients : undefined;
  if (!recipe || !texts.length) throw new Error("Expected an embedding exercise.");
  const offline = new Proxy({} as Clients, { get() { throw new Error("A recording has no server."); } });
  const context: Context = {
    clients: offline, served: null, forwarded: null, signal: new AbortController().signal,
    source: { kind: "recorded", async bytes() { throw new Error("The reply is already loaded."); } },
  };
  const request = recipe.request(settingsOf([], { model: [MODEL], text: texts }), context);
  return {
    request,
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
      const vectors = vectorsOf(reply, texts.length);
      if (vectors.some((v) => v.length !== 256 || !v.every(Number.isFinite))) throw new Error("Invalid recorded vector.");
      requireDirections(vectors);
      return reply;
    },
    draw(box: HTMLElement, data: Uint8Array) {
      recipe.draw(box, this.decode(data), request, context);
    },
  };
}
