// Which model the page's lists and blocks embed with: the one the lesson
// names, the only one served, or the one the reader chose.

import { test } from "node:test";
import assert from "node:assert/strict";
import { create } from "@bufbuild/protobuf";
import { embedBundles, embedModels } from "../src/embedmodels.js";
import { CapabilitiesResponseSchema } from "../src/gen/turbo_analysis_pb.js";
import type { WatchCollectionRequest } from "../src/gen/turbo_search_pb.js";
import { VocabularyArtifactDescriptorSchema, type VocabularyArtifactDescriptor } from "../src/gen/turbo_vocabulary_pb.js";
import type { Context, Settings } from "../src/learn/contract.js";
import { clear, keep } from "../src/learn/desk.js";
import { RUNS } from "../src/learn/registry.js";
import { samples } from "../src/learn/sampletexts.js";

const bundle = (name: string, more = {}) => ({ name, task: "TASK_EMBED", widths: [16], contextLimit: 512, model: { id: name, revision: "1", sha256: "ab" }, ...more });
const served = create(CapabilitiesResponseSchema, {
  bundles: [bundle("en-ewt", { headSteps: ["turbo-tagger:pos"] }), bundle("rerank", { task: "TASK_RERANK" }), bundle("splade", { sparseEmbeddings: true }), bundle("potion"), bundle("minilm")],
});
const ctx = { served, forwarded: null, source: { kind: "live" }, signal: new AbortController().signal, clients: {} } as unknown as Context;
const settings = (values: Record<string, string[]>): Settings => ({ one: (key) => values[key]?.[0], all: (key) => values[key] ?? [] });
const TEXT = ["A red kite circled the hill.", "The kite was red.", "A red fox slept."];
const EMBEDS = ["centroids", "cosine", "cuts", "embed", "graph", "kmeans", "nearest", "quantize", "recall", "solve", "stream", "tokens"];
const BLOCK = { text: TEXT, query: ["red kite"], sample: ["company.txt"], clusters: ["2"], seed: ["1"], graph: ["page"], example: ["bird: A red kite.", "fox: A red fox."], train: TEXT };

/** A server of one embedding model beside a reranker. */
const single = create(CapabilitiesResponseSchema, { bundles: [served.bundles[1], served.bundles[3]] });
const alone = { ...ctx, served: single } as Context;

test("the embedding models are listed in the server's order", () => {
  assert.deepEqual(embedModels(served), ["en-ewt", "splade", "potion", "minilm"]);
  assert.equal(embedBundles(served)[2], served.bundles[3]);
  for (const none of [null, undefined]) assert.deepEqual(embedModels(none), []);
});

test("a block is held back without an embedding model, or without the one it names", () => {
  const empty = { ...ctx, served: create(CapabilitiesResponseSchema, { bundles: [served.bundles[1]] }) } as Context;
  for (const name of [...EMBEDS, "context"]) {
    assert.match(RUNS[name].off(settings(BLOCK), empty), /^No embedding model is loaded\./, name);
    assert.match(RUNS[name].off(settings({ ...BLOCK, model: ["gone"] }), ctx), /^The server does not serve the embedding model gone\./, name);
    assert.ok(!RUNS[name].off(settings({ ...BLOCK, model: ["en-ewt"] }), ctx).includes("embedding model"), name);
  }
});

test("with several models a block asks for one and makes no request until one is chosen", async () => {
  const load = samples.load;
  const catalog = '[{"file":"company.txt","title":"A company"}]';
  samples.load = async (path) => new Response(path === "catalog.json" ? catalog : TEXT.join(" "));
  try {
    for (const name of EMBEDS) {
      const run: (typeof RUNS)[string] = RUNS[name];
      const values: Record<string, string[]> = name === "cosine" ? { ...BLOCK, text: TEXT.slice(0, 2) } : BLOCK;
      await run.ready?.(settings(values), ctx);
      const pick = run.picks(settings(values), ctx).find((p) => p.key === "model");
      if (pick?.kind !== "choice") throw new Error(`${name} has no model menu`);
      assert.deepEqual([pick.ask, pick.now], ["choose a model", undefined], name);
      assert.deepEqual(pick.options.map((o) => o.value), embedModels(served), name);
      assert.throws(() => run.request(settings(values), ctx), /^Error: Choose a model\.$/);
      const sent = (request: unknown): string | undefined => (request as { modelName?: string }).modelName ?? (request as { model?: string }).model;
      assert.equal(sent(run.request(settings({ ...values, model: ["minilm"] }), ctx)), "minilm", name);
      assert.equal(sent(run.request(settings(values), alone)), "potion", name);
    }
  } finally {
    samples.load = load;
  }
});

test("a search block makes its index in the space of the model chosen", async () => {
  const made: string[] = [];
  const clients = {
    search: {
      async listCollections() { return { collections: [] }; },
      async createIndex({ spec }: { spec: { space: { model: { id: string } } } }) {
        made.push(spec.space.model.id);
        throw new Error("enough");
      },
    },
  };
  const on = { ...ctx, clients, put: async () => { throw new Error("unexpected upload"); } } as unknown as Context;
  assert.throws(() => RUNS.search.request(settings(BLOCK), on), /Choose a model\./);
  const request = RUNS.search.request(settings({ ...BLOCK, model: ["minilm"] }), on);
  await assert.rejects(RUNS.search.call(request, on), /enough/);
  assert.deepEqual(made, ["minilm"]);
});

test("the context block embeds the page it was given with the model chosen", async () => {
  const asked: string[] = [];
  const window = { window: { text: TEXT[0], pageCount: 1 }, segments: [{ start: 0, end: TEXT[0].length, annotations: [{ label: "Paragraph", item: 0 }] }] };
  const clients = {
    analysis: { async inspectDocumentWindow() { return window; } },
    inference: {
      async modelMetadata({ name }: { name: string }) {
        asked.push(name);
        return { properties: {} };
      },
      async modelInfer({ modelName }: { modelName: string }) {
        asked.push(modelName);
        throw new Error("enough");
      },
    },
  };
  const on = { ...ctx, clients } as unknown as Context;
  const block = settings({ graph: ["page"], query: ["red kite"], model: ["minilm"] });
  keep("page", new Uint8Array([1]));
  try {
    assert.throws(() => RUNS.context.request(settings({ graph: ["page"], query: ["red kite"] }), on), /Choose a model\./);
    await assert.rejects(RUNS.context.call(RUNS.context.request(block, on), on), /enough/);
  } finally {
    clear();
  }
  assert.deepEqual([...new Set(asked)], ["minilm"]);
});

test("the drift block makes its index in the space of the model chosen", async () => {
  const made: string[] = [];
  const tsv = new TextEncoder().encode("# turbo-vocabulary 1\n# language=en\nterm\tkind\ttf\nkite\tterm\t2\n");
  let learnt: VocabularyArtifactDescriptor | undefined;
  const clients = {
    search: {
      async listCollections() { return { collections: [] }; },
      async createIndex({ spec }: { spec: { space: { model: { id: string } } } }) {
        made.push(spec.space.model.id);
        throw new Error("enough");
      },
    },
    vocabulary: {
      async listVocabularies() { return { vocabularies: learnt ? [learnt] : [] }; },
      async *downloadVocabulary() {
        yield { frame: { case: "vocabulary", value: learnt } };
        yield { frame: { case: "data", value: tsv } };
      },
      async deleteVocabularyArtifact() {},
    },
  };
  const request = RUNS.drift.request(settings({ seed: ["red kite"], text: ["red kite"] }), ctx) as WatchCollectionRequest;
  const language = "en-x-" + request.collectionName.slice(6).match(/.{8}/g)!.join("-");
  const put = async () => (learnt = create(VocabularyArtifactDescriptorSchema, { artifactId: "a", language, termCount: 1n, byteSize: BigInt(tsv.length) }));
  const on = { ...ctx, clients, put } as unknown as Context;
  await assert.rejects(RUNS.drift.watch!({} as HTMLElement, request, settings({ seed: ["red kite"], text: ["red kite"], model: ["minilm"] }), on), /enough/);
  assert.deepEqual(made, ["minilm"]);
});
