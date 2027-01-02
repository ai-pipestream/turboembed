// The model the page's lists and blocks embed with when none is named, on
// a server whose first bundle is a tagger.

import { test } from "node:test";
import assert from "node:assert/strict";
import { create } from "@bufbuild/protobuf";
import { defaultEmbedBundle, embedBundles, embedModels } from "../src/embedmodels.js";
import { CapabilitiesResponseSchema } from "../src/gen/turbo_analysis_pb.js";
import type { WatchCollectionRequest } from "../src/gen/turbo_search_pb.js";
import { VocabularyArtifactDescriptorSchema, type VocabularyArtifactDescriptor } from "../src/gen/turbo_vocabulary_pb.js";
import type { Context, Settings } from "../src/learn/contract.js";
import { clear, keep } from "../src/learn/desk.js";
import { RUNS } from "../src/learn/registry.js";
import { samples } from "../src/learn/sampletexts.js";

const bundle = (name: string, more = {}) => ({ name, task: "TASK_EMBED", widths: [16], contextLimit: 512, model: { id: name, revision: "1", sha256: "ab" }, ...more });
const served = create(CapabilitiesResponseSchema, {
  defaultEmbedModel: "potion",
  bundles: [bundle("en-ewt", { headSteps: ["turbo-tagger:pos"] }), bundle("rerank", { task: "TASK_RERANK" }), bundle("splade", { sparseEmbeddings: true }), bundle("potion"), bundle("minilm")],
});
const ctx = { served, forwarded: null, source: { kind: "live" }, signal: new AbortController().signal, clients: {} } as unknown as Context;
const settings = (values: Record<string, string[]>): Settings => ({ one: (key) => values[key]?.[0], all: (key) => values[key] ?? [] });
const TEXT = ["A red kite circled the hill.", "The kite was red.", "A red fox slept."];
const BLOCK = { text: TEXT, query: ["red kite"], sample: ["company.txt"], clusters: ["2"], seed: ["1"], graph: ["page"], example: ["bird: A red kite.", "fox: A red fox."], train: TEXT };

test("the server's default comes first, then the others in the server's order", () => {
  assert.deepEqual(embedModels(served), ["potion", "en-ewt", "splade", "minilm"]);
  assert.equal(embedBundles(served)[0], served.bundles[3]);
  for (const none of [null, undefined]) assert.deepEqual(embedModels(none), []);
});

test("a server without a default offers none and holds a block back until it names a model", () => {
  const taggers = create(CapabilitiesResponseSchema, { bundles: [served.bundles[0], served.bundles[2]] });
  const on = { ...ctx, served: taggers } as Context;
  const empty = { ...ctx, served: create(CapabilitiesResponseSchema, { bundles: [served.bundles[1]] }) } as Context;
  assert.equal(defaultEmbedBundle(taggers), undefined);
  assert.deepEqual(embedModels(taggers), []);
  for (const name of ["centroids", "context", "cosine", "cuts", "embed", "graph", "kmeans", "nearest", "quantize", "recall", "solve", "stream", "tokens"]) {
    assert.match(RUNS[name].off(settings(BLOCK), on), /^The server names no default embedding model among those it serves \(en-ewt, splade\)\./, name);
    assert.match(RUNS[name].off(settings(BLOCK), empty), /^No embedding model is loaded\./, name);
    const choice = RUNS[name].picks(settings(BLOCK), on).find((p) => p.key === "model");
    if (choice?.kind === "choice") assert.deepEqual(choice.options, [], name);
    assert.ok(!RUNS[name].off(settings({ ...BLOCK, model: ["en-ewt"] }), on).includes("embedding model"), name);
  }
});

test("every block that embeds offers and sends the server's default, not the tagger served first", async () => {
  const load = samples.load;
  const catalog = '[{"file":"company.txt","title":"A company"}]';
  samples.load = async (path) => new Response(path === "catalog.json" ? catalog : TEXT.join(" "));
  const offered: string[] = [];
  const sent: string[] = [];
  try {
    for (const name of ["centroids", "cosine", "cuts", "embed", "graph", "kmeans", "nearest", "quantize", "recall", "solve", "stream", "tokens"]) {
      const run = RUNS[name];
      const block = settings(name === "cosine" ? { ...BLOCK, text: TEXT.slice(0, 2) } : BLOCK);
      await run.ready?.(block, ctx);
      for (const pick of run.picks(block, ctx)) {
        if (pick.kind !== "choice" || pick.key !== "model") continue;
        assert.equal(pick.options[0].value, "potion", `${name} offers`);
        offered.push(name);
      }
      const request = run.request(block, ctx) as { model?: string; modelName?: string };
      const model = request.modelName ?? request.model;
      assert.equal(model, "potion", `${name} sends`);
      sent.push(name);
    }
  } finally {
    samples.load = load;
  }
  assert.ok(offered.length >= 10, offered.join());
  assert.equal(sent.length, 12);
});

test("a search block makes its index in the space of the server's default", async () => {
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
  const request = RUNS.search.request(settings(BLOCK), on);
  await assert.rejects(RUNS.search.call(request, on), /enough/);
  assert.deepEqual(made, ["potion"]);
});

test("the context block embeds the page it was given with the server's default", async () => {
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
  const block = settings({ graph: ["page"], query: ["red kite"] });
  keep("page", new Uint8Array([1]));
  try {
    const choice = RUNS.context.picks(block, on).find((p) => p.key === "model");
    assert.equal(choice?.kind === "choice" && choice.options[0].value, "potion");
    await assert.rejects(RUNS.context.call(RUNS.context.request(block, on), on), /enough/);
  } finally {
    clear();
  }
  assert.deepEqual([...new Set(asked)], ["potion"]);
});

test("the drift block makes its index in the space of the server's default", async () => {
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
  await assert.rejects(RUNS.drift.watch!({} as HTMLElement, request, settings({ seed: ["red kite"], text: ["red kite"] }), on), /enough/);
  assert.deepEqual(made, ["potion"]);
});
