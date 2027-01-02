// Learn a small vocabulary, use it as a fixed baseline and read the
// collection's stream one upload at a time. The upload result is a check.
import { create, equals } from "@bufbuild/protobuf";
import { embedBundles, embedModels, embedOff } from "../../embedmodels.js";
import { el } from "../../dom.js";
import { indexBody, learnBody } from "../../frames.js";
import { TurboSearchService, VocabularyDriftReportSchema, WatchCollectionRequestSchema, type CollectionEvent, type WatchCollectionRequest } from "../../gen/turbo_search_pb.js";
import { TurboVocabularyService, VocabularyArtifactDescriptorSchema, type VocabularyArtifactDescriptor } from "../../gen/turbo_vocabulary_pb.js";
import { recipe, type Context, type Settings } from "../contract.js";
import { rowWalk } from "../rowwalk.js";
import { readIn } from "../readbar.js";
import { freshName } from "./search.js";
import { modelChoice, modelIn } from "../modelpick.js";

const limits = new WeakMap<Context["clients"], string>();
const timeoutMs = 15000;
const newName = () => freshName().replace(/^lesson-/, "drift-");

export function learned(text: string, count: bigint): string[] {
  const terms = text.split("\n").slice(3).flatMap((line) => {
    const [word, kind] = line.split("\t");
    return kind === "term" && /^[a-z]+$/.test(word) ? [word] : [];
  });
  if (!terms.length || BigInt(terms.length) !== count) throw new Error("Incomplete vocabulary.");
  return terms;
}

async function baseline(ctx: Context, v: VocabularyArtifactDescriptor) {
  const { vocabulary } = ctx.clients;
  const opts = { signal: ctx.signal, timeoutMs };
  const list = await vocabulary.listVocabularies({}, opts);
  const same = (other: VocabularyArtifactDescriptor) => equals(VocabularyArtifactDescriptorSchema, v, other);
  if (!list.vocabularies.some(same)) throw new Error("The stored vocabulary is missing.");
  const bytes: number[] = [];
  let header = false;
  for await (const { frame } of vocabulary.downloadVocabulary({ artifactId: v.artifactId }, opts)) {
    if (!header && frame.case === "vocabulary" && same(frame.value)) header = true;
    else if (header && frame.case === "data" && bytes.length + frame.value.length <= 65536) {
      for (const b of frame.value) bytes.push(b);
    } else throw new Error("Unexpected vocabulary frame.");
  }
  if (BigInt(bytes.length) !== v.byteSize) throw new Error("Incomplete vocabulary download.");
  return learned(new TextDecoder("utf-8", { fatal: true }).decode(new Uint8Array(bytes)), v.termCount);
}

function timeline(box: HTMLElement, terms: string[]) {
  const idle = "Point at a report or use the arrow keys to read it.";
  const line = el("p", { class: "turbo-pointed", "aria-live": "polite", text: idle });
  const log = el("tbody");
  const head = el("thead", {}, el("tr", {}, ["Order", "Document", "Outside"].map((text) => el("th", { scope: "col", text }))));
  const scroll = el("div", { class: "turbo-scroll", tabindex: "0", role: "region", "aria-label": "Drift reports in arrival order" },
    el("table", { class: "turbo-matrix" }, head, log));
  const rows: HTMLElement[] = [];
  const notes: string[] = [];
  const title = terms.length ? "Baseline: " + terms.join(", ") : "One recorded report";
  const panel = el("div", { class: "search-lesson drift-lesson" }, el("p", { text: title }), line, scroll);
  box.replaceChildren(panel);
  rowWalk(scroll, rows, (i) => {
    rows.forEach((row, k) => row.classList.toggle("lit", i === k));
    readIn(line, i === null ? idle : notes[i], idle);
  });
  return (event: CollectionEvent, text: string) => {
    const r = event.report;
    if (!r || !(r.oovRatio >= 0 && r.oovRatio <= 1)) throw new Error("Invalid drift report.");
    const value = (100 * r.oovRatio).toFixed(1) + "%";
    const terms = r.newTerms.join(", ") || "(none)";
    const order = String(rows.length + 1);
    const bar = el("div", { class: "signals", "aria-hidden": "true" }, el("span", { style: `width:${100 * r.oovRatio}%` }));
    const row = el("tr", {}, el("th", { scope: "row", text: order }), el("td", {}, text, bar, "Outside terms: " + terms), el("td", { text: value }));
    notes.push(`Report ${order}. ${value} outside. Terms: ${terms}.`);
    rows.push(row);
    log.append(row);
  };
}

// Wait for the subscription to open before submitting anything. A timer
// cannot establish that a server stream is listening.
async function reports(ctx: Context, request: WatchCollectionRequest, texts: string[], add: ReturnType<typeof timeline>) {
  const close = new AbortController();
  const signal = AbortSignal.any([ctx.signal, close.signal]);
  const indexName = request.collectionName;
  let opened!: () => void;
  const ready = new Promise<void>((resolve) => { opened = resolve; });
  const stream = ctx.clients.search.watchCollection(request, { signal, onHeader: opened, timeoutMs: 60000 })[Symbol.asyncIterator]();
  try {
    for (const [i, text] of texts.entries()) {
      signal.throwIfAborted();
      const pending = stream.next();
      // Observe stream failures even when an upload fails first.
      void pending.catch(() => {});
      if (!i) await Promise.race([ready, pending.then(() => { throw new Error("Watch ended or sent an unexpected report before indexing."); })]);
      signal.throwIfAborted();
      const result = await ctx.put!(TurboSearchService.method.indexDocuments, indexBody(indexName, [{ id: "doc-" + (i + 1), text }]), AbortSignal.timeout(timeoutMs))
        .catch((e) => {
          ctx.unconfirmed?.(`Upload unconfirmed. Check Collections for ${indexName} after the server finishes.`);
          throw e;
        });
      signal.throwIfAborted();
      const event = await pending;
      if (event.done || event.value.collectionName !== indexName || event.value.sourceIndex !== indexName || !event.value.report ||
          result.indexName !== indexName || result.indexedDocuments !== 1 || !result.drift ||
          !equals(VocabularyDriftReportSchema, result.drift, event.value.report)) {
        throw new Error("The report does not match the upload.");
      }
      add(event.value, text);
    }
  } finally {
    close.abort();
    await stream.return?.().catch(() => {});
  }
}

async function watch(box: HTMLElement, request: WatchCollectionRequest, settings: Settings, ctx: Context) {
  const { signal, clients: { search, vocabulary } } = ctx;
  const indexName = request.collectionName;
  const collectionName = indexName;
  const model = modelIn(settings, embedModels(ctx.served));
  const bundle = embedBundles(ctx.served).find((b) => b.name === model);
  if (!ctx.put || !bundle?.model || !bundle.widths[0]) throw new Error("Load an embedding model and enable uploads.");
  const { id, revision, sha256 } = bundle.model;
  const [collections, existing] = await Promise.all([search.listCollections({}, { signal, timeoutMs }), vocabulary.listVocabularies({}, { signal, timeoutMs })]);
  if (collections.collections.some((c) => c.collectionName === indexName)) throw new Error("Collection name already in use.");
  signal.throwIfAborted();
  // A private language subtag distinguishes this file even if another
  // reader learns the same sample. Its header is part of the file hash.
  const language = "en-x-" + indexName.slice(6).match(/.{8}/g)!.join("-");
  const body = learnBody({ language, lowercase: true }, settings.all("seed"));
  const v = await ctx.put(TurboVocabularyService.method.learnVocabulary, body, AbortSignal.timeout(timeoutMs)).catch((e) => {
    ctx.unconfirmed?.(`Check Vocabulary for the language tag ${language}.`);
    throw e;
  });
  const { artifactId } = v;
  if (!artifactId || v.language !== language || existing.vocabularies.some((a) => a.artifactId === artifactId)) throw new Error("Could not confirm a fresh vocabulary. Left it alone.");
  let index = false;
  let collection = false;
  try {
    const baselineTerms = await baseline(ctx, v);
    signal.throwIfAborted();
    const space = { model: { id, revision, sha256 }, dim: bundle.widths[0] };
    await search.createIndex({ spec: { indexName, collectionName, space } }, { timeoutMs }).catch((e) => {
      ctx.unconfirmed?.(`Check Search for ${indexName}.`);
      throw e;
    });
    index = true;
    signal.throwIfAborted();
    await search.setCollection({ collectionName, baselineTerms, oovAlertThreshold: 0 }, { timeoutMs }).catch((e) => {
      ctx.unconfirmed?.(`Check Collections for ${collectionName}.`);
      throw e;
    });
    collection = true;
    signal.throwIfAborted();
    await reports(ctx, request, settings.all("text"), timeline(box, baselineTerms));
  } finally {
    const errors: string[] = [];
    if (index) await search.deleteIndex({ indexName }, { timeoutMs }).catch(() => errors.push("index " + indexName));
    if (collection) await search.deleteCollection({ collectionName }, { timeoutMs }).catch(() => errors.push("collection " + collectionName));
    await vocabulary.deleteVocabularyArtifact({ artifactId }, { timeoutMs }).catch(() => errors.push("vocabulary " + artifactId));
    if (errors.length) {
      const message = "Could not confirm removal of " + errors.join(", ");
      if (signal.aborted) ctx.unconfirmed?.(message);
      throw new Error(message);
    }
  }
  return signal.aborted ? "Stopped." : `Removed index and collection ${indexName} and vocabulary ${artifactId}.`;
}

export const drift = recipe<WatchCollectionRequest, CollectionEvent>({
  method: TurboSearchService.method.watchCollection,
  lead: true,
  freshName: newName,
  async ready(_settings, ctx) {
    if (ctx.source.kind !== "live" || limits.has(ctx.clients)) return;
    const { limits: l } = await ctx.clients.vocabulary.listDictionaryFormats({}, { signal: ctx.signal, timeoutMs });
    limits.set(ctx.clients, l?.admin && l.store ? "" : "Start an isolated server with --admin and --vocabulary-dir.");
  },
  off(settings, ctx) {
    if (ctx.source.kind !== "live") return "";
    if (!ctx.forwarded) return "This workbench did not list its writes.";
    return (limits.get(ctx.clients) ?? "Could not check vocabulary permissions.") || embedOff(settings.one("model"), ctx.served);
  },
  picks: (s, ctx) => [
    ...(s.one("model") ? [] : [modelChoice(embedModels(ctx.served), ctx.served)]),
    { kind: "lines", key: "seed", label: "Learn from", values: s.all("seed") },
    { kind: "lines", key: "text", label: "Index one line at a time", values: s.all("text") },
  ],
  request(settings, ctx) {
    for (const lines of [settings.all("seed"), settings.all("text")]) {
      if (!lines.length || lines.length > 5 || lines.some((s) => !s.trim() || !/^[A-Za-z ]{1,80}$/.test(s))) throw new Error("Use one to five lines of up to 80 English letters and spaces in each box.");
    }
    return create(WatchCollectionRequestSchema, { collectionName: ctx.resourceName ?? newName() });
  },
  watch,
  async call() { throw new Error("Use a live watch for the complete stream."); },
  draw(box, event) { timeline(box, [])(event, "Recorded document"); },
});
