// Learn a small vocabulary, use it as a fixed baseline and read the
// collection's stream one upload at a time. The upload result is a check.
import { create, equals } from "@bufbuild/protobuf";
import { el } from "../../dom.js";
import { indexBody, learnBody } from "../../frames.js";
import { TurboSearchService, VocabularyDriftReportSchema, WatchCollectionRequestSchema, type CollectionEvent, type WatchCollectionRequest } from "../../gen/turbo_search_pb.js";
import { TurboVocabularyService, VocabularyArtifactDescriptorSchema, type VocabularyArtifactDescriptor } from "../../gen/turbo_vocabulary_pb.js";
import { QueryTermFormProto } from "../../gen/turbo_analyze_query_pb.js";
import { OffsetMode } from "../../gen/turbo_typed_annotations_pb.js";
import { agrees, driftReads, driftRows, driftStory, percent, type DriftDoc, type Stemmed } from "../../viz/driftstory.js";
import type { RankRow } from "../../viz/rankrow.js";
import { recipe, type Context, type Settings } from "../contract.js";
import { rankFigure, rankList } from "../ranklist.js";
import { shelfView } from "../shelfview.js";
import { freshName } from "./search.js";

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

/** The words of some lines with their stems, from the rules an English index uses. */
async function stemmed(ctx: Context, lines: string[]): Promise<Stemmed[][]> {
  const query = lines.join("\n");
  const { fields } = await ctx.clients.analysis.analyzeQuery({ query, offsets: OffsetMode.UTF16, fieldProfiles: [{ field: "stem", language: "en", termForm: QueryTermFormProto.QUERY_TERM_FORM_STEM }] }, { signal: ctx.signal, timeoutMs });
  const starts = lines.map((_, i) => lines.slice(0, i).reduce((n, line) => n + line.length + 1, 0));
  const out: Stemmed[][] = lines.map(() => []);
  for (const t of fields[0]?.bm25Terms ?? []) {
    const line = starts.filter((at) => at <= t.spanStart).length - 1;
    out[line].push({ text: query.slice(t.spanStart, t.spanEnd), stem: t.term, start: t.spanStart - starts[line] });
  }
  return out;
}

/** The reports while they come in, and then the figure that tells them. */
function timeline(box: HTMLElement, title: string) {
  const list = rankList(["#", "document", "outside"], "Drift reports in arrival order");
  const rows: RankRow[] = [];
  const reports: { text: string; ratio: number; outside: string[] }[] = [];
  const panel = el("div", { class: "drift-lesson" }, el("p", { class: "turbo-note", text: title }), list.root);
  box.replaceChildren(panel);
  return {
    add(event: CollectionEvent, text: string) {
      const r = event.report;
      if (!r || !(r.oovRatio >= 0 && r.oovRatio <= 1)) throw new Error("Invalid drift report.");
      const i = rows.length;
      reports.push({ text, ratio: r.oovRatio, outside: r.newTerms });
      rows.push({ key: i, place: String(i + 1), words: [{ text }], note: r.newTerms.length ? `outside: ${r.newTerms.join(", ")}` : "nothing outside", bar: [{ share: r.oovRatio, hue: 5 }], score: percent(r.oovRatio) });
      list.show(rows, 0);
    },
    tell(words: Stemmed[][], lines: number) {
      const [known, ...texts] = words;
      const doc: DriftDoc = { list: known, lines, arrivals: reports.map((r, i) => ({ ...r, words: texts[i] })) };
      // The words are marked by their stems. If those did not add up to the report, the marks would be wrong.
      if (!doc.arrivals.every(agrees)) throw new Error("The marked words do not add up to the report.");
      panel.replaceChildren(rankFigure({
        frames: driftStory(doc),
        heads: ["#", "document", "outside"],
        label: "Drift reports in arrival order",
        plays: "The documents coming in, one after another",
        idle: "Point at a document to see which of its words are on the list.",
        reads: (i) => driftReads(doc, i),
        above: shelfView(doc),
        caption: "The report for each document, in the order they came",
        columns: ["#", "document", "outside terms", "outside"],
        rows: driftRows(doc),
        numbers: 3,
      }));
    },
  };
}

// Wait for the subscription to open before submitting anything. A timer
// cannot establish that a server stream is listening.
async function reports(ctx: Context, request: WatchCollectionRequest, texts: string[], add: ReturnType<typeof timeline>["add"]) {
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
  const bundle = ctx.served?.bundles.find((b) => b.task === "TASK_EMBED");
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
    const [seed, texts] = [settings.all("seed"), settings.all("text")];
    const told = timeline(box, "Baseline: " + baselineTerms.join(", "));
    const words = await stemmed(ctx, [baselineTerms.join(" "), ...texts]);
    await reports(ctx, request, texts, told.add);
    told.tell(words, seed.length);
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
  off(_settings, ctx) {
    if (ctx.source.kind !== "live") return "";
    return ctx.forwarded ? limits.get(ctx.clients) ?? "Could not check vocabulary permissions." : "This workbench did not list its writes.";
  },
  picks: (s) => [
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
  draw(box, event) { timeline(box, "One recorded report").add(event, "Recorded document"); },
});
