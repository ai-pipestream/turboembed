// Each run owns one fresh index. A failed create never authorizes a delete.
import { create } from "@bufbuild/protobuf";
import { el } from "../../dom.js";
import { indexBody } from "../../frames.js";
import { pieces } from "../../highlight.js";
import { FusionStrategy, SearchRequestSchema, TurboSearchService, type SearchRequest, type SearchResponse } from "../../gen/turbo_search_pb.js";
import { searchReads, searchRows, searchStory, type SearchDoc } from "../../viz/searchstory.js";
import { recipe } from "../contract.js";
import { hueKey, rankFigure } from "../ranklist.js";

const input = new WeakMap<SearchRequest, string[]>();
const receipts = new WeakMap<SearchResponse, string>();

export function parts(score: number, contributions: Record<number, number> | undefined): number[] {
  if (!contributions || !Object.keys(contributions).length || Object.keys(contributions).some((key) => key !== "0" && key !== "1")) {
    throw new Error("This server did not return the two-clause breakdown. Use a server with join contributions.");
  }
  const [a, b] = [contributions[0] ?? 0, contributions[1] ?? 0];
  if (![score, a, b].every(Number.isFinite) || a < 0 || b < 0 || Math.fround(a + b) !== score) throw new Error("The returned parts do not explain the score.");
  return [a, b];
}

export const freshName = () => "lesson-" + [...crypto.getRandomValues(new Uint8Array(16))].map((b) => b.toString(16).padStart(2, "0")).join("");

export const search = recipe<SearchRequest, SearchResponse>({
  method: TurboSearchService.method.search,
  lead: true,
  calls: () => 6,
  off(_settings, ctx) {
    return ctx.forwarded ? "" : "This workbench did not list the writes it allows.";
  },
  picks: (settings) => [
    { kind: "line", key: "query", label: "Search for", value: settings.one("query") ?? "" },
    { kind: "choice", key: "fusion", label: "Combine by", now: settings.one("fusion") ?? "score", options: [
      { value: "score", label: "Score" }, { value: "rank", label: "Reciprocal rank" },
    ] },
    { kind: "lines", key: "text", label: "One document per line", values: settings.all("text") },
  ],
  freshName,
  request(settings, ctx) {
    const texts = settings.all("text");
    if (!texts.length || texts.length > 8 || texts.some((s) => !s.trim() || [...s].length > 240)) throw new Error("Give one to eight documents of up to 240 characters each.");
    const terms = (settings.one("query") ?? "").trim().toLowerCase().split(/\s+/);
    if (terms.length < 2 || terms.length > 5 || terms.some((s) => !/^[a-z]+$/.test(s))) throw new Error("Use two to five English words, letters only.");
    const how = settings.one("fusion") ?? "score";
    if (how !== "score" && how !== "rank") throw new Error("Choose score or rank.");
    const indexName = ctx.resourceName ?? freshName();
    const request = create(SearchRequestSchema, {
      indexName, topK: 5, queryAst: { clause: { case: "join", value: {
        fusion: how === "score" ? FusionStrategy.SCORE : FusionStrategy.RECIPROCAL_RANK, rrfK: 60,
        children: [
          { clause: { case: "term", value: { terms, topK: 32 } } },
          { clause: { case: "phrase", value: { terms, slop: 0, topK: 32 } } },
        ],
      } } },
    });
    input.set(request, texts);
    return request;
  },
  async call(request, ctx) {
    const docs = input.get(request)!.map((text, i) => ({ id: `doc-${i + 1}`, text }));
    const bundle = ctx.served?.bundles.find((b) => b.task === "TASK_EMBED");
    if (!bundle?.model || !bundle.widths[0]) throw new Error("Load an embedding bundle for the index space.");
    const { id, revision, sha256 } = bundle.model;
    const { indexName } = request;
    const client = ctx.clients.search;
    if (!ctx.put) throw new Error("The document upload bridge is unavailable.");
    const { signal } = ctx;
    signal.throwIfAborted();
    const collectionName = indexName;
    const exists = async () => (await client.listCollections({}, { timeoutMs: 15000 })).collections.some((c) => c.collectionName === collectionName);
    if (await exists()) throw new Error("A collection already uses that name. Run again.");
    signal.throwIfAborted();
    let indexed = false;
    // Wait for the creation receipt even on Stop. Use a fresh call to
    // clean up, since Stop aborts the search signal.
    try {
      await client.createIndex({ spec: { indexName, collectionName, space: { model: { id, revision, sha256 }, dim: bundle.widths[0] } } }, { timeoutMs: 15000 });
    } catch (e) {
      if (signal.aborted) ctx.unconfirmed?.(`Could not confirm creation of ${indexName}. Check the Search tab.`);
      throw new Error(`Could not confirm creation of ${indexName}. ${String(e)}`);
    }
    try {
      signal.throwIfAborted();
      // Wait for the bounded upload too. An early abort can race the
      // server adding the collection after the index has been deleted.
      const result = await ctx.put(TurboSearchService.method.indexDocuments, indexBody(indexName, docs), AbortSignal.timeout(15000)).catch((e) => {
        ctx.unconfirmed?.(`Upload unconfirmed. Check Collections for ${indexName} after the server finishes.`);
        throw new Error(`Upload failed for ${indexName}. ${String(e)}`);
      });
      if (result.indexName !== indexName || result.indexedDocuments !== docs.length) throw new Error("Incomplete index upload.");
      indexed = true;
      signal.throwIfAborted();
      const answer = await client.search(request, { signal });
      if (answer.resolvedIndex !== indexName) throw new Error("Unexpected search index.");
      const count = (n: number, label: string) => `${n} ${label}${n === 1 ? "" : "s"}`;
      receipts.set(answer, `${count(result.indexedDocuments, "document")}, ${count(result.indexedChunks, "chunk")}. Deleted ${indexName}.`);
      return answer;
    } finally {
      // IndexDocuments also creates a collection. DeleteIndex leaves it behind.
      const failed: string[] = [];
      try {
        await client.deleteIndex({ indexName }, { timeoutMs: 15000 });
      } catch (e) {
        failed.push(`index (${String(e)})`);
      }
      try {
        if (indexed || await exists()) await client.deleteCollection({ collectionName }, { timeoutMs: 15000 });
      } catch (e) {
        failed.push(`collection (${String(e)})`);
      }
      if (failed.length) {
        const message = `Could not confirm deletion of ${indexName}. Check Search and Collections. ${failed.join(", ")}`;
        if (signal.aborted) ctx.unconfirmed?.(message);
        throw new Error(message);
      }
    }
  },
  draw(box, answer, request) {
    const note = el("p", { class: "turbo-note", text: receipts.get(answer) ?? "Recorded search results." });
    if (!answer.hits.length) return box.replaceChildren(note, el("p", { text: "No document has any of these words, so there is nothing to rank." }));
    const join = request.queryAst?.clause.case === "join" ? request.queryAst.clause.value : undefined;
    const first = join?.children[0]?.clause;
    const doc: SearchDoc = {
      terms: first?.case === "term" ? first.value.terms : [],
      ranks: join?.fusion === FusionStrategy.RECIPROCAL_RANK,
      documents: input.get(request)?.length ?? answer.hits.length,
      hits: answer.hits.map((h) => {
        const [words, phrase] = parts(h.score, h.attribution?.joinContributions);
        const found = (source: string) => {
          const at = (h.attribution?.matchedSpans ?? []).filter((m) => m.source === source).map((m) => ({ source, label: m.label, start: m.span?.start ?? 0, end: m.span?.end ?? 0 }));
          return pieces(h.text, h.chunkSpan?.start ?? 0, at).map((p) => ({ text: p.text, mark: p.sources.length > 0 }));
        };
        return { id: h.docId, text: h.text, found: { words: found("bm25_term"), phrase: found("phrase") }, words, phrase, score: h.score };
      }),
    };
    box.replaceChildren(
      note,
      rankFigure({
        frames: searchStory(doc),
        heads: ["#", "document", "score"],
        label: "The documents, in the order of their score",
        plays: "Two searches and their sum",
        idle: "Point at a document to read where its score comes from.",
        reads: (i) => searchReads(doc, i),
        below: hueKey(["from the words", "from the phrase"], [0, 5]),
        caption: "What each search gave to each document, in the order of the result",
        columns: ["document", "text", "words", "phrase", "score"],
        rows: searchRows(doc),
        numbers: 2,
      }),
    );
  },
});
