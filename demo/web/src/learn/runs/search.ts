// Each run owns one fresh index. A failed create never authorizes a delete.
import { create } from "@bufbuild/protobuf";
import { embedBundles, embedModels, embedOff } from "../../embedmodels.js";
import { el } from "../../dom.js";
import { indexBody } from "../../frames.js";
import { FusionStrategy, SearchRequestSchema, TurboSearchService, type SearchRequest, type SearchResponse } from "../../gen/turbo_search_pb.js";
import { recipe } from "../contract.js";
import { readIn } from "../readbar.js";
import { rowWalk } from "../rowwalk.js";
import { modelChoice, modelIn } from "../modelpick.js";

/** What a request is made of besides its fields: the documents, and the model of the index's space. */
const input = new WeakMap<SearchRequest, { texts: string[]; model: string }>();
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
  off(settings, ctx) {
    return ctx.forwarded ? embedOff(settings.one("model"), ctx.served) : "This workbench did not list the writes it allows.";
  },
  picks: (settings, ctx) => [
    ...(settings.one("model") ? [] : [modelChoice(embedModels(ctx.served), ctx.served)]),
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
    input.set(request, { texts, model: modelIn(settings, embedModels(ctx.served)) });
    return request;
  },
  async call(request, ctx) {
    const { texts, model } = input.get(request)!;
    const docs = texts.map((text, i) => ({ id: `doc-${i + 1}`, text }));
    const bundle = embedBundles(ctx.served).find((b) => b.name === model);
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
  draw(box, answer) {
    const result = el("div", { class: "search-lesson" }, el("p", { class: "turbo-note", text: receipts.get(answer) ?? "Recorded search results." }));
    if (!answer.hits.length) {
      result.append("No matching chunks.");
      return box.replaceChildren(result);
    }
    const peak = Math.max(...answer.hits.map((h) => h.score));
    const idle = "Point at a result or use the arrow keys to read its scores.";
    const line = el("p", { class: "turbo-pointed", "aria-live": "polite", text: idle });
    const readings: string[] = [];
    const rows = answer.hits.map((h) => {
      const scores = parts(h.score, h.attribution?.joinContributions);
      const labels = [`Words ${scores[0].toFixed(5)}`, `Phrase ${scores[1].toFixed(5)}`];
      readings.push(`${h.docId}. ${labels.join(", ")}. Total ${h.score.toFixed(5)}.`);
      const bar = el("div", { class: "signals", "aria-hidden": "true" },
        scores.map((x) => el("span", { style: `width:${peak ? 100 * x / peak : 0}%` })));
      return el("tr", {}, el("th", { scope: "row", text: h.docId }), el("td", {}, h.text, bar,
        el("div", { class: "signal-key" }, labels.map((text) => el("span", { text })))), el("td", { text: h.score.toFixed(5) }));
    });
    const head = el("thead", {}, el("tr", {}, ["Source", "Matching chunk", "Score"].map((text) => el("th", { scope: "col", text }))));
    const scroll = el("div", { class: "turbo-scroll", role: "region", tabindex: "0", "aria-label": "Score contributions" },
      el("table", { class: "turbo-matrix" }, head, el("tbody", {}, rows)));
    rowWalk(scroll, rows, (i) => {
      rows.forEach((row, k) => row.classList.toggle("lit", i === k));
      readIn(line, i === null ? idle : readings[i], idle);
    });
    result.append(line, scroll);
    box.replaceChildren(result);
  },
});
