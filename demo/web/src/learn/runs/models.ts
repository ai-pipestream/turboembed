// `turbo run models`: a sample and one card for each of the lesson's
// models (learn/modelcards.ts). Run makes four calls and changes
// nothing: the catalog (`ListModelCatalog`), what this user has agreed
// to (`ListLicenceAcceptances`), what the server serves now
// (`Capabilities`, asked afresh: a load on another tab may have changed
// it), and the sample through the steps that need no model
// (`AnalyzeDocumentProgressive`). Each change is a button of its own on
// a card. A server without a catalog is no failure of the run: the block
// says how to start one, and shows what the server finds with no model.

import { create } from "@bufbuild/protobuf";
import { Code, ConnectError } from "@connectrpc/connect";
import { AnalysisService, AnalyzePipelineRequestSchema } from "../../gen/turbo_analysis_pb.js";
import {
  ListModelCatalogRequestSchema,
  ListModelCatalogResponseSchema,
  TurboCatalogService,
  type ListModelCatalogRequest,
  type ListModelCatalogResponse,
} from "../../gen/turbo_training_pb.js";
import { OffsetMode } from "../../gen/turbo_typed_annotations_pb.js";
import { BUILT_IN_STEPS, foundIn } from "../../viz/modelfinds.js";
import { FOR_RUN, answers, offCalls, readModels, sampleOf, type LogRow } from "../../viz/modelstory.js";
import { analyzed, typedOf } from "../analysis.js";
import { path, recipe, type Clients, type Settings } from "../contract.js";
import { drawModels, type ModelsRead } from "../modelcards.js";
import { timed, type AddRow } from "../modellog.js";

/** The paths of the writes a card's buttons send, as the bridge lists what it forwards. */
export const WRITE_PATHS: Record<string, string> = {
  RecordLicenceAcceptance: path(TurboCatalogService.method.recordLicenceAcceptance),
  InstallModel: path(TurboCatalogService.method.installModel),
  LoadBundle: path(AnalysisService.method.loadBundle),
};

/** What the block's settings hold, by the request they made: the request itself is empty. */
const settled = new WeakMap<ListModelCatalogRequest, Pick<ModelsRead, "models" | "sample" | "question">>();

/** What Run read besides the catalog, by the answer it came with. */
const alongside = new WeakMap<ListModelCatalogResponse, Pick<ModelsRead, "catalog" | "acceptances" | "capabilities" | "found">>();

/** Every call this page has made for the block, by the page's own clients: a run adds to the rows and drops none. */
const sent = new WeakMap<Clients, LogRow[]>();

/** The rows of the calls sent with `clients` so far, the first call first. */
export function rowsFor(clients: Clients): LogRow[] {
  const rows = sent.get(clients) ?? [];
  sent.set(clients, rows);
  return rows;
}

/** The request: empty. A setting the block cannot read fails the run before anything is sent. */
export function modelsRequest(settings: Settings): ListModelCatalogRequest {
  const models = readModels(settings.all("model"));
  const sample = sampleOf(settings.all("text"));
  const request = create(ListModelCatalogRequestSchema);
  settled.set(request, { models, sample, question: (settings.one("question") ?? "").trim() });
  return request;
}

/** Whether `e` is the catalog call refused because the server has no catalog. */
function noCatalog(e: unknown): boolean {
  return e instanceof ConnectError && e.code === Code.Unimplemented;
}

export const models = recipe<ListModelCatalogRequest, ListModelCatalogResponse>({
  method: TurboCatalogService.method.listModelCatalog,
  // Never off: the block says itself what is missing.
  off: () => "",
  picks: (settings) => [
    { kind: "lines", key: "text", label: "Sample", values: settings.all("text") },
    { kind: "line", key: "question", label: "Question", value: settings.one("question") ?? "", optional: true },
  ],
  request: (settings) => modelsRequest(settings),
  async call(request, ctx) {
    const rows = rowsFor(ctx.clients);
    // The table is drawn when the four are over, from these rows.
    const add: AddRow = (r) => {
      rows.push(r);
      return () => undefined;
    };
    const read = <T>(call: string, send: () => Promise<T>, answer: (r: T) => string): Promise<T> => timed(add, call, FOR_RUN, send, answer);
    const { catalog: calls, analysis } = ctx.clients;
    const with_ = { signal: ctx.signal };
    let catalog: ListModelCatalogResponse | null = null;
    try {
      catalog = await read("ListModelCatalog", () => calls.listModelCatalog(request, with_), (r) => answers.catalog(r.entries.length));
    } catch (e) {
      if (!noCatalog(e)) throw e;
    }
    const acceptances = catalog && (await read("ListLicenceAcceptances", () => calls.listLicenceAcceptances({}, with_), answers.agreements));
    const capabilities = await read("Capabilities", () => analysis.capabilities({}, with_), (r) => answers.capabilities(r.bundles.length));
    const text = settled.get(request)?.sample ?? "";
    const steps = create(AnalyzePipelineRequestSchema, { docId: "lesson", text, steps: BUILT_IN_STEPS, typedResult: { view: 0, offsets: OffsetMode.UTF8 } });
    const found = await read("AnalyzeDocumentProgressive", async () => foundIn(typedOf(await analyzed(steps, ctx))), answers.sample);
    const answer = catalog ?? create(ListModelCatalogResponseSchema);
    alongside.set(answer, { catalog, acceptances, capabilities, found });
    return answer;
  },
  draw(box, answer, request, ctx) {
    const read = alongside.get(answer) ?? { catalog: answer, acceptances: null, capabilities: ctx.served, found: null };
    const set = settled.get(request) ?? { models: [], sample: "", question: "" };
    drawModels(box, { ...read, ...set, off: offCalls(ctx.forwarded, WRITE_PATHS), log: rowsFor(ctx.clients) }, ctx);
  },
});
