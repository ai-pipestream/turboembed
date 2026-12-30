// `turbo run stream`: one analysis of a whole sample text, shown as the
// stream it is. Every event is drawn on a time axis the moment it
// arrives; the page can cancel the call after a number of events or give
// it a deadline, and the reader can press Stop.

import { create } from "@bufbuild/protobuf";
import { Code, ConnectError } from "@connectrpc/connect";
import { el } from "../../dom.js";
import { AnalysisService, AnalyzePipelineRequestSchema, type AnalyzePipelineRequest, type AnalyzeProgressiveEvent, type CapabilitiesResponse } from "../../gen/turbo_analysis_pb.js";
import { ProcessingStatus } from "../../gen/turbo_typed_annotations_pb.js";
import { group, noteOf, settled, statusOf, type Arrival, type How, type Run } from "../../viz/streamstory.js";
import { analyzed, finalOf } from "../analysis.js";
import { recipe, type Context, type Pick, type Settings } from "../contract.js";
import { where } from "../devices.js";
import { choiceOf, countOf } from "../picks.js";
import { listed, loadSample, sampleFile, samplePick, sampleText, sampleTitle } from "../sampletexts.js";
import { timeline } from "../timeline.js";

/** The profile the block runs: nine steps, from blocks and sentences to a vector for each chunk. */
export const PROFILE = "default-v1";

/** The events to cancel after and the deadlines a reader may choose, after the block's own. */
export const CANCEL_AFTER = [2, 4, 6, 8];
export const DEADLINES = [1, 20, 50, 100, 200, 1000];

/** The served embedding models, in the server's order. */
function models(served: CapabilitiesResponse | null): string[] {
  return (served?.bundles ?? []).filter((b) => b.task === "TASK_EMBED").map((b) => b.name);
}

/** A number as a choice names it: grouped when it is a whole number, as given when it is not. */
const named = (v: string): string => (/^\d+$/.test(v) ? group(Number(v)) : v);

/**
 * What the picture keeps of an event that arrived `at` ms after the
 * call was sent. The event itself, with its graph bytes, is dropped.
 */
export function arrivalOf(event: AnalyzeProgressiveEvent, at: number): Arrival {
  const seq = Number(event.sequence);
  const e = event.event;
  switch (e.case) {
    case "started":
      return { kind: "started", seq, at, plan: [...e.value.stepIds] };
    case "layersReady":
      return { kind: "layers_ready", seq, at, step: e.value.completedStep, stage: e.value.stage, durationUs: Number(e.value.durationUs), layers: e.value.layers.map((l) => ({ id: l.layer, items: l.items })), graph: e.value.graph.length };
    case "stepFailed":
      return { kind: "step_failed", seq, at, step: e.value.stepId, stage: e.value.stage, durationUs: Number(e.value.durationUs), failure: e.value.failure?.message ?? "", skipped: [...e.value.skippedDependents] };
    case "complete":
      return { kind: "complete", seq, at, layers: e.value.layers.map((l) => ({ id: l.layer, items: l.items })), graph: e.value.graph.length };
    case "receipt":
      return { kind: "receipt", seq, at, status: ProcessingStatus[e.value.status] ?? String(e.value.status), requested: e.value.requestedSteps.length, executed: e.value.executedSteps.length };
    default:
      throw new Error(`event ${seq} is of a kind this page does not know`);
  }
}

/**
 * How a call that threw ended, or null for a failure the block does not
 * show: cancelled by the page as the block asks, the reader's Stop, or
 * the deadline the block gave it.
 */
export function endOf(e: unknown, cancelled: boolean, stopped: boolean, deadline: number | undefined): { how: How; error?: string } | null {
  if (cancelled) return { how: "cancelled" };
  if (stopped) return { how: "stopped" };
  if (deadline !== undefined && e instanceof ConnectError && e.code === Code.DeadlineExceeded) return { how: "deadline", error: e.rawMessage };
  return null;
}

export const stream = recipe<AnalyzePipelineRequest, AnalyzeProgressiveEvent>({
  method: AnalysisService.method.analyzeDocumentProgressive,
  off(settings, ctx) {
    const [want, served] = [settings.one("model"), models(ctx.served)];
    if (!ctx.served) return "";
    if (want && !served.includes(want)) return `The server does not serve the embedding model ${want}. Load it in the workbench's Models tab.`;
    if (!served.length) return "No embedding model is loaded. Install and load one in the workbench's Models tab.";
    return listed() ? "" : "This page has no sample texts to send: they come with the workbench.";
  },
  ready: (settings) => loadSample(sampleFile(settings)),
  picks(settings, ctx) {
    const picks: Pick[] = [samplePick(sampleFile(settings))];
    if (!settings.one("model")) {
      picks.push({ kind: "choice", key: "model", label: "Model", options: models(ctx.served).map((name) => ({ value: name, label: [name, where(ctx.served, name)].filter(Boolean).join(" on ") })) });
    }
    const after = settings.one("stop-after");
    if (after !== undefined) picks.push(choiceOf("stop-after", "Cancel", after, CANCEL_AFTER, (v) => `after event ${named(v)}`));
    const deadline = settings.one("deadline-ms");
    if (deadline !== undefined) picks.push(choiceOf("deadline-ms", "Deadline", deadline, DEADLINES, (v) => `${named(v)} ms`));
    return picks;
  },
  request(settings, ctx) {
    countOf(settings, "stop-after");
    countOf(settings, "deadline-ms");
    return create(AnalyzePipelineRequestSchema, { docId: "lesson", text: sampleText(sampleFile(settings)), profile: PROFILE, model: settings.one("model") ?? models(ctx.served)[0] ?? "" });
  },
  call: (request, ctx) => analyzed(request, ctx),
  draw(box, answer) {
    const layers = finalOf(answer).layers;
    box.replaceChildren(
      el("p", { class: "turbo-note", text: "A recorded answer has only the finished document of the call, not the events before it." }),
      el(
        "div",
        { class: "turbo-scroll", tabindex: "0", role: "group", "aria-label": "The layers of the finished document" },
        el("table", { class: "turbo-matrix" }, el("tr", {}, el("th", { scope: "col", text: "layer" }), el("th", { scope: "col", text: "annotations" })), layers.map((l) => el("tr", {}, el("td", { class: "tl-code", text: l.layer }), el("td", { class: "cell", text: group(l.items) })))),
      ),
    );
  },
  async watch(box, request, settings, ctx) {
    const deadline = countOf(settings, "deadline-ms");
    const cancelAfter = countOf(settings, "stop-after");
    const run: Run = {
      sent: { title: sampleTitle(sampleFile(settings)), bytes: new TextEncoder().encode(request.text).length, profile: request.profile, model: request.model, deadline, cancelAfter },
      arrivals: [],
      end: null,
    };
    const reduced = typeof matchMedia === "function" && matchMedia("(prefers-reduced-motion: reduce)").matches;
    const view = timeline(run, reduced);
    box.replaceChildren(el("p", { class: "turbo-note tl-note", text: noteOf(run.sent) }), view.root);

    // The block's own signal: the reader's Stop and leaving the page end it, and so does the page after `stop-after` events.
    const own = new AbortController();
    let stoppedAt: number | null = null;
    let cancelledAt: number | null = null;
    const t0 = performance.now();
    const relay = (): void => {
      stoppedAt ??= performance.now() - t0;
      own.abort();
    };
    if (ctx.signal.aborted) relay();
    else ctx.signal.addEventListener("abort", relay);
    view.start(t0);
    try {
      for await (const event of ctx.clients.analysis.analyzeDocumentProgressive(request, { signal: own.signal, timeoutMs: deadline })) {
        const at = performance.now() - t0;
        run.arrivals.push(arrivalOf(event, at));
        // The page cancels the call the moment it has read the event it waited for, before it draws it.
        if (cancelAfter !== undefined && run.arrivals.length >= cancelAfter) {
          cancelledAt = performance.now() - t0;
          own.abort();
          view.arrived();
          break;
        }
        view.arrived();
      }
      run.end = cancelledAt !== null ? { how: "cancelled", at: cancelledAt } : stoppedAt !== null ? { how: "stopped", at: stoppedAt } : { how: "complete", at: performance.now() - t0 };
    } catch (e) {
      const at = performance.now() - t0;
      const how = endOf(e, cancelledAt !== null, stoppedAt !== null, deadline);
      if (!how) {
        view.halt();
        throw e;
      }
      run.end = { ...how, at: how.how === "cancelled" ? (cancelledAt ?? at) : how.how === "stopped" ? (stoppedAt ?? at) : at };
    } finally {
      ctx.signal.removeEventListener("abort", relay);
    }
    // A Stop or a cancel that lands once every promised event is in ends nothing: the call is complete.
    run.end = settled(run.end, run);
    view.ended();
    return statusOf(run);
  },
});
