// A lesson page (`/learn/...`, rendered by turbo-manual): the page reads
// with no script, and this brings its live blocks to life. It asks the
// server what it serves and the bridge which writes it forwards, holds
// the lesson's needs against the answers, says what hardware the server
// found, and mounts each `figure.turbo-block` from the registry.

import { configureTextEncoding, getTextEncoding } from "@bufbuild/protobuf/wire";
import { spanDecoder } from "../viz/units.js";
import { el } from "../dom.js";
import type { CapabilitiesResponse } from "../gen/turbo_analysis_pb.js";
import * as rpc from "../rpc.js";
import { put } from "../upload.js";
import { each, settingsOf, type Context } from "./contract.js";
import { absentLines, deviceLines } from "./devices.js";
import { down, loading as loadingLine, missing, type Need } from "./needs.js";
import { FIGURES, RUNS } from "./registry.js";
import { mount, type Page } from "./run.js";

/** Whether this document is a page of the manual. */
export function isLesson(): boolean {
  return document.body.classList.contains("manual");
}

/**
 * A call's answer, or why there is none: the page then says so and
 * stays readable. The wait is long enough for a server whose first
 * `Capabilities` call probes its devices.
 */
async function ask<T>(call: (signal: AbortSignal) => Promise<T>): Promise<{ answer: T | null; failed?: unknown }> {
  try {
    return { answer: await call(AbortSignal.timeout(15_000)) };
  } catch (failed) {
    return { answer: null, failed };
  }
}

/** The lesson's needs, from the elements turbo-manual rendered for them. */
function needs(): { need: Need; item: HTMLElement }[] {
  return [...document.querySelectorAll<HTMLElement>("li.lesson-need")].map((item) => ({
    item,
    need: { kind: item.dataset.needKind ?? "", name: item.dataset.needName ?? "" },
  }));
}

/** The hardware the server found, under the lesson's needs. */
function hardware(served: CapabilitiesResponse): HTMLElement {
  const lines = [...deviceLines(served), ...absentLines(served)];
  return el(
    "details",
    { class: "lesson-hardware" },
    el("summary", { text: `This server found ${served.devices.length === 1 ? "1 device" : `${served.devices.length} devices`}: ${deviceLines(served).join("; ") || "none"}` }),
    el("ul", {}, lines.map((line) => el("li", { text: line }))),
  );
}

/** How often the page asks a server that is still loading, and how many times before it stops asking. */
const AGAIN_MS = 2_000;
const TRIES = 150;

/** A block that could not be set up says so in place of its controls, and keeps its fallback. */
function broken(block: HTMLElement, why: string): void {
  block.querySelector(":scope > .turbo-live")?.remove();
  const note = el("div", { class: "turbo-live" }, el("p", { class: "turbo-error", text: `This block could not be set up: ${why}` }));
  const fallback = block.querySelector(".turbo-fallback");
  if (fallback) fallback.after(note);
  else block.prepend(note);
  block.dataset.turboLive = "off";
}

/**
 * Reads the server and brings the page's blocks up. A server that is
 * up and still loading its models is asked again, `asks` counting the
 * times, and the page is drawn afresh each time: a block that is off
 * holds nothing of the reader's to lose.
 */
export async function start(asks = 0): Promise<void> {
  // The default protobuf decoder consumes a leading U+FEFF in string
  // fields. Keep it on lesson pages, including in strict UTF-8 fields.
  if (asks === 0) {
    const strict = new TextDecoder("utf-8", { ignoreBOM: true, fatal: true });
    configureTextEncoding({ ...getTextEncoding(), decodeUtf8: (bytes, fatal) => (fatal ? strict : spanDecoder).decode(bytes) });
  }
  const blocks = [...document.querySelectorAll<HTMLElement>("figure.turbo-block")];
  const asked = needs();
  if (!blocks.length && !asked.length) return;
  const [capabilities, described, ready] = await Promise.all([
    ask((signal) => rpc.analysis.capabilities({}, { signal })),
    ask((signal) => rpc.demo.describe({}, { signal })),
    ask((signal) => rpc.inference.serverReady({}, { signal })),
  ]);
  const served = capabilities.answer;
  const forwarded = described.answer ? described.answer.forwardedWrites : null;
  // A server that answers and says it is not ready is loading its models:
  // what it lists now is not yet what it will serve.
  const loading = Boolean(served && ready.answer && !ready.answer.ready);
  const patient = loading && asks < TRIES;
  // With no answer about what is served, that one reason stands for every need.
  const silent = !served ? down(capabilities.failed) : loading ? loadingLine(patient) : "";
  const unmet = silent ? [silent] : missing(asked.map((a) => a.need), served, forwarded);
  // Each need that is not met is marked where the lesson lists it, and
  // its reason, with what provides it, is a line under the needs.
  const reasons: HTMLElement[] = [];
  for (const { need, item } of asked) {
    const why = silent || missing([need], served, forwarded)[0];
    item.classList.toggle("unmet", Boolean(why));
    item.querySelector(".need-why")?.remove();
    if (!why || silent) continue;
    item.append(el("span", { class: "need-why", text: " (missing)" }));
    reasons.push(el("li", {}, el("strong", { text: `${need.kind} ${need.name}: ` }), why));
  }
  const about = document.querySelector(".lesson-about") ?? document.querySelector("article.lesson h1");
  document.querySelector(".lesson-server")?.remove();
  about?.after(
    el(
      "div",
      { class: "lesson-server", role: "status" },
      silent ? el("p", { class: loading ? "lesson-down lesson-loading" : "lesson-down", text: silent }) : null,
      served ? hardware(served) : null,
      reasons.length ? el("ul", { class: "lesson-missing" }, reasons) : null,
    ),
  );

  const context: Omit<Context, "signal"> = { clients: rpc, put, served, forwarded, source: { kind: "live" } };
  const page: Page = { context, unmet };
  const bring = async (block: HTMLElement): Promise<void> => {
    const [kind, name] = [block.dataset.turboKind ?? "", block.dataset.turboName ?? ""];
    const recipe = kind === "run" ? RUNS[name] : undefined;
    const figure = kind === "figure" ? FIGURES[name] : undefined;
    if (recipe) {
      // What a block's choices are made of is loaded first; a block that cannot load it says why itself (`off`).
      if (!unmet.length) await recipe.ready?.(settingsOf(block.attributes), { ...context, signal: new AbortController().signal }).catch(() => undefined);
      mount(block, recipe, page);
    } else if (figure && !silent) {
      block.querySelector(":scope > .turbo-live")?.remove();
      const box = el("div", { class: "turbo-live" });
      block.prepend(box);
      block.dataset.turboLive = "on";
      await figure(box, settingsOf(block.attributes), { ...context, signal: new AbortController().signal });
    }
    // A block this page has no code for keeps its fallback.
  };
  await each(blocks, bring, broken);
  if (patient) setTimeout(() => void start(asks + 1), AGAIN_MS);
}
