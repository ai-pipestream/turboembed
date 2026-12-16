// A lesson page (`/learn/...`, rendered by turbo-manual): the page reads
// with no script, and this brings its live blocks to life. It asks the
// server what it serves and the bridge which writes it forwards, holds
// the lesson's needs against the answers, says what hardware the server
// found, and mounts each `figure.turbo-block` from the registry.

import { el } from "../dom.js";
import type { CapabilitiesResponse } from "../gen/turbo_analysis_pb.js";
import * as rpc from "../rpc.js";
import { settingsOf, type Context } from "./contract.js";
import { absentLines, deviceLines } from "./devices.js";
import { down, missing, type Need } from "./needs.js";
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

export async function start(): Promise<void> {
  const blocks = [...document.querySelectorAll<HTMLElement>("figure.turbo-block")];
  const asked = needs();
  if (!blocks.length && !asked.length) return;
  const [capabilities, described] = await Promise.all([
    ask((signal) => rpc.analysis.capabilities({}, { signal })),
    ask((signal) => rpc.demo.describe({}, { signal })),
  ]);
  const served = capabilities.answer;
  const forwarded = described.answer ? described.answer.forwardedWrites : null;
  // With no answer about what is served, that one reason stands for every need.
  const silent = served ? "" : down(capabilities.failed);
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
      served ? hardware(served) : el("p", { class: "lesson-down", text: silent }),
      reasons.length ? el("ul", { class: "lesson-missing" }, reasons) : null,
    ),
  );

  const context: Omit<Context, "signal"> = { clients: rpc, served, forwarded, source: { kind: "live" } };
  const page: Page = { context, unmet };
  for (const block of blocks) {
    const [kind, name] = [block.dataset.turboKind ?? "", block.dataset.turboName ?? ""];
    const recipe = kind === "run" ? RUNS[name] : undefined;
    const figure = kind === "figure" ? FIGURES[name] : undefined;
    if (recipe) {
      mount(block, recipe, page);
    } else if (figure) {
      const box = el("div", { class: "turbo-live" });
      block.prepend(box);
      block.dataset.turboLive = "on";
      await figure(box, settingsOf(block.attributes), { ...context, signal: new AbortController().signal });
    }
    // A block this page has no code for keeps its fallback.
  }
}
