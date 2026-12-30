// `turbo run money`: the amounts of money in a text, by the sign alone or
// with their currency decided by the text and its home country, and then
// converted into a currency that the reader picks. A run with more to it
// than the sign makes a second call for that reading, so that the figure
// can show what the evidence changes. The figure plays it, and the table
// has a row for each amount.

import { el } from "../../dom.js";
import { AnalysisService, type AnalyzePipelineRequest, type AnalyzeProgressiveEvent } from "../../gen/turbo_analysis_pb.js";
import { countryLabel, currencyMany } from "../../viz/dollars.js";
import type { MoneyDoc, Step } from "../../viz/moneydata.js";
import { cells, headings, notes, readings, reads, same, story, upper, type Focus } from "../../viz/moneystory.js";
import { analyzed, typedOf } from "../analysis.js";
import { recipe, type Pick, type Settings } from "../contract.js";
import { destination } from "../destination.js";
import { docOf, moneyRequest, STEPS, withRates, type Ask } from "../moneydoc.js";
import { moneyPicture } from "../moneypicture.js";
import { howOf, narrated } from "../narrated.js";
import { rowWalk } from "../rowwalk.js";
import { loadSample, sampleFile, sampleText } from "../sampletexts.js";
import { textOf } from "../viewdoc.js";

/** How long a frame stays while the figure plays, and how long its move takes. */
const FRAME_MS = 4400;
const MOVE_MS = 2600;

/** The longest text the block sends, in characters, and the most amounts that the picture draws. */
export const MOST_CHARS = 6000;
export const MOST_AMOUNTS = 16;

/** What the reading line says while nothing is chosen. */
export const IDLE = "Point at an amount, a name or a coin to see what the server says of it.";

/** The currencies that the block converts into: the euro and those of the lesson's file of rates. */
export const TARGETS = ["USD", "KRW", "EUR", "GBP", "JPY", "AUD", "CAD", "HKD", "NZD", "SGD"] as const;
/** The home countries that it offers, and none. */
export const HOMES = ["none", "AU", "CA", "GB", "HK", "NZ", "SG", "US"] as const;

/**
 * Where a sample text is from, as its licence asks a page that shows it to
 * say. The lesson has the links to the article and to the licence, since
 * the page's own code names no other host (demo/tests/unary.rs).
 */
export const CREDITS: Readonly<Record<string, string>> = {
  "flood_levy.txt": "“Australia announces levy bill to offset cost of Queensland floods”, Wikinews, 27 January 2011, CC BY 2.5",
};

/** One of the values that a setting may have. */
function known<T extends string>(settings: Settings, key: string, values: readonly T[], without: T): T {
  const given = settings.one(key) ?? without;
  const one = values.find((v) => v === given);
  if (!one) throw new Error(`${key} is ${given}, and it must be one of ${values.join(", ")}`);
  return one;
}

/** What a run asks for, by its settings. */
export function askOf(settings: Settings): Ask {
  const named = known(settings, "step", Object.values(STEPS), STEPS.sign);
  const step = (Object.keys(STEPS) as Step[]).find((s) => STEPS[s] === named)!;
  const home = known(settings, "home-country", HOMES, "none");
  const rule = known(settings, "convert-from", ["document", "given", "written"] as const, "document");
  return { step, rule, target: known(settings, "target-currency", TARGETS, "USD"), home: home === "none" ? "" : home, published: (settings.one("publication-date") ?? "").trim() };
}

/** What a run asks for, by its request, and the signs read alone, by the answer that says more. */
const asks = new WeakMap<AnalyzePipelineRequest, Ask & { sample: string }>();
const signs = new WeakMap<AnalyzeProgressiveEvent, AnalyzeProgressiveEvent>();

export const money = recipe<AnalyzePipelineRequest, AnalyzeProgressiveEvent>({
  method: AnalysisService.method.analyzeDocumentProgressive,
  // The steps are sets of rules, so they need no model.
  off: () => "",
  ready: async (settings) => void (sampleFile(settings) && (await loadSample(sampleFile(settings)))),
  picks(settings, ctx): Pick[] {
    const { step, target, rule } = askOf(settings);
    const home = settings.one("home-country");
    const picks: Pick[] = [];
    if (!sampleFile(settings)) picks.push({ kind: "lines", key: "text", label: "The text", values: settings.all("text"), whole: true });
    if (step === "converted") {
      picks.push(destination(ctx.source?.kind === "live", TARGETS.map((value) => ({ value, label: `${upper(currencyMany(value))} (${value})` })), target));
      picks.push({ kind: "line", key: "publication-date", label: "Date of publication (may stay empty)", value: settings.one("publication-date") ?? "", optional: true });
    }
    if (home !== undefined) picks.push({ kind: "choice", key: "home-country", label: "Home country", options: HOMES.map((value) => ({ value, label: value === "none" ? "Not given" : countryLabel(value) })), now: home });
    if (step === "converted") {
      picks.push({ kind: "choice", key: "convert-from", label: "Evidence for conversion", now: rule, options: [
        { value: "document", label: "Include document evidence" },
        { value: "given", label: "Written or supplied" },
        { value: "written", label: "Written only" },
      ] });
    }
    return picks;
  },
  request(settings) {
    const [ask, sample] = [askOf(settings), sampleFile(settings)];
    const text = sample ? sampleText(sample) : textOf(settings);
    const size = [...text].length;
    if (size > MOST_CHARS) throw new Error(`the text has ${size} characters, and this block takes at most ${MOST_CHARS}`);
    const request = moneyRequest(text, ask);
    asks.set(request, { ...ask, sample });
    return request;
  },
  calls: (request) => (asks.get(request)?.step === "sign" ? 1 : 2),
  async call(request, ctx) {
    const ask = asks.get(request);
    if (!ask || ask.step === "sign") return analyzed(request, ctx);
    const plain = await analyzed(moneyRequest(request.text, { ...ask, step: "sign", home: "" }), ctx);
    // The text is sent again, also when only the currency to convert into has changed: a graph that was converted before is not used.
    const answer = await analyzed(request, ctx);
    if (ask.step === "converted") withRates(typedOf(answer));
    signs.set(answer, plain);
    return answer;
  },
  draw(box, answer, request) {
    const ask = asks.get(request) ?? { step: "sign" as const, target: "", home: "", published: "", sample: "" };
    const [full, plain] = [typedOf(answer), signs.get(answer)];
    const doc = ask.step === "sign" ? docOf(ask, request.text, full) : docOf(ask, request.text, plain ? typedOf(plain) : full, full);
    if (doc.amounts.length > MOST_AMOUNTS) throw new Error(`the server finds ${doc.amounts.length} amounts, and this block draws at most ${MOST_AMOUNTS}`);
    // The lesson runs its article twice, and tells how its currencies are decided the first time.
    if (ask.sample && ask.step === "converted") doc.told = true;
    box.replaceChildren(figure(doc, CREDITS[ask.sample]));
  },
});

/** Where the text of the picture is from, and all of it. */
function source(doc: MoneyDoc, credit: string): HTMLElement[] {
  return [
    el("p", { class: "mo-credit", text: `The picture shows parts of the article ${credit}.` }),
    el("details", { class: "mo-whole" }, el("summary", { text: "The whole article" }), doc.text.split(/\n+/).filter(Boolean).map((text) => el("p", { text }))),
  ];
}

let figures = 0;

/** The figure: the narration, the picture, the clock, the reading line, then the table. */
export function figure(doc: MoneyDoc, credit?: string): HTMLElement {
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const id = `mo-${++figures}`;
  const frames = story(doc);
  const view = moneyPicture(doc, matchMedia("(max-width: 40rem)").matches);

  const rowEls = doc.amounts.map((a, i) => {
    const [amount, ...rest] = cells(doc, i);
    return el("tr", { "data-source": a.source }, el("th", { scope: "row", text: amount }), rest.map((text) => el("td", { text })));
  });
  const heads = headings(doc);
  const table = el("table", { class: "turbo-matrix vt-table mo-table", "aria-labelledby": `${id}-t` }, el("thead", {}, el("tr", {}, heads.map((h) => el("th", { scope: "col", text: h })))), el("tbody", {}, rowEls));
  const tableBox = el("div", { class: "turbo-scroll st-scroll", tabindex: "0", role: "group", "aria-label": "The amounts, one per row" }, table);

  const told = narrated<Focus>(
    {
      frames,
      frameMs: FRAME_MS,
      moveMs: MOVE_MS,
      label: "From the text to its amounts",
      idle: doc.amounts.length ? IDLE : "",
      readings: readings(doc),
      reads: (focus) => reads(doc, focus),
      show: (frame, ms) => view.show(frames[frame], ms),
      light(focus) {
        view.light(focus);
        rowEls.forEach((tr, amount) => tr.classList.toggle("lit", same(focus, { amount })));
      },
    },
    reduced,
  );
  view.onPoint((focus, by) => told.point(focus, howOf(by)));
  rowWalk(tableBox, rowEls, (amount, by) => told.point(amount === null ? null : { amount }, howOf(by)));

  return el(
    "div",
    { class: "mo-figure" },
    el("div", { class: "turbo-stage mo-ground" }, told.says, view.root, told.clock, told.line),
    credit ? source(doc, credit) : null,
    rowEls.length ? el("div", { class: "vt-tables" }, el("p", { class: "vt-caption", id: `${id}-t`, text: "Each amount and what decided its currency. Confidence ranks the evidence. It does not measure the chance of being right." }), tableBox, notes(doc).map((text) => el("p", { class: "mo-note", text }))) : null,
  );
}
