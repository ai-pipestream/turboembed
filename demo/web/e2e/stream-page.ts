// What the browser tests of the lesson "Streaming analysis" share
// (learn-stream.test.ts on the runner's small stack,
// learn-stream-figures.test.ts for how the figure behaves and
// learn-stream-numbers.test.ts for the lesson's numbers, both on the real
// model): the lesson's own text, a stack of each test's own, the lesson
// open on it, and the parts of the `run stream` figure read as the page
// shows them. A test file names the bundle (`${BUNDLES}/potion-base-8M`)
// and skips without the folder; this file only reads what it is given.
//
// Times and the order of two steps of one stage vary from run to run, so
// nothing here holds a time, and the order is held only as far as the
// stages make it: `started` first, a step of stage n after at least one
// step of stage n - 1, `complete` and then `receipt` last.
//
// The table under the picture is read by the text of its heads, never by
// the place of a column, and an event's step is read from a `step`
// column when there is one and from the `event` cell when it holds both.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { chromium, type Browser, type Locator, type Page } from "playwright";
import { lessonText, open, openLesson, scrolled, type Opened } from "./lesson-page.js";
import { Stack } from "./stack.js";

export const PATH = "/learn/document/streaming";
export const LESSON = lessonText(PATH);
/** The model the lesson's numbers are written for. */
export const MODEL = "potion-base-8M";
export const METHOD = "turbo.result.v1.AnalysisService/AnalyzeDocumentProgressive";
/** The profile the block runs, as the lesson names it. */
export const PROFILE = "default-v1";
/** The sample each of the lesson's three blocks names, in order. */
export const SAMPLES = LESSON.runs.map((r) => r.lines.get("sample")?.[0] ?? "");
/** The deadline the third block gives its call, in milliseconds. */
export const DEADLINE = Number(LESSON.runs[2]?.lines.get("deadline-ms")?.[0]);
/** What one of the lesson's pictures shows, and the SHA-256 of the file it was read from. */
export interface PictureRead {
  sha256: string;
  /** The rows whose event arrived, in the order of the numbers on their marks, each with what is written beside its mark. */
  filled: [name: string, beside: string][];
  /** The rows that say `never arrived`. */
  never: string[];
  /** Of the third picture: its deadline in ms, how many marks are left of that line, and when the call ended. */
  cut?: { deadline: number; before: number; ended: number };
}
/**
 * The pictures of the three blocks, read by eye. No test here can read a
 * picture. But a test can tell that a file is no longer the one that was
 * read, and hold what was read to the lesson (learn-stream.test.ts). So
 * look at a new picture, and write down here what it shows.
 */
export const PICTURES: PictureRead[] = [
  {
    sha256: "0ffa3856ac45bb6eb83357fdba9c4cff45d2e9ef35934cc30d72f471b66081cd",
    filled: [
      ["started", "9 steps"],
      ["turbo-structure:blocks", "turbo:structure 867"],
      ["turbo-sentdetect:rules", "turbo:sentences 1,393"],
      ["turbo:structure-boundaries", "turbo:boundaries 1,393"],
      ["turbo-tokenize:uax29-untyped", "turbo:tokens 29,948"],
      ["turbo:subwords", "turbo:subwords 40,921"],
      ["turbo-geo:names", "turbo:entities 416"],
      ["turbo:chunker", "turbo:chunks 9"],
      ["turbo:level-builder", "turbo:levels 9"],
      ["turbo:chunk-vectors", ""],
      ["complete", "9 layers"],
      ["receipt", "COMPLETE"],
    ],
    never: [],
  },
  {
    sha256: "f7cf9123ed588901e563225d867e50b53cd398b25f41e16aae8ae3a6422f5634",
    filled: [
      ["started", "9 steps"],
      ["turbo-structure:blocks", "turbo:structure 867"],
      ["turbo-sentdetect:rules", "turbo:sentences 1,393"],
      ["turbo:structure-boundaries", "turbo:boundaries 1,393"],
    ],
    never: ["turbo-tokenize:uax29-untyped", "turbo-geo:names", "turbo:subwords", "turbo:chunker", "turbo:level-builder", "turbo:chunk-vectors", "complete", "receipt"],
  },
  {
    sha256: "2d0587a65478c3f3694d8444a6fca69851e5b3153fa923f6a38962df29bed757",
    filled: [
      ["started", "9 steps"],
      ["turbo-structure:blocks", ""],
      ["turbo-sentdetect:rules", ""],
      ["turbo:structure-boundaries", ""],
      ["turbo-tokenize:uax29-untyped", ""],
      ["turbo:subwords", ""],
      ["turbo-geo:names", "turbo:entities 286"],
      ["turbo:chunker", ""],
      ["turbo:level-builder", ""],
    ],
    never: ["turbo:chunk-vectors", "complete", "receipt"],
    cut: { deadline: 75, before: 7, ended: 101 },
  },
];
/** The lesson's headings this file reads. */
export const TERMINAL = "Optional: run it from a terminal";

/** The workbench's sample texts, as its catalog lists them. */
export interface Sample {
  title: string;
  file: string;
}
export const CATALOG: Sample[] = JSON.parse(new TextDecoder().decode(readFileSync("demo/static/samples/catalog.json"))) as Sample[];
/** A sample text as a browser reads it: a byte order mark at its start is dropped. */
export const sampleText = (file: string): string => new TextDecoder().decode(readFileSync(`demo/static/samples/texts/${file}`));
/** A sample file's own length in bytes. */
export const fileBytes = (file: string): number => readFileSync(`demo/static/samples/texts/${file}`).length;

/** The three blocks of the lesson, in order: the whole stream, the cancelled call and the deadline. */
export interface Blocks {
  whole: Locator;
  cancel: Locator;
  deadline: Locator;
}

/** Opens the lesson at `base` and finds its three blocks. */
export async function lessonBlocks(page: Page, base: string): Promise<Blocks> {
  const find = await openLesson(page, base, PATH, 3);
  return { whole: find("stream", 0), cancel: find("stream", 1), deadline: find("stream", 2) };
}

/**
 * A stack of the test's own serving `models`, a browser, a page of `o`
 * and the lesson open on it; the page records no error by the end of
 * `body`, and the stack is closed after it. The machine may be busy, so
 * every wait of the page's is given a minute.
 */
export async function onLesson(models: string[], o: Opened, body: (page: Page, blocks: Blocks, errors: string[], stack: Stack) => Promise<void>): Promise<void> {
  const stack = await Stack.start({ models });
  const browser: Browser = await chromium.launch();
  try {
    const errors: string[] = [];
    const page = await open(browser, o, errors);
    page.setDefaultTimeout(60_000);
    const blocks = await lessonBlocks(page, stack.url);
    await body(page, blocks, errors, stack);
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
    await stack.close();
  }
}

// ---------------------------------------------------------------------
// The parts of the figure.

/**
 * The figure's stage: the narration, the picture, its legend, the clock
 * and the reading line, in that order. The narration, the legend and the
 * reading line each sit in a box (`.tl-hold`) with hidden copies
 * (`.tl-sizer`) that only keep its room; the live one is the one that is
 * not a copy.
 */
export const stage = (block: Locator): Locator => block.locator(".turbo-answer .turbo-stage");
/** The picture: one row for each event, one Tab stop. */
export const picture = (block: Locator): Locator => block.locator(".turbo-answer svg.tl-svg");
/** The narration, which a screen reader reads as it changes. */
export const says = (block: Locator): Locator => stage(block).locator("p.turbo-says.tl-says[role=status]:not(.tl-sizer)");
/** The line that reads the row the reader points at or chose. */
export const reads = (block: Locator): Locator => stage(block).locator("p.turbo-pointed.tl-reads:not(.tl-sizer)");
/** The legend's items shown now, each by its `data-item`: `started`, `layers_ready`, `step_failed`, `complete`, `receipt` or `empty`. */
export const legend = (block: Locator): Promise<string[]> =>
  stage(block)
    .locator(".tl-legend:not(.tl-sizer) > span[data-item]")
    .evaluateAll((ss) => ss.filter((x) => !(x as HTMLElement).hidden).map((x) => x.getAttribute("data-item") ?? ""));
/** The caption over the table, and the table itself, and the box it scrolls in. */
export const caption = (block: Locator): Locator => block.locator(".turbo-answer p.tl-caption");
export const eventTable = (block: Locator): Locator => block.locator(".turbo-answer table.tl-table");
export const tableBox = (block: Locator): Locator => block.locator(".turbo-answer .tl-scroll");
/** The note over the figure: what was sent. */
export const sentNote = (block: Locator): Locator => block.locator(".turbo-answer p.tl-note");
/** The block's Stop button. */
export const stopButton = (block: Locator): Locator => block.locator("button.turbo-stop");
/** A block's menu by its label: Text, Cancel or Deadline. */
export const menu = (block: Locator, label: string): Locator => block.locator("label.turbo-pick", { hasText: label }).locator("select");

/** One row of the picture, as it is drawn. */
export interface PictureRow {
  name: string;
  /** Its event has arrived and is shown. */
  filled: boolean;
  /**
   * The number on its mark: the order of arrival. Null for an empty row,
   * and for a mark that carries its number beside it (`receipt`,
   * `step_failed`): that number is part of its label, which the page
   * leaves out where there is no room for it. The table has every number.
   */
  seq: number | null;
  /** What it says when it is empty: `never arrived`, `will not run`, or nothing. */
  never: string;
  /** Its classes: `tl-started`, `tl-step`, ... */
  classes: string[];
}

/** The rows of the picture, top to bottom. */
export function pictureRows(block: Locator): Promise<PictureRow[]> {
  return picture(block)
    .locator("g.tl-row")
    .evaluateAll((gs) =>
      gs.map((g) => {
        const num = g.querySelector(".tl-mark text.tl-num")?.textContent ?? "";
        return {
          name: g.querySelector("text.tl-name")?.textContent ?? "",
          filled: !g.classList.contains("tl-empty") && g.querySelector(".tl-mark") !== null,
          seq: num ? Number(num) : null,
          never: g.querySelector("text.tl-never")?.textContent ?? "",
          classes: [...g.classList],
        };
      }),
    );
}

/** How many rows of the picture are filled. */
export async function filled(block: Locator): Promise<number> {
  return (await pictureRows(block)).filter((r) => r.filled).length;
}

/** The kinds of event the stream sends. */
export const KINDS = ["started", "layers_ready", "step_failed", "complete", "receipt"] as const;

/** One row of the table under the picture, read by its heads. */
export interface EventRow {
  /** The event's sequence number; null for an event that never arrived. */
  seq: number | null;
  /** When it arrived, as the page shows it (`69 ms`), or what it says in its place (`never arrived`). */
  arrived: string;
  kind: string;
  step: string;
  stage: string;
  wrote: string;
  ran: string;
  doc: string;
  /** The row's `data-key`: the row of the picture it belongs to. */
  key: string;
  /** Every cell by its head. */
  cells: Map<string, string>;
}

/** The column whose head is one of `names`, as the page shows them now; -1 when there is none. */
function column(heads: string[], ...names: string[]): number {
  for (const name of names) {
    const at = heads.indexOf(name);
    if (at >= 0) return at;
  }
  return -1;
}

/** An `event` cell: its kind first, and for a step its step after it. */
export function eventCell(text: string): { kind: string; step: string } {
  const t = text.trim();
  const kind = [...KINDS].sort((a, b) => b.length - a.length).find((k) => t.startsWith(k)) ?? t;
  return { kind, step: t.slice(kind.length).replace(/^[\s:,·-]+/, "").trim() };
}

/** The table's heads, in order. */
export function heads(block: Locator): Promise<string[]> {
  return eventTable(block).locator("thead th").evaluateAll((ths) => ths.map((th) => (th.textContent ?? "").trim()));
}

/** The rows of the table under the picture, in order. */
export async function eventRows(block: Locator): Promise<EventRow[]> {
  const h = await heads(block);
  const rows = await eventTable(block)
    .locator("tbody tr")
    .evaluateAll((trs) =>
      trs.map((tr) => ({
        key: (tr as HTMLElement).dataset.key ?? "",
        // An event cell holds its kind and, for a step, the step, in two spans whose text runs together.
        cells: [...tr.children].map((c) => (c.querySelector(".tl-kind") ? `${c.querySelector(".tl-kind")?.textContent ?? ""} ${c.querySelector(".tl-step")?.textContent ?? ""}` : (c.textContent ?? "")).trim()),
      })),
    );
  const at = {
    seq: column(h, "#"),
    arrived: column(h, "arrived"),
    event: column(h, "event"),
    step: column(h, "step"),
    stage: column(h, "stage"),
    wrote: column(h, "wrote"),
    ran: column(h, "run time"),
    doc: column(h, "document so far"),
  };
  for (const [name, i] of Object.entries(at)) if (name !== "step") assert.ok(i >= 0, `the table has no column for ${name}: its heads are ${h.join(" | ")}`);
  return rows.map(({ key, cells }) => {
    const cell = (i: number): string => (i >= 0 ? (cells[i] ?? "") : "");
    const event = eventCell(cell(at.event));
    return {
      seq: cell(at.seq) ? Number(cell(at.seq).replaceAll(",", "")) : null,
      arrived: cell(at.arrived),
      kind: event.kind,
      step: at.step >= 0 ? cell(at.step) : event.step,
      stage: cell(at.stage),
      wrote: cell(at.wrote),
      ran: cell(at.ran),
      doc: cell(at.doc),
      key,
      cells: new Map(h.map((name, i) => [name, cells[i] ?? ""])),
    };
  });
}

/** The row of the picture an event belongs to, by its name: the step, or the kind. */
export const rowName = (r: EventRow): string => (r.kind === "layers_ready" || r.kind === "step_failed" ? r.step : r.kind);

/** Each row of the picture that carries a number on its mark has the number of its event in the table. */
export function numbersAgree(drawn: PictureRow[], rows: EventRow[], what: string): void {
  for (const p of drawn) {
    if (p.seq === null) continue;
    const r = rows.find((e) => rowName(e) === p.name);
    assert.equal(p.seq, r?.seq, `${what}: the number on the row of ${p.name}`);
  }
}

/** A time the page shows, `1,341 ms`, as a number. */
export const msOf = (text: string): number => Number(text.replace(/ ms$/, "").replaceAll(",", ""));

/**
 * Holds the order of the events that arrived to what the stages allow:
 * sequence numbers 1, 2, ... with no gap, `started` first, a step of
 * stage n after at least one of stage n - 1, `complete` and then
 * `receipt` last when they came, and arrival times that never decrease.
 */
export function inStageOrder(rows: EventRow[], what: string): void {
  const arrived = rows.filter((r) => r.seq !== null);
  assert.deepEqual(
    arrived.map((r) => r.seq),
    arrived.map((_, i) => i + 1),
    `${what}: the sequence numbers`,
  );
  if (arrived.length) assert.equal(arrived[0].kind, "started", `${what}: the first event`);
  const steps = arrived.filter((r) => r.kind === "layers_ready" || r.kind === "step_failed");
  steps.forEach((r, k) => {
    const stage = Number(r.stage);
    if (stage > 0) assert.ok(steps.slice(0, k).some((s) => Number(s.stage) === stage - 1), `${what}: ${r.step} of stage ${stage} came before any step of stage ${stage - 1}`);
  });
  const complete = arrived.findIndex((r) => r.kind === "complete");
  const receipt = arrived.findIndex((r) => r.kind === "receipt");
  if (complete >= 0) assert.ok(arrived.slice(complete + 1).every((r) => r.kind === "receipt"), `${what}: only the receipt after complete`);
  if (receipt >= 0) assert.equal(receipt, arrived.length - 1, `${what}: the receipt last`);
  for (let i = 1; i < arrived.length; i++) assert.ok(msOf(arrived[i].arrived) >= msOf(arrived[i - 1].arrived), `${what}: event ${i + 1} arrived at ${arrived[i].arrived}, before event ${i} at ${arrived[i - 1].arrived}`);
}

/** The parts of a row's reading: "Event 3 arrived after 171 ms: turbo-sentdetect:rules has finished. It ran for 47.9 ms and wrote 1,393 annotations to turbo:sentences." */
export function readingOf(line: string): { seq: number; at: string; rest: string } {
  const m = /^Event ([\d,]+) arrived after ([\d,]+ ms): (.*)$/.exec(line);
  if (!m) throw new Error(`not the reading of an event: ${line}`);
  return { seq: Number(m[1].replaceAll(",", "")), at: m[2], rest: m[3] };
}

/** Whose words a deadline end shows, and the party the lesson names for them. */
export const PARTIES: Record<string, string> = {
  "the operation timed out": "this page's own timer",
  "Connect deadline exceeded": "the workbench's timer",
  "gRPC deadline exceeded": "the server",
};

/**
 * The words a deadline end quotes and whose they are: the end sentence
 * quotes the message that came with `deadline_exceeded` and names the
 * party it comes from; the page, the workbench or the server.
 */
export function whoseWords(end: string): { words: string; party: string } {
  const m = /Its status is deadline_exceeded, and the message "([^"]*)" comes from ([^.]*)\./.exec(end);
  if (!m) throw new Error(`a deadline end that quotes no error and names no party: ${end}`);
  assert.ok(m[1] in PARTIES, `words of no party the lesson names: "${m[1]}" in ${end}`);
  assert.equal(m[2], PARTIES[m[1]], `the party named for "${m[1]}": ${end}`);
  return { words: m[1], party: m[2] };
}

/** Waits until the call of `block` has ended, for as long as a busy machine needs. */
export async function ended(block: Locator): Promise<void> {
  const handle = await block.elementHandle();
  await block.page().waitForFunction((b) => !(b as Element).hasAttribute("aria-busy"), handle, { timeout: 120_000 });
}

/** Presses Run, waits until the call has ended and the clock has taken over, then for the page to stop scrolling. */
export async function runStream(block: Locator): Promise<void> {
  await block.locator("button.turbo-run").click();
  await ended(block);
  await block.locator(".turbo-answer .turbo-clock:not(.tl-waiting) input[type=range]").waitFor();
  await scrolled(block.page());
}

/** Waits until at least `n` rows of the picture are filled while the call runs. */
export async function filling(block: Locator, n: number): Promise<void> {
  const handle = await block.elementHandle();
  await block.page().waitForFunction(([b, k]) => (b as Element).querySelectorAll("svg.tl-svg g.tl-row:not(.tl-empty) .tl-mark").length >= (k as number), [handle, n] as const, { timeout: 120_000 });
}

/** The end frame's sentence: the narration once the call is over and the clock rests on its last frame. */
export async function endSentence(block: Locator): Promise<string> {
  return ((await says(block).textContent()) ?? "").trim();
}

/**
 * Holds what a run that may have ended at its deadline shows to agree
 * with itself: the rows filled are the events the table lists as
 * arrived, a prefix of the order of arrival (numbers 1 to n); the rest
 * say `never arrived`; the status line and the end sentence name the
 * same n and the same ending. Gives n.
 */
export async function agrees(block: Locator, deadline: number): Promise<number> {
  const rows = await eventRows(block);
  const arrived = rows.filter((r) => r.seq !== null);
  const n = arrived.length;
  inStageOrder(rows, `the deadline of ${deadline} ms`);
  const drawn = await pictureRows(block);
  const shown = drawn.filter((r) => r.filled);
  assert.equal(shown.length, n, `${shown.length} rows filled and ${n} events in the table`);
  assert.deepEqual(
    shown.map((r) => r.name).sort(),
    arrived.map(rowName).sort(),
    "the filled rows are the events the table lists as arrived",
  );
  numbersAgree(drawn, rows, `the deadline of ${deadline} ms`);
  const status = ((await block.locator(".turbo-controls .turbo-status").textContent()) ?? "").trim();
  const end = await endSentence(block);
  const total = (s: number): string => `${s.toLocaleString("en-US")} ms`;
  const complete = n === 12 && arrived[11].kind === "receipt" && status.startsWith("12 events in ");
  if (complete) {
    // A complete call is over when its last event has been read: inside the deadline, or a little past it.
    const last = msOf(arrived[11].arrived);
    assert.ok(end.startsWith(`All 12 events arrived, the last one after ${total(last)}. `), end);
    assert.ok(status.startsWith(`12 events in ${total(last)}, `), status);
    assert.ok(end.endsWith(last <= deadline ? ` The deadline of ${total(deadline)} was never reached.` : ` That is past the deadline of ${total(deadline)}: the last events were already on their way when the time was up.`), end);
    assert.equal(drawn.filter((r) => r.never).length, 0, "no row says it never arrived");
  } else {
    const events = n === 1 ? "1 event" : `${n} events`;
    const at = `its deadline of ${total(deadline)}`.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    // The status line: at the deadline, or so many ms after it.
    const said = new RegExp(`^The call ended (?:at ${at}|([\\d,]+) ms after ${at}), ${n ? `after ${events}` : "before any event"}\\.$`).exec(status);
    // The end sentence: when the call ended, how late, how many events were read, and the status with its words.
    const told = new RegExp(`^The call ended at ([\\d,]+) ms, (?:at ${at}|([\\d,]+) ms after ${at}), with ${n ? `${events} read` : "no event read"}\\. Its status is deadline_exceeded, and the message "`).exec(end);
    if (!said || !told) throw new Error(`the status line or the end sentence is not as expected: ${status} / ${end}`);
    assert.equal(told[2], said[1], `the status line and the end sentence give the same lateness: ${status} / ${end}`);
    if (told[2] !== undefined) assert.equal(msOf(told[1]) - deadline, msOf(told[2]), `the end's time less the deadline: ${end}`);
    else assert.ok(Math.abs(msOf(told[1]) - deadline) <= 1, end);
    whoseWords(end);
    // The caption gives the same end, and the line drawn there says the call ended.
    const cap = ((await block.locator(".turbo-answer p.tl-caption").textContent()) ?? "").trim();
    const lead = n ? `The ${events} that arrived before the call ended at ${told[1]} ms, ${n === 12 ? "in the order they arrived" : `then the ${12 - n} that never did`}.` : `No event arrived before the call ended at ${told[1]} ms.`;
    assert.ok(cap.startsWith(lead), `the caption: ${cap}; expected it to start: ${lead}`);
    assert.equal(cap.endsWith(" The column run time is how long each step ran on the server."), arrived.some((r) => r.kind === "layers_ready"), cap);
    assert.equal(await block.locator(".turbo-answer svg.tl-svg text.tl-end-label").textContent(), "the call ended");
    if (n === 0) assert.ok(end.endsWith("No event arrived, so the page never learned the plan."), end);
    else assert.ok(end.endsWith(n === 12 ? "All 12 events had arrived by then." : `${12 - n} of the 12 events never arrived.`), end);
    assert.equal(drawn.filter((r) => r.never === "never arrived").length, drawn.length - n, "every empty row says it never arrived");
    assert.equal(rows.filter((r) => r.seq === null && r.arrived === "never arrived").length, rows.length - n, "the table lists the rest as never arrived");
    // The page shows the ending in its figure, not as a failed block.
    assert.ok(!/turbo-error/.test((await block.locator(".turbo-controls .turbo-status").getAttribute("class")) ?? ""), "the status line is no error");
    assert.equal(await block.locator(".turbo-answer p.turbo-error").count(), 0);
  }
  return n;
}
