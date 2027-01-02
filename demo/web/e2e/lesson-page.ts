// What the browser tests of any lesson share: opening a page that
// records its errors, waiting until every block of the lesson is set up,
// finding a block, pressing Run and waiting for the answer and for the
// scroll to it to stop, the clock of a figure that moves, or its moves by
// hand, so that no test depends on how fast the machine is, the tables the
// page draws, the calls the page sends (each by name, or one with its
// bodies) and the answers it gets (as they come, or changed on the way),
// the files it downloads, the order of its Tab stops, a block's Rust command run as a
// reader would run it, and the lesson's own Markdown (its prose, its
// tables, its fenced blocks and its run blocks' settings), so a test can
// hold the page and the lesson to each other. A lesson's page
// `/learn/<path>` is the file `manual/<path>.md`.

import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { readFileSync } from "node:fs";
import { fromBinary, toBinary } from "@bufbuild/protobuf";
import type { Browser, Locator, Page, Request } from "playwright";
import { AnalyzePipelineRequestSchema, AnalyzeProgressiveEventSchema, type AnalyzePipelineRequest } from "../src/gen/turbo_analysis_pb.js";
import type { TypedDocumentResult } from "../src/gen/turbo_typed_annotations_pb.js";

export const SCALE = Number(process.env.TURBO_E2E_SCALE ?? "1");

export interface Opened {
  width: number;
  height: number;
  reducedMotion?: "reduce" | "no-preference";
  colorScheme?: "light" | "dark";
  /** A phone, whose screen is tapped. */
  touch?: boolean;
}

/** A page that records any error of its script or its console in `errors`. */
export async function open(browser: Browser, o: Opened, errors: string[]): Promise<Page> {
  const context = await browser.newContext({ viewport: { width: o.width, height: o.height }, deviceScaleFactor: SCALE, reducedMotion: o.reducedMotion, colorScheme: o.colorScheme, hasTouch: o.touch, isMobile: o.touch });
  const page = await context.newPage();
  page.on("pageerror", (e) => errors.push(`page error: ${e.message}`));
  page.on("console", (m) => m.type() === "error" && errors.push(`console: ${m.text()}`));
  return page;
}

/** Finds a block of the open lesson by its name and its place among the blocks of that name, counted from 0. */
export type Find = (name: string, nth?: number) => Locator;

/** Chooses the first model offered in every menu that waits for the reader to choose one. */
export async function choose(scope: Page | Locator): Promise<void> {
  const waiting = scope.locator('select:has(option[value=""]:text-is("choose a model"))');
  for (let i = 0; i < (await waiting.count()); i++) if (!(await waiting.nth(i).inputValue())) await waiting.nth(i).selectOption({ index: 1 });
}

/** Opens the lesson page `path` at `base`, waits until each of its `count` blocks is set up, on or off, and chooses a model where a block asks for one. */
export async function openLesson(page: Page, base: string, path: string, count: number): Promise<Find> {
  await page.goto(`${base}${path}`);
  await page.waitForFunction((n) => {
    const blocks = [...document.querySelectorAll<HTMLElement>("figure.turbo-block")];
    return blocks.length === n && blocks.every((b) => b.dataset.turboLive === "on" || b.dataset.turboLive === "off");
  }, count);
  await choose(page);
  return (name, nth = 0) => page.locator(`figure.turbo-block[data-turbo-name="${name}"]`).nth(nth);
}

/** Picks `model` in a block's Model menu, when the block has one. */
export async function pick(block: Locator, model: string): Promise<void> {
  if (await block.locator("select").count()) await block.locator("select").selectOption(model);
}

/** The models a block's Model menu offers, in order; none when it has no menu. */
export function offered(block: Locator): Promise<string[]> {
  return block.locator("select option").evaluateAll((os) => os.map((o) => (o as HTMLOptionElement).value).filter(Boolean));
}

/**
 * Waits until the page has stopped scrolling: the same scrollY 300 ms
 * apart. The page scrolls a drawn answer into view, smoothly, so a box
 * read before then can move under the test.
 */
export async function scrolled(page: Page): Promise<number> {
  let last = await page.evaluate(() => scrollY);
  for (let i = 0; i < 40; i++) {
    await page.waitForTimeout(300);
    const now = await page.evaluate(() => scrollY);
    if (now === last) return now;
    last = now;
  }
  throw new Error("the page was still scrolling after 12 s");
}

/** What a figure that moves draws in a block's answer: its clock. */
export const CLOCK = ".turbo-answer .turbo-stage .turbo-clock";

/**
 * Presses a run block's Run, waits for `drawn` (a selector inside the
 * block) and for the call to end, then for the page to stop scrolling to
 * the answer. A call that fails draws nothing, so `drawn` is then waited
 * for in vain: use `press` for a run that is to be refused.
 */
export async function run(block: Locator, drawn = CLOCK): Promise<void> {
  await press(block);
  await block.locator(drawn).first().waitFor();
  await scrolled(block.page());
}

/** Presses a run block's Run and waits until its call has ended, whatever it answered. */
export async function press(block: Locator): Promise<void> {
  await block.locator("button.turbo-run").click();
  const handle = await block.elementHandle();
  await block.page().waitForFunction((b) => !(b as Element).hasAttribute("aria-busy"), handle);
}

/** A block's boxes of lines, in order. */
export const boxes = (block: Locator): Locator => block.locator(".turbo-lines textarea");
/** A block's one-line boxes (a setting of kind `line`), in order. */
export const lineBoxes = (block: Locator): Locator => block.locator(".turbo-lines input.turbo-line");
/** A block's "The lesson's own" buttons, one per box, in the order of the boxes. */
export const resets = (block: Locator): Locator => block.locator(".turbo-lines button.turbo-reset");
/** The line beside a block's Run that says how the last run went. */
export const status = (block: Locator): Locator => block.locator(".turbo-controls .turbo-status");
/**
 * The narration over a figure, which a screen reader reads as it changes:
 * a child of the stage, or of a box of the stage's that keeps its room
 * (whose hidden copies carry no role, so are never matched).
 */
export const narration = (block: Locator): Locator => block.locator(".turbo-stage > p.turbo-says[role=status], .turbo-stage > div > p.turbo-says[role=status]");
/** The line under a figure that reads what the reader points at. */
export const pointed = (block: Locator): Locator => block.locator(".turbo-stage > p.turbo-pointed");
/** What the clock of a figure reads, such as "Frame 2 of 13". */
export const counter = (block: Locator): Locator => block.locator(".turbo-clock .turbo-frame");
/** The clock's scrubber. */
export const scrubber = (block: Locator): Locator => block.locator(".turbo-clock input[type=range]");
/** One of the clock's buttons: Play (which reads Pause while it plays), Back or Step. */
export const clockButton = (block: Locator, which: "play" | "back" | "step"): Locator => block.locator(`.turbo-clock button.turbo-${which}`);

/** How many frames the clock of a figure has. */
export async function frameCount(block: Locator): Promise<number> {
  return Number(await scrubber(block).getAttribute("max")) + 1;
}

/** Moves a figure's clock to frame `n`, counted from 0, with the scrubber. */
export async function seek(block: Locator, n: number): Promise<void> {
  await scrubber(block).fill(String(n));
  const frames = await frameCount(block);
  if ((await counter(block).textContent()) !== `Frame ${n + 1} of ${frames}`) throw new Error(`the scrubber did not move to frame ${n + 1}: ${await counter(block).textContent()}`);
}

/** Waits until the clock of `block` reads something other than `was`, for up to `ms`; gives what it reads then. */
export async function ticked(block: Locator, was: string, ms: number): Promise<string> {
  const handle = await counter(block).elementHandle();
  await block.page().waitForFunction(([c, w]) => (c as Element).textContent !== w, [handle, was] as const, { timeout: ms });
  return (await counter(block).textContent()) ?? "";
}

/**
 * Takes the step into the next frame, and from then on nothing on the
 * page moves by itself: what comes back puts every move where it is `ms`
 * after the step.
 */
export async function byHand(block: Locator): Promise<(ms: number) => Promise<void>> {
  await block.evaluate((b) => {
    const [page, stage] = [window as unknown as { toTime(ms: number): void }, b.querySelector(".turbo-stage") as Element];
    let [now, id, waiting] = [0, 0, new Map<number, FrameRequestCallback>()];
    window.requestAnimationFrame = (f) => (waiting.set(++id, f), id);
    window.cancelAnimationFrame = (i) => void waiting.delete(i);
    const refresh = (): void => {
      const all = [...waiting.values()];
      waiting = new Map();
      for (const f of all) f(now);
    };
    b.querySelector<HTMLButtonElement>(".turbo-step")?.click();
    const moves = document.getAnimations().filter((a) => stage.contains((a.effect as KeyframeEffect).target));
    for (const a of moves) a.pause();
    refresh();
    page.toTime = (ms) => {
      while (now < ms) {
        now = Math.min(ms, now + 16);
        refresh();
      }
      for (const a of moves) a.currentTime = ms;
    };
  });
  return (ms) => block.evaluate((_, ms) => (window as unknown as { toTime(ms: number): void }).toTime(ms), ms);
}

/** The narration of every frame of a figure, in order, read by seeking each with the scrubber. */
export async function narrations(block: Locator): Promise<string[]> {
  const said: string[] = [];
  const frames = await frameCount(block);
  for (let n = 0; n < frames; n++) {
    await seek(block, n);
    said.push(((await narration(block).textContent()) ?? "").trim());
  }
  return said;
}

/** The rows of an HTML table that carry data, each as the text of its cells (`th` and `td`) in order; the header row is left out. */
export function htmlTable(table: Locator): Promise<string[][]> {
  return table.locator("tr").evaluateAll((rows) =>
    rows.filter((r) => r.querySelector("td")).map((r) => [...r.children].filter((c) => c.tagName === "TD" || c.tagName === "TH").map((c) => (c.textContent ?? "").trim())),
  );
}

/** A lesson's Markdown, read from the file its page is made from. */
export interface LessonText {
  /** The file, from the repository's root. */
  file: string;
  /** The whole Markdown. */
  text: string;
  /** The Markdown with every run of white space made one space, so a sentence is found across its line breaks. */
  prose: string;
  /** The headings `## ...` in order. */
  headings: string[];
  /** Each block's `caption:` line, in order. */
  captions: string[];
  /** Asserts that the lesson says `words`, white space folded. */
  says(words: string): void;
  /** The `nth` Markdown table under the heading `heading` (counted from 0): its rows after the header and the separator, each as its cells. */
  table(heading: string, nth?: number): string[][];
  /** The bodies of the fences of `language` under the heading `heading`, in order. */
  fences(heading: string, language: string): string[];
  /** Each `turbo run` block, in order: its name and its setting lines by key (`text` may repeat). */
  runs: { name: string; lines: Map<string, string[]> }[];
}

/**
 * Counts the calls the page sends to `method` (such as
 * `AnalysisService/AnalyzeDocumentProgressive`) from now on, and keeps
 * each one's body.
 */
export function calls(page: Page, method: string): { count(): number; bodies: Uint8Array[] } {
  const bodies: Uint8Array[] = [];
  page.on("request", (r) => {
    if (r.method() === "POST" && r.url().endsWith(`/${method}`)) bodies.push(new Uint8Array(r.postDataBuffer() ?? new Uint8Array()));
  });
  return { count: () => bodies.length, bodies };
}

/** What the console says of a call refused because the server is busy. */
export const BUSY_LOG = "console: Failed to load resource: the server responded with a status of 503 (Service Unavailable)";

/**
 * The bodies of the calls to `method` that the server took from now on,
 * in order, and how many it refused as busy. A server refuses a call
 * while every session of its model is in use. That can be its own short
 * pass, after a call it refused for its text (docs/kserve.md, A model
 * that is down), so a page with a server to itself meets it too. The
 * page sends such a call again (`infer` in src/learn/book.ts): the next
 * call has to be the refused one, unchanged.
 */
export function taken(page: Page, method: string): () => Promise<{ bodies: Uint8Array[]; busy: number }> {
  const sent: Request[] = [];
  page.on("request", (r) => {
    if (r.method() === "POST" && r.url().endsWith(`/${method}`)) sent.push(r);
  });
  return async () => {
    const bodies: Uint8Array[] = [];
    let busy = 0;
    let refused: Uint8Array | null = null;
    for (const r of sent) {
      const body = new Uint8Array(r.postDataBuffer() ?? new Uint8Array());
      if (refused) assert.deepEqual(body, refused, "a call refused as busy is sent again as it was");
      const reply = await r.response();
      refused = reply?.status() === 503 && (await reply.text()).includes("TURBO_E_BUSY") ? body : null;
      if (refused) busy++;
      else bodies.push(body);
    }
    assert.equal(refused, null, "the last call refused as busy is sent again");
    return { bodies, busy };
  };
}

/** The message a Connect call of one message carries: a streaming call's body has a 5-byte envelope in front of it, a unary call's none. */
export function message(body: Uint8Array, streaming: boolean): Uint8Array {
  return streaming ? body.subarray(5, 5 + new DataView(body.buffer, body.byteOffset).getUint32(1)) : body;
}

/** The `AnalyzeDocumentProgressive` requests that the page sends from now on. */
export function asked(page: Page): () => AnalyzePipelineRequest[] {
  const { bodies } = calls(page, "turbo.result.v1.AnalysisService/AnalyzeDocumentProgressive");
  return () => bodies.map((b) => fromBinary(AnalyzePipelineRequestSchema, message(b, true)));
}

/**
 * Keeps the body of every answer the page gets from `method` from now
 * on, in order: a unary call's message (or its error), a streaming
 * call's whole stream, which `envelopes` cuts into its messages.
 */
export function answers(page: Page, method: string): Promise<Uint8Array>[] {
  const got: Promise<Uint8Array>[] = [];
  page.on("response", (r) => {
    if (r.request().method() === "POST" && r.url().endsWith(`/${method}`)) got.push(r.body().then((b) => new Uint8Array(b)));
  });
  return got;
}

/** The name of every call the page sends from now on (`InstallModel`), in the order it sends them. */
export function sent(page: Page): string[] {
  const names: string[] = [];
  page.on("request", (r) => {
    const m = /^\/[\w.]+\/(\w+)$/.exec(new URL(r.url()).pathname);
    if (r.method() === "POST" && m) names.push(m[1]);
  });
  return names;
}

/** The messages of a Connect stream, in order: each envelope's message, the envelope that ends the stream left out. */
export function envelopes(body: Uint8Array): Uint8Array[] {
  const out: Uint8Array[] = [];
  for (let at = 0; at + 5 <= body.length; ) {
    const flags = body[at];
    const len = new DataView(body.buffer, body.byteOffset + at + 1, 4).getUint32(0);
    if (!(flags & 2)) out.push(body.subarray(at + 5, at + 5 + len));
    at += 5 + len;
  }
  return out;
}

/**
 * Lets each `AnalyzeDocumentProgressive` of the page go to the server,
 * and gives `change` the finished document of its answer before the page
 * gets it: for a picture of something that a small test model does not
 * answer. A call that `which` does not take goes by as it is.
 */
export async function changed(page: Page, change: (typed: TypedDocumentResult) => void, which: (request: AnalyzePipelineRequest) => boolean = () => true): Promise<void> {
  await page.route(
    (url) => url.pathname.endsWith("/AnalyzeDocumentProgressive"),
    async (route) => {
      const asked = new Uint8Array(route.request().postDataBuffer() ?? new Uint8Array());
      if (!which(fromBinary(AnalyzePipelineRequestSchema, message(asked, true)))) return route.continue();
      const response = await route.fetch();
      const got = new Uint8Array(await response.body());
      const out: number[] = [];
      for (const bytes of envelopes(got)) {
        const event = fromBinary(AnalyzeProgressiveEventSchema, bytes);
        if (event.event.case === "complete" && event.event.value.typed) change(event.event.value.typed);
        const now = toBinary(AnalyzeProgressiveEventSchema, event);
        out.push(0, now.length >>> 24, (now.length >>> 16) & 255, (now.length >>> 8) & 255, now.length & 255);
        for (const byte of now) out.push(byte);
      }
      // The envelope that ends the stream, as it came.
      let at = 0;
      while (at + 5 <= got.length && !(got[at] & 2)) at += 5 + new DataView(got.buffer, got.byteOffset + at + 1, 4).getUint32(0);
      for (const byte of got.subarray(at)) out.push(byte);
      await route.fulfill({ response, body: (globalThis as unknown as { Buffer: { from(bytes: number[]): string } }).Buffer.from(out) });
    },
  );
}

/** Presses `button` and gives the file it downloads: the name the page gives it and its bytes. */
export async function downloaded(button: Locator): Promise<{ name: string; bytes: Uint8Array }> {
  const [file] = await Promise.all([button.page().waitForEvent("download"), button.click()]);
  const path = await file.path();
  return { name: file.suggestedFilename(), bytes: new Uint8Array(readFileSync(path)) };
}

/**
 * The Tab stops inside `root` in the order Tab reaches them, each named
 * by its tag and then its `aria-label`, or else its text: `button Step`,
 * `div 9 layers and ...`. The walk starts from a stop put just before
 * `root` for it and presses Tab until the focus leaves `root`, at most
 * `most` times.
 */
export async function tabOrder(page: Page, root: Locator, most = 60): Promise<string[]> {
  const handle = await root.elementHandle();
  if (!handle) throw new Error("no element to walk");
  await root.evaluate((r) => {
    const before = document.createElement("span");
    before.tabIndex = 0;
    before.id = "e2e-before";
    r.before(before);
    before.focus();
  });
  const seen: string[] = [];
  try {
    for (let i = 0; i < most; i++) {
      await page.keyboard.press("Tab");
      const at = await page.evaluate((r) => {
        const e = document.activeElement;
        if (!e || !(r as Element).contains(e)) return null;
        const words = e.getAttribute("aria-label") ?? (e.tagName === "INPUT" ? `${(e as HTMLInputElement).type}` : (e.textContent ?? "").replace(/\s+/g, " ").trim());
        return `${e.tagName.toLowerCase()} ${words}`;
      }, handle);
      if (at === null) return seen;
      seen.push(at);
    }
    throw new Error(`Tab did not leave the element after ${most} presses: ${seen.join(", ")}`);
  } finally {
    await page.evaluate(() => document.getElementById("e2e-before")?.remove());
  }
}

/** What a failed run draws in its answer: the gRPC status and the server's message, `INVALID_ARGUMENT: ...`. */
export const failedWith = (block: Locator): Locator => block.locator(".turbo-answer p.turbo-error code");

/** The Tab stops inside `root`, itself included: what a keyboard reaches there. */
export function tabStops(root: Locator): Promise<number> {
  return root.evaluate(
    (w) =>
      [w, ...w.querySelectorAll("*")].filter((e) => {
        const t = e.getAttribute("tabindex");
        return t === null ? e.matches("a[href], button, input, select, textarea") : Number(t) >= 0;
      }).length,
  );
}

/**
 * Holds that `box`, a table's scroll box, is the table's one Tab stop:
 * nothing in it but the box takes the focus, Tab from the stop before it
 * lands on the box, and one more Tab leaves the table. The focus is left
 * outside the box.
 */
export async function oneTableStop(page: Page, box: Locator, name: string): Promise<void> {
  assert.equal(await tabStops(box), 1, `the ${name} table holds one Tab stop`);
  const inside = (): Promise<boolean> => box.evaluate((b) => b.contains(document.activeElement));
  await box.focus();
  await page.keyboard.press("Shift+Tab");
  assert.equal(await inside(), false, `Shift+Tab from the ${name} table's box leaves the table`);
  await page.keyboard.press("Tab");
  assert.equal(await box.evaluate((b) => document.activeElement === b), true, `Tab from the stop before the ${name} table lands on its box`);
  await page.keyboard.press("Tab");
  assert.equal(await inside(), false, `one more Tab leaves the ${name} table`);
}

/** The places among `rows` of the rows that carry the class `lit` now. */
export function litRows(rows: Locator): Promise<number[]> {
  return rows.evaluateAll((rs) => rs.flatMap((r, i) => (r.classList.contains("lit") ? [i] : [])));
}

/** What `line` reads while the pointer is on row `i` of `rows`, moved there from the page's corner. */
export async function pointedRow(page: Page, rows: Locator, i: number, line: Locator): Promise<string> {
  await page.mouse.move(1, 1);
  await rows.nth(i).hover();
  return (await line.textContent()) ?? "";
}

/**
 * Holds the arrow keys of a table's scroll box `box` to what pointing
 * does: ArrowDown, ArrowDown, End and Home light exactly the row walked
 * to among `rows` (the rows the walk takes), and `line`, the figure's
 * reading line, reads what pointing at that row reads. Escape gives back
 * what the line read, and the rows lit, before the walk. The row walked
 * to is in sight in the window. The pointer is left in the page's corner.
 */
export async function walkTable(page: Page, box: Locator, rows: Locator, line: Locator, name: string): Promise<void> {
  const n = await rows.count();
  assert.ok(n >= 3, `the ${name} table has ${n} rows to walk`);
  const want = new Map<number, string>();
  for (const i of [0, 1, n - 1]) want.set(i, await pointedRow(page, rows, i, line));
  await page.mouse.move(1, 1);
  const idle = (await line.textContent()) ?? "";
  const idleLit = await litRows(rows);
  await box.focus();
  for (const [key, i] of [["ArrowDown", 0], ["ArrowDown", 1], ["End", n - 1], ["Home", 0]] as [string, number][]) {
    await page.keyboard.press(key);
    assert.deepEqual(await litRows(rows), [i], `${key} on the ${name} table lights row ${i + 1} alone`);
    assert.equal((await line.textContent()) ?? "", want.get(i), `${key} on the ${name} table reads row ${i + 1} as pointing at it does`);
    // The row walked to is in sight in the window.
    const [top, bottom, high] = await rows.nth(i).evaluate((r) => {
      const b = r.getBoundingClientRect();
      return [b.top, b.bottom, innerHeight];
    });
    assert.ok(top >= -0.5 && bottom <= high + 0.5, `row ${i + 1} of the ${name} table, walked to with ${key}, runs from ${top} to ${bottom} px in a window ${high} px high`);
  }
  await page.keyboard.press("Escape");
  assert.equal((await line.textContent()) ?? "", idle, `Escape on the ${name} table gives back the line it read before`);
  assert.deepEqual(await litRows(rows), idleLit, `Escape on the ${name} table gives back the rows lit before`);
}

/**
 * The page scrolls the picture over a table from under the pointer: with
 * the pointer resting on `picture`, End on the table's scroll box `box`
 * brings the last of `rows` into view, the browser tells the picture that
 * the pointer left it, and that row stays the one lit and read in `line`.
 * The pointer is left in the page's corner, with no row walked to.
 */
export async function pictureLeft(page: Page, picture: Locator, box: Locator, rows: Locator, line: Locator, name: string): Promise<void> {
  const last = (await rows.count()) - 1;
  const want = await pointedRow(page, rows, last, line);
  // In a low window the last row is out of sight while the picture is in it, so End has to scroll.
  const size = page.viewportSize() ?? { width: 1280, height: 900 };
  await page.setViewportSize({ width: size.width, height: 320 });
  await picture.evaluate((p) => p.scrollIntoView({ block: "start", behavior: "instant" }));
  const at = await picture.boundingBox();
  if (!at) throw new Error(`the picture over the ${name} table has no box`);
  await page.mouse.move(at.x + at.width / 2, at.y + Math.min(at.height / 2, 40), { steps: 3 });
  // The mark is set once every listener of the leave has run.
  await picture.evaluate((p) => {
    p.removeAttribute("data-e2e-left");
    p.addEventListener("pointerleave", () => setTimeout(() => p.setAttribute("data-e2e-left", "")), { once: true });
  });
  await box.evaluate((b) => (b as HTMLElement).focus({ preventScroll: true }));
  await page.keyboard.press("End");
  const left = await page.waitForFunction((p) => (p as Element).hasAttribute("data-e2e-left"), await picture.elementHandle(), { timeout: 10_000 }).then(() => true, () => false);
  assert.ok(left, `End on the ${name} table scrolls the picture from under the pointer`);
  assert.deepEqual(await litRows(rows), [last], `End on the ${name} table, with the pointer resting on the picture, lights the last row alone`);
  assert.equal((await line.textContent()) ?? "", want, `End on the ${name} table, with the pointer resting on the picture, reads the last row`);
  await page.keyboard.press("Escape");
  await page.mouse.move(1, 1);
  await page.setViewportSize(size);
}

/**
 * Notes, in the page, where the pointer is pressed from now on: a test
 * that clicks Run and moves the pointer no more knows where it rests.
 * Read it with `restingAt`.
 */
export function notePresses(page: Page): Promise<void> {
  return page.evaluate(() => {
    document.addEventListener("pointerdown", (e) => document.documentElement.setAttribute("data-e2e-pressed", `${e.clientX} ${e.clientY}`), true);
  });
}

/** Where the pointer was last pressed, noted by `notePresses`. */
export async function restingAt(page: Page): Promise<[number, number]> {
  const at = (await page.locator("html").getAttribute("data-e2e-pressed")) ?? "";
  const [x, y] = at.split(" ").map(Number);
  if (!at || Number.isNaN(x) || Number.isNaN(y)) throw new Error("no press was noted");
  return [x, y];
}

/**
 * The resting pointer: with the pointer left where Run was pressed
 * (noted by `notePresses`), ArrowDown on the box reads the first row of
 * `rows` and lights it alone, whatever row the page scrolls under the
 * pointer; then a real move of the pointer onto another row in sight
 * reads that row. Gives the row under the resting pointer after the key
 * (-1 for none), so a caller can say whether the case was met. The
 * pointer is left in the page's corner.
 */
export async function restingPointer(page: Page, box: Locator, rows: Locator, line: Locator, name: string): Promise<number> {
  const [x, y] = await restingAt(page);
  await box.focus();
  await page.keyboard.press("ArrowDown");
  // The browser points at what scrolled under the pointer a moment after the scroll ends.
  await scrolled(page);
  await page.waitForTimeout(400);
  const keyed = (await line.textContent()) ?? "";
  const keyedLit = await litRows(rows);
  const under = await rows.evaluateAll((rs, [px, py]) => {
    const hit = document.elementFromPoint(px, py);
    return rs.findIndex((r) => r.contains(hit));
  }, [x, y] as const);
  // A real move onto a row in sight that is neither the first nor the one under the pointer.
  const boxes = await rows.evaluateAll((rs) => rs.map((r) => {
    const b = r.getBoundingClientRect();
    return { x: b.left + Math.min(b.width / 2, 40), y: b.top + b.height / 2, top: b.top, bottom: b.bottom };
  }));
  const high = await page.evaluate(() => innerHeight);
  const k = boxes.findIndex((b, i) => i > 0 && i !== under && b.top >= 0 && b.bottom <= high);
  assert.ok(k > 0, `the ${name} table has a row in sight to move onto`);
  await page.mouse.move(boxes[k].x, boxes[k].y, { steps: 4 });
  const moved = (await line.textContent()) ?? "";
  const movedLit = await litRows(rows);
  await page.keyboard.press("Escape");
  const first = await pointedRow(page, rows, 0, line);
  const other = await pointedRow(page, rows, k, line);
  await page.mouse.move(1, 1);
  assert.equal(keyed, first, `ArrowDown on the ${name} table with the pointer resting where Run was pressed (on row ${under + 1} after the key) reads the first row`);
  assert.deepEqual(keyedLit, [0], `ArrowDown on the ${name} table lights the first row alone`);
  assert.equal(moved, other, `a real move onto row ${k + 1} of the ${name} table reads that row`);
  assert.deepEqual(movedLit, [k], `a real move onto row ${k + 1} of the ${name} table lights it alone`);
  return under;
}

/** The command under "The same call in Rust" of a block, as it reads, and is copied, with what the block holds now. */
export async function shownCommand(block: Locator): Promise<string> {
  const call = block.locator("details.turbo-call");
  if (!(await call.evaluate((d) => (d as HTMLDetailsElement).open))) await call.locator("summary").click();
  return call.locator(".turbo-rust p code").innerText();
}

/** The values a command passes, each `'...'` in it, in order. */
export const quoted = (command: string): string[] => [...command.matchAll(/'([^']*)'/g)].map((m) => m[1]);

/**
 * What the command a block shows prints, typed into a shell as a reader
 * would: the example built under `bin` stands in for `cargo run`, and
 * `server` for the lesson's server.
 */
export function typedCommand(shown: string, example: string, server: string, bin: string): Promise<string> {
  const start = `cargo run -p turbo-manual-examples --example ${example} --`;
  assert.ok(shown.startsWith(start), shown);
  const line = `"${bin}/examples/${example}"${shown.slice(start.length)} --server ${server}`;
  return new Promise((resolve, reject) => {
    const child = spawn("sh", ["-c", line], { stdio: ["ignore", "pipe", "pipe"] });
    const [out, err] = [[] as string[], [] as string[]];
    const text = new TextDecoder();
    child.stdout?.on("data", (d) => out.push(text.decode(d)));
    child.stderr?.on("data", (d) => err.push(text.decode(d)));
    child.once("exit", (code) => (code === 0 ? resolve(out.join("")) : reject(new Error(`${line}: exit ${code}: ${err.join("")}`))));
  });
}

/** The Markdown of the lesson page `path` (`/learn/<path>` is `manual/<path>.md`). */
export function lessonText(path: string): LessonText {
  const file = `manual/${path.replace(/^\/learn\//, "")}.md`;
  const text = new TextDecoder().decode(readFileSync(file));
  const prose = text.replace(/\s+/g, " ");
  /** The lines from the heading `heading` to the next heading of its level. */
  const section = (heading: string): string => {
    const start = text.indexOf(`\n## ${heading}\n`);
    if (start < 0) throw new Error(`${file} has no heading "${heading}"`);
    const end = text.indexOf("\n## ", start + 1);
    return text.slice(start, end < 0 ? undefined : end);
  };
  return {
    file,
    text,
    prose,
    headings: text.split("\n").filter((l) => l.startsWith("## ")).map((l) => l.slice(3)),
    captions: [...text.matchAll(/^caption: (.*)$/gm)].map((m) => m[1]),
    says(words) {
      assert.ok(prose.includes(words.replace(/\s+/g, " ")), `${file} does not say: ${words}`);
    },
    table(heading, nth = 0) {
      const tables: string[][][] = [];
      let rows: string[][] = [];
      for (const line of section(heading).split("\n")) {
        if (line.startsWith("|")) rows.push(line.split("|").slice(1, -1).map((c) => c.trim()));
        else if (rows.length) {
          tables.push(rows);
          rows = [];
        }
      }
      if (rows.length) tables.push(rows);
      const found = tables[nth];
      if (!found || found.length < 3) throw new Error(`${file} has no table ${nth + 1} under "${heading}"`);
      return found.slice(2);
    },
    fences(heading, language) {
      const part = section(heading);
      const out: string[] = [];
      const open = "```" + language + "\n";
      for (let at = part.indexOf(open); at >= 0; at = part.indexOf(open, at + 1)) {
        const body = at + open.length;
        out.push(part.slice(body, part.indexOf("```", body)));
      }
      return out;
    },
    runs: [...text.matchAll(/```turbo run (\S+)\n([\s\S]*?)```/g)].map((m) => {
      const lines = new Map<string, string[]>();
      for (const line of m[2].split("\n").filter(Boolean)) {
        const at = line.indexOf(": ");
        lines.set(line.slice(0, at), [...(lines.get(line.slice(0, at)) ?? []), line.slice(at + 2)]);
      }
      return { name: m[1], lines };
    }),
  };
}

/**
 * The request a block's "Show the call" lists, as the block holds its
 * settings now: each field of the request by its proto name, with what
 * the block sends (`not set` for a field it leaves out).
 */
export async function shownCall(block: Locator): Promise<Map<string, string>> {
  const call = block.locator("details.turbo-call");
  if (!(await call.evaluate((d) => (d as HTMLDetailsElement).open))) await call.locator("summary").click();
  const fields = call.locator("table.turbo-fields");
  await fields.waitFor();
  return new Map((await htmlTable(fields)).map((r) => [r[0], r[2]]));
}

/** The options a command passes, each `--key value` in order, a value in single quotes or bare. */
export const options = (command: string): [string, string][] => [...command.matchAll(/--([\w-]+) (?:'((?:[^']|'\\'')*)'|([^\s']+))/g)].map((m) => [m[1], m[2] !== undefined ? m[2].replaceAll("'\\''", "'") : m[3]]);

/** How wide the page is beside its window: a page that scrolls sideways is wider. */
export function widths(page: Page): Promise<[number, number]> {
  return page.evaluate(() => [document.documentElement.scrollWidth, innerWidth] as [number, number]);
}

/** Every control, scroll box and figure of a block that reaches outside its block, each named; none when all stay inside. */
export function outsideBlocks(page: Page): Promise<string[]> {
  return page.evaluate(() => {
    const found: string[] = [];
    for (const block of document.querySelectorAll("figure.turbo-block")) {
      const b = block.getBoundingClientRect();
      for (const c of block.querySelectorAll("button, select, textarea, input, .turbo-scroll, .turbo-stage, details, svg")) {
        const r = c.getBoundingClientRect();
        if (!r.width || !r.height) continue;
        // Inside a box that scrolls, what is out of sight is the box's own business.
        if (c.parentElement?.closest(".turbo-scroll")) continue;
        if (r.left < b.left - 0.5 || r.right > b.right + 0.5) found.push(`${c.tagName.toLowerCase()}.${c.getAttribute("class") ?? ""} leaves its block by ${Math.round(Math.max(b.left - r.left, r.right - b.right))} px`);
      }
    }
    return found;
  });
}

/**
 * Where a block's Run button is on the first screen, as lessons 5 and 7
 * hold it: the line that lists the server's devices is as long as the
 * machine's own names, so it is taken out and given the room two lines
 * of it need. Gives the button's box, the room kept for that line, the
 * page's scroll and the window's height.
 */
export async function firstScreen(page: Page, block: Locator): Promise<{ top: number; bottom: number; room: number; scrollY: number; high: number }> {
  const devices = page.locator(".lesson-server");
  await devices.waitFor();
  const room = await devices.evaluate((d) => {
    const line = parseFloat(getComputedStyle(d).lineHeight) || 22;
    (d as HTMLElement).style.display = "none";
    return 2 * line + 24;
  });
  const button = await block.locator("button.turbo-run").boundingBox();
  if (!button) throw new Error("the Run button has no box");
  const [scrollY, high] = await page.evaluate(() => [window.scrollY, window.innerHeight]);
  return { top: button.y, bottom: button.y + button.height, room, scrollY, high };
}
