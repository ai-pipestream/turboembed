// What the two real-model browser tests of the chunking lesson share
// (learn-cuts-figures.test.ts holds how its two figures behave,
// learn-cuts-numbers.test.ts holds its numbers): the lesson's own text,
// a stack of each test's own serving the real potion-base-8M, the
// lesson open on it, and the parts of the two figures read as the page
// shows them. The test file names the bundle (`${BUNDLES}/potion-base-8M`)
// and skips without the folder; this file only reads what it is given.
// What any lesson's tests share is in lesson-page.ts.

import assert from "node:assert/strict";
import { chromium, type Browser, type Locator, type Page } from "playwright";
import { htmlTable, lessonText, open, openLesson, pick, pointed, scrolled, type Opened } from "./lesson-page.js";
import { Stack } from "./stack.js";

export const PATH = "/learn/chunking/exact-cuts";
export const LESSON = lessonText(PATH);
/** The model the lesson's numbers are written for. */
export const MODEL = "potion-base-8M";
/** The lesson's four paragraphs and the budget both blocks ask for. */
export const TEXTS = LESSON.runs[0].lines.get("text") ?? [];
export const MAX = Number(LESSON.runs[0].lines.get("max-tokens")?.[0] ?? "0");
export const METHOD = "turbo.result.v1.AnalysisService/AnalyzeDocumentProgressive";

/** The lesson's blocks. */
export interface Blocks {
  cuts: Locator;
  solve: Locator;
}

/**
 * A stack of the test's own serving `models`, a browser, a page of `o`
 * and the lesson open on it with potion-base-8M picked; the page records
 * no error by the end of `body`, and the stack is closed after it.
 */
export async function onLesson(models: string[], o: Opened, body: (page: Page, blocks: Blocks, errors: string[], stack: Stack) => Promise<void>): Promise<void> {
  const stack = await Stack.start({ models });
  const browser: Browser = await chromium.launch();
  try {
    const errors: string[] = [];
    const page = await open(browser, o, errors);
    const find = await openLesson(page, stack.url, PATH, 2);
    const blocks = { cuts: find("cuts"), solve: find("solve") };
    for (const block of [blocks.cuts, blocks.solve]) await pick(block, MODEL);
    await body(page, blocks, errors, stack);
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
    await stack.close();
  }
}

/** The note over a block's answer: the model, the sentences, the tokens and the budget. */
export const note = async (block: Locator): Promise<string> => (await block.locator(".turbo-answer .turbo-where").textContent()) ?? "";

// ---------------------------------------------------------------------
// `run cuts`

/** The strip of `run cuts`: the sentences, a post for each boundary and the rows of chunks, one Tab stop. */
export const strip = (cuts: Locator): Locator => cuts.locator("svg.turbo-cut-strip");
/** The budget slider under the strip, its button that asks the server, and the line under them. */
export const slider = (cuts: Locator): Locator => cuts.locator(".turbo-cut-dials input[type=range]");
/** The box beside the slider that takes the budget as a number. */
export const numberBox = (cuts: Locator): Locator => cuts.locator(".turbo-cut-dials input[type=number]");
export const askButton = (cuts: Locator): Locator => cuts.locator("button.turbo-cut-ask");
export const asked = (cuts: Locator): Locator => cuts.locator("p.turbo-cut-asked");

/** One chunk as a table under the strip shows it. */
export interface TableChunk {
  /** Sentences `[start, end)`, counted from 0. */
  start: number;
  end: number;
  tokens: number;
  over: boolean;
  /** The cost of the boundary it ends at and its size penalty; absent in the table of the server's chunks alone. */
  boundary?: number;
  penalty?: number;
  cost: number;
  /** The row as the page shows it, cell for cell. */
  cells: string[];
}

/** The name of a row of chunks: `fill` is greedy chunking, `best` optimal chunking. */
export const ROWS = { fill: "Greedy chunking", best: "Optimal chunking" };
/** The table of a row, chunk by chunk. */
export const cutTable = (cuts: Locator, row: "fill" | "best"): Locator => cuts.locator(`.turbo-cut-tables > .turbo-scroll[aria-label="${ROWS[row]}, chunk by chunk"] table`);
/** The one table of a text whose figure shows only the server's chunks. */
export const serverTable = (cuts: Locator): Locator => cuts.locator('.turbo-cut-tables > .turbo-scroll[aria-label="The server\'s chunks, chunk by chunk"] table');

/** `"1 to 4"` or `"17"` as sentences `[0, 4)` or `[16, 17)`. */
export function span(cell: string): [number, number] {
  const m = /^(\d+)(?: to (\d+))?$/.exec(cell);
  if (!m) throw new Error(`not a span of sentences: ${cell}`);
  return [Number(m[1]) - 1, Number(m[2] ?? m[1])];
}

/** The rows of a table under the strip, its sums row left out. */
export async function chunksOf(table: Locator): Promise<TableChunk[]> {
  const rows = await htmlTable(table.locator("tbody"));
  return rows.map((cells) => {
    const [start, end] = span(cells[1]);
    const tokens = Number(cells[2].replace(" (over)", ""));
    const over = cells[2].endsWith(" (over)");
    if (cells.length === 6) return { start, end, tokens, over, boundary: Number(cells[3]), penalty: Number(cells[4]), cost: Number(cells[5]), cells };
    return { start, end, tokens, over, cost: Number(cells[3]), cells };
  });
}

/** The sums row under a table's chunks, cell for cell: "total", then tokens, boundary, penalty and cost (or tokens and cost). */
export async function footOf(table: Locator): Promise<string[]> {
  return (await htmlTable(table.locator("tfoot")))[0] ?? [];
}

/** The scroll box of a table under the strip: the table's one Tab stop, whose arrow keys walk its rows. */
export const tableBox = (table: Locator): Locator => table.locator("xpath=ancestor::div[contains(concat(' ', @class, ' '), ' turbo-scroll ')][1]");

/** The total a table's caption states: "... at a budget of 64: total cost 3106." */
export async function captionTotal(table: Locator): Promise<{ budget: number; total: number }> {
  const caption = (await table.locator("caption").textContent()) ?? "";
  const m = /at a budget of (\d+): total cost (\d+)\.$/.exec(caption);
  if (!m) throw new Error(`a caption with no budget and total: ${caption}`);
  return { budget: Number(m[1]), total: Number(m[2]) };
}

/** The sentences the text is split after, counted from 1. */
export const splitsOf = (chunks: TableChunk[]): number[] => chunks.slice(0, -1).map((c) => c.end);

/** Moves the budget slider to `max` as a reader drags it. */
export async function budget(cuts: Locator, max: number): Promise<void> {
  await slider(cuts).fill(String(max));
  assert.equal(await numberBox(cuts).inputValue(), String(max), "the box beside the slider follows it");
}

/** Clicks **Ask the server** and waits until the line under it says what the server answered. */
export async function askServer(cuts: Locator): Promise<string> {
  await askButton(cuts).click();
  const line = await asked(cuts).elementHandle();
  await cuts.page().waitForFunction((p) => !(p?.textContent ?? "").startsWith("Asking"), line, { timeout: 30_000 });
  return (await asked(cuts).textContent()) ?? "";
}

/** What the reading line says for every sentence of the strip, walked with Home and the right arrow key. */
export async function sentenceReadings(cuts: Locator): Promise<string[]> {
  const page = cuts.page();
  const n = Number(await strip(cuts).getAttribute("aria-valuemax"));
  await strip(cuts).focus();
  await page.keyboard.press("Home");
  const out: string[] = [];
  for (let i = 0; i < n; i++) {
    out.push((await pointed(cuts).textContent()) ?? "");
    await page.keyboard.press("ArrowRight");
  }
  return out;
}

/** A sentence's reading taken apart: its number, its text, its tokens, what the boundary after it costs (null after the last) and why. */
export function sentenceOf(line: string): { i: number; text: string; tokens: number; boundary: number | null; because: string } {
  const m = /^Sentence (\d+): "(.*)" (\d+) tokens?\. (?:The boundary after it costs (\d+): (.*)\.|The text ends after it\.)$/.exec(line);
  if (!m) throw new Error(`not the reading of a sentence: ${line}`);
  return { i: Number(m[1]), text: m[2], tokens: Number(m[3]), boundary: m[4] === undefined ? null : Number(m[4]), because: m[5] ?? "" };
}

// ---------------------------------------------------------------------
// `run solve`

/** The table of lowest costs, as the page lists it under the figure, last sentence first. */
export interface Entry {
  /** The sentence the entry is for, counted from 1. */
  from: number;
  /** How many chunks can start at that sentence. */
  candidates: number;
  /** The best of them ends after this sentence, or with the text (`null`). */
  end: number | null;
  boundary: number;
  penalty: number;
  rest: number;
  total: number;
  cells: string[];
}

export async function entries(solve: Locator): Promise<Entry[]> {
  const rows = await htmlTable(solve.locator("table.turbo-solve-table"));
  return rows.map((cells) => {
    const [from, candidates, end, boundary, penalty, rest, total] = cells;
    return { from: Number(from), candidates: Number(candidates), end: end === "the end" ? null : Number(end.replace(/^after /, "")), boundary: Number(boundary), penalty: Number(penalty), rest: Number(rest), total: Number(total), cells };
  });
}

/** The table's row of cells under the figure: one Tab stop. */
export const cells = (solve: Locator): Locator => solve.locator("svg.turbo-solve-svg g.cells");

/** An entry's reading taken apart: "From sentence 9: 5 candidate chunks. The best ends after sentence 12: 400 + 165 + 660 = 1225." */
export function cellOf(line: string): Omit<Entry, "cells"> {
  const m = /^From sentence (\d+): (\d+) candidate chunks?\. The best (?:ends after sentence (\d+)|runs to the end of the text): (\d+) \+ (\d+) \+ (\d+) = (\d+)\.$/.exec(line);
  if (!m) throw new Error(`not the reading of a filled cell: ${line}`);
  return { from: Number(m[1]), candidates: Number(m[2]), end: m[3] === undefined ? null : Number(m[3]), boundary: Number(m[4]), penalty: Number(m[5]), rest: Number(m[6]), total: Number(m[7]) };
}

/** The candidate chunks in the frame on the clock: each one's sum as its label reads, and whether it is the best. */
export function candidates(solve: Locator): Promise<{ sum: string; best: boolean }[]> {
  return solve.locator("svg.turbo-solve-svg g.tries g.try").evaluateAll((gs) => gs.map((g) => ({ sum: g.querySelector("text.sum")?.textContent ?? "", best: g.classList.contains("kept") })));
}

/** The pairs (first sentence, last sentence or null for the end) the walk frame's narration names: "The best chunk from sentence 1 ends after 4, from 5 after 8, ...". */
export function walked(says: string): [number, number | null][] {
  const out: [number, number | null][] = [];
  for (const m of says.matchAll(/from (?:sentence )?(\d+) (?:ends )?(?:after (\d+)|at the end of the text)/g)) out.push([Number(m[1]), m[2] === undefined ? null : Number(m[2])]);
  return out;
}

/** Waits for the page to stop scrolling, then for a figure's glide (900 ms) to end. */
export async function settled(page: Page): Promise<void> {
  await scrolled(page);
  await page.waitForTimeout(1200);
}
