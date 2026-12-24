// What the two real-model browser tests of the lesson "Tokens, sentences
// and subwords" share (learn-tokens-figures.test.ts holds how its figure
// behaves, learn-tokens-numbers.test.ts holds its numbers): the lesson's
// own text, one stack for each test file serving the real models, the
// lesson opened afresh on it for each test, the parts of the figure read as the page shows
// them, the server's own cut of a text for a test to measure the
// picture against, and the picture's geometry. The test files name the
// bundles (`${BUNDLES}/...`) and skip without the folder; this file only
// reads what it is given. What any lesson's tests share is in
// lesson-page.ts.

import assert from "node:assert/strict";
import * as nodeTest from "node:test";
import { createClient } from "@connectrpc/connect";
import { createConnectTransport } from "@connectrpc/connect-web";
import { chromium, type Browser, type Locator, type Page } from "playwright";
import { AnalysisService } from "../src/gen/turbo_analysis_pb.js";
import { OffsetMode } from "../src/gen/turbo_typed_annotations_pb.js";
import { annotationsOf, typedOf } from "../src/learn/analysis.js";
import {
  htmlTable,
  lessonText,
  open,
  openLesson,
  scrolled,
  type Opened,
} from "./lesson-page.js";
import { Stack } from "./stack.js";

export const PATH = "/learn/text/tokens-sentences-subwords";
export const LESSON = lessonText(PATH);
/** The model the lesson's numbers are written for, and the one its optional part adds. */
export const MODEL = "potion-base-8M";
export const MULTI = "potion-multilingual-128M";
/** The first block's paragraph and the second block's Japanese sentences, as the lesson sets them. */
export const PARAGRAPH = (LESSON.runs[0].lines.get("text") ?? []).join("\n");
export const JAPANESE = (LESSON.runs[1].lines.get("text") ?? []).join("\n");
/** The three steps every block sends, in order. */
export const STEPS = [
  "turbo-sentdetect:rules",
  "turbo-tokenize:uax29-untyped",
  "turbo:subwords",
];
export const METHOD =
  "turbo.result.v1.AnalysisService/AnalyzeDocumentProgressive";

/** The lesson's blocks: the paragraph and the Japanese sentences. */
export interface Blocks {
  english: Locator;
  japanese: Locator;
}

/**
 * The stack a test file shares: started by the first test that asks,
 * serving the models it names, and closed when the file's tests end.
 * The server keeps nothing from one call to the next, so sharing it
 * changes no answer; each test still opens the lesson in a page of its
 * own. A file asks for one set of models.
 */
let shared: { models: string; stack: Promise<Stack> } | null = null;
// `after` is node:test's own; the type file the tests share names `test` only.
(nodeTest as unknown as { after(fn: () => Promise<void>): void }).after(
  async () => {
    if (shared) await (await shared.stack).close();
  },
);

function stackFor(models: string[]): Promise<Stack> {
  const key = models.join(" ");
  if (shared && shared.models !== key)
    throw new Error(
      `this file's tests ask for two sets of models: ${shared.models} and ${key}`,
    );
  shared ??= { models: key, stack: Stack.start({ models }) };
  return shared.stack;
}

/**
 * The file's stack serving `models`, a browser, a page of `o` and the
 * lesson opened on it afresh; the page records no error by the end of
 * `body`. Each block starts on its own model, the first option of its
 * menu.
 */
export async function onLesson(
  models: string[],
  o: Opened,
  body: (
    page: Page,
    blocks: Blocks,
    errors: string[],
    stack: Stack,
  ) => Promise<void>,
): Promise<void> {
  const stack = await stackFor(models);
  const browser: Browser = await chromium.launch();
  try {
    const errors: string[] = [];
    const page = await open(browser, o, errors);
    const find = await openLesson(page, stack.url, PATH, 2);
    await body(
      page,
      { english: find("tokens", 0), japanese: find("tokens", 1) },
      errors,
      stack,
    );
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
}

// ---------------------------------------------------------------------
// The figure as the page shows it.

/** The note over a block's answer: "The server answered: 3 sentences, 29 words and 51 subwords in 167 bytes. The subwords are those of potion-base-8M." */
export const note = async (block: Locator): Promise<string> =>
  (await block.locator(".turbo-answer .turbo-where").textContent()) ?? "";

/** The note's numbers: sentences, words, subwords (`pieces` in this code) and bytes, and the model. */
export function noteOf(line: string): {
  sentences: number;
  words: number;
  pieces: number;
  bytes: number;
  model: string;
} {
  const m =
    /^The server answered: (\d+) sentences?, (\d+) words? and (\d+) subwords? in (\d+) bytes?\. The subwords are those of (\S+)\.$/.exec(
      line,
    );
  if (!m) throw new Error(`not the note of a tokens block: ${line}`);
  return {
    sentences: Number(m[1]),
    words: Number(m[2]),
    pieces: Number(m[3]),
    bytes: Number(m[4]),
    model: m[5],
  };
}

/** The picture: one Tab stop. */
export const picture = (block: Locator): Locator =>
  block.locator("svg.tk-rows");
/** The line under the picture that reads the word in focus. */
export const reads = (block: Locator): Locator =>
  block.locator(".tk-reading p.tk-reads");

/** The three counts above the picture, as they read now: sentences, words and subwords. */
export async function counts(
  block: Locator,
): Promise<[number, number, number]> {
  const values = await block
    .locator(".tk-counts .tk-count .tk-value")
    .allTextContents();
  assert.equal(values.length, 3, "three counts above the picture");
  return values.map(Number) as [number, number, number];
}

/** Which of the three rows are drawn (`on`) now. */
export async function rowsOn(block: Locator): Promise<string[]> {
  const out: string[] = [];
  for (const key of ["sentences", "words", "pieces"])
    if (await picture(block).locator(`g.tk-row.tk-${key}.on`).count())
      out.push(key);
  return out;
}

/** The table of sentences under the figure: sentence, bytes, words, subwords, and the row "all". */
// Each table is found by its first column's head, and sits in a box of its own that scrolls.
export const sentenceTable = (block: Locator): Promise<string[][]> =>
  htmlTable(
    block.locator(
      ".vt-tables .turbo-scroll table.tk-table:has(thead th:first-child:text-is('sentence'))",
    ),
  );
/** The table of words under the figure: word, sentence, bytes, text and the subwords the server lists with it. */
export const wordTable = (block: Locator): Promise<string[][]> =>
  htmlTable(
    block.locator(
      ".vt-tables .turbo-scroll table.tk-table:has(thead th:first-child:text-is('word'))",
    ),
  );
export const wordRows = (block: Locator): Locator =>
  block.locator(
    ".vt-tables .turbo-scroll table.tk-table:has(thead th:first-child:text-is('word')) tbody tr",
  );

/**
 * A cell of the words table's last column taken apart:
 * `"Pass 2419, ep 12705"` as `[["Pass", 2419], ["ep", 12705]]`, a subword
 * that reaches into the word from an earlier one, in round brackets
 * (`"(した 2417), 。 28"`), with its brackets taken off, and `"none"`
 * as none.
 */
export function listedPieces(cell: string): [string, number][] {
  return piecesIn(cell).map((p) => [p.text, p.id]);
}

/** The same cell, each subword with whether it is in round brackets: one that reaches in from an earlier word. */
export function piecesIn(
  cell: string,
): { text: string; id: number; reaches: boolean }[] {
  if (cell === "none") return [];
  const out: { text: string; id: number; reaches: boolean }[] = [];
  for (const m of cell.matchAll(/(\()?(.+?) (\d+)(\))?(?:, |$)/g))
    out.push({
      text: m[2],
      id: Number(m[3]),
      reaches: m[1] === "(" && m[4] === ")",
    });
  return out;
}

/** One tile of the close-up: a subword's text and its id (null for a word with no subword), and whether the server lists it with the word from outside it. */
export interface CloseTile {
  text: string;
  id: number | null;
  listed: boolean;
  note: string;
}

/** The close-up of the word in focus, tile by tile. */
export function closeUp(block: Locator): Promise<CloseTile[]> {
  return block.locator(".tk-close .tk-tile-big").evaluateAll((ts) =>
    ts.map((t) => {
      const id = t.querySelector(".tk-tile-id")?.textContent ?? "";
      const none = t.classList.contains("none");
      return {
        text: t.querySelector(".tk-tile-text")?.textContent ?? "",
        id: none ? null : Number(id),
        listed: t.classList.contains("listed"),
        note: none
          ? id
          : [...t.querySelectorAll(".tk-tile-note")]
              .map((n) => n.textContent ?? "")
              .join("; "),
      };
    }),
  );
}

/** What the reading line says for every word, walked with Home and the right arrow key, with the close-up of each. */
export async function walkWords(
  block: Locator,
): Promise<{ line: string; tiles: CloseTile[] }[]> {
  const page = block.page();
  const n = (await wordTable(block)).length;
  await picture(block).focus();
  await page.keyboard.press("Home");
  const out: { line: string; tiles: CloseTile[] }[] = [];
  for (let i = 0; i < n; i++) {
    out.push({
      line: (await reads(block).textContent()) ?? "",
      tiles: await closeUp(block),
    });
    await page.keyboard.press("ArrowRight");
  }
  return out;
}

/** The first sentence of a word's reading taken apart: `"Passepartout" is word 13 of 29, in sentence 2, at bytes 62 to 74.` */
export function wordOf(line: string): {
  text: string;
  k: number;
  of: number;
  sentence: number | null;
  start: number;
  end: number;
  rest: string;
} {
  const m =
    /^"(.*?)" is word (\d+) of (\d+)(?:, in sentence (\d+))?, at bytes (\d+) to (\d+)\.(?: (.*))?$/.exec(
      line,
    );
  if (!m) throw new Error(`not the reading of a word: ${line}`);
  return {
    text: m[1],
    k: Number(m[2]),
    of: Number(m[3]),
    sentence: m[4] === undefined ? null : Number(m[4]),
    start: Number(m[5]),
    end: Number(m[6]),
    rest: m[7] ?? "",
  };
}

/** Waits for the page to stop scrolling, then for a row's cut (900 ms) to end. */
export async function settled(page: Page): Promise<void> {
  await scrolled(page);
  await page.waitForTimeout(1300);
}

/** Presses a key on the picture and gives the line under it. */
export async function key(block: Locator, name: string): Promise<string> {
  await block.page().keyboard.press(name);
  return (await reads(block).textContent()) ?? "";
}

// ---------------------------------------------------------------------
// The server's own cut of a text, for the test to measure the page against.

export interface Span {
  start: number;
  end: number;
}

/** What the server split a text into: its sentences, words and subwords, as UTF-8 byte spans, each subword with its id and the word the server gives it to. */
export interface Cut {
  text: string;
  sentences: Span[];
  words: (Span & { sentence?: number })[];
  pieces: (Span & { id: number; word?: number })[];
}

/** One call of the test's own, as the page makes it: the three steps through the stack's Connect proxy, in binary protobuf. */
export async function cutBy(
  stack: Stack,
  model: string,
  text: string,
): Promise<Cut> {
  const client = createClient(
    AnalysisService,
    createConnectTransport({ baseUrl: stack.url, useBinaryFormat: true }),
  );
  let complete = null;
  for await (const event of client.analyzeDocumentProgressive({
    docId: "lesson",
    text,
    steps: STEPS,
    model,
    typedResult: { view: 0, offsets: OffsetMode.UTF8 },
  })) {
    if (event.event.case === "complete") complete = event;
  }
  if (!complete) throw new Error("the stream ended without its final answer");
  const typed = typedOf(complete);
  const span = (a: { spans: { start: number; end: number }[] }): Span => ({
    start: a.spans[0].start,
    end: a.spans[0].end,
  });
  return {
    text: typed.rawText,
    sentences: annotationsOf(typed, "turbo:sentences").map(span),
    words: annotationsOf(typed, "turbo:tokens").map((a) => ({
      ...span(a),
      sentence:
        a.value.case === "token" ? a.value.value.sentenceIndex : undefined,
    })),
    pieces: annotationsOf(typed, "turbo:subwords").map((a) => ({
      ...span(a),
      id: a.value.case === "subword" ? a.value.value.vocabId : 0,
      word: a.value.case === "subword" ? a.value.value.tokenIndex : undefined,
    })),
  };
}

/** The characters of a text (code points), each with the byte it starts at. */
export function charsOf(text: string): { ch: string; byte: number }[] {
  const enc = new TextEncoder();
  let byte = 0;
  return [...text].map((ch) => {
    const at = byte;
    byte += enc.encode(ch).length;
    return { ch, byte: at };
  });
}

/** The characters a byte span covers, by their place among the characters: those that start inside it. */
export function charsIn(text: string, s: Span): number[] {
  return charsOf(text).flatMap((c, i) =>
    c.byte >= s.start && c.byte < s.end ? [i] : [],
  );
}

const overlap = (a: Span, b: Span): boolean =>
  a.start < b.end && b.start < a.end;

/** Subwords that are in no word, and words with no subword under them, by span overlap. */
export function looseAndUnread(cut: Cut): {
  loose: number[];
  unread: number[];
} {
  return {
    loose: cut.pieces.flatMap((p, k) =>
      cut.words.some((w) => overlap(p, w)) ? [] : [k],
    ),
    unread: cut.words.flatMap((w, k) =>
      cut.pieces.some((p) => overlap(p, w)) ? [] : [k],
    ),
  };
}

// ---------------------------------------------------------------------
// The picture's geometry.

interface Box {
  x0: number;
  x1: number;
  y0: number;
  y1: number;
}

/** The boxes the picture draws, as the page lays them out now. */
export interface Drawn {
  /** The picture's box (the scroll box it sits in) and the SVG's own. */
  frame: Box;
  svg: Box;
  /** Every character's box, white space left out, in the order of the text. */
  chars: Box[];
  /** Every band of the words row and tile of the subwords row, in the order they are drawn. */
  bands: Box[];
  tiles: Box[];
  /** Everything else drawn, named, for the check that nothing leaves the picture. */
  rest: (Box & { what: string })[];
}

export function drawn(block: Locator): Promise<Drawn> {
  return picture(block).evaluate((svg) => {
    const box = (e: Element) => {
      const r = e.getBoundingClientRect();
      return { x0: r.left, x1: r.right, y0: r.top, y1: r.bottom };
    };
    const real = (e: Element) => {
      const r = e.getBoundingClientRect();
      return r.width > 0 && r.height > 0 && !e.closest("defs");
    };
    const frame = svg.closest(".tk-box") ?? svg;
    return {
      frame: box(frame),
      svg: box(svg),
      chars: [...svg.querySelectorAll(".tk-ch")].map(box),
      bands: [...svg.querySelectorAll("g.tk-words .tk-band")].map(box),
      tiles: [...svg.querySelectorAll("g.tk-pieces .tk-tile")].map(box),
      rest: [...svg.querySelectorAll("text, rect, line, circle, path")]
        .filter(real)
        .map((e) => ({
          ...box(e),
          what: `${e.tagName}.${e.getAttribute("class") ?? ""}`,
        })),
    };
  });
}

const middle = (b: Box): number => (b.x0 + b.x1) / 2;

/**
 * The characters each mark lies under, read off the boxes: a mark's
 * line of text is the nearest above it, and it lies under each
 * character of that line whose middle falls inside it.
 */
function under(chars: Box[], mark: Box): number[] {
  const above = chars.filter((c) => c.y1 <= mark.y0 + 0.5);
  if (!above.length) return [];
  const line = Math.max(...above.map((c) => c.y0));
  return chars.flatMap((c, i) =>
    Math.abs(c.y0 - line) < 0.5 && middle(c) >= mark.x0 && middle(c) <= mark.x1
      ? [i]
      : [],
  );
}

/**
 * What is wrong with the picture against the server's cut `cut`: a band
 * not under exactly the characters of its word, a tile not under exactly
 * the characters of its piece, two tiles of one lane or two bands of one
 * line that overlap, anything drawn outside the picture's box. Boxes are
 * compared with boxes only, so the check holds whatever size a cell is.
 */
export function wrongIn(d: Drawn, cut: Cut): string[] {
  const out: string[] = [];
  const chars = charsOf(cut.text);
  // The drawn characters are the text's characters that are not white space, in order.
  const drawnAt = chars.flatMap((c, i) => (/\s/u.test(c.ch) ? [] : [i]));
  if (drawnAt.length !== d.chars.length)
    out.push(
      `the picture draws ${d.chars.length} characters, and the text has ${drawnAt.length} that are not white space`,
    );
  const place = new Map(drawnAt.map((i, k) => [i, k]));
  const of = (s: Span): number[] =>
    charsIn(cut.text, s).flatMap((i) =>
      place.has(i) ? [place.get(i) as number] : [],
    );
  // Each mark covers part of one mark of the server's (all of it when the mark is on one line), in order.
  const match = (
    name: string,
    marks: Box[],
    spans: Span[],
    label: (k: number) => string,
  ): void => {
    let k = 0;
    let left = new Set(spans.length ? of(spans[0]) : []);
    for (const [j, m] of marks.entries()) {
      while (k < spans.length && !left.size) {
        k++;
        left = new Set(k < spans.length ? of(spans[k]) : []);
      }
      const got = under(d.chars, m);
      if (k >= spans.length) {
        out.push(`${name} ${j + 1} is one more than the server's marks`);
        return;
      }
      if (!got.length || got.some((c) => !left.has(c))) {
        out.push(
          `${name} ${j + 1} lies under the characters ${got.join(", ") || "none"}, not under those of ${label(k)} (${[...left].join(", ")})`,
        );
        return;
      }
      // A mark that holds the characters it lies under, one line of them: no character of its line is missed.
      for (const c of got) left.delete(c);
      const sameLine = [...left].filter(
        (c) => Math.abs(d.chars[c].y0 - d.chars[got[0]].y0) < 0.5,
      );
      if (sameLine.length)
        out.push(
          `${name} ${j + 1} misses the characters ${sameLine.join(", ")} of ${label(k)} on its line`,
        );
      for (const c of sameLine) left.delete(c);
      // Under the characters: below the bottom of every one of them.
      const low = Math.max(...got.map((c) => d.chars[c].y1));
      if (m.y0 < low - 0.5)
        out.push(
          `${name} ${j + 1} starts at ${m.y0.toFixed(1)}, above the bottom of its characters at ${low.toFixed(1)}`,
        );
    }
    while (k < spans.length && !left.size) {
      k++;
      left = new Set(k < spans.length ? of(spans[k]) : []);
    }
    if (k < spans.length)
      out.push(
        `${name}s end before ${label(k)}: the picture draws ${marks.length}`,
      );
  };
  match(
    "band",
    d.bands,
    cut.words,
    (k) =>
      `word ${k + 1} "${new TextDecoder().decode(new TextEncoder().encode(cut.text).subarray(cut.words[k].start, cut.words[k].end))}"`,
  );
  match(
    "tile",
    d.tiles,
    cut.pieces,
    (k) => `subword ${k + 1} (id ${cut.pieces[k].id})`,
  );
  // No two marks of one lane, or of one line of bands, overlap.
  for (const [name, marks] of [
    ["band", d.bands],
    ["tile", d.tiles],
  ] as [string, Box[]][]) {
    const lanes = new Map<number, Box[]>();
    for (const m of marks) {
      const lane =
        [...lanes.keys()].find((y) => Math.abs(y - m.y0) < 0.5) ?? m.y0;
      lanes.set(lane, [...(lanes.get(lane) ?? []), m]);
    }
    for (const lane of lanes.values()) {
      const sorted = [...lane].sort((a, b) => a.x0 - b.x0);
      for (let j = 1; j < sorted.length; j++)
        if (sorted[j].x0 < sorted[j - 1].x1 - 0.5)
          out.push(
            `two ${name}s of one lane overlap: ${sorted[j - 1].x0.toFixed(1)}..${sorted[j - 1].x1.toFixed(1)} and ${sorted[j].x0.toFixed(1)}..${sorted[j].x1.toFixed(1)}`,
          );
    }
  }
  // Nothing leaves the picture's box.
  const inside = (b: Box, o: Box): boolean =>
    b.x0 >= o.x0 - 0.5 &&
    b.x1 <= o.x1 + 0.5 &&
    b.y0 >= o.y0 - 0.5 &&
    b.y1 <= o.y1 + 0.5;
  if (!inside(d.svg, d.frame))
    out.push(
      `the picture's SVG runs ${d.svg.x0.toFixed(1)}..${d.svg.x1.toFixed(1)} across, outside its box ${d.frame.x0.toFixed(1)}..${d.frame.x1.toFixed(1)}`,
    );
  for (const r of d.rest)
    if (!inside(r, d.svg))
      out.push(
        `${r.what} at ${r.x0.toFixed(1)}..${r.x1.toFixed(1)}, ${r.y0.toFixed(1)}..${r.y1.toFixed(1)} is outside the picture ${d.svg.x0.toFixed(1)}..${d.svg.x1.toFixed(1)}, ${d.svg.y0.toFixed(1)}..${d.svg.y1.toFixed(1)}`,
      );
  return out;
}

/** What the reading line says of a word no subword covers, and what the legend says of its hatching. */
export const NO_PIECE = "No subword covers it.";
export const NO_PIECE_LEGEND = "a word no subword covers";
