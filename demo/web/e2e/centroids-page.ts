// What the two browser tests of the centroids lesson share
// (learn-centroids.test.ts against the runner's own server with the
// tiny test models, learn-centroids-numbers.test.ts against the real
// models the lesson names): opening the page, finding its blocks, and
// reading its tables and the lesson's Markdown. What any lesson's tests
// share is in lesson-page.ts.

import { readFileSync } from "node:fs";
import type { Locator, Page } from "playwright";
import { choose, scrolled, scrubber, seek } from "./lesson-page.js";

export { counter, narration, open, pick, SCALE, scrolled, scrubber, seek, type Opened } from "./lesson-page.js";

export const LESSON = "/learn/vectors/centroids";
export const LESSON_TEXT = new TextDecoder().decode(readFileSync("manual/vectors/centroids.md"));
/** The lesson's prose with every run of white space made one space, so a sentence can be found across its line breaks. */
export const PROSE = LESSON_TEXT.replace(/\s+/g, " ");

/** The lesson's blocks once the page has set each one up. */
export interface Blocks {
  first: Locator;
  circle: Locator;
  kmeans: Locator;
  languages: Locator;
}

/** Opens the lesson at `base` and waits until all four of its blocks are set up, and chooses a model where one asks for it. */
export async function lesson(page: Page, base: string): Promise<Blocks> {
  await page.goto(`${base}${LESSON}`);
  await page.waitForFunction(() => {
    const blocks = [...document.querySelectorAll<HTMLElement>("figure.turbo-block")];
    return blocks.length === 4 && blocks.every((b) => b.dataset.turboLive === "on" || b.dataset.turboLive === "off");
  });
  await choose(page);
  const run = (name: string): Locator => page.locator(`figure.turbo-block[data-turbo-name="${name}"]`);
  return { first: run("centroids").nth(0), circle: run("centroid-circle"), kmeans: run("kmeans"), languages: run("centroids").nth(1) };
}

/** Presses a run block's Run, waits for the figure it draws, and waits for the page to stop scrolling to it. */
export async function run(block: Locator): Promise<void> {
  await block.locator("button.turbo-run").click();
  await block.locator(".turbo-answer .turbo-stage .turbo-clock").waitFor();
  await scrolled(block.page());
}

/** A row of the first table under the globe, as the page shows it. */
export interface Verdict {
  text: string;
  cosines: string[];
  label: string;
  probability: string;
}

/** The rows of a `run centroids` block's first table: its sentence, its cosines, its label (or "no label") and that label's probability. */
export function verdicts(block: Locator): Promise<Verdict[]> {
  return block.locator("table.turbo-verdicts tr:has(td)").evaluateAll((rows) =>
    rows.map((r) => {
      const cells = [...r.querySelectorAll("td.cell")].map((c) => c.textContent ?? "");
      return {
        text: (r.querySelector("th")?.textContent ?? "").replace(/^\d+\. /, ""),
        cosines: cells.slice(0, -1),
        label: r.querySelector("td.verdict")?.textContent ?? "",
        probability: cells[cells.length - 1],
      };
    }),
  );
}

/** Where every dot of a globe stands now. */
export function marks(block: Locator): Promise<string[]> {
  return block.locator(".turbo-globe svg g.dot").evaluateAll((gs) => gs.map((g) => g.getAttribute("transform") ?? ""));
}

/** Waits until the dots of a globe have stopped moving, and gives where they stand. */
export async function still(block: Locator): Promise<string[]> {
  let last = await marks(block);
  for (let i = 0; i < 50; i++) {
    await block.page().waitForTimeout(150);
    const now = await marks(block);
    if (now.join("|") === last.join("|")) return now;
    last = now;
  }
  throw new Error("the globe's dots were still moving after 7.5 s");
}

/**
 * The numbers on a block's globe that lie under a name or over another
 * number on the last frame, each with what it meets. The boxes are the
 * drawn text's own.
 */
export async function hiddenNumbers(block: Locator): Promise<string[]> {
  await seek(block, Number(await scrubber(block).getAttribute("max")));
  await still(block);
  return block.locator(".turbo-globe svg").evaluate((svg) => {
    const boxes = (selector: string): { text: string; r: DOMRect }[] =>
      [...svg.querySelectorAll(selector)].filter((e) => e.textContent && getComputedStyle(e).visibility !== "hidden" && Number(getComputedStyle(e).opacity) > 0.2).map((e) => ({ text: e.textContent ?? "", r: e.getBoundingClientRect() }));
    const [numbers, names] = [boxes("g.dot text.tag"), boxes("g.names text")];
    // A line of text has room above and below its letters, so two boxes that only touch there are apart.
    const over = (a: DOMRect, b: DOMRect): boolean => a.left < b.right - 1 && b.left < a.right - 1 && a.top + 0.3 * a.height < b.bottom - 0.2 * b.height && b.top + 0.3 * b.height < a.bottom - 0.2 * a.height;
    const out: string[] = [];
    numbers.forEach((n, i) => {
      for (const name of names) if (over(n.r, name.r)) out.push(`${n.text} under ${name.text}`);
      for (const m of numbers.slice(i + 1)) if (over(n.r, m.r)) out.push(`${n.text} over ${m.text}`);
    });
    return numbers.length ? out : ["the globe has no numbers"];
  });
}

/**
 * The Markdown table under the heading `heading` of the lesson: its rows
 * after the header and the separator, each as its cells.
 */
export function markdownTable(heading: string): string[][] {
  const lines = LESSON_TEXT.split("\n");
  const start = lines.indexOf(`## ${heading}`);
  if (start < 0) throw new Error(`the lesson has no heading "${heading}"`);
  const rows: string[][] = [];
  for (let i = start + 1; i < lines.length && !lines[i].startsWith("## "); i++) {
    if (!lines[i].startsWith("|")) {
      if (rows.length) break;
      continue;
    }
    rows.push(lines[i].split("|").slice(1, -1).map((c) => c.trim()));
  }
  if (rows.length < 3) throw new Error(`the lesson has no table under "${heading}"`);
  return rows.slice(2);
}

/** The bodies of the fences of `language` under the heading `heading` of the lesson, in order. */
export function fences(heading: string, language: string): string[] {
  const start = LESSON_TEXT.indexOf(`\n## ${heading}\n`);
  if (start < 0) throw new Error(`the lesson has no heading "${heading}"`);
  const end = LESSON_TEXT.indexOf("\n## ", start + 1);
  const section = LESSON_TEXT.slice(start, end < 0 ? undefined : end);
  const out: string[] = [];
  const open = "```" + language + "\n";
  for (let at = section.indexOf(open); at >= 0; at = section.indexOf(open, at + 1)) {
    const body = at + open.length;
    out.push(section.slice(body, section.indexOf("```", body)));
  }
  return out;
}
