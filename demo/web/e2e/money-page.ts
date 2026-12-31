// What the browser tests of the lesson "The currency behind a dollar sign"
// share: the lesson opened afresh for each test, the parts of a drawn
// block, and what its picture shows of each amount and of each country.
// learn-money.test.ts holds what the page says, and learn-money-picture.test.ts
// how it moves and answers a pointer, a finger and the keys. The steps are
// rules and need no model, so both run on the runner's own server, which
// has the lesson's rates (scripts/e2e-web.sh). What any lesson's tests
// share is in lesson-page.ts.

import assert from "node:assert/strict";
import { chromium, type Browser, type Locator, type Page } from "playwright";
import { boxes, clockButton, lessonText, lineBoxes, open, openLesson, run, type Opened } from "./lesson-page.js";

export const BASE = process.env.TURBO_E2E_URL ?? "http://127.0.0.1:8080";
export const PATH = "/learn/values/currencies";
export const LESSON = lessonText(PATH);
export const [SIGN, DOCUMENT, CONVERTED] = ["turbo-numeric:money", "turbo-numeric:document-money", "turbo-numeric:converted-money"];

export const DESK = { width: 1280, height: 1000, reducedMotion: "reduce" } as const;
export const PHONE = { width: 390, height: 844, reducedMotion: "reduce" } as const;

/** The lesson's blocks: the report by its signs, with its evidence, and converted, then the cafe, the text about two countries and the agency's story. */
export interface Blocks {
  signs: Locator;
  evidence: Locator;
  converted: Locator;
  cafe: Locator;
  two: Locator;
  agency: Locator;
}

/** A browser, a page of `o` and the lesson opened on it; the page records no error by the end of `body`. */
export async function onLesson(o: Opened, body: (page: Page, blocks: Blocks) => Promise<void>, base = BASE): Promise<void> {
  const browser: Browser = await chromium.launch();
  try {
    const errors: string[] = [];
    const page = await open(browser, o, errors);
    const find = await openLesson(page, base, PATH, 6);
    const [signs, evidence, converted, cafe, two, agency] = LESSON.runs.map((r, i) => find(r.name, i));
    await body(page, { signs, evidence, converted, cafe, two, agency });
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
}

/** The text of the lesson's block `n`, counted from 0. */
export const textOf = (n: number): string => (LESSON.runs[n].lines.get("text") ?? []).join("\n");

/** What a reader can change in a block. */
export interface Change {
  text?: string;
  target?: string;
  home?: string;
  date?: string;
}

const menu = (block: Locator, label: string): Locator => block.locator("label.turbo-pick", { hasText: label }).locator("select");
export const targets = (block: Locator): Locator => menu(block, "Convert to");
export const homes = (block: Locator): Locator => menu(block, "Home country");

/** Changes what `change` names, by the words of the menus, and runs the block. */
export async function runWith(block: Locator, { text, target, home, date }: Change): Promise<void> {
  if (text !== undefined) await boxes(block).fill(text);
  if (date !== undefined) await lineBoxes(block).fill(date);
  if (target !== undefined) await targets(block).selectOption({ label: target });
  if (home !== undefined) await homes(block).selectOption({ label: home });
  await run(block);
}

/** The picture of a drawn block, the line under it, its table's rows, the box they scroll in and the lines below. */
export const picture = (block: Locator): Locator => block.locator(".turbo-answer .mo-picture");
export const reading = (block: Locator): Locator => block.locator(".turbo-answer .turbo-pointed:not([aria-hidden])");
export const read = async (block: Locator): Promise<string> => (await reading(block).textContent()) ?? "";
export const rowsOf = (block: Locator): Locator => block.locator(".turbo-answer .mo-table tbody tr");
export const tableBox = (block: Locator): Locator => block.locator(".turbo-answer .st-scroll");
export const notes = (block: Locator): Promise<string[]> => block.locator(".turbo-answer .mo-note").allTextContents();

export const amountMark = (block: Locator, n: number): Locator => picture(block).locator(".mo-mark.mo-amount").nth(n);
export const nameMark = (block: Locator, n: number): Locator => picture(block).locator(".mo-mark.mo-name").nth(n);
export const coin = (block: Locator, country: string): Locator => picture(block).locator(".mo-coin", { hasText: country });
export const boardRow = (block: Locator, n: number): Locator => picture(block).locator(`.mo-row[data-amount="${n}"]`);

/**
 * What the picture shows of an amount at rest: the letters before its
 * sign in the text, its currency and what stands beside it on the board,
 * and how it looks (`sign`, `known` or `open`). All are empty before it
 * is read.
 */
export type Shown = [letters: string, currency: string, beside: string, looks: string];

export const shown = (block: Locator): Promise<Shown[]> =>
  picture(block).evaluate((p) => {
    const flaps = (row: Element, name: string): string => [...row.querySelectorAll(`.${name} .fl-cell`)].map((c) => c.firstChild?.textContent ?? "").join("").trim();
    const marks = [...p.querySelectorAll(".mo-mark.mo-amount")];
    return [...p.querySelectorAll(".mo-row[data-amount]")].map((row, i) => [marks[i].querySelector(".mo-slot")?.firstChild?.textContent ?? "", flaps(row, "mo-code"), flaps(row, "mo-field"), marks[i].getAttribute("data-tone") ?? ""] as Shown);
  });

/** What the picture shows of each country: its name, what is on its coin, the number beside it, and how the coin looks: `gold`, `open` for one that keeps an amount undecided, `assumed` or `any`. */
export const coins = (block: Locator): Promise<string[]> =>
  picture(block).locator(".mo-coin").evaluateAll((all) => all.map((c) => [".mo-land", ".mo-face", ".mo-count"].map((part) => c.querySelector(part)?.textContent).concat(c.getAttribute("data-state") ?? "").filter(Boolean).join(" ")));

/** The date and the rates on the board, as its flaps show them. */
export const board = (block: Locator): Promise<string[]> =>
  picture(block).locator(".mo-rates > *").evaluateAll((all) => all.map((row) => [...row.querySelectorAll(".fl-cell")].map((c) => c.firstChild?.textContent ?? "").join("").trimEnd()));

/** The amounts, names and rows that are lit now, by their places. */
export const lit = (block: Locator): Promise<Record<"amounts" | "names" | "rows" | "coins", number[]>> =>
  picture(block).evaluate((p) => {
    const places = (all: string): number[] => [...p.querySelectorAll(all)].flatMap((e, i) => (e.classList.contains("lit") ? [i] : []));
    return { amounts: places(".mo-mark.mo-amount"), names: places(".mo-mark.mo-name"), rows: places(".mo-row[data-amount]"), coins: places(".mo-coin") };
  });

/** Stops a figure that plays by itself. */
export async function paused(block: Locator): Promise<void> {
  if ((await clockButton(block, "play").textContent()) === "Pause") await clockButton(block, "play").click();
}
