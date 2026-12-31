// What the browser tests of the lesson "Find, score and mask PII" share:
// the lesson opened afresh for each test, and the parts of a drawn block.
// learn-checks.test.ts holds the two blocks with dials, and
// learn-pii.test.ts the two with the letter. The steps that find PII are
// rules and need no model, so both run on the runner's own server
// (scripts/e2e-web.sh). What any lesson's tests share is in
// lesson-page.ts.

import assert from "node:assert/strict";
import { chromium, type Browser, type Locator, type Page } from "playwright";
import { boxes, lessonText, open, openLesson, press, type Opened } from "./lesson-page.js";

export { asked, byHand } from "./lesson-page.js";

const BASE = process.env.TURBO_E2E_URL ?? "http://127.0.0.1:8080";
export const PATH = "/learn/privacy/pii";
export const LESSON = lessonText(PATH);
export const [FIND, SCORE, REWRITE] = ["turbo-pii:pii", "turbo-pii:risk", "turbo-pii:redact"];

export const DESK = { width: 1280, height: 1000, reducedMotion: "reduce" } as const;
export const PHONE = { width: 390, height: 844, reducedMotion: "reduce" } as const;

/** The lesson's blocks: the two card numbers, the IBAN with the DNI, the letter, and the letter masked. */
export interface Blocks {
  cards: Locator;
  bank: Locator;
  letter: Locator;
  masked: Locator;
}

/** A browser, a page of `o` and the lesson opened on it; the page records no error by the end of `body`. */
export async function onLesson(o: Opened, body: (page: Page, blocks: Blocks) => Promise<void>): Promise<void> {
  const browser: Browser = await chromium.launch();
  try {
    const errors: string[] = [];
    const page = await open(browser, o, errors);
    const find = await openLesson(page, BASE, PATH, 4);
    await body(page, { cards: find("checks"), bank: find("checks", 1), letter: find("pii"), masked: find("pii", 1) });
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
}

/** The text of the lesson's block `n`, counted from 0. */
export const textOf = (n: number): string => (LESSON.runs[n].lines.get("text") ?? []).join("\n");

/** The picture of a drawn block, the line under it, its table's rows and the box they scroll in. */
export const picture = (block: Locator): Locator => block.locator(".turbo-answer :is(.cd-picture, .pi-picture)");
export const reading = (block: Locator): Locator => block.locator(".turbo-answer .turbo-pointed:not([aria-hidden])");
export const read = async (block: Locator): Promise<string> => (await reading(block).textContent()) ?? "";
export const rowsOf = (block: Locator): Locator => block.locator(".turbo-answer table tbody tr");
export const tableBox = (block: Locator): Locator => block.locator(".turbo-answer .st-scroll");

/** Puts `text` in a block's box and presses Run; gives what the block's answer says. */
export async function answerTo(block: Locator, text: string): Promise<string> {
  await boxes(block).fill(text);
  await press(block);
  return (await block.locator(".turbo-answer").textContent()) ?? "";
}
