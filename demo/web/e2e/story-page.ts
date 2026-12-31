// What every figure told in frames has to keep, whatever it draws
// (docs/manual.md, "A figure that moves"): a sentence of its own for each
// frame, a clock that stays where it is, one Tab stop with the arrow
// keys, and the last frame at once for a reader who wants no motion.
import assert from "node:assert/strict";
import type { Browser, Locator, Page } from "playwright";
import { counter, clockButton, frameCount, narrations, open, openLesson, outsideBlocks, press, run, scrubber, seek, status, widths } from "./lesson-page.js";

/** The two windows every lesson is read in: a desktop in the light scheme, and a phone in the dark one. */
export const WINDOWS = [
  { width: 1280, height: 800, touch: false, colorScheme: "light" },
  { width: 390, height: 844, touch: true, colorScheme: "dark" },
] as const;

/** The line that reads what the reader points at, and not the hidden copies that keep its room. */
export const reading = (block: Locator): Locator => block.locator(".turbo-stage .turbo-pointed:not([aria-hidden])");

/** Holds that a block that cannot run here says why (`why` is in its text) and shows its picture. */
export async function heldBack(block: Locator, why: string): Promise<void> {
  assert.equal(await block.getAttribute("data-turbo-live"), "off");
  assert.ok(await block.locator("button.turbo-run").isDisabled());
  const text = await block.innerText();
  assert.ok(text.includes(why), `"${why}" is not in: ${text}`);
  assert.ok(await block.locator("img").evaluate(async (e) => (await (e as HTMLImageElement).decode(), (e as HTMLImageElement).naturalWidth > 0)), "its picture loads");
}

/** Holds that the page and every block on it fit in the window. */
export async function fits(page: Page): Promise<void> {
  const [wide, inner] = await widths(page);
  assert.ok(wide <= inner, `the page is ${wide} px wide in a window of ${inner}`);
  assert.deepEqual(await outsideBlocks(page), []);
}

/**
 * Walks the frames of a drawn figure and gives their sentences. There are
 * `frames` of them, no two alike, and the clock stays at one height so
 * that Step can be pressed again without looking for it.
 */
export async function told(block: Locator, frames: number): Promise<string[]> {
  assert.equal(await frameCount(block), frames, "the figure's frames");
  const says = await narrations(block);
  assert.ok(says.every((s) => s.length > 0), "every frame says something");
  assert.equal(new Set(says).size, frames, `no two frames say the same: ${says.join(" / ")}`);
  const tops: number[] = [];
  for (let n = 0; n < frames; n++) {
    await seek(block, n);
    tops.push(await scrubber(block).evaluate((s) => s.getBoundingClientRect().top - (s.closest(".turbo-stage") as Element).getBoundingClientRect().top));
  }
  assert.ok(Math.max(...tops) - Math.min(...tops) <= 1, `the clock moves from frame to frame: ${tops.join(", ")}`);
  return says;
}

/**
 * Holds that `box` is one Tab stop, that `key` reads something in the
 * reading line, and that Escape gives the line back. Gives what was read.
 */
export async function walked(block: Locator, box: Locator, key = "ArrowDown"): Promise<string> {
  const inside = await box.evaluate((b) => [...b.querySelectorAll("a[href], button, input, select, textarea, [tabindex]")].filter((e) => (e as HTMLElement).tabIndex >= 0).length);
  assert.deepEqual([await box.getAttribute("tabindex"), inside], ["0", 0], "the picture is one Tab stop");
  await block.page().mouse.move(1, 1);
  const idle = await reading(block).textContent();
  await box.focus();
  await box.press(key);
  const read = (await reading(block).textContent()) ?? "";
  assert.notEqual(read, idle, `${key} reads something`);
  await box.press("Escape");
  assert.equal(await reading(block).textContent(), idle, "Escape lets go");
  return read;
}

/** Holds that a reader who asked for less motion gets the last frame at once and is offered no Play. */
export async function still(browser: Browser, base: string, path: string, count: number, find: { name: string; nth?: number; frames: number }): Promise<void> {
  const errors: string[] = [];
  const page = await open(browser, { width: 390, height: 844, reducedMotion: "reduce" }, errors);
  const block = (await openLesson(page, base, path, count))(find.name, find.nth);
  await run(block);
  assert.equal(await counter(block).textContent(), `Frame ${find.frames} of ${find.frames}`);
  assert.equal(await clockButton(block, "play").isVisible(), false, "no Play");
  await clockButton(block, "back").click();
  assert.equal(await counter(block).textContent(), `Frame ${find.frames - 1} of ${find.frames}`);
  assert.deepEqual(errors, []);
  await page.context().close();
}

/** Empties one of a block's boxes: Run is off, the page says what to do, and the box gets its words back. */
export async function wantsWords(block: Locator, box: Locator): Promise<void> {
  const words = await box.inputValue();
  await box.fill(" ");
  assert.ok(await block.locator("button.turbo-run").isDisabled(), "Run is off");
  assert.equal(await status(block).innerText(), "Write at least one line to run.");
  await box.fill(words);
  assert.ok(await block.locator("button.turbo-run").isEnabled(), "Run is back");
}

/** Runs a block that is to refuse its input, and gives the page's words for why. Nothing is drawn. */
export async function refused(block: Locator): Promise<string> {
  await press(block);
  assert.equal(await block.locator(".turbo-answer .turbo-stage").count(), 0, "no figure is drawn");
  return block.innerText();
}
