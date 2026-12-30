// The last block of the lesson "Stemming, lemmas and stopwords", `run
// lemmas`, in a real browser. The model the lesson names is 618.5 MiB, so
// these tests serve the small test model that has the same heads
// (testdata/tiny-bert-heads-bundle). Its tags and lemmas mean nothing,
// and the tests hold the page to whatever the server answers: what is
// sent, the table, the lines from each word to its stem and its lemma,
// and what a reader can point at. The words of the lesson about the real
// model are held in learn-lemmas-numbers.test.ts.

import assert from "node:assert/strict";
import { test } from "node:test";
import { fromBinary } from "@bufbuild/protobuf";
import type { Locator, Page } from "playwright";
import { AnalyzePipelineRequestSchema } from "../src/gen/turbo_analysis_pb.js";
import { shortOf } from "../src/viz/lemmastory.js";
import { boxes, calls, clockButton, counter, frameCount, htmlTable, litRows, message, oneTableStop, outsideBlocks, press, run, seek, status, tabStops, ticked, walkTable, widths, type Opened } from "./lesson-page.js";
import { ANALYZE, arrive, direct, LESSON, letters, marked, movedOut, onLesson, picture, read, reading, rowsOf, seen, setOff, SMALL, stackOf, tableBox, type Tagged } from "./stems-page.js";

const DESK = { width: 1280, height: 1000, reducedMotion: "reduce" } as const;
const PHONE = { width: 390, height: 844, reducedMotion: "reduce" } as const;
/** The name a server gives the model: its folder's. */
const NAME = "tiny-bert-heads-bundle";
const TEXT = (LESSON.runs[4].lines.get("text") ?? []).join("\n");

const lesson = async (o: Opened, body: (page: Page, lemmas: Locator) => Promise<void>): Promise<void> => {
  const stack = await stackOf({ models: [SMALL] });
  await onLesson(stack.url, o, (page, { lemmas }) => body(page, lemmas));
};
/** The words of `text` that are not stopwords, as the server gives them without the page. */
const rows = async (text: string): Promise<Tagged[]> => (await direct((await stackOf({ models: [SMALL] })).url).tagged(NAME, text)).filter((w) => !w.stop);

const FULL: Record<string, string> = { ADJ: "adjective", DET: "determiner", NOUN: "noun", PUNCT: "punctuation mark", VERB: "verb" };
const word = (block: Locator, row: number): Locator => picture(block).locator(`.lm-word[data-row="${row}"]`);
const names = (block: Locator, side: "stem" | "lemma"): Promise<string[]> => picture(block).locator(`.lm-${side}`).allTextContents();
const lit = (block: Locator, side: "stem" | "lemma"): Promise<string[]> => picture(block).locator(`.lm-${side}.lit`).allTextContents();
/** The different values, whatever their capitals. */
const distinct = (all: readonly string[]): string[] => [...new Set(all.map((s) => s.toLowerCase()))].sort();

test("one request runs the six steps, on a model that has both a tagger and a lemma head", async () => {
  await lesson(DESK, async (page, lemmas) => {
    assert.equal(await lemmas.getAttribute("data-turbo-live"), "on");
    assert.equal(await lemmas.locator("select").count(), 0, "with one such model there is nothing to pick");
    const asked = calls(page, ANALYZE);
    await run(lemmas);
    assert.equal(asked.count(), 1);
    const request = fromBinary(AnalyzePipelineRequestSchema, message(asked.bodies[0], true));
    assert.deepEqual([request.text, request.model], [TEXT, NAME]);
    assert.deepEqual(request.steps, ["turbo-sentdetect:rules", "turbo-tokenize:uax29-untyped", "turbo-stopword:bundled", "turbo-stem:stemmer", "turbo-tagger:pos", "turbo-tagger:lemmas"]);
  });
});

test("the table and the picture have every word that is not a stopword, with its part of speech, stem and lemma as the server gives them", async () => {
  await lesson(DESK, async (_page, lemmas) => {
    for (const text of [TEXT, "Two geese and a goose saw the Danube.\nThe geese flew on."]) {
      await boxes(lemmas).fill(text);
      await run(lemmas);
      const want = await rows(text);
      assert.deepEqual(await htmlTable(lemmas.locator(".lm-table")), want.map((w) => [w.written, FULL[w.tag] ?? w.tag, w.stem, w.lemma]), text);
      assert.deepEqual(await picture(lemmas).locator(".lm-name").allTextContents(), want.map((w) => w.written));
      assert.deepEqual(await picture(lemmas).locator(".lm-tag").allTextContents(), want.map((w) => shortOf(w.tag)));
      assert.deepEqual([distinct(await names(lemmas, "stem")), distinct(await names(lemmas, "lemma"))], [distinct(want.map((w) => w.stem)), distinct(want.map((w) => w.lemma))]);
      assert.deepEqual([(await names(lemmas, "stem")).length, (await names(lemmas, "lemma")).length], [distinct(want.map((w) => w.stem)).length, distinct(want.map((w) => w.lemma)).length], "each stem and each lemma is there once");
    }
  });
});

/** How far each end of each line is from the word, the stem or the lemma it should touch, at most, in px; and whether two stems or two lemmas overlap. */
const ends = (block: Locator, want: readonly Tagged[]): Promise<{ off: number; overlap: string[] }> =>
  picture(block).evaluate(
    (p, all) => {
      const box = (e: Element): DOMRect => e.getBoundingClientRect();
      const words = [...p.querySelectorAll(".lm-word")];
      let off = 0;
      const overlap: string[] = [];
      for (const side of ["stem", "lemma"] as const) {
        const knots = [...p.querySelectorAll(`.lm-${side}`)];
        [...p.querySelectorAll<SVGPathElement>(`.lm-to-${side}`)].forEach((path, row) => {
          const knot = knots.find((k) => (k.textContent ?? "").toLowerCase() === all[row][side].toLowerCase());
          if (!knot) throw new Error(`no ${side} ${all[row][side]}`);
          const m = path.getScreenCTM() as DOMMatrix;
          const at = (n: number): DOMPoint => path.getPointAtLength(n).matrixTransform(m);
          const [from, to] = [at(0), at(path.getTotalLength())];
          const [w, k] = [box(words[row]), box(knot)];
          const [edge, reach] = side === "stem" ? [w.left, k.right] : [w.right, k.left];
          off = Math.max(off, Math.abs(from.x - edge), Math.abs(from.y - (w.top + w.height / 2)), Math.abs(to.x - reach), Math.abs(to.y - (k.top + k.height / 2)));
        });
        knots.sort((a, b) => box(a).top - box(b).top).forEach((k, i) => i > 0 && box(knots[i - 1]).bottom > box(k).top + 0.5 && overlap.push(`${knots[i - 1].textContent} on ${k.textContent}`));
      }
      return { off, overlap };
    },
    want.map(({ stem, lemma }) => ({ stem, lemma })),
  );

test("each line joins a word to its own stem and its own lemma, at any width", async () => {
  const want = await rows(TEXT);
  for (const [name, o] of [["desktop", DESK], ["phone", PHONE]] as [string, Opened][]) {
    await lesson(o, async (page, lemmas) => {
      await run(lemmas);
      const holds = async (at: string): Promise<void> => {
        const { off, overlap } = await ends(lemmas, want);
        assert.ok(off < 4.5, `${at}: a line ends ${off} px from what it joins`);
        assert.deepEqual(overlap, [], at);
        const [wide, inner] = await widths(page);
        assert.ok(wide <= inner, `${at}: the page is ${wide} px wide in a window of ${inner} px`);
        assert.deepEqual(await outsideBlocks(page), [], at);
      };
      await holds(name);
      await page.setViewportSize({ width: 700, height: 900 });
      await page.waitForTimeout(200);
      await holds(`${name}, then 700 px wide`);
    });
  }
});

test("the stems come first, then the parts of speech, then the lemmas, and nothing else moves", async () => {
  for (const o of [DESK, PHONE] as Opened[]) {
    await lesson(o, async (_page, lemmas) => {
      await run(lemmas);
      const frames = await frameCount(lemmas);
      assert.ok(frames >= 4, `${frames} frames`);
      const at = new Set<string>();
      const shown: string[] = [];
      for (let f = 0; f < frames; f++) {
        await seek(lemmas, f);
        const now = await Promise.all([".lm-stem", ".lm-to-stem", ".lm-tag", ".lm-lemma", ".lm-to-lemma"].map((part) => seen(lemmas, part)));
        shown.push(now.map((is) => (is ? "x" : ".")).join(""));
        at.add(
          await lemmas.locator(".st-stage").evaluate((s) => {
            const top = s.getBoundingClientRect().top;
            return [".st-text", ".lm-field", ".turbo-clock", ".vt-reads"].map((c) => Math.round((s.querySelector(c)?.getBoundingClientRect().top ?? 0) - top)).join(" ") + ` ${Math.round(s.getBoundingClientRect().height)}`;
          }),
        );
      }
      assert.deepEqual(shown.slice(0, 4), [".....", "xx...", "xxx..", "xxxxx"]);
      assert.ok(shown.slice(4).every((s) => s === "xxxxx"));
      assert.equal(at.size, 1, [...at].join(" | "));
    });
  }
});

/** What is in the picture for the time of a move only. */
const PASSING = ".lm-copy, .st-falling";

test("the story plays by itself, and a move that is over or cut short leaves nothing behind", async () => {
  await lesson({ width: 844, height: 390, reducedMotion: "no-preference" }, async (page, lemmas) => {
    await run(lemmas);
    if ((await counter(lemmas).textContent())?.startsWith("Frame 1 ")) await ticked(lemmas, (await counter(lemmas).textContent()) ?? "", 20_000);
    await clockButton(lemmas, "play").click();
    await seek(lemmas, 0);
    await clockButton(lemmas, "step").click();
    const copies = picture(lemmas).locator(PASSING);
    assert.ok((await copies.count()) >= (await rows(TEXT)).length, "each word goes to its stem");
    await clockButton(lemmas, "back").click();
    assert.equal(await copies.count(), 0);
    // To the lemmas, and then the phone is turned: nothing that the move left holds the page open.
    await seek(lemmas, 2);
    await clockButton(lemmas, "step").click();
    await movedOut(lemmas, PASSING);
    assert.ok((await counter(lemmas).textContent())?.startsWith("Frame 4 "));
    await page.setViewportSize({ width: 390, height: 844 });
    await page.waitForTimeout(200);
    const [wide, inner] = await widths(page);
    assert.ok(wide <= inner, `turned, the page is ${wide} px wide in a window of ${inner} px`);
  });
});

test("each word sets off from its own row and lands on its own stem or lemma, and its letters fall inside the picture", async () => {
  const want = await rows(TEXT);
  await lesson({ ...DESK, reducedMotion: "no-preference" }, async (_page, lemmas) => {
    await run(lemmas);
    if ((await clockButton(lemmas, "play").textContent()) === "Pause") await clockButton(lemmas, "play").click();
    const words = await letters(lemmas, ".lm-word");
    for (const [side, frame] of [["stem", 0], ["lemma", 2]] as const) {
      await seek(lemmas, frame);
      await setOff(lemmas);
      const from = await letters(lemmas, ".lm-copy");
      assert.equal(from.length, want.length);
      from.forEach((l, row) => assert.ok(Math.hypot(l.left - words[row].left, l.top - words[row].top) < 1.5, `${want[row].written} sets off from its row to its ${side}`));
      const [cut, falling] = [await letters(lemmas, ".lm-copy .st-cut"), await letters(lemmas, ".lm-copy .st-falling")];
      assert.equal(falling.length, cut.length);
      falling.forEach((l, k) => assert.ok(Math.hypot(l.left - cut[k].left, l.top - cut[k].top) < 1.5, `the letters of cut ${k + 1} fall from where they stood`));
      await arrive(lemmas);
      const [to, there, called] = [await letters(lemmas, ".lm-copy"), await letters(lemmas, `.lm-${side}`), await names(lemmas, side)];
      to.forEach((l, row) => {
        const own = there[called.findIndex((n) => n.toLowerCase() === want[row][side].toLowerCase())];
        assert.ok(Math.hypot(l.left - own.left, l.top - own.top) < 1.5, `${want[row].written} lands on its ${side}`);
      });
      const under = await picture(lemmas).evaluate((p) => {
        const floor = (p.querySelector(".lm-field") as Element).getBoundingClientRect().bottom;
        return Math.max(0, ...[...p.querySelectorAll<HTMLElement>(".st-falling > span")].map((l) => l.getBoundingClientRect().top - floor));
      });
      assert.ok(under < 12, `the letters of the last rows end ${under} px under the picture`);
    }
  });
});

test("a word that a finger tapped is still read after Back", async () => {
  await lesson({ ...PHONE, touch: true }, async (_page, lemmas) => {
    await run(lemmas);
    await word(lemmas, 2).tap();
    const reads = await read(lemmas);
    assert.ok(reads.startsWith("“"), reads);
    await clockButton(lemmas, "back").tap();
    assert.equal(await read(lemmas), reads);
  });
});

test("a word, a stem and a lemma read what a search finds, under the pointer, by the keys and from the table", async () => {
  await lesson(DESK, async (page, lemmas) => {
    await run(lemmas);
    await page.mouse.move(1, 1);
    const want = await rows(TEXT);
    const idle = await read(lemmas);
    assert.equal(idle, "Point at a word, a stem or a lemma to see what a search for it finds.");
    // "left" is there twice, in rows 1 and 4, and both have one stem.
    assert.deepEqual([want[0], want[3]].map((w) => [w.written, w.stem]), [["left", "left"], ["left", "left"]]);
    await word(lemmas, 0).hover();
    const ofLeft = await read(lemmas);
    assert.ok(ofLeft.startsWith(`“left”, ${FULL[want[0].tag]}. By its stem, “left”, a search finds left (2 times). By its lemma, “${want[0].lemma}”, it finds `), ofLeft);
    assert.deepEqual([await lit(lemmas, "stem"), await lit(lemmas, "lemma"), await marked(lemmas, "main")], [["left"], [want[0].lemma], [1]]);
    assert.deepEqual(await litRows(rowsOf(lemmas)), [0]);
    // The same word in the text above.
    await page.mouse.move(1, 1);
    await picture(lemmas).locator('.st-text [data-word="1"]').hover();
    assert.equal(await read(lemmas), ofLeft);
    // A stopword of the text has no row, and reads nothing.
    await picture(lemmas).locator('.st-text [data-word="0"]').hover();
    assert.equal(await read(lemmas), idle);
    const stem = picture(lemmas).locator(".lm-stem", { hasText: /^left$/ });
    await stem.hover();
    const ofStem = await read(lemmas);
    assert.ok(ofStem.startsWith("The stem “left”: 2 words have it, left (2 times). "), ofStem);
    assert.deepEqual([await marked(lemmas, "lit"), await litRows(rowsOf(lemmas))], [[1, 7], [0, 3]]);
    await page.mouse.move(1, 1);

    // The keys: one Tab stop; Down and Up walk the rows, Left goes to the stem and Right back to the word and on to the lemma.
    assert.equal(await tabStops(picture(lemmas)), 1);
    await picture(lemmas).focus();
    const pressed = async (key: string): Promise<string> => (await page.keyboard.press(key), read(lemmas));
    assert.equal(await pressed("ArrowDown"), ofLeft);
    assert.equal(await pressed("ArrowLeft"), ofStem);
    assert.equal(await pressed("ArrowRight"), ofLeft);
    assert.ok((await pressed("ArrowRight")).startsWith(`The lemma “${want[0].lemma}”: `), await read(lemmas));
    assert.ok((await pressed("End")).startsWith(`“${want[want.length - 1].written}”, `), await read(lemmas));
    assert.ok((await pressed("ArrowUp")).startsWith(`“${want[want.length - 2].written}”, `), await read(lemmas));
    assert.equal(await pressed("Home"), ofLeft);
    assert.equal(await pressed("Escape"), idle);

    await walkTable(page, tableBox(lemmas), rowsOf(lemmas), reading(lemmas), "lemmas");
    await oneTableStop(page, tableBox(lemmas), "lemmas");
  });
});

test("a text with too many words and one with nothing but stopwords are refused in words", async () => {
  await lesson(DESK, async (_page, lemmas) => {
    await boxes(lemmas).fill("train ".repeat(25));
    await press(lemmas);
    assert.match((await status(lemmas).textContent()) ?? "", /the text has 25 words that are not stopwords, and this block draws at most 24/);
    await boxes(lemmas).fill("to be or not to be");
    await press(lemmas);
    assert.match((await status(lemmas).textContent()) ?? "", /every word of the text is a stopword, so there is nothing to draw/);
    await boxes(lemmas).fill("?!");
    await press(lemmas);
    assert.match((await status(lemmas).textContent()) ?? "", /the text has no words, so there is nothing to draw/);
    await boxes(lemmas).fill("train ".repeat(24));
    await run(lemmas);
    assert.equal(await picture(lemmas).locator(".lm-word").count(), 24);
  });
});
