// How the figure of the lesson "Tokens, sentences and subwords" behaves,
// on the real models the lesson names: a stack of each test's own serves
// potion-base-8M and potion-multilingual-128M from the folder
// TURBO_E2E_LESSON_BUNDLES names (the runner's tiny models are not the
// lesson's, so its blocks are off there, see learn-tokens.test.ts). Run
// and the scroll to the answer, reduced motion, the frames of the three
// samples (the paragraph, the Japanese sentences on each model), a row
// drawn in, the counts, the picture's geometry at two widths, the keys and the
// pointer, the close-up, the texts at the edges and a phone's width. The
// lesson's numbers are held in learn-tokens-numbers.test.ts. Without the
// folder these tests are skipped.

import assert from "node:assert/strict";
import { test } from "node:test";
import { fromBinary } from "@bufbuild/protobuf";
import type { Locator, Page } from "playwright";
import { AnalyzePipelineRequestSchema } from "../src/gen/turbo_analysis_pb.js";
import {
  boxes,
  calls,
  clockButton,
  counter,
  firstScreen,
  frameCount,
  message,
  narration,
  narrations,
  notePresses,
  oneTableStop,
  outsideBlocks,
  pick,
  pictureLeft,
  press,
  restingPointer,
  run,
  scrolled,
  scrubber,
  seek,
  status,
  tabStops,
  ticked,
  walkTable,
  widths,
} from "./lesson-page.js";
import {
  charsOf,
  closeUp,
  counts,
  cutBy,
  drawn,
  JAPANESE,
  key,
  listedPieces,
  looseAndUnread,
  METHOD,
  MODEL,
  MULTI,
  NO_PIECE,
  piecesIn,
  note,
  noteOf,
  onLesson,
  PARAGRAPH,
  picture,
  reads,
  rowsOn,
  sentenceTable,
  settled,
  STEPS,
  walkWords,
  wordOf,
  wordRows,
  wordTable,
  wrongIn,
  type Blocks,
  type CloseTile,
  type Cut,
} from "./tokens-page.js";

// A folder of the real bundles the lessons name, each under its model's name.
const BUNDLES = process.env.TURBO_E2E_LESSON_BUNDLES ?? "";
const DEVICE = process.env.TURBO_E2E_DEVICE ?? "0";
const SHOTS = process.env.TURBO_E2E_SHOTS ?? "";
const MODELS = [
  `bundle=${BUNDLES}/potion-base-8M,device=${DEVICE},sessions=2`,
  `bundle=${BUNDLES}/potion-multilingual-128M,device=${DEVICE},sessions=2`,
];

/** The three samples: A, the paragraph on its own model; B, the Japanese sentences on theirs; C, the same switched to potion-base-8M. */
type Sample = "A" | "B" | "C";
const SAMPLES: Sample[] = ["A", "B", "C"];
const TEXT: Record<Sample, string> = { A: PARAGRAPH, B: JAPANESE, C: JAPANESE };
const MODEL_OF: Record<Sample, string> = { A: MODEL, B: MULTI, C: MODEL };
const NAME: Record<Sample, string> = {
  A: "the paragraph on potion-base-8M",
  B: "the Japanese sentences on potion-multilingual-128M",
  C: "the Japanese sentences on potion-base-8M",
};

/** The block of a sample, set to its model. */
async function blockOf(blocks: Blocks, s: Sample): Promise<Locator> {
  if (s === "A") return blocks.english;
  await pick(blocks.japanese, MODEL_OF[s]);
  return blocks.japanese;
}

/**
 * The frames of each sample (viz/tokenstory.ts), each as what its
 * narration says and the rows it shows. A has full stops that end no
 * sentence and a word with a comma; B and C have neither, B has a
 * subword over two words and C words with no subword.
 */
const S = ["sentences"];
const SW = ["sentences", "words"];
const SWP = ["sentences", "words", "pieces"];
const FRAMES: Record<Sample, [RegExp, string[]][]> = {
  A: [
    [
      /^This is the text you sent: \d+ characters\. The server split it three ways\.$/,
      [],
    ],
    [
      /^Sentences: \d+\. The text has \d+ punctuation marks that can end a sentence, and \d+ of them do\.$/,
      S,
    ],
    [/^\d+ of them end no sentence: the ones after /, S],
    [/^Words: \d+\. They cover \d+ of the \d+ characters: /, SW],
    [
      /^"eighty-day" has no space in it and is 2 words\. "20,000" has a comma in it and is 1 word\.$/,
      SW,
    ],
    [/^Subwords: \d+, from the tokenizer of potion-base-8M\. /, SWP],
    [/^"Passepartout" is 1 word and 4 subwords: /, SWP],
    [/^\d+ subwords are in no word, the first of them /, SWP],
    [/^One text, split three ways: /, SWP],
  ],
  B: [
    [/^This is the text you sent: \d+ characters\./, []],
    [
      /^Sentences: 2\. The text has 2 punctuation marks that can end a sentence, and each of them does\.$/,
      S,
    ],
    [
      /^Words: \d+\. They cover \d+ of the \d+ characters: punctuation is left out\.$/,
      SW,
    ],
    [
      /^The text puts no space between its words, and the server still finds \d+\.$/,
      SW,
    ],
    [
      /^Subwords: \d+, from the tokenizer of potion-multilingual-128M\. /,
      SWP,
    ],
    [/^"パスパルトゥー" is 1 word and 6 subwords: /, SWP],
    [
      /^\d+ subwords are in no word, the first of them the "。" after "た"\. /,
      SWP,
    ],
    [/^A subword can be longer than a word: /, SWP],
    [/^One text, split three ways: /, SWP],
  ],
  C: [
    [/^This is the text you sent: \d+ characters\./, []],
    [/^Sentences: 2\. /, S],
    [/^Words: \d+\. /, SW],
    [/^The text puts no space between its words, /, SW],
    [/^Subwords: \d+, from the tokenizer of potion-base-8M\. /, SWP],
    [
      /^No word here is split into more than one subword: \d+ of the \d+ words are 1 subword each\.$/,
      SWP,
    ],
    [/^\d+ subwords are in no word, /, SWP],
    [
      /^There are \d+ words that no subword covers, starting with "フォッグ"\. They never reach the model\.$/,
      SWP,
    ],
    [/^One text, split three ways: /, SWP],
  ],
};

/** The narration is a status, never empty, and never the same in two frames running. */
function varied(said: string[]): void {
  said.forEach((s, n) =>
    assert.notEqual(s, "", `frame ${n + 1} has no narration`),
  );
  for (let n = 1; n < said.length; n++)
    assert.notEqual(
      said[n],
      said[n - 1],
      `frames ${n} and ${n + 1} say the same`,
    );
}

/** The counts the note states, as the three counts above the picture show them for the rows `on`. */
function countsFor(
  n: ReturnType<typeof noteOf>,
  on: string[],
): [number, number, number] {
  return [
    on.includes("sentences") ? n.sentences : 0,
    on.includes("words") ? n.words : 0,
    on.includes("pieces") ? n.pieces : 0,
  ];
}

/**
 * Every row that is drawn now is whole: each of its bars inside the
 * part of the row its cut has passed, no band of the uncut row and no
 * blade left, and as many bars as the note counts (at 1280 px each word
 * and subword of the samples fits on one line, and a sentence has its
 * number once, where it starts).
 */
async function whole(
  block: Locator,
  n: ReturnType<typeof noteOf>,
): Promise<string[]> {
  return picture(block).evaluate(
    (svg, want) => {
      const out: string[] = [];
      for (const key of ["sentences", "words", "pieces"]) {
        const rows = [...svg.querySelectorAll(`g.tk-row.tk-${key}`)];
        if (!rows.some((r) => r.classList.contains("on"))) continue;
        let marks = 0;
        for (const r of rows) {
          const g = r.querySelector("g.tk-marks") as SVGGElement | null;
          const id =
            /url\(#([^)]+)\)/.exec(g?.getAttribute("clip-path") ?? "")?.[1] ??
            "";
          const keep = document.getElementById(id)?.querySelector("rect");
          const reach = keep
            ? Number(keep.getAttribute("x")) +
              Number(keep.getAttribute("width"))
            : -1;
          for (const m of g ? [...g.children] : []) {
            const b = (m as SVGGraphicsElement).getBBox();
            if (b.x + b.width > reach + 0.5)
              out.push(
                `a mark of the ${key} row ends at ${b.x + b.width}, past its cut at ${reach}`,
              );
          }
          if (r.querySelector(".tk-whole.on"))
            out.push(`the ${key} row still shows its uncut band`);
          if (r.querySelector(".tk-blade.on"))
            out.push(`the ${key} row still shows its blade`);
          marks +=
            key === "sentences"
              ? r.querySelectorAll("text.tk-num").length
              : r.querySelectorAll(key === "words" ? ".tk-band" : ".tk-tile")
                  .length;
        }
        const count = want[key as "sentences" | "words" | "pieces"];
        if (marks !== count)
          out.push(
            `the ${key} row has ${marks} marks, and the note counts ${count}`,
          );
      }
      return out;
    },
    { sentences: n.sentences, words: n.words, pieces: n.pieces },
  );
}

/** Waits until every row drawn is whole (its cut of 900 ms has run), for up to 5 s; gives what is still wrong then. */
async function wholeSoon(
  block: Locator,
  n: ReturnType<typeof noteOf>,
): Promise<string[]> {
  let wrong = await whole(block, n);
  for (let i = 0; i < 50 && wrong.length; i++) {
    await block.page().waitForTimeout(100);
    wrong = await whole(block, n);
  }
  return wrong;
}

// ---------------------------------------------------------------------
// Run, the scroll to the answer, reduced motion, the first screen.

for (const reducedMotion of ["no-preference", "reduce"] as const) {
  for (const which of ["english", "japanese"] as const) {
    test(
      `Run on the ${which === "english" ? "paragraph" : "Japanese"} block answers and brings the answer into view, never past its first line, with its clock in view (${reducedMotion === "reduce" ? "reduced motion" : "with motion"})`,
      { skip: !BUNDLES },
      async () => {
        await onLesson(
          MODELS,
          { width: 1280, height: 800, reducedMotion },
          async (page, blocks) => {
            const block = blocks[which];
            await run(block);
            assert.match(
              (await status(block).textContent()) ?? "",
              /^Answered in /,
            );
            await scrolled(page);
            const answer = await block.locator(".turbo-answer").boundingBox();
            if (!answer) throw new Error("the answer has no box");
            const high = await page.evaluate(() => window.innerHeight);
            assert.ok(
              answer.y >= 0,
              `the answer's top is ${answer.y} px, above the screen`,
            );
            assert.ok(
              answer.y + answer.height <= high || answer.y <= 40,
              `the answer runs from ${answer.y} to ${answer.y + answer.height} px in a window ${high} px high`,
            );
            const clock = await block
              .locator(".turbo-answer .turbo-clock")
              .boundingBox();
            if (!clock) throw new Error("the clock has no box");
            assert.ok(
              clock.y >= 0 && clock.y + clock.height <= high,
              `the clock runs from ${clock.y} to ${clock.y + clock.height} px in a window ${high} px high`,
            );
            if (reducedMotion === "reduce") {
              const frames = await frameCount(block);
              assert.equal(
                await counter(block).textContent(),
                `Frame ${frames} of ${frames}`,
                "with reduced motion the figure opens on its last frame",
              );
              assert.equal(await clockButton(block, "play").isVisible(), false);
              assert.equal(
                await scrubber(block).inputValue(),
                String(frames - 1),
              );
              assert.deepEqual(
                await rowsOn(block),
                SWP,
                "all three rows are drawn",
              );
              const n = noteOf(await note(block));
              assert.deepEqual(await counts(block), [
                n.sentences,
                n.words,
                n.pieces,
              ]);
              assert.deepEqual(await whole(block, n), []);
            } else
              assert.equal(
                await clockButton(block, "play").textContent(),
                "Pause",
                "with motion it plays after Run",
              );
          },
        );
      },
    );
  }
}

for (const [width, height] of [[1280, 800], [390, 844]]) {
  test(
    `the first Run button is on the first screen at ${width} by ${height}, and each block's box holds the lesson's text`,
    { skip: !BUNDLES },
    async () => {
      await onLesson(
        MODELS,
        { width, height },
        async (page, { english, japanese }) => {
          for (const [block, text] of [
            [english, PARAGRAPH],
            [japanese, JAPANESE],
          ] as [Locator, string][]) {
            assert.equal(await block.getAttribute("data-turbo-live"), "on");
            assert.equal(await boxes(block).count(), 1);
            assert.equal(await boxes(block).inputValue(), text);
          }
          const at = await firstScreen(page, english);
          assert.equal(at.scrollY, 0);
          assert.ok(
            at.top >= 0 && at.bottom + at.room <= at.high,
            `the first Run button runs from ${at.top} to ${at.bottom} px, with ${at.room} px for the devices' line, in a window ${at.high} px high`,
          );
        },
      );
    },
  );
}

// ---------------------------------------------------------------------
// The frames.

for (const s of SAMPLES) {
  test(
    `the frames of ${NAME[s]}: ${FRAMES[s].length} of them, each narration a status that says what its frame shows, its rows and counts with it`,
    { skip: !BUNDLES },
    async () => {
      await onLesson(
        MODELS,
        { width: 1280, height: 900, reducedMotion: "reduce" },
        async (_page, blocks) => {
          const block = await blockOf(blocks, s);
          await run(block);
          const n = noteOf(await note(block));
          assert.equal(n.model, MODEL_OF[s]);
          assert.equal(await frameCount(block), FRAMES[s].length);
          assert.equal(await narration(block).getAttribute("role"), "status");
          const said = await narrations(block);
          varied(said);
          for (const [k, [says, on]] of FRAMES[s].entries()) {
            assert.match(said[k], says, `frame ${k + 1}`);
            await seek(block, k);
            assert.deepEqual(
              await rowsOn(block),
              on,
              `the rows of frame ${k + 1}`,
            );
            assert.deepEqual(
              await counts(block),
              countsFor(n, on),
              `the counts of frame ${k + 1}`,
            );
          }
          // The last frame names the three counts the note states.
          assert.equal(
            said[said.length - 1],
            `One text, split three ways: ${n.sentences} sentences, ${n.words} words and ${n.pieces} subwords. A token the model drops can still count toward its limit.`,
          );
        },
      );
    },
  );
}

test(
  "the paragraph's figure plays by itself, and Pause, Step, Back and the scrubber move it a frame at a time",
  { skip: !BUNDLES },
  async () => {
    await onLesson(
      MODELS,
      { width: 1280, height: 900 },
      async (page, { english }) => {
        await run(english);
        const frames = await frameCount(english);
        const play = clockButton(english, "play");
        assert.equal(await play.textContent(), "Pause", "it plays after Run");
        assert.equal(
          await counter(english).textContent(),
          `Frame 1 of ${frames}`,
        );
        assert.equal(
          await ticked(english, `Frame 1 of ${frames}`, 20000),
          `Frame 2 of ${frames}`,
        );
        await play.click();
        assert.equal(await play.textContent(), "Play");
        const paused = (await counter(english).textContent()) ?? "";
        await page.waitForTimeout(4000);
        assert.equal(
          await counter(english).textContent(),
          paused,
          "paused, the clock stays",
        );
        await seek(english, 2);
        await clockButton(english, "step").click();
        assert.equal(
          await counter(english).textContent(),
          `Frame 4 of ${frames}`,
        );
        await clockButton(english, "back").click();
        await clockButton(english, "back").click();
        assert.equal(
          await counter(english).textContent(),
          `Frame 2 of ${frames}`,
        );
        await seek(english, 0);
        assert.equal(await clockButton(english, "back").isDisabled(), true);
        await seek(english, frames - 1);
        assert.equal(await clockButton(english, "step").isDisabled(), true);
        // Play on the last frame starts the story over.
        await play.click();
        assert.equal(
          await counter(english).textContent(),
          `Frame 1 of ${frames}`,
        );
      },
    );
  },
);

for (const s of SAMPLES) {
  test(
    `with motion, each row of ${NAME[s]} that is drawn in ends whole, with every bar the note counts`,
    { skip: !BUNDLES },
    async () => {
      await onLesson(
        MODELS,
        { width: 1280, height: 900 },
        async (page, blocks) => {
          const block = await blockOf(blocks, s);
          await run(block);
          const n = noteOf(await note(block));
          const frames = await frameCount(block);
          // The first cut, as the clock plays it.
          assert.equal(
            await ticked(block, `Frame 1 of ${frames}`, 20000),
            `Frame 2 of ${frames}`,
          );
          assert.deepEqual(await rowsOn(block), S);
          assert.deepEqual(
            await wholeSoon(block, n),
            [],
            "the sentences row after its cut",
          );
          assert.deepEqual(await counts(block), countsFor(n, S));
          await clockButton(block, "play").click();
          // The rest, a Step at a time: each Step plays the frame's move.
          for (let k = 2; k < frames; k++) {
            await clockButton(block, "step").click();
            assert.equal(
              await counter(block).textContent(),
              `Frame ${k + 1} of ${frames}`,
            );
            const on = await rowsOn(block);
            assert.deepEqual(on, FRAMES[s][k][1], `the rows of frame ${k + 1}`);
            assert.deepEqual(await wholeSoon(block, n), [], `frame ${k + 1}`);
            assert.deepEqual(
              await counts(block),
              countsFor(n, on),
              `the counts after frame ${k + 1}`,
            );
          }
        },
      );
    },
  );
}

// ---------------------------------------------------------------------
// The counts and the picture's geometry.

for (const s of SAMPLES) {
  test(
    `the counts above the picture of ${NAME[s]} are the note's, the tables' and the server's`,
    { skip: !BUNDLES },
    async () => {
      await onLesson(
        MODELS,
        { width: 1280, height: 900, reducedMotion: "reduce" },
        async (_page, blocks, _errors, stack) => {
          const block = await blockOf(blocks, s);
          await run(block);
          const n = noteOf(await note(block));
          assert.deepEqual(await counts(block), [
            n.sentences,
            n.words,
            n.pieces,
          ]);
          const sentences = await sentenceTable(block);
          assert.deepEqual(sentences[sentences.length - 1], [
            "all",
            String(n.bytes),
            String(n.words),
            String(n.pieces),
          ]);
          assert.equal(sentences.length - 1, n.sentences);
          assert.equal((await wordTable(block)).length, n.words);
          const cut = await cutBy(stack, MODEL_OF[s], TEXT[s]);
          assert.deepEqual(
            [
              cut.sentences.length,
              cut.words.length,
              cut.pieces.length,
              new TextEncoder().encode(cut.text).length,
            ],
            [n.sentences, n.words, n.pieces, n.bytes],
          );
        },
      );
    },
  );
}

for (const width of [1100, 390]) {
  for (const s of SAMPLES) {
    test(
      `at ${width} px every band of ${NAME[s]} is under its word's characters, every tile under its subword's, no two of one lane overlap, and nothing leaves the picture`,
      { skip: !BUNDLES },
      async () => {
        await onLesson(
          MODELS,
          { width, height: 900, reducedMotion: "reduce" },
          async (_page, blocks, _errors, stack) => {
            const block = await blockOf(blocks, s);
            await run(block);
            const cut = await cutBy(stack, MODEL_OF[s], TEXT[s]);
            const d = await drawn(block);
            assert.ok(
              d.bands.length >= cut.words.length &&
                d.tiles.length >= cut.pieces.length,
              `${d.bands.length} bands and ${d.tiles.length} tiles`,
            );
            assert.deepEqual(wrongIn(d, cut), []);
            if (SHOTS)
              await block.screenshot({
                path: `${SHOTS}/learn-tokens-${s}-${width}.png`,
              });
          },
        );
      },
    );
  }
}

// ---------------------------------------------------------------------
// The keys, the pointer and the close-up.

const textOf = (cut: Cut, p: { start: number; end: number }): string =>
  new TextDecoder().decode(
    new TextEncoder().encode(cut.text).subarray(p.start, p.end),
  );

/** What the reading line and the close-up of word `k` must say, from the words table's row and the server's cut. */
function readingHolds(
  line: string,
  tiles: CloseTile[],
  row: string[],
  k: number,
  n: number,
  cut: Cut,
): void {
  const w = wordOf(line);
  const [a, b] = row[2].split("..").map(Number);
  assert.deepEqual(
    [
      w.text,
      w.k,
      w.of,
      w.sentence === null ? "-" : String(w.sentence),
      w.start,
      w.end,
    ],
    [row[3], k + 1, n, row[1], a, b],
    `the reading of word ${k + 1}: ${line}`,
  );
  // Each subword the table lists with the word is named in the reading: in it with its id, or beside it as "subword <id>".
  for (const [text, id] of listedPieces(row[4]))
    assert.ok(
      w.rest.includes(`"${text}" ${id}`) ||
        w.rest.includes(`subword ${id}`) ||
        w.rest.includes(`subwords ${id}`),
      `word ${k + 1}'s reading names "${text}" ${id}: ${line}`,
    );
  // The close-up: the subwords in the word, in order, then those in no word the server lists with it.
  const { loose, unread } = looseAndUnread(cut);
  const span = cut.words[k];
  const inWord = cut.pieces.filter(
    (p) => p.start < span.end && span.start < p.end,
  );
  const listed = loose
    .filter((p) => cut.pieces[p].word === k)
    .map((p) => cut.pieces[p]);
  // "none" in the table only for a word no subword touches.
  assert.equal(
    row[4] === "none",
    unread.includes(k),
    `word ${k + 1}'s subwords cell: ${row[4]}`,
  );
  if (unread.includes(k)) {
    assert.ok(w.rest.startsWith(NO_PIECE), `word ${k + 1}: ${line}`);
    assert.deepEqual(
      tiles.map((t) => [t.text, t.id]),
      [[row[3], null]],
      `the close-up of word ${k + 1}, which has no subword`,
    );
  } else
    assert.deepEqual(
      tiles.map((t) => [t.text, t.id, t.listed]),
      [
        ...inWord.map((p) => [textOf(cut, p), p.id, false]),
        ...listed.map((p) => [textOf(cut, p), p.id, true]),
      ],
      `the close-up of word ${k + 1}`,
    );
}

for (const s of SAMPLES) {
  test(
    `the picture of ${NAME[s]} is one Tab stop whose keys walk the words, each reading true of its word against the table, with its subwords and ids in the close-up`,
    { skip: !BUNDLES },
    async () => {
      await onLesson(
        MODELS,
        { width: 1280, height: 900, reducedMotion: "reduce" },
        async (page, blocks, _errors, stack) => {
          const block = await blockOf(blocks, s);
          await run(block);
          await page.mouse.move(1, 1);
          const wrap = block.locator(".tk-wrap");
          assert.equal(
            await tabStops(wrap),
            1,
            "the picture's frame holds one Tab stop",
          );
          await picture(block).focus();
          await page.keyboard.press("Tab");
          assert.equal(
            await wrap.evaluate((w) => w.contains(document.activeElement)),
            false,
            "Tab leaves the picture",
          );
          await page.keyboard.press("Shift+Tab");
          assert.equal(
            await picture(block).evaluate((p) => document.activeElement === p),
            true,
            "Shift+Tab comes back to it",
          );
          const before = (await reads(block).textContent()) ?? "";
          const table = await wordTable(block);
          const cut = await cutBy(stack, MODEL_OF[s], TEXT[s]);
          const walked = await walkWords(block);
          assert.equal(walked.length, table.length);
          walked.forEach((w, k) =>
            readingHolds(w.line, w.tiles, table[k], k, table.length, cut),
          );
          for (let k = 1; k < walked.length; k++)
            assert.notEqual(
              walked[k].line,
              walked[k - 1].line,
              `words ${k} and ${k + 1} read the same`,
            );
          // The right arrow key stops at the last word; End, Left and Home; the table's row of the word is lit.
          assert.equal(
            await key(block, "ArrowRight"),
            walked[walked.length - 1].line,
          );
          assert.equal(await key(block, "Home"), walked[0].line);
          assert.equal(
            await key(block, "ArrowLeft"),
            walked[0].line,
            "the left arrow key stops at the first word",
          );
          assert.equal(await key(block, "End"), walked[walked.length - 1].line);
          assert.equal(
            await key(block, "ArrowLeft"),
            walked[walked.length - 2].line,
          );
          assert.match(
            (await wordRows(block)
              .nth(walked.length - 2)
              .getAttribute("class")) ?? "",
            /(^| )lit( |$)/,
          );
          // Escape lets the word go: the line reads the frame's own word again.
          assert.equal(await key(block, "Escape"), before);
        },
      );
    },
  );
}

for (const s of ["A", "B"] as Sample[]) {
  test(
    `pointing at each word of ${NAME[s]}, at its band and at its table row reads what the keys read`,
    { skip: !BUNDLES },
    async () => {
      await onLesson(
        MODELS,
        { width: 1280, height: 900, reducedMotion: "reduce" },
        async (page, blocks, _errors, stack) => {
          const block = await blockOf(blocks, s);
          await run(block);
          const walked = await walkWords(block);
          await page.keyboard.press("Escape");
          const cut = await cutBy(stack, MODEL_OF[s], TEXT[s]);
          // The boxes are read where the picture is now; pointing at a table row may scroll the page, so the rows come last.
          await picture(block).scrollIntoViewIfNeeded();
          await scrolled(page);
          const d = await drawn(block);
          // Each word's first character, by its place among the characters drawn, and the band under it.
          const chars = charsOf(cut.text);
          const drawnAt = chars.flatMap((c, i) =>
            /\s/u.test(c.ch) ? [] : [i],
          );
          const firstChar = (k: number): number =>
            drawnAt.findIndex((i) => chars[i].byte >= cut.words[k].start);
          const misread: string[] = [];
          const at = async (x: number, y: number): Promise<string> => {
            await page.mouse.move(1, 1);
            await page.mouse.move(x, y);
            return (await reads(block).textContent()) ?? "";
          };
          for (let k = 0; k < cut.words.length; k++) {
            const c = d.chars[firstChar(k)];
            const mid = (c.x0 + c.x1) / 2;
            const byChar = await at(mid, (c.y0 + c.y1) / 2);
            if (byChar !== walked[k].line)
              misread.push(
                `word ${k + 1}'s first character reads ${byChar.slice(0, 50)}`,
              );
            const below = d.bands
              .filter((b) => b.y0 >= c.y1 - 0.5 && mid >= b.x0 && mid <= b.x1)
              .sort((p, q) => p.y0 - q.y0);
            if (!below.length)
              misread.push(
                `word ${k + 1} has no band under its first character`,
              );
            else {
              const byBand = await at(
                (below[0].x0 + below[0].x1) / 2,
                (below[0].y0 + below[0].y1) / 2,
              );
              if (byBand !== walked[k].line)
                misread.push(
                  `word ${k + 1}'s band reads ${byBand.slice(0, 50)}`,
                );
            }
          }
          for (let k = 0; k < cut.words.length; k++) {
            await page.mouse.move(1, 1);
            await wordRows(block).nth(k).hover();
            const byRow = (await reads(block).textContent()) ?? "";
            if (byRow !== walked[k].line)
              misread.push(
                `word ${k + 1}'s table row reads ${byRow.slice(0, 50)}`,
              );
            if (
              !((await wordRows(block).nth(k).getAttribute("class")) ?? "")
                .split(" ")
                .includes("lit")
            )
              misread.push(
                `word ${k + 1}'s table row is not lit while pointed at`,
              );
          }
          assert.deepEqual(misread, []);
        },
      );
    },
  );
}

/** The words table's scroll box, which is the table's one Tab stop. */
const wordsBox = (block: Locator): Locator =>
  block.locator(
    ".vt-tables div.turbo-scroll:has(> table.tk-table:has(thead th:first-child:text-is('word')))",
  );
const sentencesBox = (block: Locator): Locator =>
  block.locator(
    ".vt-tables div.turbo-scroll:has(> table.tk-table:has(thead th:first-child:text-is('sentence')))",
  );

test(
  "the words table is one Tab stop whose arrow keys, Home and End light the word walked to and read it as pointing at its row does, and Escape gives back the frame's own word",
  { skip: !BUNDLES },
  async () => {
    await onLesson(
      MODELS,
      { width: 1280, height: 900, reducedMotion: "reduce" },
      async (page, { english }) => {
        await run(english);
        const box = wordsBox(english);
        assert.equal(
          await box.getAttribute("aria-label"),
          "Each word, with its subwords and their ids",
        );
        await oneTableStop(page, box, "words");
        await walkTable(page, box, wordRows(english), reads(english), "words");
        await pictureLeft(page, english.locator("svg.tk-rows").first(), box, wordRows(english), reads(english), "words");
        // The words read as the picture's keys read them: Home on the table is the first word.
        await box.focus();
        await page.keyboard.press("Home");
        assert.match(
          (await reads(english).textContent()) ?? "",
          /^"Mr" is word 1 of \d+,/,
        );
        await page.keyboard.press("Escape");
        // The sentence table points at nothing: its rows are never lit and the keys on it read nothing.
        const before = (await reads(english).textContent()) ?? "";
        await sentencesBox(english).focus();
        await page.keyboard.press("ArrowDown");
        assert.equal(await reads(english).textContent(), before);
        assert.equal(
          await sentencesBox(english).locator("tr.lit").count(),
          0,
        );
      },
    );
  },
);

test(
  "with the pointer left where Run was clicked, ArrowDown on the words table reads the first word, not the row the page scrolls under the pointer, and a real move onto a row reads that row",
  { skip: !BUNDLES },
  async () => {
    await onLesson(
      MODELS,
      { width: 1280, height: 900, reducedMotion: "reduce" },
      async (page, { english }) => {
        await notePresses(page);
        await run(english);
        const under = await restingPointer(
          page,
          wordsBox(english),
          wordRows(english),
          reads(english),
          "words",
        );
        // The case is met: after the key the page has scrolled a later word's row under the resting pointer.
        assert.ok(
          under > 0,
          `the row under the resting pointer after the key is ${under + 1}`,
        );
      },
    );
  },
);

// ---------------------------------------------------------------------
// The texts at the edges.

test(
  "an empty box turns Run off and says why, and the lesson's own text turns it on again",
  { skip: !BUNDLES },
  async () => {
    await onLesson(
      MODELS,
      { width: 1280, height: 900 },
      async (_page, { english, japanese }) => {
        for (const [block, text] of [
          [english, PARAGRAPH],
          [japanese, JAPANESE],
        ] as [Locator, string][]) {
          await boxes(block).fill("");
          assert.equal(
            await block.locator("button.turbo-run").isDisabled(),
            true,
          );
          assert.equal(
            await status(block).textContent(),
            "Write at least one line to run.",
          );
          await boxes(block).fill("  \n   ");
          assert.equal(
            await block.locator("button.turbo-run").isDisabled(),
            true,
            "a box of spaces is empty",
          );
          await block.locator("button.turbo-reset").click();
          assert.equal(await boxes(block).inputValue(), text);
          assert.equal(
            await block.locator("button.turbo-run").isDisabled(),
            false,
          );
        }
      },
    );
  },
);

/** Runs a block on `text` and gives the note's numbers and the narrations, which must vary. */
async function runOn(
  block: Locator,
  text: string,
): Promise<{ n: ReturnType<typeof noteOf>; said: string[] }> {
  await boxes(block).fill(text);
  await run(block);
  const n = noteOf(await note(block));
  const said = await narrations(block);
  varied(said);
  return { n, said };
}

test(
  "one word: the figure plays, the words table has one row, and the keys read that word",
  { skip: !BUNDLES },
  async () => {
    await onLesson(
      MODELS,
      { width: 1280, height: 900, reducedMotion: "reduce" },
      async (_page, { english }) => {
        const { n, said } = await runOn(english, "Passepartout");
        assert.deepEqual([n.words, n.pieces, n.bytes], [1, 4, 12]);
        assert.ok(
          said.includes("Words: 1. It covers every character of the text."),
          said.join("\n"),
        );
        assert.ok(
          said.includes(
            '"Passepartout" is 1 word and 4 subwords: "Pass", "ep", "art" and "out".',
          ),
          said.join("\n"),
        );
        assert.equal((await wordTable(english)).length, 1);
        await picture(english).focus();
        assert.match(
          await key(english, "End"),
          /^"Passepartout" is word 1 of 1, in sentence 1, at bytes 0 to 12\. It is 4 subwords: /,
        );
        assert.equal(
          await key(english, "ArrowRight"),
          await key(english, "Home"),
        );
      },
    );
  },
);

test(
  "a text with no word: no words table, a narration that says so, and keys that read nothing",
  { skip: !BUNDLES },
  async () => {
    await onLesson(
      MODELS,
      { width: 1280, height: 900, reducedMotion: "reduce" },
      async (page, { english }) => {
        const { n, said } = await runOn(english, "£ . ! ?");
        assert.equal(n.words, 0);
        assert.ok(
          said.includes("The server found no word in this text."),
          said.join("\n"),
        );
        assert.equal(
          await english.locator(".vt-tables table").count(),
          1,
          "the table of sentences only",
        );
        assert.equal(await wordRows(english).count(), 0);
        assert.equal((await reads(english).textContent()) ?? "", "");
        await picture(english).focus();
        for (const k of ["Home", "ArrowRight", "End", "Escape"])
          assert.equal(await key(english, k), "", `the key ${k}`);
        const [wide, inner] = await widths(page);
        assert.ok(wide <= inner);
      },
    );
  },
);

test(
  "two lines: the box sends them joined by a line break, and the picture starts the second on a line of its own",
  { skip: !BUNDLES },
  async () => {
    await onLesson(
      MODELS,
      { width: 1280, height: 900, reducedMotion: "reduce" },
      async (page, { english }, _errors, stack) => {
        const text = "Mr. Fogg left London.\nHe came back.";
        const sent = calls(page, METHOD);
        const { n } = await runOn(english, text);
        assert.equal(sent.count(), 1);
        const request = fromBinary(
          AnalyzePipelineRequestSchema,
          message(sent.bodies[0], true),
        );
        assert.deepEqual(
          [request.text, request.steps, request.model],
          [text, STEPS, MODEL],
        );
        assert.deepEqual([n.sentences, n.words], [2, 7]);
        const d = await drawn(english);
        const drawnAt = charsOf(text).flatMap((c, i) =>
          /\s/u.test(c.ch) ? [] : [i],
        );
        const [dot, he] = [
          drawnAt.indexOf(text.indexOf("London.") + 6),
          drawnAt.indexOf(text.indexOf("He")),
        ];
        assert.ok(
          d.chars[he].y0 > d.chars[dot].y1,
          "the second line starts below the first",
        );
        assert.ok(
          Math.abs(d.chars[he].x0 - d.chars[0].x0) <= 0.5,
          "at the left edge, where the first does",
        );
        assert.deepEqual(wrongIn(d, await cutBy(stack, MODEL, text)), []);
      },
    );
  },
);

// ---------------------------------------------------------------------
// The tables at a desktop's width.

test(
  "at 1280 px no table is wider than its box: a long list of subwords goes on in a new line, and a subword stays beside its id",
  { skip: !BUNDLES },
  async () => {
    await onLesson(
      MODELS,
      { width: 1280, height: 900, reducedMotion: "reduce" },
      async (page: Page, { english, japanese }) => {
        await run(english);
        await press(japanese);
        await japanese.locator(".turbo-clock").waitFor();
        await settled(page);
        let longest = 0;
        for (const table of await page.locator("table.tk-table").all()) {
          const fit = await table.evaluate((t) => {
            const box = t.closest(".turbo-scroll") as HTMLElement;
            const cells = [...t.querySelectorAll("td.tk-list")];
            return {
              name: box.getAttribute("aria-label"),
              over: box.scrollWidth - box.clientWidth,
              split: cells.flatMap((c) => [...c.children].filter((s) => new Set([...s.getClientRects()].map((r) => Math.round(r.top))).size !== 1).map((s) => s.textContent)),
              lines: cells.map((c) => new Set([...c.children].map((s) => Math.round(s.getBoundingClientRect().top))).size),
            };
          });
          assert.ok(fit.over <= 0, `${fit.name}: ${fit.over} px wider than its box`);
          assert.deepEqual(fit.split, [], `${fit.name}: a subword and its id on two lines`);
          longest = Math.max(longest, ...fit.lines);
        }
        assert.ok(longest >= 2, "the lesson has a word whose subwords need a second line");
      },
    );
  },
);

// ---------------------------------------------------------------------
// A phone's width.

for (const colorScheme of ["light", "dark"] as const) {
  test(
    `at 390 px the lesson does not scroll sideways after both blocks have run, every control stays in its block, and the tables are readable (${colorScheme})`,
    { skip: !BUNDLES },
    async () => {
      await onLesson(
        MODELS,
        { width: 390, height: 844, colorScheme, reducedMotion: "reduce" },
        async (page: Page, { english, japanese }) => {
          await run(english);
          await press(japanese);
          await japanese.locator(".turbo-clock").waitFor();
          await settled(page);
          const [wide, inner] = await widths(page);
          assert.ok(
            wide <= inner,
            `the page is ${wide} px wide in a window of ${inner} px`,
          );
          assert.deepEqual(await outsideBlocks(page), []);
          // Each table: in its own box, all of it reachable by scrolling that box, in type no smaller than 12 px.
          for (const table of await page.locator("table.tk-table").all()) {
            const fit = await table.evaluate((t) => {
              const box = t.closest(".turbo-scroll") as HTMLElement | null;
              const cell = t.querySelector("td") as HTMLElement | null;
              return {
                boxed: !!box,
                reach: box
                  ? box.scrollWidth >= t.getBoundingClientRect().width - 0.5
                  : false,
                size: cell ? parseFloat(getComputedStyle(cell).fontSize) : 0,
                head: t.querySelector("th")?.textContent ?? "",
              };
            });
            assert.ok(
              fit.boxed && fit.reach,
              `the table headed "${fit.head}" is not all inside its scroll box`,
            );
            assert.ok(
              fit.size >= 12,
              `the table headed "${fit.head}" is set in ${fit.size} px type`,
            );
          }
          // The picture's box stays inside its block, and the legend names the rows where the row names do not fit.
          for (const block of [english, japanese]) {
            const b = await block.locator(".tk-box").boundingBox();
            assert.ok(
              b && b.width <= 390,
              `a picture's box is ${b?.width} px wide`,
            );
            assert.match(
              (await block.locator(".tk-wrap").getAttribute("class")) ?? "",
              /(^| )narrow( |$)/,
            );
            assert.equal(await block.locator(".tk-legend").isVisible(), true);
          }
          if (SHOTS) {
            await english.screenshot({
              path: `${SHOTS}/learn-tokens-phone-${colorScheme}.png`,
            });
            await japanese.screenshot({
              path: `${SHOTS}/learn-tokens-ja-phone-${colorScheme}.png`,
            });
          }
        },
      );
    },
  );
}

for (const colorScheme of ["light", "dark"] as const) {
  test(
    `at 390 by 844, after Run nothing scrolls the page sideways, and the narration, its buttons and the picture follow each other (${colorScheme})`,
    { skip: !BUNDLES },
    async () => {
      await onLesson(
        MODELS,
        { width: 390, height: 844, colorScheme },
        async (page, { english }) => {
          await run(english);
          for (const moment of ["after Run", "after the first cut"]) {
            if (moment === "after the first cut")
              await ticked(
                english,
                `Frame 1 of ${await frameCount(english)}`,
                20000,
              );
            const [wide, inner] = await widths(page);
            assert.ok(
              wide <= inner,
              `${moment}: the page is ${wide} px wide in a window of ${inner} px`,
            );
            assert.equal(
              await page.evaluate(() => scrollX),
              0,
              `${moment}: the page has not scrolled sideways`,
            );
          }
          const at = await narration(english).evaluate((says) => {
            const next = says.nextElementSibling;
            const [a, c, b] = [
              says,
              says.parentElement?.querySelector(":scope > .turbo-clock"),
              next,
            ].map((e) => e?.getBoundingClientRect());
            return {
              next: next?.className ?? "",
              gaps: a && b && c ? [c.top - a.bottom, b.top - c.bottom] : [],
              overlap:
                a && b
                  ? Math.min(a.right, b.right) - Math.max(a.left, b.left)
                  : 0,
            };
          });
          assert.equal(
            at.next,
            "tk-wrap" + (at.next.includes("narrow") ? " narrow" : ""),
            "the picture comes straight after the narration",
          );
          assert.ok(
            at.gaps.length === 2 && at.gaps.every((g) => g >= 0 && g <= 24),
            `the buttons start ${at.gaps[0]} px below the narration, and the picture ${at.gaps[1]} px below them`,
          );
          assert.ok(
            at.overlap > 0,
            "the narration stands over the picture, not beside it",
          );
        },
      );
    },
  );
}

test(
  "a subword that wraps over two lines of the picture is read as one subword: once in the reading line, from both of its halves",
  { skip: !BUNDLES },
  async () => {
    // One word longer than a line at a phone's width, so the picture breaks it, and a subword, where the line is full.
    const text = "Antidisestablishmentarianismfloccinaucinihilipilification";
    await onLesson(
      MODELS,
      { width: 390, height: 844, reducedMotion: "reduce" },
      async (page, { english }, _errors, stack) => {
        const cut = await cutBy(stack, MODEL, text);
        assert.equal(cut.words.length, 1);
        await boxes(english).fill(text);
        await run(english);
        // Find a width at which some subword has characters on two lines.
        let wrapped: {
          piece: number;
          halves: { x0: number; x1: number; y0: number; y1: number }[];
        } | null = null;
        for (let width = 390; width >= 300 && !wrapped; width -= 7) {
          await page.setViewportSize({ width, height: 844 });
          await page.waitForTimeout(300);
          const d = await drawn(english);
          assert.deepEqual(wrongIn(d, cut), [], `at ${width} px`);
          for (const [k, p] of cut.pieces.entries()) {
            const at = charsOf(text).flatMap((c, i) =>
              c.byte >= p.start && c.byte < p.end ? [i] : [],
            );
            const lines = new Set(at.map((i) => Math.round(d.chars[i].y0)));
            if (lines.size < 2) continue;
            // Its halves: the tiles under its first and its last character.
            const half = (i: number) =>
              d.tiles.find(
                (t) =>
                  t.y0 >= d.chars[i].y1 - 0.5 &&
                  (d.chars[i].x0 + d.chars[i].x1) / 2 >= t.x0 &&
                  (d.chars[i].x0 + d.chars[i].x1) / 2 <= t.x1 &&
                  t.y0 - d.chars[i].y1 < 60,
              );
            const halves = [half(at[0]), half(at[at.length - 1])].filter(
              (t) => t !== undefined,
            );
            wrapped = { piece: k, halves };
            break;
          }
        }
        if (!wrapped)
          throw new Error(
            "no width from 390 to 300 px wraps a subword of the long word",
          );
        assert.equal(
          wrapped.halves.length,
          2,
          "the subword is drawn in two halves",
        );
        // Both halves have an open edge where the line ends: no rounded corners, a dashed outline.
        const open = await picture(english)
          .locator("rect.tk-tile.open")
          .evaluateAll((rs) =>
            rs.map((r) => ({
              rx: r.getAttribute("rx"),
              dashed:
                !!r.getAttribute("stroke-dasharray") ||
                getComputedStyle(r).strokeDasharray !== "none",
            })),
          );
        assert.ok(
          open.length >= 2 && open.length % 2 === 0,
          `${open.length} open halves`,
        );
        assert.ok(
          open.every((o) => o.rx === "0" && o.dashed),
          JSON.stringify(open),
        );
        const wrappedText = new TextDecoder().decode(
          new TextEncoder()
            .encode(text)
            .subarray(
              cut.pieces[wrapped.piece].start,
              cut.pieces[wrapped.piece].end,
            ),
        );
        const p = cut.pieces[wrapped.piece];
        const name = `"${new TextDecoder().decode(new TextEncoder().encode(text).subarray(p.start, p.end))}" ${p.id}`;
        const misread: string[] = [];
        for (const h of wrapped.halves) {
          await page.mouse.move(1, 1);
          await page.mouse.move((h.x0 + h.x1) / 2, (h.y0 + h.y1) / 2);
          const line = (await reads(english).textContent()) ?? "";
          const times = line.split(name).length - 1;
          if (times !== 1)
            misread.push(
              `a half reads the subword ${name} ${times} times: ${line}`,
            );
          // The reading names each of the word's subwords once: as many as the server gave.
          const named = [...line.matchAll(/"[^"]+" \d+/g)].length;
          if (named !== cut.pieces.length)
            misread.push(
              `a half's reading names ${named} subwords, and the server gave ${cut.pieces.length}: ${line}`,
            );
          const said = `The two parts of "${wrappedText}" at the end of one line and the start of the next are one subword.`;
          if (!line.includes(said))
            misread.push(`a half's reading does not say: ${said}: ${line}`);
        }
        assert.deepEqual(misread, []);
      },
    );
  },
);

test(
  "a text of more than 1,200 characters, and a paste of 3,000: the picture draws words up to 1,200 characters, says so under it, keeps its height, and the tables hold every word",
  { skip: !BUNDLES },
  async () => {
    await onLesson(
      MODELS,
      { width: 1280, height: 900, reducedMotion: "reduce" },
      async (_page, { english }, _errors, stack) => {
        const heights: number[] = [];
        for (const times of [8, 18]) {
          const text = Array.from({ length: times }, () => PARAGRAPH).join(" ");
          const cut = await cutBy(stack, MODEL, text);
          await boxes(english).fill(text);
          await run(english);
          const capped = (
            (await english.locator("p.tk-capped").textContent()) ?? ""
          ).trim();
          const m =
            /^The picture shows the first ([\d,]+) characters\. The tables below have every sentence and word\.$/.exec(
              capped,
            );
          if (!m) throw new Error(`the note under a capped picture: ${capped}`);
          const shown = Number(m[1].replace(/,/g, ""));
          assert.ok(
            shown <= 1200 && shown < [...text].length,
            `${shown} characters drawn of ${[...text].length}`,
          );
          // It stops where a word ends.
          const chars = charsOf(text);
          const end =
            shown < chars.length
              ? chars[shown].byte
              : new TextEncoder().encode(text).length;
          assert.ok(
            cut.words.some((w) => w.end === end),
            `the picture stops at byte ${end}, where no word ends`,
          );
          // What it draws is the text up to there, each bar under its characters.
          const part: Cut = {
            text: [...text].slice(0, shown).join(""),
            sentences: cut.sentences.filter((s) => s.start < end),
            words: cut.words.filter((w) => w.end <= end),
            pieces: cut.pieces.filter((p) => p.end <= end),
          };
          assert.deepEqual(wrongIn(await drawn(english), part), []);
          // The tables hold every word and every sentence, and the note counts them all.
          assert.equal((await wordTable(english)).length, cut.words.length);
          assert.equal(
            (await sentenceTable(english)).length - 1,
            cut.sentences.length,
          );
          assert.deepEqual(
            noteOf(await note(english)).pieces,
            cut.pieces.length,
          );
          // The note is the last thing of the picture's frame.
          assert.equal(
            await english.locator(".tk-wrap > p.tk-capped:last-child").count(),
            1,
          );
          heights.push((await picture(english).boundingBox())?.height ?? 0);
        }
        // The paste of 3,000 characters draws no taller a picture than the text of some 1,300: both stop near 1,200.
        assert.ok(
          heights[1] <= heights[0] * 1.1,
          `the pictures are ${heights[0]} and ${heights[1]} px high`,
        );
      },
    );
  },
);

test(
  "the word table of the Japanese sentences on potion-multilingual-128M shows, in round brackets first, each subword that reaches into a word from an earlier one",
  { skip: !BUNDLES },
  async () => {
    await onLesson(
      MODELS,
      { width: 1280, height: 900, reducedMotion: "reduce" },
      async (_page, { japanese }, _errors, stack) => {
        await run(japanese);
        const table = await wordTable(japanese);
        const cells = table.map((r) => [r[3], r[4]]);
        const want: [string, string][] = [
          ["十", "(八十 180821)"],
          ["間", "(日間 108791)"],
          ["界", "(世界 3219)"],
          ["周", "(一周 105024)"],
          ["た", "(した 2417), 。 28"],
          ["の", "(彼の 139599)"],
          ["た", "(った 6217), 。 28"],
        ];
        assert.deepEqual(
          cells.filter((c) => c[1].startsWith("(")),
          want,
          "the rows with a subword in brackets",
        );
        assert.equal(
          cells.filter((c) => c[1] === "none").length,
          0,
          "every word is touched by a subword",
        );
        // Each bracketed subword is the server's, listed with the word before, and touches this word.
        const cut = await cutBy(stack, MULTI, JAPANESE);
        for (const [k, r] of table.entries())
          for (const p of piecesIn(r[4]).filter((p) => p.reaches)) {
            const piece = cut.pieces.find(
              (q) =>
                q.id === p.id &&
                q.start < cut.words[k].end &&
                cut.words[k].start < q.end,
            );
            assert.ok(
              piece && piece.word !== undefined && piece.word < k,
              `word ${k + 1}'s bracketed subword ${p.text} ${p.id}`,
            );
          }
      },
    );
  },
);

test(
  "at 390 px the Japanese sentences on potion-multilingual-128M draw 世界 across a line end as two open halves, read as one subword",
  { skip: !BUNDLES },
  async () => {
    await onLesson(
      MODELS,
      { width: 390, height: 844, reducedMotion: "reduce" },
      async (page, { japanese }, _errors, stack) => {
        await run(japanese);
        const cut = await cutBy(stack, MULTI, JAPANESE);
        const tiles = picture(japanese).locator("rect.tk-tile");
        const open = picture(japanese).locator("rect.tk-tile.open");
        assert.equal(
          await tiles.count(),
          cut.pieces.length + (await open.count()) / 2,
          "one tile for each subword, and one more for each subword split in two",
        );
        assert.equal(await open.count(), 2, "one subword split in two");
        assert.deepEqual(
          await open.evaluateAll((rs) => rs.map((r) => r.getAttribute("rx"))),
          ["0", "0"],
        );
        assert.deepEqual(wrongIn(await drawn(japanese), cut), []);
        const walked = await walkWords(japanese);
        const lines = walked
          .map((w) => w.line)
          .filter((l) =>
            l.includes(
              "at the end of one line and the start of the next are one subword.",
            ),
          );
        assert.ok(lines.length >= 1, "a reading names the split subword");
        for (const l of lines)
          assert.match(
            l,
            /The two parts of "世界" at the end of one line and the start of the next are one subword\./,
          );
        const [wide, inner] = await widths(page);
        assert.ok(wide <= inner);
      },
    );
  },
);

test(
  "a right-to-left text: the narration's quoted runs are kept apart in bdi, and at 390 px nothing scrolls sideways",
  { skip: !BUNDLES },
  async () => {
    const arabic = "سافر السيد فوغ حول العالم في ثمانين يوما. تبعه باسبارتو.";
    await onLesson(
      MODELS,
      { width: 390, height: 844, reducedMotion: "reduce" },
      async (page, { english }) => {
        await boxes(english).fill(arabic);
        await run(english);
        const said = await narrations(english);
        varied(said);
        // In every frame, each quoted run of the reader's text is a bdi of its own.
        const unkept: string[] = [];
        for (let k = 0; k < said.length; k++) {
          await seek(english, k);
          const q = await narration(english).evaluate((p) => ({
            quoted: [...(p.textContent ?? "").matchAll(/"([^"]+)"/g)].map(
              (m) => m[1],
            ),
            bdi: [...p.querySelectorAll("bdi")].map((b) => b.textContent ?? ""),
          }));
          for (const run of q.quoted.filter((r) => /[\u0600-\u06ff]/.test(r)))
            if (!q.bdi.includes(run))
              unkept.push(`frame ${k + 1}: "${run}" is not in a bdi`);
        }
        assert.ok(
          said.some((x) => /"[\u0600-\u06ff]/.test(x)),
          "some frame quotes the text",
        );
        assert.deepEqual(unkept, []);
        // The reading line and the words table keep the text in bdi too.
        await picture(english).focus();
        await page.keyboard.press("Home");
        assert.ok(
          (await reads(english).locator("bdi").count()) >= 1,
          "the reading line's quote is a bdi",
        );
        assert.ok(
          (await wordRows(english).first().locator("td.tk-text bdi").count()) >=
            1,
          "the words table's text is a bdi",
        );
        const [wide, inner] = await widths(page);
        assert.ok(
          wide <= inner,
          `the page is ${wide} px wide in a window of ${inner} px`,
        );
        assert.deepEqual(await outsideBlocks(page), []);
      },
    );
  },
);

test(
  "End on the picture reads the last word, pressed while the figure plays and after it has ended, twenty times",
  { skip: !BUNDLES },
  async () => {
    await onLesson(
      MODELS,
      { width: 1280, height: 900 },
      async (page, { english }) => {
        await run(english);
        const n = (await wordTable(english)).length;
        const lastWord = new RegExp(`^"[^"]+" is word ${n} of ${n},`);
        const wrong: string[] = [];
        for (let i = 0; i < 20; i++) {
          // Playing: start the story over and press End at a different moment each time.
          await seek(english, 0);
          await clockButton(english, "play").click();
          await page.waitForTimeout(150 + 450 * (i % 10));
          await picture(english).focus();
          await page.keyboard.press("End");
          for (const after of [0, 400, 3600]) {
            if (after)
              await page.waitForTimeout(after - (after === 3600 ? 400 : 0));
            const line = (await reads(english).textContent()) ?? "";
            if (!lastWord.test(line))
              wrong.push(
                `try ${i + 1}, ${after} ms after End while playing: ${line.slice(0, 60)}`,
              );
          }
          // Ended: on the last frame.
          await seek(english, (await frameCount(english)) - 1);
          await picture(english).focus();
          await page.keyboard.press("Escape");
          await page.keyboard.press("End");
          const line = (await reads(english).textContent()) ?? "";
          if (!lastWord.test(line))
            wrong.push(`try ${i + 1}, after the end: ${line.slice(0, 60)}`);
        }
        assert.deepEqual(wrong, []);
      },
    );
  },
);

test(
  "a new reading starts at the top after scrolling a long text's close-up",
  { skip: !BUNDLES },
  async () => {
    await onLesson(
      MODELS,
      { width: 360, height: 840, reducedMotion: "reduce" },
      async (page, { english }) => {
        const text =
          "antidisestablishmentarianism floccinaucinihilipilification " +
          "a complicated word for a small disagreement ".repeat(27) + ".";
        await boxes(english).fill(text);
        await run(english);
        await english.locator('input[type="range"]').first().press("End");
        const panel = english.locator(".tk-reading");
        await page.mouse.move(1, 1);
        await panel.evaluate((el) => {
          window.scrollBy(0, el.getBoundingClientRect().top - 145);
          el.scrollTop = 120;
        });
        assert.ok(await panel.evaluate((el) => el.scrollTop > 0));
        await wordRows(english).first().locator("th").hover();
        assert.match(await reads(english).innerText(), /antidisestablishmentarianism/);
        assert.equal(await panel.evaluate((el) => el.scrollTop), 0);
      },
    );
  },
);
