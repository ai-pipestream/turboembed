// The lesson "Tokens, sentences and subwords" held to its numbers, on
// the real models it names (docs/manual.md, Writing rules): a stack of
// each test's own serves potion-base-8M and potion-multilingual-128M
// from the folder TURBO_E2E_LESSON_BUNDLES names, and every number the
// lesson states about what the reader sees is read off the page, off the
// block's Rust program, off one call of the test's own, or off the
// bundle the server loads. Each is also found in the lesson's text, so
// neither can change alone: when a number in the lesson stops being
// true, the test that holds it fails and says which. Without the folder
// these tests are skipped.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { fromBinary } from "@bufbuild/protobuf";
import { createClient } from "@connectrpc/connect";
import { createConnectTransport } from "@connectrpc/connect-web";
import type { Locator } from "playwright";
import {
  AnalysisService,
  AnalyzePipelineRequestSchema,
} from "../src/gen/turbo_analysis_pb.js";
import { annotationsOf, typedOf } from "../src/learn/analysis.js";
import {
  boxes,
  calls,
  message,
  narrations,
  options,
  pick,
  run,
  seek,
  shownCommand,
  typedCommand,
} from "./lesson-page.js";
import {
  charsOf,
  closeUp,
  NO_PIECE,
  NO_PIECE_LEGEND,
  piecesIn,
  wrongIn,
  cutBy,
  drawn,
  JAPANESE,
  LESSON,
  listedPieces,
  METHOD,
  MODEL,
  MULTI,
  note,
  noteOf,
  onLesson,
  PARAGRAPH,
  picture,
  sentenceTable,
  STEPS,
  walkWords,
  wordOf,
  wordTable,
  counts,
} from "./tokens-page.js";

// A folder of the real bundles the lessons name, each under its model's name.
const BUNDLES = process.env.TURBO_E2E_LESSON_BUNDLES ?? "";
const DEVICE = process.env.TURBO_E2E_DEVICE ?? "0";
const BIN = process.env.TURBO_E2E_BIN ?? "";
const SHOTS = process.env.TURBO_E2E_SHOTS ?? "";
const MODELS = [
  `bundle=${BUNDLES}/potion-base-8M,device=${DEVICE},sessions=2`,
  `bundle=${BUNDLES}/potion-multilingual-128M,device=${DEVICE},sessions=2`,
];
const says = LESSON.says;
const TERMINAL = "Optional: run it from a terminal";
const ANOTHER = "Optional: another model, another vocabulary";
const NEXT = "Where to go next";

/** A count as the lesson writes it: 29,528. */
const grouped = (n: number): string => n.toLocaleString("en-US");
/** A cell of a lesson's table with its code marks taken off: "`Mr`" as "Mr". */
const bare = (cell: string): string => cell.replace(/^`|`$/g, "");
/** "`eighty` and `day`" or "`Phil` `ea` `s`" as their items. */
const items = (cell: string): string[] =>
  [...cell.matchAll(/`([^`]+)`/g)].map((m) => m[1]);
/** The byte each character of the paragraph starts at. */
const byteAt = (text: string, char: number): number => charsOf(text)[char].byte;

/** Runs a block on `text` (its own text when none) and gives the note's numbers. */
async function runOn(
  block: Locator,
  text?: string,
): Promise<ReturnType<typeof noteOf>> {
  if (text !== undefined) await boxes(block).fill(text);
  await run(block);
  return noteOf(await note(block));
}

test(
  "the opening and One text, three rows: 3 sentences, 29 words, 51 subwords and 167 bytes, the three rows and the three steps",
  { skip: !BUNDLES },
  async () => {
    await onLesson(
      MODELS,
      { width: 1280, height: 900, reducedMotion: "reduce" },
      async (page, { english }) => {
        const sent = calls(page, METHOD);
        const n = await runOn(english);
        assert.deepEqual(
          [n.sentences, n.words, n.pieces, n.bytes, n.model],
          [3, 29, 51, 167, MODEL],
        );
        assert.deepEqual(await counts(english), [3, 29, 51]);
        says(
          "A reader counts 3 sentences. A search engine counts 29 words. The model that turns it into a vector counts 51 subwords.",
        );
        assert.ok(
          LESSON.captions[0].includes(
            "the 3 sentences, the 29 words and the 51 subwords",
          ),
          LESSON.captions[0],
        );
        // The three rows of the lesson's table are the picture's three rows, named as the table names them.
        const rows = LESSON.table("One text, three rows").map((r) =>
          bare(r[0]),
        );
        assert.deepEqual(rows, ["sentences", "words", "subwords"]);
        const names = await picture(english)
          .locator("text.tk-name")
          .allTextContents();
        assert.deepEqual(
          names.slice(0, 3),
          rows,
          "the row names at the left of the picture's first line",
        );
        // The three steps the lesson names are the call's, in that order, with the model on the last.
        const request = fromBinary(
          AnalyzePipelineRequestSchema,
          message(sent.bodies[0], true),
        );
        assert.deepEqual(request.steps, STEPS);
        assert.equal(request.model, MODEL);
        says(
          "`turbo-sentdetect:rules` finds the sentences, `turbo-tokenize:uax29-untyped` finds the words and `turbo:subwords` finds the subwords. Only the last one needs a model.",
        );
      },
    );
  },
);

test(
  "Sentences: 7 full stops, 3 of them end a sentence, the lesson's table of the seven row by row, and the rings on the four that end no sentence",
  { skip: !BUNDLES },
  async () => {
    await onLesson(
      MODELS,
      { width: 1280, height: 900, reducedMotion: "reduce" },
      async (_page, { english }) => {
        await runOn(english);
        const chars = charsOf(PARAGRAPH);
        const stops = chars.flatMap((c, i) => (c.ch === "." ? [i] : []));
        assert.equal(stops.length, 7);
        says("The paragraph has 7 full stops, and 3 sentences.");
        const said = await narrations(english);
        assert.equal(
          said[1],
          "Sentences: 3. The text has 7 punctuation marks that can end a sentence, and 3 of them do.",
        );
        // The lesson's table, row by row: the word before each full stop, and whether it ends a sentence on the page.
        const table = LESSON.table(
          "Sentences: seven full stops, three endings",
        );
        assert.equal(table.length, stops.length);
        const ends = new Set(
          (await sentenceTable(english))
            .slice(0, -1)
            .map((r) => Number(r[1].split("..")[1])),
        );
        for (const [k, [after, end]] of table.entries()) {
          const before = [...PARAGRAPH].slice(0, stops[k]).join("");
          assert.ok(
            before.endsWith(bare(after)),
            `full stop ${k + 1} follows "${bare(after)}": ${before.slice(-12)}`,
          );
          assert.equal(
            ends.has(byteAt(PARAGRAPH, stops[k]) + 1) ? "yes" : "no",
            end,
            `the full stop after ${after}`,
          );
        }
        // The frame of the four that end no sentence names them and rings them.
        const idle = table.filter((r) => r[1] === "no").map((r) => bare(r[0]));
        assert.deepEqual(idle, ["Mr", "No", "8", "p"]);
        assert.equal(
          said[2],
          `4 of them end no sentence: the ones after ${idle
            .slice(0, -1)
            .map((w) => `"${w}"`)
            .join(", ")} and "${idle[idle.length - 1]}".`,
        );
        await seek(english, 2);
        const d = await drawn(english);
        const rings = await picture(english)
          .locator("circle.tk-ring")
          .evaluateAll((cs) =>
            cs.map((c) => {
              const r = c.getBoundingClientRect();
              return [(r.left + r.right) / 2, (r.top + r.bottom) / 2];
            }),
          );
        const drawnAt = chars.flatMap((c, i) => (/\s/u.test(c.ch) ? [] : [i]));
        const ringed = rings.map(
          ([x, y]) =>
            drawnAt[
              d.chars.findIndex(
                (c) => x >= c.x0 && x <= c.x1 && y >= c.y0 && y <= c.y1,
              )
            ],
        );
        assert.deepEqual(
          ringed,
          stops.filter((_, k) => table[k][1] === "no"),
          "a ring round each full stop that ends no sentence, and no other",
        );
        // A sentence's span leaves out the space after it.
        const sentences = await sentenceTable(english);
        assert.equal(sentences[0][1], "0..45");
        assert.ok(sentences[1][1].startsWith("46.."));
        says(
          "The first sentence is bytes 0 to 45 and the second starts at byte 46.",
        );
      },
    );
  },
);

test(
  "Words: 29 bars covering 131 of 166 characters, and the lesson's table of the rules against the page's words",
  { skip: !BUNDLES },
  async () => {
    await onLesson(
      MODELS,
      { width: 1280, height: 900, reducedMotion: "reduce" },
      async (_page, { english }) => {
        const n = await runOn(english);
        assert.equal(n.words, 29);
        says("The second row has 29 bars.");
        const said = await narrations(english);
        assert.equal([...PARAGRAPH].length, 166);
        assert.equal(
          said[0],
          "This is the text you sent: 166 characters. The server split it three ways.",
        );
        assert.equal(
          said[3],
          "Words: 29. They cover 131 of the 166 characters: spaces and most punctuation are left out.",
        );
        says(
          "Spaces are left out too: the text has 166 characters, and the 29 words cover 131 of them.",
        );
        const words = (await wordTable(english)).map((r) => r[3]);
        for (const [inText, as] of LESSON.table(
          "Words: what you type into a search box",
        )) {
          assert.ok(
            PARAGRAPH.includes(bare(inText)),
            `the paragraph has ${inText}`,
          );
          const want = items(as);
          const at = words.findIndex((_, k) =>
            want.every((w, j) => words[k + j] === w),
          );
          assert.ok(
            at >= 0,
            `the words of ${inText} are ${want.join(" and ")} on the page: ${words.join(" | ")}`,
          );
        }
        assert.ok(
          words.includes("day") &&
            words.includes("20,000") &&
            !words.includes("eighty-day"),
        );
        says(
          "Somebody who types `day` finds this paragraph, and somebody who types `20,000` finds it too.",
        );
        // The server says which sentence each word is in: the table's column against the sentence spans.
        const spans = (await sentenceTable(english))
          .slice(0, -1)
          .map((r) => r[1].split("..").map(Number));
        for (const r of await wordTable(english)) {
          const [a] = r[2].split("..").map(Number);
          assert.equal(
            r[1],
            String(spans.findIndex(([s, e]) => a >= s && a < e) + 1),
            `the sentence of word ${r[0]}`,
          );
        }
      },
    );
  },
);

test(
  "Subwords: 29,528 rows of 256 numbers are 7,559,168, the eight words of more than one subword cell for cell, and the three bullets",
  { skip: !BUNDLES },
  async () => {
    // The two factors, from the bundle the server loads and from the server itself.
    const manifest = JSON.parse(
      new TextDecoder().decode(
        readFileSync(`${BUNDLES}/potion-base-8M/manifest.json`),
      ),
    );
    const rows = Number(manifest.static_embedding?.vocab_size);
    const dim = Number(manifest.embed?.dim);
    const vocab: Record<string, number> = JSON.parse(
      new TextDecoder().decode(
        readFileSync(`${BUNDLES}/potion-base-8M/tokenizer.json`),
      ),
    ).model.vocab;
    assert.deepEqual(
      [rows, Object.keys(vocab).length, dim],
      [29528, 29528, 256],
    );
    assert.equal(rows * dim, 7559168);
    says(
      `\`potion-base-8M\` has a **vocabulary** of ${grouped(rows)} subwords instead. Each one has a row of ${dim} numbers`,
    );
    says(
      `${grouped(rows)} rows of ${dim} numbers are ${grouped(rows * dim)} numbers, the 8M of its name.`,
    );
    // The model's own vocabulary writes the subwords that continue a word with ##, and is in lower case.
    assert.deepEqual(
      [vocab["##ep"], vocab["##art"], vocab["##out"]],
      [12705, 7451, 4839],
    );
    says(
      "In the model's own vocabulary the subwords that continue a word are written `##ep`, `##art` and `##out`.",
    );
    assert.equal(manifest.tokenizer?.normalizer?.lowercase, true);
    says(
      "This model's vocabulary is all in lower case, so its tokenizer turns the text into lower case before it looks anything up.",
    );
    await onLesson(
      MODELS,
      { width: 1280, height: 900, reducedMotion: "reduce" },
      async (_page, { english }, _errors, stack) => {
        await runOn(english);
        const served = await createClient(
          AnalysisService,
          createConnectTransport({ baseUrl: stack.url, useBinaryFormat: true }),
        ).capabilities({});
        assert.deepEqual(
          served.bundles.find((b) => b.name === MODEL)?.widths,
          [dim],
          "the server serves vectors of 256 numbers",
        );
        const walked = await walkWords(english);
        const words = walked.map((w) => ({
          ...wordOf(w.line),
          tiles: w.tiles,
        }));
        // 21 words are one subword, the other 8 are the lesson's table.
        const single = words.filter(
          (w) =>
            w.tiles.filter((t) => !t.listed).length === 1 &&
            w.tiles[0].text === w.text,
        );
        assert.equal(single.length, 21);
        says(
          "21 of the 29 words are in the vocabulary whole, and each is one subword. The other 8 are split into smaller ones:",
        );
        const said = await narrations(english);
        assert.match(said[6], / 21 of the 29 words are 1 subword each\.$/);
        const many = words
          .filter((w) => w.tiles.filter((t) => !t.listed).length > 1)
          .map((w) => {
            const own = w.tiles.filter((t) => !t.listed);
            return [
              `\`${w.text}\``,
              own.map((t) => `\`${t.text}\``).join(" "),
              own.map((t) => String(t.id)).join(", "),
            ];
          });
        assert.deepEqual(
          many,
          LESSON.table("Subwords: what the model reads"),
          "the table of the 8 words of more than one subword, cell for cell",
        );
        says(
          "`Passepartout` reaches it as `Pass`, `ep`, `art` and `out`, four rows of its table.",
        );
        // Punctuation is read: 7 subwords in no word, five full stops, a comma and a hyphen, every full stop 18.
        const loose = words.flatMap((w) => w.tiles.filter((t) => t.listed));
        assert.equal(loose.length, 7);
        assert.deepEqual(loose.map((t) => t.text).sort(), [
          ",",
          "-",
          ".",
          ".",
          ".",
          ".",
          ".",
        ]);
        assert.deepEqual(
          [...new Set(loose.filter((t) => t.text === ".").map((t) => t.id))],
          [18],
        );
        // The subwords that are in words, counted on the page: each word's own tiles (no subword of this text is in two words).
        const inWords = words.reduce(
          (k, w) =>
            k + w.tiles.filter((t) => !t.listed && t.id !== null).length,
          0,
        );
        assert.equal(inWords, 44);
        assert.equal(
          inWords + loose.length,
          noteOf(await note(english)).pieces,
        );
        assert.match(said[7], /^7 subwords are in no word, /);
        says(
          "7 of the 51 subwords are in no word: five full stops, a comma and a hyphen. Every full stop is the same subword, 18. With the 44 subwords that are in words, that makes 51.",
        );
        // Capital letters are not: the and The.
        const table = await wordTable(english);
        assert.deepEqual(
          table
            .filter((r) => r[3].toLowerCase() === "the")
            .map((r) => [r[3], r[4]]),
          [
            ["the", "the 1002"],
            ["The", "The 1002"],
          ],
        );
        says("`the` and `The` both have the id 1002.");
        // £2 starts before the word 20,000; a subword belongs to the first word it touches, and one in no word to the word before it.
        const money = words.find((w) => w.text === "20,000");
        assert.deepEqual(
          [money?.tiles[0].text, money?.tiles[0].note],
          ["£2", "starts before this word"],
        );
        says("`£2` starts before the word `20,000` does.");
        const cut = await cutBy(stack, MODEL, PARAGRAPH);
        for (const cutOf of [cut, await cutBy(stack, MULTI, JAPANESE)])
          for (const p of cutOf.pieces) {
            const touched = cutOf.words.findIndex(
              (w) => p.start < w.end && w.start < p.end,
            );
            const before = cutOf.words.findLastIndex((w) => w.end <= p.start);
            assert.equal(
              p.word,
              touched >= 0 ? touched : before,
              `the subword at bytes ${p.start} to ${p.end} of "${cutOf.text.slice(0, 12)}" belongs to ${touched >= 0 ? "the first word it touches" : "the word before it"}`,
            );
          }
        const quoted = await cutBy(stack, MODEL, "“Fogg”.");
        assert.equal(quoted.pieces[0].start, 0);
        assert.equal(quoted.pieces[0].word, 0);
        const alone = await cutBy(stack, MODEL, "!!!");
        assert.deepEqual(alone.pieces.map((p) => p.word), [undefined, undefined, undefined]);
        says("The server lists a subword with the first word it touches.");
        says("In `!!!` there's no word to give any of the three marks to.");
      },
    );
  },
);

test(
  "Why the number of subwords matters: the sentence table cell for cell, and a budget of 20 gives chunks of 17, 20 and 14",
  { skip: !BUNDLES },
  async () => {
    await onLesson(
      MODELS,
      { width: 1280, height: 900, reducedMotion: "reduce" },
      async (_page, { english }, _errors, stack) => {
        await runOn(english);
        const lesson = LESSON.table("Why the number of subwords matters").map(
          (r) => [r[0], r[1].replace(" to ", ".."), r[2], r[3]],
        );
        assert.deepEqual(
          await sentenceTable(english),
          lesson,
          "the lesson's sentence table and the page's",
        );
        says("The second sentence has 12 words and 20 subwords");
        assert.deepEqual(lesson[1].slice(2), ["12", "20"]);
        // One call of the test's own, as lesson 7's chunker would make it, with a budget of 20.
        says(
          "Ask that lesson's chunker to split this paragraph with a budget of 20 tokens, and each sentence gets a chunk of its own, of 17, 20 and 14 tokens.",
        );
        const client = createClient(
          AnalysisService,
          createConnectTransport({ baseUrl: stack.url, useBinaryFormat: true }),
        );
        let complete = null;
        for await (const event of client.analyzeDocumentProgressive({
          docId: "lesson",
          text: PARAGRAPH,
          profile: "default-v1",
          model: MODEL,
          chunkBudget: { maxTokens: 20 },
          typedResult: {},
        })) {
          if (event.event.case === "complete") complete = event;
        }
        if (!complete)
          throw new Error("the stream ended without its final answer");
        const chunks = annotationsOf(typedOf(complete), "turbo:chunks").flatMap(
          (a) =>
            a.value.case === "chunk" && a.value.value.level === 0
              ? [a.value.value]
              : [],
        );
        assert.deepEqual(
          chunks.map((c) => [
            c.sentenceStart,
            c.sentenceEnd,
            c.modelTokens,
            c.overBudget,
          ]),
          [
            [0, 1, 17, false],
            [1, 2, 20, false],
            [2, 3, 14, false],
          ],
        );
        // The chunker's tokens are the subwords of the sentence table.
        assert.deepEqual(
          chunks.map((c) => String(c.modelTokens)),
          lesson.slice(0, 3).map((r) => r[3]),
        );
      },
    );
  },
);

test(
  "Another model: the Japanese block on potion-multilingual-128M gives 2 sentences, 24 words and 27 subwords, id 4 on the first character, and subwords over two words",
  { skip: !BUNDLES },
  async () => {
    await onLesson(
      MODELS,
      { width: 1280, height: 900, reducedMotion: "reduce" },
      async (_page, { japanese }) => {
        assert.equal(LESSON.runs[1].lines.get("model")?.[0], MULTI);
        const n = await runOn(japanese);
        assert.deepEqual(
          [n.sentences, n.words, n.pieces, n.model],
          [2, 24, 27, MULTI],
        );
        assert.ok(
          LESSON.captions[1].startsWith(
            "Two Japanese sentences split into 24 words and into the 27 subwords",
          ),
          LESSON.captions[1],
        );
        says("The word row has 24 bars.");
        says("Its 27 subwords cover every word.");
        const sentences = await sentenceTable(japanese);
        assert.equal(sentences.length - 1, 2);
        assert.ok(sentences[1][1].startsWith("57.."));
        assert.equal(sentences[0][1], "0..57");
        says(
          "The second sentence starts at byte 57, the byte where the first one ends.",
        );
        // A run of katakana is one word; every other character is a word of its own, but the two 。, which are no words.
        const table = await wordTable(japanese);
        const texts = table.map((r) => r[3]);
        assert.deepEqual(
          texts.filter((t) => [...t].length > 1),
          ["フォッグ", "パスパルトゥー"],
        );
        const others = [...JAPANESE].filter(
          (c) => !"フォッグパスパルトゥー".includes(c),
        );
        assert.deepEqual(others.filter((c) => c === "。").length, 2);
        assert.deepEqual(
          texts.filter((t) => [...t].length === 1),
          others.filter((c) => c !== "。"),
          "every other character but 。 is a word, in order",
        );
        says(
          "`フォッグ` is Fogg and `パスパルトゥー` is Passepartout. Every other character is a word of its own, except the two `。`, which are no words.",
        );
        assert.ok(
          texts.includes("世") &&
            texts.includes("界") &&
            !texts.includes("世界"),
        );
        // The model has 世界, 八十 and 一周 as single subwords, each over two words.
        for (const piece of ["世界", "八十", "一周"]) {
          const row = table.find((r) => r[3] === [...piece][0]);
          assert.equal(
            listedPieces(row?.[4] ?? "none")[0]?.[0],
            piece,
            `the word ${[...piece][0]} is under the subword ${piece}`,
          );
        }
        says(
          'Its vocabulary has `世界` as one subword, and `八十`, "eighty", and `一周`, "one lap".',
        );
        // A subword over two words is the first word's, and stands in brackets on the line of the second.
        const second = table.find((r) => r[3] === "界");
        assert.deepEqual(
          piecesIn(second?.[4] ?? "none")[0],
          {
            text: "世界",
            id: listedPieces(
              table.find((r) => r[3] === "世")?.[4] ?? "none",
            )[0]?.[1],
            reaches: true,
          },
          `the line of 界: ${second?.[4]}`,
        );
        says(
          "A subword over two words belongs to the first of them, so the table under the picture lists `世界` on the line of `世` and repeats it in brackets on the line of `界`.",
        );
        assert.equal(
          await japanese.locator("svg.tk-rows .tk-band.tk-none").count(),
          0,
          "no word without a subword",
        );
        // Id 4 is on the first character with the subword after it: two tiles there.
        assert.deepEqual(
          listedPieces(table[0][4])
            .slice(0, 2)
            .map((p) => p[1] === 4),
          [true, false],
        );
        says(
          "One of the 27 is `▁`, id 4, which this model's vocabulary uses to say that a word starts here. It is drawn on the first character together with the subword after it, which is why the subword row has two bars there.",
        );
        assert.deepEqual(listedPieces(table[0][4])[0], ["フ", 4]);
        says(
          "Its span is that character, so the table lists it as `フ 4`.",
        );
        const d = await drawn(japanese);
        const first = d.chars[0];
        // The tiles of the first line lie between its characters and the next line's.
        const next = Math.min(
          Infinity,
          ...d.chars.filter((c) => c.y0 > first.y1).map((c) => c.y0),
        );
        const mid = (first.x0 + first.x1) / 2;
        const there = d.tiles.filter(
          (t) =>
            t.y0 >= first.y1 - 0.5 &&
            t.y1 <= next + 0.5 &&
            t.x0 <= mid &&
            t.x1 >= mid,
        );
        assert.equal(there.length, 2, "two tiles under the first character");
      },
    );
  },
);

test(
  "Another model: switched to potion-base-8M the same block has the same sentences and words, 19 subwords, and the lesson's 7 words with nothing under them",
  { skip: !BUNDLES },
  async () => {
    await onLesson(
      MODELS,
      { width: 1280, height: 900, reducedMotion: "reduce" },
      async (_page, { japanese }) => {
        await runOn(japanese);
        const [sentencesBefore, wordsBefore] = [
          (await sentenceTable(japanese)).map((r) => r.slice(0, 3)),
          (await wordTable(japanese)).map((r) => r.slice(0, 4)),
        ];
        says(
          "Now choose `potion-base-8M` in the **Model** menu under the text and click **Run** again.",
        );
        // The menu is where the lesson says: under the box of text, labelled Model.
        const menu = japanese.locator("label.turbo-pick:has(select)");
        assert.match(((await menu.textContent()) ?? "").trim(), /^Model/);
        const [box, select] = [
          await boxes(japanese).boundingBox(),
          await menu.locator("select").boundingBox(),
        ];
        assert.ok(
          box && select && select.y >= box.y + box.height - 0.5,
          `the menu's top is at ${select?.y} px and the box ends at ${box ? box.y + box.height : "?"} px`,
        );
        await pick(japanese, MODEL);
        const n = await runOn(japanese);
        assert.deepEqual(
          [n.sentences, n.words, n.pieces, n.model],
          [2, 24, 19, MODEL],
        );
        assert.deepEqual(
          (await sentenceTable(japanese)).map((r) => r.slice(0, 3)),
          sentencesBefore,
          "the sentences stay",
        );
        assert.deepEqual(
          (await wordTable(japanese)).map((r) => r.slice(0, 4)),
          wordsBefore,
          "the words stay",
        );
        says(
          "The sentences and the words stay as they were, because those steps use no model. The subword row has 19 bars, and 7 words have nothing under them:",
        );
        const walked = await walkWords(japanese);
        const none = walked
          .filter((w) => wordOf(w.line).rest.startsWith(NO_PIECE))
          .map((w) => wordOf(w.line).text);
        assert.deepEqual(
          none.map((t) => `\`${t}\``),
          LESSON.table(ANOTHER).map((r) => r[0]),
          "the words with no subword, in the lesson's table and on the page",
        );
        assert.equal(
          await japanese.locator("svg.tk-rows .tk-band.tk-none").count(),
          7,
          "the picture hatches 7 words",
        );
        assert.ok(
          ((await japanese.locator(".tk-legend").textContent()) ?? "").includes(
            NO_PIECE_LEGEND,
          ),
          "the legend names the hatching",
        );
        // The vocabulary has は: the first は, after 氏, is read; the second, straight after the name, is dropped with it.
        const vocab: Record<string, number> = JSON.parse(
          new TextDecoder().decode(
            readFileSync(`${BUNDLES}/potion-base-8M/tokenizer.json`),
          ),
        ).model.vocab;
        assert.ok(vocab["は"] !== undefined, "potion-base-8M's vocabulary has は");
        const ha = walked
          .map((w) => wordOf(w.line))
          .filter((w) => w.text === "は");
        assert.equal(ha.length, 2);
        assert.match(
          ha[0].rest,
          new RegExp(`^It is 1 subword, "は" ${vocab["は"]}\\.`),
          "the first は is read",
        );
        assert.equal(
          walked.map((w) => wordOf(w.line))[ha[0].k - 2].text,
          "氏",
          "the first は follows 氏",
        );
        assert.ok(
          ha[1].rest.startsWith(NO_PIECE),
          `the second は: ${ha[1].rest}`,
        );
        assert.equal(
          walked.map((w) => wordOf(w.line))[ha[1].k - 2].text,
          "パスパルトゥー",
          "the second は follows the name",
        );
        says(
          "The vocabulary does have `は`, and the first `は` of the text, after `氏`, is read. The second one stands straight after the name.",
        );
        says(
          "The two reach it as one word, it can't build that word, and all of it is dropped.",
        );
      },
    );
  },
);

test(
  "Another model: the paragraph on potion-multilingual-128M splits Passepartout into Passe, part and out, with the lesson's ids",
  { skip: !BUNDLES },
  async () => {
    await onLesson(
      MODELS,
      { width: 1280, height: 900, reducedMotion: "reduce" },
      async (_page, { japanese }) => {
        says(
          "Run the paragraph at the top of the page with the second model as well. `Passepartout` is `Passe`, `part` and `out` there, with the ids 98755, 17363 and 6054.",
        );
        const n = await runOn(japanese, PARAGRAPH);
        assert.equal(n.model, MULTI);
        const row = (await wordTable(japanese)).find(
          (r) => r[3] === "Passepartout",
        );
        assert.deepEqual(listedPieces(row?.[4] ?? "none"), [
          ["Passe", 98755],
          ["part", 17363],
          ["out", 6054],
        ]);
        says("An id means something only together with the name of its model.");
      },
    );
  },
);

test(
  "Another model: on potion-multilingual-128M the paragraph has 60 subwords, every full stop and comma has the start-of-word marker and itself, and the subword after a mark is drawn from it",
  { skip: !BUNDLES },
  async () => {
    await onLesson(
      MODELS,
      { width: 1280, height: 900, reducedMotion: "reduce" },
      async (_page, { japanese }, _errors, stack) => {
        const n = await runOn(japanese, PARAGRAPH);
        assert.deepEqual([n.model, n.pieces], [MULTI, 60]);
        says(
          "The subword row has 60 bars now, and every full stop and comma has two.",
        );
        const cut = await cutBy(stack, MULTI, PARAGRAPH);
        assert.equal(cut.pieces.length, 60);
        // Each full stop and comma: exactly two subwords with its span, id 4 first and then the mark itself.
        const marks = charsOf(PARAGRAPH).filter(
          (c) => c.ch === "." || c.ch === ",",
        );
        assert.equal(marks.length, 9, "7 full stops and 2 commas");
        const bytes = new TextEncoder().encode(PARAGRAPH);
        for (const m of marks) {
          const on = cut.pieces.filter(
            (p) => p.start === m.byte && p.end === m.byte + 1,
          );
          assert.equal(
            on.length,
            2,
            `two subwords on the "${m.ch}" at byte ${m.byte}`,
          );
          assert.equal(
            on[0].id,
            4,
            `the start-of-word marker first on the "${m.ch}" at byte ${m.byte}`,
          );
          assert.notEqual(on[1].id, 4);
          assert.equal(
            new TextDecoder().decode(bytes.subarray(on[1].start, on[1].end)),
            m.ch,
          );
        }
        says(
          "so the mark becomes a word of its own: first `▁`, id 4, and then the mark itself.",
        );
        // The subword after the full stop of 8.45 is drawn from the full stop onwards: its span starts there.
        const point = PARAGRAPH.indexOf("8.45") + 1;
        const after = cut.pieces.filter(
          (p) =>
            p.start ===
              new TextEncoder().encode(PARAGRAPH.slice(0, point)).length &&
            p.end > p.start + 1,
        );
        assert.equal(
          after.length,
          1,
          "one subword runs on from the full stop of 8.45",
        );
        assert.equal(
          new TextDecoder().decode(
            bytes.subarray(after[0].start, after[0].end),
          ),
          ".45",
        );
        says(
          "the picture draws that subword, such as `45` in `8.45`, from the full stop onwards.",
        );
        // On the page: the word 8.45's close-up shows it as its text from the full stop, and the picture's tile lies under ".45".
        await picture(japanese).focus();
        const words = (await wordTable(japanese)).map((r) => r[3]);
        const k = words.indexOf("8.45");
        await japanese.page().keyboard.press("Home");
        for (let i = 0; i < k; i++)
          await japanese.page().keyboard.press("ArrowRight");
        const tiles = await closeUp(japanese);
        assert.ok(
          tiles.some((t) => t.text === ".45" && t.id === after[0].id),
          JSON.stringify(tiles),
        );
        const d = await drawn(japanese);
        assert.deepEqual(
          wrongIn(d, cut),
          [],
          "every tile of the 60 under its own characters",
        );
      },
    );
  },
);

test(
  "Run it from a terminal: the lesson's command passes the block's values and prints the lesson's output exactly, which is the page's tables",
  { skip: !BUNDLES },
  async () => {
    await onLesson(
      MODELS,
      { width: 1280, height: 900, reducedMotion: "reduce" },
      async (_page, { english }, _errors, stack) => {
        const [command] = LESSON.fences(TERMINAL, "sh");
        const [out] = LESSON.fences(TERMINAL, "text");
        // The block's own command and the lesson's pass the same options: the model and the text.
        const values = (c: string): [string, string][] =>
          options(c).filter(([k]) => k !== "example");
        const shown = await shownCommand(english);
        assert.deepEqual(
          new Map(values(shown)),
          new Map(values(command)),
          `the block's command:\n${shown}\nthe lesson's:\n${command}`,
        );
        assert.deepEqual(
          new Map(values(command)),
          new Map([
            ["model", MODEL],
            ["text", PARAGRAPH],
          ]),
        );
        // The lesson's own command, typed against the test's server, prints the lesson's output exactly.
        assert.equal(
          await typedCommand(
            command.replace(/\\\n\s*/g, "").trimEnd(),
            "tokens",
            stack.grpc,
            BIN,
          ),
          out,
          "the tokens program prints what the lesson shows",
        );
        // Its first line is the note's numbers, and its two tables are the page's.
        await runOn(english);
        const n = noteOf(await note(english));
        assert.ok(
          out.startsWith(
            `${n.sentences} sentences, ${n.words} words and ${n.pieces} subwords in ${n.bytes} bytes, with the tokenizer of ${n.model}\n`,
          ),
          out.split("\n")[0],
        );
        const [, sentencesPart, wordsPart] = out.split("\n\n");
        assert.deepEqual(
          sentencesPart
            .split("\n")
            .slice(1)
            .map((l) => l.trim().split(/\s+/)),
          (await sentenceTable(english)).slice(0, -1),
          "the program's sentences and the page's",
        );
        assert.deepEqual(
          wordsPart
            .trimEnd()
            .split("\n")
            .slice(1)
            .map((l) =>
              /^\s*(\d+)\s+(\d+)\s+(\d+\.\.\d+)  (\S+)\s+(.*)$/
                .exec(l)
                ?.slice(1),
            ),
          await wordTable(english),
          "the program's words and the page's",
        );
        says("so the full stop after `Mr` is on the line of `Mr`");
        if (SHOTS)
          await english.screenshot({ path: `${SHOTS}/learn-tokens-real.png` });
      },
    );
  },
);

test(
  "Where to go next: p.m. before a small letter and before a capital, Fogg's well-known punctuality, and z. B. in German",
  { skip: !BUNDLES },
  async () => {
    await onLesson(
      MODELS,
      { width: 1280, height: 900, reducedMotion: "reduce" },
      async (_page, { english }) => {
        // 1. After p.m.: a small letter, then a capital.
        says(
          "Add ` on Wednesday.` after `p.m.` and run it. There are still 3 sentences, because a small letter follows `p.m.`",
        );
        assert.equal(
          (await runOn(english, `${PARAGRAPH} on Wednesday.`)).sentences,
          3,
        );
        says(
          "Then put ` The train was late.` there instead. Now there are 4: a capital letter follows, and `p.m.` is allowed to end its sentence.",
        );
        assert.equal(
          (await runOn(english, `${PARAGRAPH} The train was late.`)).sentences,
          4,
        );
        const last = (await sentenceTable(english)).slice(0, -1);
        assert.equal(
          last[2][1],
          `126..${new TextEncoder().encode(PARAGRAPH).length}`,
          "the third sentence ends with p.m.",
        );
        // 2. Fogg's well-known punctuality.
        const fogg = "Fogg's well-known punctuality cost him nothing.";
        says(`Replace the text with \`${fogg}\``);
        says(
          "It has 7 words. `Fogg's` is one, because an apostrophe between two letters stays, and `well-known` is two.",
        );
        const n = await runOn(english, fogg);
        assert.equal(n.words, 7);
        const words = (await wordTable(english)).map((r) => r[3]);
        assert.ok(
          words.includes("Fogg's") &&
            words.includes("well") &&
            words.includes("known"),
          words.join(" | "),
        );
        // 3. German: the split after z.
        const german = "Herr Fogg wettete z. B. 20.000 Pfund.";
        says(
          `Replace it with \`${german}\` and look at the sentence row. The server splits after \`z.\`,`,
        );
        await runOn(english, german);
        const cut = (await sentenceTable(english)).slice(0, -1);
        assert.ok(cut.length >= 2, `${cut.length} sentences`);
        assert.equal(
          cut[0][1],
          `0..${german.indexOf("z.") + 2}`,
          "the first sentence ends after z.",
        );
      },
    );
  },
);

// The lesson's command names the paragraph, and the second block's own text is the Japanese the lesson quotes.
test(
  "the lesson's two blocks are the texts the lesson's prose quotes",
  { skip: !BUNDLES },
  async () => {
    says(`text: ${PARAGRAPH}`);
    assert.equal(
      JAPANESE,
      "フォッグ氏は八十日間で世界を一周した。パスパルトゥーは彼の後を追った。",
    );
    says(
      'The two sentences were written for this lesson. They say "Mr. Fogg went round the world in eighty days. Passepartout followed him."',
    );
    assert.ok(
      LESSON.fences(TERMINAL, "sh")[0].includes(`--text '${PARAGRAPH}'`),
    );
    assert.ok(LESSON.fences(TERMINAL, "sh")[0].includes(`--model ${MODEL}`));
    assert.ok(LESSON.headings.includes(NEXT));
  },
);
