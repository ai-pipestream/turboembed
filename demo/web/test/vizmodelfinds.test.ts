// What `run models` reads in the server's answers (viz/modelfinds.ts):
// the sentences, places, dates and money of the steps that need no
// model, and what each of the lesson's four models finds in the sample.
// The answers are the real ones and the expected words and numbers are
// the lesson's own tables and tree, read from the lesson.

import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { create, type MessageInitShape } from "@bufbuild/protobuf";
import { ModelInferResponseSchema, type ModelInferResponse } from "../src/gen/open_inference_grpc_pb.js";
import { TypedAnnotationSchema, TypedDocumentResultSchema, type TypedDocumentResult } from "../src/gen/turbo_typed_annotations_pb.js";
import {
  BUILT_IN_STEPS,
  BUILT_IN_WHAT,
  CITIES,
  FIRST_WORDS,
  NONE,
  NOT_A_TREE,
  NO_QUESTION,
  NO_WORD,
  firstWords,
  foundIn,
  grouped,
  lemmaWords,
  markReads,
  notTried,
  parsedWords,
  piecesOf,
  rowSays,
  rowsOf,
  scored,
  stepsOf,
  taggedWords,
  treeOf,
  treeText,
  widthOf,
  type Arc,
  type Found,
  type Result,
  type Word,
} from "../src/viz/modelfinds.js";
import { PENN, RELATIONS } from "../src/viz/modeltags.js";
import { LESSON, builtIn, entries, lemmatized, lessonSetting, lessonTable, lessonText, parsed, tagged, vectorsFor } from "./modelfixture.js";

type Of<K extends Result["kind"]> = Extract<Result, { kind: K }>;
const [QUESTION] = lessonSetting("question");
const sentences = foundIn(builtIn()).sentences;

/** A made-up answer: a text, and layers whose annotations are given by their bytes and their value. */
type Value = MessageInitShape<typeof TypedAnnotationSchema>["value"];
function made(rawText: string, layers: Record<string, [number, number, Value?][]>): TypedDocumentResult {
  return create(TypedDocumentResultSchema, {
    rawText,
    layers: Object.entries(layers).map(([id, all]) => ({ id, annotations: all.map(([start, end, value]) => ({ spans: [{ start, end }], value })) })),
  });
}

/** An answer of `ModelInfer` with these rows of numbers. */
function vectors(rows: number[][]): ModelInferResponse {
  const raw = new Uint8Array(new Float32Array(rows.flat()).buffer);
  return create(ModelInferResponseSchema, { outputs: [{ name: "vectors", datatype: "FP32", shape: [BigInt(rows.length), BigInt(rows[0].length)] }], rawOutputContents: [raw] });
}

const cells = (found: Found): string[] => rowsOf(found).map((r) => r.items.map((i) => i.text).join(", ") || NONE);

test("the first card's rows are the lesson's, from the real answer", () => {
  const found = foundIn(builtIn());
  const lesson = lessonTable("| Row | Found in the sample | How |");
  assert.deepEqual(rowsOf(found).map((r) => r.label), lesson.map((r) => r[0]));
  assert.deepEqual(cells(found), lesson.map((r) => r[1]));
  assert.deepEqual(cells(found), ["3", "London, Bombay, Calcutta", "2 October 1872 (1872-10-02), in eighty days (no day of the calendar)", "\u00a320,000 (20,000 GBP)"]);
});

test("the count of cities is the count of rows in the list that the server is built with", () => {
  const lines = new TextDecoder().decode(readFileSync("analysis/geo/data/naturalearth-populated-places.txt")).split("\n");
  assert.equal(lines.filter((l) => l.trim() && !l.startsWith("#")).length, CITIES);
  assert.equal(BUILT_IN_WHAT, "Named entity recognition (NER) with rules and a list of 7,342 cities from Natural Earth, which is in the public domain. No model to download, nothing to agree to.");
  assert.ok(LESSON.includes("a list of 7,342 cities"), "the lesson has the same number");
});

test("every mark is in one row, every item is a mark, and the text can be put together again", () => {
  const found = foundIn(builtIn());
  const items = rowsOf(found).flatMap((r) => r.items);
  assert.deepEqual(items.flatMap((i) => (i.mark === null ? [] : [i.mark])).sort((a, b) => a - b), found.marks.map((_, k) => k));
  for (const i of items) if (i.mark !== null) assert.equal(found.marks[i.mark].item, i.text);
  const pieces = piecesOf(found);
  assert.equal(pieces.map((p) => p.text).join(""), found.text);
  // A number stands before each sentence, and the kind of a mark under its first piece.
  assert.deepEqual(pieces.flatMap((p) => (p.sentence ? [`${p.sentence} ${p.text.slice(0, 11)}`] : [])), ["1 Phileas Fog", "2 He had bet ", "3 In "]);
  assert.deepEqual(pieces.flatMap((p) => p.starts.map((k) => `${found.marks[k].kind} ${p.text}`)), ["place London", "date 2 October 1872", "money \u00a320,000", "date in eighty days", "place Bombay", "place Calcutta"]);
});

test("marks that overlap are drawn over each other, each from where it starts", () => {
  const text = "1 May 1900 in Rome.";
  const found = foundIn(made(text, { "turbo:sentences": [[0, 19]], "turbo:tokens": [[0, 1]], "turbo:temporal": [[0, 10, { case: "temporal", value: { iso: "1900-05-01" } }]], "turbo:entities": [[2, 5, { case: "entity", value: { tagset: "turbo-geo:names", kind: "location" } }], [14, 18, { case: "entity", value: { tagset: "turbo-geo:names", kind: "location" } }]] }));
  assert.deepEqual(found.marks.map((m) => [m.kind, m.written]), [["date", "1 May 1900"], ["place", "May"], ["place", "Rome"]]);
  assert.deepEqual(piecesOf(found).map((p) => [p.text, p.marks, p.starts]), [["1 ", [0], [0]], ["May", [0, 1], [1]], [" 1900", [0], []], [" in ", [], []], ["Rome", [2], [2]], [".", [], []]]);
});

test("a place is taken once however many layers list it, and only from the list of cities", () => {
  const city: Value = { case: "entity", value: { tagset: "turbo-geo:names", kind: "location" } };
  const person: Value = { case: "entity", value: { tagset: "turbo-geo:names", kind: "person" } };
  const merged: Value = { case: "entity", value: { tagset: "ner", kind: "location" } };
  const typed = made("Rome and Bern", { "turbo:sentences": [[0, 13]], "turbo:tokens": [[0, 4], [5, 8], [9, 13]] });
  typed.layers.push(...made("Rome and Bern", { "turbo:entities": [[0, 4, city], [9, 13, merged]] }).layers, ...made("Rome and Bern", { "turbo:entities": [[0, 4, city], [5, 8, person]] }).layers);
  assert.deepEqual(foundIn(typed).marks.map((m) => m.written), ["Rome"]);
});

test("a name with a score below 0.80 is no place, and one without a score is", () => {
  const places = (...scores: (number | undefined)[]): string[] => {
    const names = [[0, 5], [6, 10], [11, 16], [17, 21]];
    const typed = made("Alice Mary Paris Rome", { "turbo:sentences": [[0, 21]], "turbo:tokens": [[0, 5]], "turbo:entities": names.map(([start, end]) => [start, end, { case: "entity", value: { tagset: "turbo-geo:names", kind: "location" } }]) });
    typed.layers[2].annotations.forEach((a, i) => (a.probability = scores[i]));
    const found = foundIn(typed);
    assert.equal(found.marks.map((m) => m.written).join(", ") || NONE, cells(found)[1], "the row has the names that are marked");
    return [cells(found)[1], rowSays(found)[1]];
  };
  assert.deepEqual(places(0.15, 0.79, 0.8, undefined), ["Paris, Rome", "The list of cities has Paris and Rome."]);
  assert.deepEqual(places(0.15, 0.15, 0.15, 0.15), [NONE, "The list of cities has no place in this sample."]);
});

test("a date says the day, month, quarter or year it was read as, and a length of time is no date", () => {
  const time = (kind: string, timex = ""): Value => ({ case: "time", value: { kind, grain: "day", timex } });
  const day = (iso: string): Value => ({ case: "temporal", value: { iso } });
  const read = (layers: Record<string, [number, number, Value?][]>): string => cells(foundIn(made("October 1872.", { "turbo:sentences": [[0, 13]], "turbo:tokens": [[0, 7]], ...layers })))[2];
  assert.equal(read({ "turbo:temporal": [[0, 12, day("1872-10")]], "turbo:times": [[0, 12, time("daterange", "1872-10")]] }), "October 1872 (1872-10)");
  assert.equal(read({ "turbo:times": [[0, 12, time("daterange", "1872")]] }), "October 1872 (1872)");
  // A stretch of days that comes in brackets of its own gets no second pair.
  assert.equal(read({ "turbo:times": [[0, 12, time("daterange", "(1872-10-01,1872-11-01,P1M)")]] }), "October 1872 (1872-10-01,1872-11-01,P1M)");
  assert.equal(read({ "turbo:times": [[0, 12, time("datetime")]] }), "October 1872 (no day of the calendar)");
  for (const kind of ["duration", "set", "time"]) assert.equal(read({ "turbo:times": [[0, 12, time(kind, "P3D")]] }), NONE, kind);
});

test("an amount is written with its thousands apart and its currency", () => {
  assert.deepEqual(["20000", "1234.50", "999", "-1000000", "0.5", "n/a"].map(grouped), ["20,000", "1,234.50", "999", "-1,000,000", "0.5", "n/a"]);
  const money: Value = { case: "money", value: { currency: "EUR", coefficient: "5", plainAmount: "5000000" } };
  assert.equal(cells(foundIn(made("5 million euros", { "turbo:sentences": [[0, 15]], "turbo:tokens": [[0, 1]], "turbo:money": [[0, 15, money]] })))[3], "5 million euros (5,000,000 EUR)");
});

test("the reading line has one sentence for each kind as it comes in", () => {
  assert.deepEqual(rowSays(foundIn(builtIn())), ["The rules find 3 sentences.", "The list of cities has London, Bombay and Calcutta.", "The rules read 2 dates.", "The rules read 1 amount of money."]);
  const none = foundIn(made("Hello there.", { "turbo:sentences": [[0, 12]], "turbo:tokens": [[0, 5], [6, 11]] }));
  assert.deepEqual(rowSays(none), ["The rules find 1 sentence.", "The list of cities has no place in this sample.", "The rules read no date.", "The rules read no amount of money."]);
  assert.deepEqual(cells(none), ["1", NONE, NONE, NONE]);
  // Many places: five by name, and how many more.
  const many: Found = { ...none, marks: ["A", "B", "C", "D", "E", "F", "G", "A"].map((written) => ({ kind: "place", start: 0, end: 1, written, item: written })) };
  assert.equal(rowSays(many)[1], "The list of cities has A, B, C, D, E and 2 more.");
});

test("a mark reads as what it is and what it was read as", () => {
  const found = foundIn(builtIn());
  assert.deepEqual(found.marks.map((_, k) => markReads(found, k)), [
    "London: a place.",
    "2 October 1872 (1872-10-02): a date.",
    "\u00a320,000 (20,000 GBP): an amount of money.",
    "in eighty days (no day of the calendar): a date.",
    "Bombay: a place.",
    "Calcutta: a place.",
  ]);
  assert.equal(markReads(found, null), "3 sentences, each with its number before it.");
});

test("an answer without a layer the block asked for, or with a place outside the text, is refused", () => {
  assert.throws(() => foundIn(made("One.", {})), { message: "the answer has no turbo:sentences layer" });
  assert.throws(() => foundIn(made("One.", { "turbo:sentences": [[0, 9]], "turbo:tokens": [] })), { message: "a span runs from 0 to 9, and the text has 4 bytes" });
  assert.throws(() => taggedWords(builtIn()), { message: "the answer has no turbo:pos layer" });
});

test("a model is tried on a sample with a word in it, and the embeddings model only with a question", () => {
  const found = foundIn(builtIn());
  assert.equal(found.words, 42);
  const none = foundIn(made("!!!", { "turbo:sentences": [[0, 3]], "turbo:tokens": [] }));
  for (const kind of ["embeddings", "pos", "dependencies", "lemmas"] as const) {
    assert.equal(notTried(kind, QUESTION, found), "", kind);
    assert.equal(notTried(kind, QUESTION, none), NO_WORD, kind);
    assert.equal(notTried(kind, "", found), kind === "embeddings" ? NO_QUESTION : "", kind);
  }
  assert.equal(NO_QUESTION, "Type a question into the box above and click Run.");
});

test("each model is asked for its one step, after the sentences and words", () => {
  const before = ["turbo-structure:blocks", "turbo-sentdetect:rules", "turbo-tokenize:uax29-untyped"];
  assert.deepEqual(BUILT_IN_STEPS, [...before, "turbo-geo:names", "turbo-namefind:rule-entities"]);
  assert.deepEqual(stepsOf("pos"), [...before, "turbo-tagger:pos"]);
  assert.deepEqual(stepsOf("dependencies"), [...before, "turbo-tagger:dependencies"]);
  assert.deepEqual(stepsOf("lemmas"), [...before, "turbo-tagger:lemmas"]);
});

test("embeddings: the lesson's three scores, and the sentence that is closest", () => {
  const r = scored(QUESTION, sentences, vectorsFor(0)) as Of<"embeddings">;
  assert.deepEqual(r.rows.map((s) => [String(s.n), s.cosine]), lessonTable("| Sentence | Cosine similarity to the question |"));
  assert.deepEqual(r.rows.map((s) => s.cosine), ["0.128", "0.675", "0.058"]);
  assert.deepEqual(r.rows.map((s) => s.closest), [false, true, false]);
  assert.equal(r.line, '"How much money did he bet?" is closest to sentence 2.');
  // A bar is as long as its score, and the row has the sentence's first words.
  for (const s of r.rows) assert.equal(s.share.toFixed(3), s.cosine);
  assert.deepEqual(r.rows.map((s) => s.words), ["Phileas Fogg left London on 2 October 1872 with\u2026", "He had bet \u00a320,000 that he would be back in\u2026", "In Bombay they boarded the train for Calcutta\u2026"]);
  assert.equal(widthOf(vectorsFor(0)), 256);
});

test("embeddings: the lesson's other question, with the scores it states", () => {
  const lesson = LESSON.replace(/\s+/g, " ");
  const r = scored("Who was waiting in India?", sentences, vectorsFor(1)) as Of<"embeddings">;
  const [a, b, c] = r.rows.map((s) => s.cosine);
  assert.ok(lesson.includes(`Type **Who was waiting in India?** into the box above the sample and click **Run**. The scores are now ${a}, ${b} and ${c}. Sentence 3 wins`), `${a}, ${b}, ${c}`);
  assert.equal(r.line, '"Who was waiting in India?" is closest to sentence 3.');
});

test("embeddings: scores that read the same tie, one below 0 draws no bar, and a question of unknown words is close to nothing", () => {
  const three = sentences.slice(0, 3);
  const tie = scored("Q?", three, vectors([[1, 0], [1, 1], [1, 1.0002], [-1, 0]])) as Of<"embeddings">;
  assert.deepEqual(tie.rows.map((s) => [s.cosine, s.closest, s.share > 0]), [["0.707", true, true], ["0.707", true, true], ["-1.000", false, false]]);
  assert.equal(tie.line, '"Q?" is closest to sentences 1 and 2.');
  const all = scored("Q?", three, vectors([[1, 0], [1, 0], [2, 0], [3, 0]])) as Of<"embeddings">;
  assert.equal(all.line, '"Q?" is closest to sentences 1, 2 and 3.');
  const none = scored("Zzz?", three, vectors([[0, 0], [1, 0], [0, 1], [-1, -1]])) as Of<"embeddings">;
  assert.equal(none.line, "The model found no word that it knows in the question, so every score is 0.");
  assert.deepEqual(none.rows.map((s) => [s.cosine, s.closest]), [["0.000", false], ["0.000", false], ["0.000", false]]);
  // A score that rounds to zero from below has no sign.
  assert.equal((scored("Q?", three.slice(0, 1), vectors([[1, 0], [-0.0001, 1]])) as Of<"embeddings">).rows[0].cosine, "0.000");
  assert.throws(() => scored("Q?", three, vectors([[1, 0], [1, 0]])), /Expected 4 rows, received 2/);
});

test("a sentence's first words end at a space, with an ellipsis when some are left out", () => {
  assert.equal(firstWords("Short."), "Short.");
  assert.equal(firstWords("x".repeat(FIRST_WORDS)), "x".repeat(FIRST_WORDS));
  assert.equal(firstWords("One two, three", 10), "One two\u2026", "no comma before the ellipsis");
  assert.equal(firstWords("A".repeat(60), 10), `${"A".repeat(10)}\u2026`, "one long word is cut inside");
  assert.equal(firstWords("\u{1F682}\u{1F682}\u{1F682}\u{1F682}", 2), "\u{1F682}\u{1F682}\u2026", "a character outside the first plane is one");
});

test("part of speech: the lesson's twelve tags and six meanings", () => {
  const r = taggedWords(tagged()) as Of<"pos">;
  assert.equal(r.line, "The first sentence, with the model's tag under each word.");
  assert.equal(r.says, "The model has a tag for each of the 42 words.");
  assert.equal(r.pairs.map((p) => `${p.word} ${p.tag}`).join(", "), "Phileas NNP, Fogg NNP, left VBD, London NNP, on IN, 2 CD, October NNP, 1872 CD, with IN, his PRP$, servant NN, Passepartout NNP");
  // The lesson's table has one row a tag, with every word that has it.
  const lesson = lessonTable("| Word | Tag | Meaning |");
  assert.deepEqual(r.key.map((k) => [r.pairs.filter((p) => p.tag === k.term).map((p) => p.word).join(", "), k.term, k.meaning]), lesson);
});

test("part of speech: every word has the sample's 42 under their sentences, with the two tags that the lesson calls wrong", () => {
  const { every } = taggedWords(tagged()) as Of<"pos">;
  assert.deepEqual(every.head, ["#", "Word", "Tag"]);
  assert.deepEqual(every.groups.map((g) => [g.title, g.rows.length]), [["Sentence 1", 12], ["Sentence 2", 12], ["Sentence 3", 18]]);
  const rows = every.groups.flatMap((g) => g.rows);
  assert.deepEqual(rows.map((r) => r[0]), Array.from({ length: 42 }, (_, i) => String(i + 1)));
  assert.deepEqual(rows.filter((r) => ["eighty", "boarded"].includes(r[1])), [["23", "eighty", "NN"], ["28", "boarded", "JJ"]]);
  assert.ok(LESSON.replace(/\s+/g, " ").includes("*eighty* is tagged NN, a noun, where CD is right, and *boarded* is tagged JJ, an adjective"));
});

test("dependencies: the lesson's tree, line for line, and its nine meanings", () => {
  const r = parsedWords(parsed()) as Of<"dependencies">;
  assert.equal(r.line, "The first sentence as a tree: each word under the word it depends on.");
  assert.equal(r.says, 'The first sentence hangs on the word "left".');
  const lines = treeText(r.tree ?? []);
  assert.deepEqual(lines, lessonText("left "));
  assert.equal(lines.length, 12);
  assert.deepEqual(r.key.map((k) => [k.term, k.meaning]), lessonTable("| Label | Meaning |"));
  assert.equal(r.key.length, 9);
});

test("dependencies: every word names the word it depends on with that word's number", () => {
  const { every } = parsedWords(parsed()) as Of<"dependencies">;
  assert.deepEqual(every.head, ["#", "Word", "Depends on", "Label"]);
  assert.deepEqual(every.groups[0].rows, [
    ["1", "Phileas", "left (3)", "nsubj"],
    ["2", "Fogg", "Phileas (1)", "flat"],
    ["3", "left", "none", "root"],
    ["4", "London", "left (3)", "obj"],
    ["5", "on", "2 (6)", "case"],
    ["6", "2", "left (3)", "obl"],
    ["7", "October", "2 (6)", "nmod:unmarked"],
    ["8", "1872", "2 (6)", "nmod:unmarked"],
    ["9", "with", "servant (11)", "case"],
    ["10", "his", "servant (11)", "nmod:poss"],
    ["11", "servant", "left (3)", "obl"],
    ["12", "Passepartout", "servant (11)", "appos"],
  ]);
  assert.equal(every.groups.flatMap((g) => g.rows).length, 42);
});

test("an answer that is no tree is not drawn as one, and every word still lists it", () => {
  const words = ["A", "B", "C"].map((text, i): Word => ({ n: i + 1, text, sentence: 1 }));
  const tree = (...heads: (number | null | undefined)[]): string[] | null => {
    const arcs = new Map(heads.flatMap((head, i): [number, Arc][] => (head === undefined ? [] : [[i, { head, relation: "x" }]])));
    const lines = treeOf(words, arcs);
    return lines && treeText(lines);
  };
  assert.deepEqual(tree(null, 0, 1), ["A        x", "\u2514\u2500 B     x", "   \u2514\u2500 C  x"]);
  assert.equal(tree(1, 2, 0), null, "no root");
  assert.equal(tree(null, null, 0), null, "two roots");
  assert.equal(tree(null, 2, 1), null, "two words that hang on each other");
  assert.equal(tree(null, 1, 0), null, "a word that hangs on itself");
  assert.equal(tree(null, 9, 0), null, "a head outside the sentence");
  assert.equal(tree(null, undefined, 0), null, "a word with no answer");
  // The same through a whole answer: the root of the first sentence is made to hang on a word of its own.
  const typed = parsed();
  for (const a of typed.layers.find((l) => l.id === "turbo:dependencies")?.annotations ?? []) if (a.value.case === "dependency" && a.value.value.targetIndex === 2) a.value.value.headIndex = 0;
  const r = parsedWords(typed) as Of<"dependencies">;
  assert.equal(r.tree, null);
  assert.equal(r.line, "The model's answer for this sentence is not a tree.");
  assert.equal(r.line, NOT_A_TREE);
  assert.deepEqual(r.key, []);
  assert.deepEqual(r.every.groups[0].rows[2], ["3", "left", "Phileas (1)", "root"]);
});

test("lemmas: the lesson's seven words, 7 of 42", () => {
  const r = lemmaWords(lemmatized()) as Of<"lemmas">;
  assert.deepEqual(r.rows.map((w) => [w.word, w.lemma]), lessonTable("| Word | Lemma |"));
  assert.equal(r.line, "7 of 42 words are not in their dictionary form.");
  assert.ok(LESSON.replace(/\s+/g, " ").includes("Seven of the sample's 42 words are not in that form"));
  const rows = r.every.groups.flatMap((g) => g.rows);
  assert.equal(rows.length, 42);
  // A word that differs by its capital only is in the whole list and not in the short one.
  assert.deepEqual(rows.filter((x) => x[1] === "He" || x[1] === "In"), [["13", "He", "he"], ["25", "In", "in"]]);
});

test("lemmas: one word and no word have sentences of their own, and a word without a lemma is not counted", () => {
  const lemma = (targetIndex: number, text: string): Value => ({ case: "lemma", value: { targetIndex, lemma: text } });
  const line = (all: [number, number, Value][]): string => lemmaWords(made("He left", { "turbo:sentences": [[0, 7]], "turbo:tokens": [[0, 2], [3, 7]], "turbo:lemmas": all })).line;
  assert.equal(line([[0, 2, lemma(0, "he")], [3, 7, lemma(1, "leave")]]), "1 of 2 words is not in its dictionary form.");
  assert.equal(line([[0, 2, lemma(0, "he")], [3, 7, lemma(1, "left")]]), "None of the 2 words differs from its dictionary form.");
  assert.equal(line([[0, 2, lemma(0, "he")]]), "None of the 2 words differs from its dictionary form.");
});

test("the keys have all 36 word tags of the Penn Treebank and a meaning for the common relations", () => {
  const tags = "CC CD DT EX FW IN JJ JJR JJS LS MD NN NNS NNP NNPS PDT POS PRP PRP$ RB RBR RBS RP SYM TO UH VB VBD VBG VBN VBP VBZ WDT WP WP$ WRB".split(" ");
  assert.equal(tags.length, 36);
  assert.deepEqual(Object.keys(PENN), tags);
  const common = "root nsubj obj iobj obl det amod advmod aux cop mark cc conj nummod nmod compound xcomp ccomp advcl acl punct flat case appos nmod:poss nmod:unmarked".split(" ");
  for (const label of common) assert.ok(RELATIONS[label], label);
  for (const meaning of [...Object.values(PENN), ...Object.values(RELATIONS)]) assert.ok(meaning && !meaning.endsWith("."), meaning);
  // A tag or a label of another scheme has an empty meaning, and so has a word that every object knows.
  const typed = tagged();
  for (const a of typed.layers.find((l) => l.id === "turbo:pos")?.annotations ?? []) if (a.value.case === "posTag") a.value.value.tag = a.value.value.targetIndex ? "constructor" : "DET";
  assert.deepEqual((taggedWords(typed) as Of<"pos">).key, [{ term: "DET", meaning: "" }, { term: "constructor", meaning: "" }]);
});

test("the sizes in the lesson's list of files are the first model's", () => {
  const [potion] = entries();
  assert.deepEqual(potion.files.map((f) => [f.path, String(f.size).replace(/\B(?=(\d{3})+$)/g, ",")]), lessonTable("| File | Bytes |"));
});

test("a sentence that starts with U+FEFF keeps it", () => {
  const found = foundIn(made("\ufeffFogg left.", { "turbo:sentences": [[0, 13]], "turbo:tokens": [[3, 7], [8, 12]] }));
  assert.deepEqual(found.sentences.map((s) => s.text), ["\ufeffFogg left."]);
  assert.equal(piecesOf(found).map((p) => p.text).join(""), "\ufeffFogg left.");
});
