// What the cards of `run models` say of a model's licences
// (viz/modelterms.ts), on the real catalog's entries and on the text of
// CC BY-SA 4.0 that the page carries.

import { test } from "node:test";
import assert from "node:assert/strict";
import { TEXTS } from "../src/learn/licencetexts.js";
import {
  AGREED_TO,
  LEARNED_FROM,
  OUR_READING,
  OWN_LICENCE,
  becauseLines,
  classOf,
  creditOf,
  knowLines,
  legalBlocks,
  legalLabel,
  licenceName,
  namesOf,
  recordsLine,
  sameTerms,
  secure,
  sourcesOf,
} from "../src/viz/modelterms.js";
import { LESSON, entries } from "./modelfixture.js";

const [EMBEDDINGS, POS, DEPENDENCIES, LEMMAS, TWO_LICENCES, RESEARCH] = [0, 1, 2, 3, 4, 5];

test("a Creative Commons licence is written as people write it, and any other by its identifier", () => {
  const names = { "CC-BY-SA-4.0": "CC BY-SA 4.0", "CC-BY-3.0-US": "CC BY 3.0 US", "CC-BY-4.0": "CC BY 4.0", "CC-BY-NC-SA-3.0": "CC BY-NC-SA 3.0", "Apache-2.0": "Apache-2.0", MIT: "MIT", "ODC-By-1.0": "ODC-By-1.0", "CC0-1.0": "CC0-1.0", "LicenseRef-RestrictedPublic": "LicenseRef-RestrictedPublic" };
  for (const [id, name] of Object.entries(names)) assert.equal(licenceName(id), name);
  assert.deepEqual(namesOf(entries()[TWO_LICENCES].terms), ["CC BY-SA 3.0", "CC BY-SA 4.0"]);
  const [a] = entries()[DEPENDENCIES].terms;
  assert.deepEqual(namesOf([a, a]), ["CC BY-SA 4.0"], "each once");
  assert.equal(sameTerms(a, { ...a }), true);
  assert.equal(sameTerms(a, { ...a, text: "https://example.com/" }), false, "a licence whose text is at another address is another set of terms");
});

test("what to know: the class in plain words, and that they are our reading", () => {
  const all = entries();
  const open = "Use it for anything, at work too. If you pass it on, keep its licence with it and say where it came from.";
  const alike = "Use it for anything, at work too. If you pass on the model, or something you built from it, that goes out under the same licence, names its source and says what you changed.";
  const local = "Local only. Check the publisher's terms or the non-commercial licence below. Keep the files and any model you train on them on your machine.";
  assert.deepEqual(all.map((e) => knowLines(e)[0]), [open, open, alike, alike, alike, local]);
  for (const e of all) assert.deepEqual(knowLines(e).slice(1), ["This is our reading. The licence's own text is what counts."]);
  assert.equal(OUR_READING, knowLines(all[0])[1]);
  assert.deepEqual(knowLines({ ...all[0], licenceClass: "CLASS_OF_TOMORROW" })[0], "Read the terms at the address below before you use it.");
  assert.deepEqual(all.map((e) => classOf(e.licenceClass)), ["open", "open", "alike", "alike", "alike", "local"]);
  // The lesson says the same of the first two kinds, in its own list.
  const lesson = LESSON.replace(/\s+/g, " ");
  assert.ok(lesson.includes("Use the model for anything, at work too. If you pass it on, keep its licence with it and say where it came from"));
  assert.ok(lesson.includes("If you pass on the model, or something you built from it, that goes out under the same licence, names its source and says what you changed."));
});

test("a treebank that a model learned from five times over is said once", () => {
  const all = entries();
  assert.equal(all[LEMMAS].trainedOn.length, 5, "the catalog lists it once a column");
  const treebank = { name: "Universal Dependencies English Web Treebank r2.18", licence: "CC-BY-SA-4.0", terms: "https://creativecommons.org/licenses/by-sa/4.0/legalcode" };
  assert.deepEqual(sourcesOf(all[LEMMAS]), [treebank]);
  assert.deepEqual(sourcesOf(all[DEPENDENCIES]), [treebank]);
  assert.deepEqual(sourcesOf(all[EMBEDDINGS]).map((s) => s.name), ["allenai/c4 (English), through minishlab/tokenlearn-c4-en-bge-base-v1.5"], "a comma in a name is no column");
  assert.deepEqual(sourcesOf(all[POS]).map(LEARNED_FROM), ["Learned from MASC 3.0.0, under CC BY 3.0 US"]);
  // One source under two licences is two lines: each licence is one to know of.
  const [first] = all[DEPENDENCIES].trainedOn;
  const two = { ...all[DEPENDENCIES], trainedOn: [first, { ...first, licence: "MIT" }] };
  assert.deepEqual(sourcesOf(two).map((s) => s.licence), ["CC-BY-SA-4.0", "MIT"]);
});

test("why a card asks: what it learned from, one line a licence", () => {
  const all = entries();
  const because = (k: number): string[] => becauseLines(all[k], all[k].missingTerms);
  const lesson = "It learned from Universal Dependencies English Web Treebank r2.18, which is under CC BY-SA 4.0.";
  assert.deepEqual(because(DEPENDENCIES), [lesson]);
  assert.deepEqual(because(LEMMAS), [lesson]);
  assert.deepEqual(because(TWO_LICENCES), ["It learned from nyu-mll/multi_nli, which is under CC BY-SA 3.0.", "It learned from stanfordnlp/snli, which is under CC BY-SA 4.0."]);
  // Two sources under one licence, and a model that is itself under what it asks for.
  const e = all[DEPENDENCIES];
  const two = { ...e, trainedOn: [...e.trainedOn, { ...e.trainedOn[0], name: "Another treebank" }] };
  assert.deepEqual(becauseLines(two, e.missingTerms), ["It learned from Universal Dependencies English Web Treebank r2.18 and Another treebank, which are under CC BY-SA 4.0."]);
  assert.deepEqual(becauseLines({ ...e, trainedOn: [] }, e.missingTerms), ["The model itself is under CC BY-SA 4.0."]);
});

test("the credit line says a paragraph that five heads repeat once, and then what each adds", () => {
  const { attribution } = entries()[LEMMAS];
  const once = "Trained on the Universal Dependencies English Web Treebank (Silveira et al., 2014)";
  assert.equal(attribution.split(once).length - 1, 5);
  const credit = creditOf(attribution);
  assert.equal(credit.split(once).length - 1, 1);
  assert.ok(credit.startsWith(attribution.slice(0, attribution.indexOf("(upos)"))), "the paragraph is whole");
  assert.ok(credit.endsWith("(upos): test accuracy 0.9302 (baseline 0.8617, ud-en-ewt-upos); (xpos): test accuracy 0.9207 (baseline 0.8381, ud-en-ewt-xpos); (feats): test accuracy 0.9331 (baseline 0.8292, ud-en-ewt-feats); (lemma): test accuracy 0.9564 (baseline 0.9503, ud-en-ewt-lemma); (deps): test accuracy 0.7874 (baseline 0.3322, ud-en-ewt-deps)"), credit);
  for (const k of [EMBEDDINGS, POS, DEPENDENCIES]) assert.equal(creditOf(entries()[k].attribution), entries()[k].attribution, "one credit is left as it is");
  assert.equal(creditOf("By A. | By B."), "By A. | By B.", "credits with no sentence in common stay apart");
  assert.equal(creditOf("By A. | By A."), "By A.");
});

test("what the click records and for whom, and that nothing can be recorded without a name", () => {
  assert.equal(recordsLine("reader", ["CC BY-SA 4.0"], "I agree: install"), 'Clicking "I agree: install" records on this server that reader agreed to CC BY-SA 4.0, with the time and the name of this model.');
  assert.match(recordsLine("reader", ["CC BY-SA 3.0", "CC BY-SA 4.0"], "I agree: load"), /^Clicking "I agree: load" records .* agreed to CC BY-SA 3\.0 and CC BY-SA 4\.0, with/);
  assert.equal(recordsLine("", ["CC BY-SA 4.0"], "I agree: install"), "This server does not know who you are, so it cannot record an agreement.");
  assert.equal(OWN_LICENCE("Apache-2.0"), "Its own licence: Apache-2.0");
  assert.equal(AGREED_TO("CC-BY-SA-4.0"), "The terms you agreed to: CC BY-SA 4.0");
  assert.equal(legalLabel("CC-BY-SA-4.0"), "The text of CC BY-SA 4.0");
});

test("an address is a link only when it is https", () => {
  assert.equal(secure("https://creativecommons.org/licenses/by-sa/4.0/legalcode"), true);
  for (const text of ["http://example.com", "javascript:alert(1)", "LICENSE.txt", ""]) assert.equal(secure(text), false, text);
  for (const e of entries()) assert.ok(e.terms.every((t) => secure(t.text)));
  assert.equal(entries()[RESEARCH].licence, "Apache-2.0");
});

const LEGAL = TEXTS["CC-BY-SA-4.0"];
const blocks = legalBlocks(LEGAL);
const paragraphs = blocks.flatMap((b) => (b.kind === "para" ? [b] : []));

test("the licence's text in the box has every word of the file, in its order", () => {
  const words = (text: string): string[] => text.split(/\s+/).filter((w) => w && !/^[=-]{3,}$/.test(w));
  assert.deepEqual(words(paragraphs.map((b) => b.text).join(" ")), words(LEGAL));
  assert.equal(blocks.length - paragraphs.length, LEGAL.split("\n").filter((l) => /^\s*(?:={3,}|-{3,})\s*$/.test(l)).length, "each rule of the text is a rule");
});

test("the licence's own numbers open their paragraphs, indented as the text has them", () => {
  // Section 4: a, b and c stand under each other, though the text has an empty line inside b and none before c.
  const at = paragraphs.findIndex((b) => b.text.startsWith("Section 4 -- "));
  assert.deepEqual(paragraphs.slice(at, at + 6).map((b) => [b.text.slice(0, 13), b.indent, b.hang]), [
    ["Section 4 -- ", 0, 0],
    ["Where the Lic", 0, 0],
    ["a. for the av", 2, 3],
    ["b. if You inc", 2, 3],
    ["including for", 5, 0],
    ["c. You must c", 2, 3],
  ]);
  // A number inside an item stands further in than the item's own.
  assert.deepEqual(paragraphs.filter((x) => /^1\. /.test(x.text)).map((x) => [x.indent > 2, x.hang]).slice(0, 1), [[true, 3]]);
});

test("a text's lines flow into paragraphs, cut at empty lines, rules and items", () => {
  assert.deepEqual(legalBlocks("Title\n\nOne\ntwo.\n=====\n  a. First\n     goes on\n  b. Second\n\n       1. Inner\n---"), [
    { kind: "para", text: "Title", indent: 0, hang: 0 },
    { kind: "para", text: "One two.", indent: 0, hang: 0 },
    { kind: "rule" },
    { kind: "para", text: "a. First goes on", indent: 2, hang: 3 },
    { kind: "para", text: "b. Second", indent: 2, hang: 3 },
    { kind: "para", text: "1. Inner", indent: 7, hang: 3 },
    { kind: "rule" },
  ]);
  assert.deepEqual(legalBlocks("\n\n"), []);
});
