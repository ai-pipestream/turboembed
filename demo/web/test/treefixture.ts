// The sentences of the dependency parsing lesson with the trees that the
// lesson's model gives them, and made-up trees of any size.

import assert from "node:assert/strict";
import type { DepWord, Parse } from "../src/viz/deptree.js";

/** A sentence and its arcs, one for each word: `head/relation`, or `head/relation=tag`. A head is counted from 1, and 0 is the root, as in CoNLL-U. */
export type Written = readonly [sentence: string, arcs: string];

export const DETECTIVE: Written = ["The detective who followed Fogg arrested him in Liverpool.", "2/det 6/nsubj 4/nsubj 2/acl:relcl 4/obj 0/root 6/obj 9/case 6/obl"];
export const TELESCOPE: Written = ["Fogg saw the ship with his telescope.", "2/nsubj 0/root 4/det 2/obj 7/case 7/nmod:poss 2/obl"];
export const MASTS: Written = ["Fogg saw the ship with two masts.", "2/nsubj 0/root 4/det 2/obj 7/case 7/nummod 4/nmod"];
export const OLD: Written = ["The old man the boats.", "3/det 3/amod 0/root 5/det 3/appos"];
export const CAUGHT: Written = ["The police caught the robber.", "2/det 3/nsubj 0/root 5/det 3/obj"];
export const WAS_CAUGHT: Written = ["The robber was caught by the police.", "2/det 4/nsubj:pass 4/aux:pass 0/root 7/case 7/det 4/obl:agent"];
/** The parser takes "Never had Passepartout seen": its verb comes after its subject, and the subject after a helping verb. */
export const STORM: Written = ["Never had Passepartout seen such a storm.", "4/advmod 4/aux 4/nsubj 0/root 7/det:predet 7/det 4/obj"];
export const STORY: readonly Written[] = [
  ["Phileas Fogg bet half his fortune on a trip around the world.", "3/nsubj 1/flat 0/root 6/det:predet 6/nmod:poss 3/obj 9/case 9/det 3/obl 12/case 12/det 9/nmod"],
  ["A detective took him for a bank robber and followed him.", "2/det 3/nsubj 0/root 3/obj 8/case 8/det 8/compound 3/obl 10/cc 3/conj 10/obj"],
  ["In India, Passepartout rescued a young widow, Aouda.", "2/case 4/obl 4/nsubj 0/root 7/det 7/amod 4/obj 7/appos"],
  ["The detective arrested Fogg in Liverpool.", "2/det 3/nsubj 0/root 3/obj 6/case 3/obl"],
  ["The real robber had been caught by the police in Edinburgh.", "3/det 3/amod 6/nsubj:pass 6/aux 6/aux:pass 0/root 9/case 9/det 6/obl:agent 11/case 6/obl"],
  ["Aouda married Fogg.", "2/nsubj 0/root 2/obj"],
];

/** Short sentences, whose root has the shortest arcs beside it. */
export const WON: Written = ["They won.", "2/nsubj 0/root"];
export const MARRIED: Written = ["Aouda married Fogg.", "2/nsubj 0/root 2/obj"];
/** Ten arcs lead from "that" and from "Jack" up to the root. */
export const JACK: Written = [
  "This is the dog that worried the cat that killed the rat that ate the malt that lay in the house that Jack built.",
  "4/nsubj 4/cop 4/det 0/root 6/nsubj 4/acl:relcl 8/det 6/obj 10/nsubj 8/acl:relcl 12/det 10/obj 14/nsubj 12/acl:relcl 16/det 14/obj 18/nsubj 16/acl:relcl 21/case 21/det 18/obl 24/obj 24/nsubj 21/acl:relcl",
];

/** The sentences of one text, a space between them, as the page reads them from an answer. */
export function treesOf(...sentences: readonly Written[]): Parse[] {
  const text = sentences.map(([sentence]) => sentence).join(" ");
  let at = 0;
  return sentences.map(([sentence, arcs]) => {
    const found = [...sentence.matchAll(/[\p{L}\p{N}'’]+/gu)];
    const its = arcs.split(" ").map((arc) => arc.split(/[/=]/));
    assert.equal(found.length, its.length, `${sentence} has an arc for each word`);
    const words = found.map((m, i): DepWord => {
      const [head, relation, tag = ""] = its[i];
      return { start: at + m.index, end: at + m.index + m[0].length, written: m[0], tag, head: head === "0" ? null : Number(head) - 1, relation };
    });
    const start = at;
    at += sentence.length + 1;
    return { text, start, end: start + sentence.length, words };
  });
}
export const treeOf = (sentence: Written): Parse => treesOf(sentence)[0];

/** Numbers from 0 to 1 that are the same for the same seed. */
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** A tree of `n` words whose arcs may cross: the words are put under one another in a random order. */
export function madeUp(n: number, rand: () => number): Parse {
  const order = Array.from({ length: n }, (_, i) => i).sort(() => rand() - 0.5);
  const names = ["nsubj", "obj", "obl", "det", "conj", "nsubj:pass", "obl:agent", "nmod:unmarked"];
  const arcs = Array.from({ length: n }, () => "");
  order.forEach((word, k) => (arcs[word] = k === 0 ? "0/root" : `${order[Math.floor(rand() * k)] + 1}/${names[Math.floor(rand() * names.length)]}`));
  return treeOf([order.map((_, i) => "abcdefghijklm".slice(0, 1 + ((i * 5) % 11))).join(" "), arcs.join(" ")]);
}
