// The frames of `run parse`, and what its picture, its reading line and
// its table say of the dependency tree of a sentence: how every word
// gets its head, how the sentence hangs from its root as a tree, and
// which phrases hang from the root as its subject and its object. No DOM
// here.

import { childBy, meaningOf, phraseOf, subtree, type Parse } from "./deptree.js";
import { partOf } from "./lemmastory.js";
import { code, count, listed, quoted, say, type Sentence } from "./sentence.js";

/** What a frame has more than the one before it. */
export type Stage = "words" | "near" | "far" | "root" | "tree" | "phrases";

/** A phrase that a frame puts a box round: the word it hangs from, and what it is. */
export interface Marked {
  head: number;
  role: "subject" | "object" | "passive subject" | "agent" | "phrase";
}

export interface Frame {
  stage: Stage;
  says: Sentence;
  marked: readonly Marked[];
}

/** How many words lie between a word and its head. */
const apart = (word: number, head: number): number => Math.abs(word - head) - 1;

/** What the frame says in which the sentence becomes a tree: in a row of words it hangs from its root, and in a column it grows to the right. */
export const treeSays = (row: boolean): Sentence => (row ? say`Pick the sentence up by its root, and every other word hangs from its head.` : say`Each word moves to the right of its head, and the root stays at the left.`);

/** The frames for a sentence that is a tree. A frame with nothing new to show is left out. */
export function story(parse: Parse): Frame[] {
  const { words } = parse;
  const name = (i: number): string => quoted(words[i].written);
  const root = words.findIndex((w) => w.head === null);
  const arcs = words.flatMap((w, i) => (w.head === null ? [] : [{ word: i, head: w.head }]));
  const near = arcs.filter((a) => apart(a.word, a.head) === 0);
  const far = arcs.filter((a) => apart(a.word, a.head) > 0);
  const frames: Frame[] = [];
  const add = (stage: Stage, says: Sentence, marked: readonly Marked[] = []): void => void frames.push({ stage, says, marked });

  if (!arcs.length) add("words", say`The sentence has one word. It is the root, and nothing hangs from it.`);
  else add("words", say`The sentence has ${words.length} words. For each one the parser looks for its head, the word it belongs to.`);
  const first = "An arc goes from each head to the word that belongs to it.";
  if (near.length) {
    const some = near.slice(0, 2).map((a) => `${name(a.word)} to ${name(a.head)}`);
    const these = `${near.length > some.length ? ", such as" : ":"} ${listed(some)}`;
    add("near", near.length === 1 ? say`${first} One word belongs to its neighbour${these}.` : say`${first} Here ${near.length} words belong to a neighbour${these}.`);
  }
  if (far.length) {
    const most = Math.max(...far.map((a) => apart(a.word, a.head)));
    const longest = far.filter((a) => apart(a.word, a.head) === most);
    const joins = say`joins ${name(longest[0].head)} and ${name(longest[0].word)}, with ${count(most, "word")} in between`;
    const which = longest.length === 1 ? "The longest" : longest.length === far.length ? "One of them" : "One of the longest";
    if (!near.length) add("far", say`${first} ${which} ${joins}.`);
    else add("far", far.length === 1 ? say`The last arc is longer. It ${joins}.` : say`The other ${far.length} arcs are longer. ${which} ${joins}.`);
  }
  if (arcs.length) {
    add("root", say`Only ${name(root)} has no head. It is the root of the sentence.`);
    add("tree", treeSays(true));
  }
  const last = phrases(parse, root);
  if (last) add("phrases", last.says, last.marked);
  return frames;
}

/** The last frame: the subject and the object of the root, or its longest phrase when it has neither. */
function phrases(parse: Parse, root: number): { says: Sentence; marked: Marked[] } | null {
  const { words } = parse;
  const verb = quoted(words[root].written);
  const phrase = (i: number): string => quoted(phraseOf(parse, i));
  const [subject, object] = [childBy(words, root, "nsubj"), childBy(words, root, "obj")];
  const [passive, agent] = [childBy(words, root, "nsubj:pass"), childBy(words, root, "obl:agent")];
  if (passive !== null) {
    const marked: Marked[] = [{ head: passive, role: "passive subject" }];
    const says = say`${verb} is passive. Its subject, on the arc ${code("nsubj:pass")}, is the one it was done to: ${phrase(passive)}.`;
    if (agent === null) return { says, marked };
    return { says: say`${says} The one who did it is on ${code("obl:agent")}: ${phrase(agent)}.`, marked: [...marked, { head: agent, role: "agent" }] };
  }
  const link = childBy(words, root, "cop");
  // In "Fogg is a gentleman" the root is no verb.
  if (subject !== null && link !== null) return { says: say`The subject hangs on the arc ${code("nsubj")}: ${phrase(subject)}. The word ${quoted(words[link].written)} links it to ${verb}, the root.`, marked: [{ head: subject, role: "subject" }] };
  if (subject !== null || object !== null) {
    const marked: Marked[] = [];
    if (subject !== null) marked.push({ head: subject, role: "subject" });
    if (object !== null) marked.push({ head: object, role: "object" });
    if (subject !== null && object !== null) return { says: say`The subject of ${verb} hangs on the arc ${code("nsubj")}: ${phrase(subject)}. Its object hangs on ${code("obj")}: ${phrase(object)}.`, marked };
    return subject !== null ? { says: say`The subject of ${verb} hangs on the arc ${code("nsubj")}: ${phrase(subject)}.`, marked } : { says: say`The object of ${verb} hangs on the arc ${code("obj")}: ${phrase(object as number)}.`, marked };
  }
  const under = words.flatMap((w, i) => (w.head === root ? [{ head: i, size: subtree(words, i).length }] : [])).sort((a, b) => b.size - a.size)[0];
  if (!under || under.size < 2) return null;
  return { says: say`A word and all that hangs under it make a phrase. The longest one under ${verb} is ${phrase(under.head)}.`, marked: [{ head: under.head, role: "phrase" }] };
}

/** What the reading line says of word `i`. */
export function reads(parse: Parse, i: number): Sentence {
  const { words } = parse;
  const w = words[i];
  const name = say`${quoted(w.written)}${w.tag ? `, ${partOf(w.tag)},` : ""}`;
  const under = subtree(words, i);
  const phrase = under.length > 1 ? ` With the words under it: ${quoted(phraseOf(parse, i))}.` : "";
  if (words.length === 1) return say`${name} is the root and the only word.`;
  if (w.head === null) return say`${name} is the root. It has no head, and every other word hangs under it.`;
  const meaning = meaningOf(w.relation);
  return say`${name} belongs to ${quoted(words[w.head].written)} by the relation ${code(w.relation)}${meaning ? `: ${meaning}` : ""}.${phrase}`;
}

/** A row of the table for each word: its number from 1, the word, its part of speech when `tagged`, its head and its relation with what that means. */
export const headings = (tagged: boolean): string[] => ["#", "word", ...(tagged ? ["part of speech"] : []), "head", "relation", "meaning"];

export function cells({ words }: Parse, i: number, tagged: boolean): string[] {
  const w = words[i];
  const head = w.head === null ? "none" : `${words[w.head].written} (${w.head + 1})`;
  return [String(i + 1), w.written, ...(tagged ? [partOf(w.tag)] : []), head, w.relation, meaningOf(w.relation)];
}
